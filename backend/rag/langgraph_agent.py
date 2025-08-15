import os
from langgraph.graph import StateGraph, END
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from typing import Dict, Any, Optional, List, Union

try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict
from pydantic import SecretStr, BaseModel, Field, validator
import time
import datetime
import re
import json

# Import the modular intent classifier
from .intent_modules import (
    IntentClassifierFactory,
    IntentType,
    ClassificationResult,
)

# Dynamic NER is imported locally where needed for better performance

# Import configuration
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from config import (
        COMPANY_NAME,
        COMPANY_BRAND,
        COMPANY_CONTEXT,
        DEFAULT_WARRANTY_PERIOD,
    )
except ImportError:
    # Fallback to environment variables if config import fails
    COMPANY_NAME = os.getenv("COMPANY_NAME", "Asian Paints Beautiful Homes")
    COMPANY_BRAND = os.getenv("COMPANY_BRAND", "Asian Paints Beautiful Homes")
    COMPANY_CONTEXT = os.getenv(
        "COMPANY_CONTEXT",
        "Beautiful Homes is a furniture and lighting shop, not a paint store.",
    )
    DEFAULT_WARRANTY_PERIOD = os.getenv("DEFAULT_WARRANTY_PERIOD", "1-year")
    # Dynamic product type mappings are now loaded from the retriever
# No hardcoded mappings needed - they are generated from the dataset


# --- Advanced Product Detail Handler ---
def resolve_product(slots, history=None):
    # First try to get product_name, then fall back to product_type
    product = slots.get("product_name") or slots.get("PRODUCT_TYPE")

    # If we have a product_name, use it directly
    if slots.get("product_name"):
        return slots["product_name"]

    # If we have a PRODUCT_TYPE, try to construct a more specific product name
    if slots.get("PRODUCT_TYPE"):
        product_type = slots["PRODUCT_TYPE"]
        # Try to combine with brand if available
        if slots.get("brand"):
            return f"{slots['brand']} {product_type}"
        # Try to combine with size if available
        elif slots.get("size"):
            return f"{slots['size']} {product_type}"
        else:
            return product_type

    # Fallback to history
    if not product and history:
        for turn in reversed(history or []):
            if "product_name" in turn.get("slots", {}):
                product = turn["slots"]["product_name"]
                break
            elif "PRODUCT_TYPE" in turn.get("slots", {}):
                product = turn["slots"]["PRODUCT_TYPE"]
                break

    return product


def extract_product_name_from_query(user_query):
    """Extract product name from queries like 'give me details of [Product Name]'"""
    import re

    # Pattern to match "details of [Product Name]" or similar
    patterns = [
        r"details of (.+)",
        r"give me details of (.+)",
        r"tell me about (.+)",
        r"what about (.+)",
        r"show me details of (.+)",
        r"get details of (.+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, user_query, re.IGNORECASE)
        if match:
            product_name = match.group(1).strip()
            # Remove trailing punctuation
            product_name = re.sub(r"[^\w\s-]+$", "", product_name)
            return product_name

    return None


def resolve_details(slots, user_query):
    detail = slots.get("PRODUCT_DETAIL")
    if not detail:
        # Look for specific detail keywords in the query
        keywords = [
            "pattern",
            "material",
            "dimensions",
            "color",
            "type",
            "description",
            "brand",
            "price",
            "size",
        ]
        found = [k for k in keywords if k in user_query.lower()]
        # If no specific details requested, return comprehensive details
        return (
            found
            if found
            else ["title", "brand", "price", "material", "color", "size", "category"]
        )
    if isinstance(detail, list):
        return detail
    return [detail]


def get_available_fields(doc):
    return list(doc.metadata.keys())


def map_detail_to_field(detail, available_fields):
    field_map = {
        "pattern": "pattern",
        "material": "material",
        "dimensions": "size",
        "color": "color",
        "type": "sub_category",
        "description": "sku_description",  # Fixed: map description to sku_description field
        "brand": "brand",
        "price": "price",
        "category": "category",
        "size": "size",
        "title": "title",
        "name": "title",
    }
    for k, v in field_map.items():
        if detail.lower() in [k, v] and v in available_fields:
            return v
    if detail in available_fields:
        return detail
    return None


def build_contextual_prompt(product, details, user_query, history, fallback_msg):
    # Format details in a more structured way
    details_text = ""
    for detail_type, value in details.items():
        if value and str(value).lower() != "nan":
            if detail_type == "title":
                details_text += f"Product Name: {value}\n"
            elif detail_type == "price":
                details_text += f"Price: ₹{value}\n"
            elif detail_type == "brand":
                details_text += f"Brand: {value}\n"
            elif detail_type == "material":
                details_text += f"Material: {value}\n"
            elif detail_type == "color":
                details_text += f"Color: {value}\n"
            elif detail_type == "size":
                details_text += f"Size: {value}\n"
            elif detail_type == "category":
                details_text += f"Category: {value}\n"
            else:
                details_text += f"{detail_type.capitalize()}: {value}\n"

    # Smart history selection: preserve important context while optimizing performance
    history_text = ""
    if history:
        # Always include the last 2 turns for immediate context
        recent_turns = history[-2:]

        # Look for product-related context in the last 10 turns
        product_context_turns = []
        for turn in history[-10:]:
            if any(
                keyword in turn.get("message", "").lower()
                for keyword in [
                    "product",
                    "bed",
                    "sofa",
                    "chair",
                    "table",
                    "rug",
                    "light",
                    "curtain",
                ]
            ):
                product_context_turns.append(turn)

        # Combine recent turns with product context turns (avoid duplicates)
        all_relevant_turns = recent_turns + product_context_turns
        unique_turns = []
        seen_messages = set()

        for turn in all_relevant_turns:
            message = turn.get("message", "")
            if message not in seen_messages:
                unique_turns.append(turn)
                seen_messages.add(message)

        # Limit to reasonable size (max 5 turns to balance context and performance)
        selected_turns = unique_turns[-5:]

        history_text = "\n".join(
            f"{turn['role']}: {turn['message']}" for turn in selected_turns
        )

    prompt = (
        f"User asked: '{user_query}'\n"
        f"Product: {product}\n"
        f"Available Details:\n{details_text}\n"
        f"{fallback_msg}\n"
        f"Recent conversation:\n{history_text}\n"
        "Please provide a concise, friendly, and informative response about this product. "
        "Include all available details in a natural, conversational way. "
        "If some information is missing, only mention what is available. "
        "Keep the response focused and helpful."
    )
    return prompt


def advanced_product_detail_handler(slots, retriever, llm, user_query, history=None):
    # First try to extract product name directly from the query
    product = extract_product_name_from_query(user_query)
    print(f"Extracted product from query: {product}")

    # If not found in query, try to resolve from slots
    if not product:
        product = resolve_product(slots, history)
        print(f"Resolved product from slots: {product}")

    if not product:
        return "Which product do you mean? Please specify."
    details_requested = resolve_details(slots, user_query)

    # Try multiple search strategies to find the product
    docs = []

    # Strategy 1: Direct product name search
    docs.extend(retriever.retrieve(product, k=3))

    # Strategy 2: Search with quotes for exact match
    exact_search = f'"{product}"'
    docs.extend(retriever.retrieve(exact_search, k=3))

    # Strategy 3: Search by product type if available
    if slots.get("product_type"):
        product_type_search = f"{slots['product_type']} {product}"
        docs.extend(retriever.retrieve(product_type_search, k=3))

    # Remove duplicates based on content
    unique_docs = []
    seen_content = set()
    for doc in docs:
        content_hash = hash(doc.page_content)
        if content_hash not in seen_content:
            unique_docs.append(doc)
            seen_content.add(content_hash)

    if not unique_docs:
        return f"Sorry, I couldn't find details for {product}."

    # Use the first document (most relevant)
    doc = unique_docs[0]
    available_fields = get_available_fields(doc)
    print(f"Available fields in document: {available_fields}")
    print(f"Document metadata: {doc.metadata}")

    details = {}
    for detail in details_requested:
        field = map_detail_to_field(detail, available_fields)
        if field and field in doc.metadata:
            details[detail] = doc.metadata[field]
        else:
            details[detail] = None

    # Also try to extract from document content if not found in metadata
    content_lower = doc.page_content.lower()
    product_lower = product.lower()

    # Try to find additional details from content
    if not details.get("brand") or details["brand"] is None:
        # Look for brand patterns in content
        brand_patterns = ["brand:", "by", "manufactured by", "produced by"]
        for pattern in brand_patterns:
            if pattern in content_lower:
                # Extract brand after pattern
                start_idx = content_lower.find(pattern) + len(pattern)
                end_idx = content_lower.find(" ", start_idx)
                if end_idx == -1:
                    end_idx = len(content_lower)
                brand = content_lower[start_idx:end_idx].strip()
                if brand and len(brand) > 2:
                    details["brand"] = brand.title()
                    break

    if not details.get("material") or details["material"] is None:
        # Look for material patterns
        material_patterns = [
            "material:",
            "made of",
            "constructed from",
            "fabricated from",
        ]
        for pattern in material_patterns:
            if pattern in content_lower:
                start_idx = content_lower.find(pattern) + len(pattern)
                end_idx = content_lower.find(" ", start_idx)
                if end_idx == -1:
                    end_idx = len(content_lower)
                material = content_lower[start_idx:end_idx].strip()
                if material and len(material) > 2:
                    details["material"] = material.title()
                    break

    if not details.get("color") or details["color"] is None:
        # Look for color patterns
        color_patterns = ["color:", "colour:", "available in", "comes in"]
        for pattern in color_patterns:
            if pattern in content_lower:
                start_idx = content_lower.find(pattern) + len(pattern)
                end_idx = content_lower.find(" ", start_idx)
                if end_idx == -1:
                    end_idx = len(content_lower)
                color = content_lower[start_idx:end_idx].strip()
                if color and len(color) > 2:
                    details["color"] = color.title()
                    break

    # Try to extract description from content if not found in metadata
    if not details.get("description") or details["description"] is None:
        # Look for description patterns
        desc_patterns = ["description:", "details:", "features:", "about:", "overview:"]
        for pattern in desc_patterns:
            if pattern in content_lower:
                start_idx = content_lower.find(pattern) + len(pattern)
                # Look for end of description (next pattern or end of content)
                end_idx = len(content_lower)
                for other_pattern in desc_patterns:
                    if other_pattern in content_lower[start_idx:]:
                        other_idx = content_lower.find(other_pattern, start_idx)
                        if other_idx < end_idx:
                            end_idx = other_idx

                description = content_lower[start_idx:end_idx].strip()
                if (
                    description and len(description) > 10
                ):  # Ensure meaningful description
                    details["description"] = description.capitalize()
                    break

        # If no pattern found, try to extract meaningful content
        if not details.get("description") or details["description"] is None:
            # Look for sentences that contain product-related keywords
            sentences = doc.page_content.split(".")
            for sentence in sentences:
                sentence_lower = sentence.lower()
                if product_lower in sentence_lower and any(
                    keyword in sentence_lower
                    for keyword in [
                        "beautiful",
                        "elegant",
                        "stunning",
                        "features",
                        "design",
                        "style",
                        "quality",
                        "premium",
                    ]
                ):
                    if len(sentence.strip()) > 20:  # Ensure meaningful sentence
                        details["description"] = sentence.strip()
                        break

    print(f"Extracted details: {details}")

    missing = [d for d, v in details.items() if not v]
    fallback_msg = ""
    if missing:
        fallback_msg = f"Sorry, I couldn't find: {', '.join(missing)} for {product}."
    prompt = build_contextual_prompt(
        product, details, user_query, history, fallback_msg
    )

    # Generate natural language response with timeout handling
    try:
        llm_response = llm.predict(prompt)
    except Exception as e:
        print(f"LLM prediction failed: {e}")
        # Fallback response if LLM fails
        details_text = ""
        for detail_type, value in details.items():
            if value and str(value).lower() != "nan":
                if detail_type == "title":
                    details_text += f"Product Name: {value}. "
                elif detail_type == "price":
                    details_text += f"Price: ₹{value}. "
                elif detail_type == "brand":
                    details_text += f"Brand: {value}. "
                elif detail_type == "material":
                    details_text += f"Material: {value}. "
                elif detail_type == "color":
                    details_text += f"Color: {value}. "
                elif detail_type == "size":
                    details_text += f"Size: {value}. "
                elif detail_type == "category":
                    details_text += f"Category: {value}. "
                elif detail_type == "description":
                    details_text += f"Description: {value}. "
                else:
                    details_text += f"{detail_type.capitalize()}: {value}. "

        llm_response = f"Here are the details for {product}: {details_text}"

    # Return structured response for UI
    # Remove description from details to avoid duplication in UI
    filtered_details = {
        k: v
        for k, v in details.items()
        if v and str(v).lower() != "nan" and k != "description"
    }
    return ProductDetailResponse(
        product_name=product,
        details=filtered_details,
        message=llm_response,
    )


# --- Phase 4: Enhanced Intent Classification System ---

# Global intent classifier instance - using hybrid approach with trained model + rule-based fallback
import os

# Domain classification removed - not needed during chat

# Import config for centralized API key management
from config import get_openai_key

# Phase 4: Features are always enabled - no configuration needed
ENABLE_PHASE4_FEATURES = True
ENABLE_DOMAIN_CLASSIFICATION = False  # Not used anymore
ENABLE_HYBRID_RESPONSES = True
ENABLE_SMART_ROUTING = True

current_dir = os.path.dirname(os.path.abspath(__file__))
trained_model_path = os.path.join(current_dir, "..", "trained_deberta_model")

intent_classifier = IntentClassifierFactory.create(
    "improved_hybrid",
    {
        "confidence_threshold": 0.7,
        "primary_classifier": "huggingface",
        "fallback_classifier": "rule_based",
        "openai_fallback": True,  # Enable OpenAI as third fallback
        "enable_intent_specific_rules": True,
        "implementation_configs": {
            "huggingface": {
                "model_path": trained_model_path,
                "device": "cpu",
            },
            "rule_based": {"similarity_threshold": 0.3},
            "openai": {
                "model_name": "gpt-3.5-turbo",  # Use regular model for fallback
                "api_key": get_openai_key(),
                "temperature": 0.0,
                "max_tokens": 10,
            },
        },
    },
)


def set_intent_classifier(classifier):
    """Set the global intent classifier instance"""
    global intent_classifier
    intent_classifier = classifier


def switch_to_huggingface():
    """Switch to HuggingFace implementation"""
    global intent_classifier
    intent_classifier = IntentClassifierFactory.create(
        "huggingface",
        {
            "model_path": trained_model_path,
            "device": "cpu",
            # Intent mapping will be loaded dynamically from trained model
        },
    )
    print("✅ Switched to HuggingFace implementation")


def switch_to_rule_based():
    """Switch to rule-based implementation"""
    global intent_classifier
    intent_classifier = IntentClassifierFactory.create("rule_based")
    print("✅ Switched to rule-based implementation")


def switch_to_improved_hybrid():
    """Switch to improved hybrid implementation with OpenAI fallback"""
    global intent_classifier
    intent_classifier = IntentClassifierFactory.create(
        "improved_hybrid",
        {
            "confidence_threshold": 0.7,
            "primary_classifier": "huggingface",
            "fallback_classifier": "rule_based",
            "openai_fallback": True,  # Enable OpenAI as third fallback
            "enable_intent_specific_rules": True,
            "implementation_configs": {
                "huggingface": {
                    "model_path": trained_model_path,
                    "device": "cpu",
                },
                "rule_based": {"similarity_threshold": 0.3},
                "openai": {
                    "model_name": "gpt-3.5-turbo",  # Use regular model for fallback
                    "api_key": get_openai_key(),
                    "temperature": 0.0,
                    "max_tokens": 10,
                },
            },
        },
    )
    print("✅ Switched to improved hybrid implementation with OpenAI fallback")


def switch_to_hybrid():
    """Switch to legacy hybrid implementation"""
    global intent_classifier
    intent_classifier = IntentClassifierFactory.create_hybrid(
        {
            "implementations": ["huggingface", "rule_based"],
            "min_confidence_threshold": 0.3,
            "fallback_strategy": "best_confidence",
            "implementation_configs": {
                "huggingface": {
                    "model_path": trained_model_path,
                    "device": "cpu",
                    "intent_mapping": {
                        "BUDGET_QUERY": 0,
                        "CATEGORY_LIST": 1,
                        "CLARIFY": 2,
                        "GREETING": 3,
                        "HELP": 4,
                        "INVALID": 5,
                        "PRODUCT_DETAIL": 6,
                        "PRODUCT_SEARCH": 7,
                        "WARRANTY_QUERY": 8,
                    },
                },
                "rule_based": {"similarity_threshold": 0.3},
            },
        }
    )
    print("✅ Switched to legacy hybrid implementation")


# --- Response Schema Validation ---


class ProductSuggestion(BaseModel):
    """Schema for product suggestion responses"""

    type: str = Field(default="product_suggestion")
    summary: str
    products: List[Dict[str, str]] = Field(
        ..., description="List of products with name, price, url"
    )


class CategoryNotFound(BaseModel):
    """Schema for category not found responses"""

    type: str = Field(default="category_not_found")
    requested_category: str
    available_categories: List[str]
    message: str


class BudgetConstraint(BaseModel):
    """Schema for budget constraint responses"""

    type: str = Field(default="budget_constraint")
    category: str
    requested_budget: str
    message: str


class CategoryList(BaseModel):
    """Schema for category listing responses"""

    type: str = Field(default="category_list")
    categories: List[str]
    message: str


class GreetingResponse(BaseModel):
    """Schema for greeting responses"""

    type: str = Field(default="greeting")
    message: str


class ClarificationRequest(BaseModel):
    """Schema for clarification requests"""

    type: str = Field(default="clarification")
    message: str


class ErrorResponse(BaseModel):
    """Schema for error responses"""

    type: str = Field(default="error")
    message: str


class ProductDetailResponse(BaseModel):
    """Schema for product detail responses"""

    type: str = Field(default="product_detail")
    product_name: str
    details: Dict[str, str]
    message: str


# Phase 4: Enhanced Response Schemas
class HybridResponse(BaseModel):
    """Schema for hybrid knowledge + product responses"""

    type: str = Field(default="hybrid")
    knowledge_content: str
    products: List[Dict[str, str]]
    summary: str
    message: str = ""


class ProductEnhancementResponse(BaseModel):
    """Schema for product-enhanced responses"""

    type: str = Field(default="product_enhancement")
    base_response: str
    enhanced_products: List[Dict[str, str]]
    enhancement_reason: str
    message: str = ""


# --- State Management ---


class AgentState(TypedDict, total=False):
    # Core fields (existing)
    user_message: str
    retriever: Any
    llm: Any
    retrieved_docs: Optional[List[Document]]
    llm_response: Optional[Union[Dict, str]]
    intent: Optional[IntentType]
    intent_confidence: Optional[float]
    intent_scores: Optional[Dict[str, float]]
    response_schema: Optional[str]
    last_prompted_slot: Optional[str]
    slots: Dict[str, str]
    conversation_history: Optional[list]
    pending_intent: Optional[IntentType]
    required_slots: Optional[list]
    slot_prompt_turn: Optional[int]
    corrections: Optional[list]
    conversation_summary: Optional[str]
    session_id: Optional[str]
    product_type_mappings: Optional[Dict[str, str]]
    paint_redirect: Optional[bool]

    # Phase 4: Enhanced Blog + Product Integration Fields (optional)
    blog_context: Optional[Dict[str, Any]]  # Blog content context and metadata
    response_type: Optional[
        str
    ]  # "knowledge_only", "product_only", "hybrid", "fallback"
    search_metadata: Optional[Dict[str, Any]]  # Search performance and content sources
    content_sources: Optional[List[str]]  # Sources used for response generation
    knowledge_relevance_score: Optional[float]  # How relevant the knowledge content is
    product_enhancement_score: Optional[float]  # How well products enhance the response


# --- Slot Templates ---
SLOT_TEMPLATES = {
    # Core product-related intents - Only require essential slots
    IntentType.PRODUCT_SEARCH: [
        "product_type",  # Essential - what they want to buy
    ],
    IntentType.PRODUCT_DETAIL: [
        "product_type"
    ],  # Only require product_type, brand is optional
    IntentType.BUDGET_QUERY: [
        "product_type",  # Essential - what they want to buy
        "budget",  # Essential - their budget constraint
    ],
    IntentType.WARRANTY_QUERY: ["product_type", "brand"],
    # Legacy intents (for backward compatibility)
    IntentType.PRODUCT: ["product_type"],  # Simplified - only product_type required
    # IntentType.BUDGET: ["room_type", "product_type", "budget"],  # Legacy - use BUDGET_QUERY
    # No slots needed for these intents
    IntentType.GREETING: [],
    IntentType.HELP: [],
    IntentType.CATEGORY_LIST: [],
    IntentType.INVALID: [],
    IntentType.CLARIFY: [],
    IntentType.META: [],
}


def get_required_slots_for_intent(intent):
    return SLOT_TEMPLATES.get(intent, [])


def reconstruct_product_name_from_entities(extracted_slots, original_text):
    """Reconstruct a product name from extracted entities"""
    # Priority order for product name reconstruction
    if "PRODUCT_NAME" in extracted_slots:
        return extracted_slots["PRODUCT_NAME"]

    # Special handling for known product name patterns
    # Look for patterns like "City Lights", "Lighting Up Lisbon", "Lights Out Gold"
    known_product_patterns = [
        "city lights",
        "lighting up lisbon",
        "lights out gold",
        "drop dead gorgeous",
        "time to shine",
        "keeper of my heart",
        "bolt",
        "positive energy",
        "purity",
        "skyfall",
        "captured",
    ]

    # Known brand names that should not be treated as product names
    known_brands = [
        "pure royale",
        "white teak",
        "asian paints",
        "bathsense",
        "ador",
        "royale",
    ]

    # Check if the original text contains any known product name patterns
    original_lower = original_text.lower()
    for pattern in known_product_patterns:
        if pattern in original_lower:
            # Extract the full product name from the original text
            # Look for the pattern and extend to get the full product name
            start_idx = original_lower.find(pattern)
            if start_idx != -1:
                # Try to extract the full product name (up to the next punctuation or end)
                end_idx = original_text.find("(", start_idx)
                if end_idx == -1:
                    end_idx = original_text.find(")", start_idx)
                if end_idx == -1:
                    end_idx = len(original_text)

                product_name = original_text[start_idx:end_idx].strip()
                return product_name

    # Check if the text contains a known brand (should be treated as BRAND, not PRODUCT_NAME)
    for brand in known_brands:
        if brand in original_lower:
            # If it's a known brand, don't treat it as a product name
            # Let the NER model handle it as BRAND
            pass

    # Combine multiple product types
    if "PRODUCT_TYPE" in extracted_slots:
        product_types = extracted_slots["PRODUCT_TYPE"].split(", ")
        if len(product_types) > 1:
            return " ".join(product_types)
        else:
            base_product = product_types[0]

    # Combine material + product type
    if "MATERIAL" in extracted_slots and "PRODUCT_TYPE" in extracted_slots:
        material = extracted_slots["MATERIAL"]
        product_type = extracted_slots["PRODUCT_TYPE"].split(", ")[
            0
        ]  # Take first if multiple
        return f"{material} {product_type}"

    # Combine color + product type (if color is not a location word)
    if "COLOR" in extracted_slots and "PRODUCT_TYPE" in extracted_slots:
        color = extracted_slots["COLOR"]
        # Filter out location words that might be misclassified as colors
        location_words = [
            "city",
            "town",
            "village",
            "country",
            "state",
            "place",
            "location",
        ]
        if color.lower() not in location_words:
            product_type = extracted_slots["PRODUCT_TYPE"].split(", ")[0]
            return f"{color} {product_type}"

    # Fallback to product type only
    if "PRODUCT_TYPE" in extracted_slots:
        return extracted_slots["PRODUCT_TYPE"]

    # Last resort: return original text
    return original_text


# --- Enhanced Budget Extraction ---
def extract_budget_from_text(text: str) -> Optional[str]:
    """Extract budget information from text using regex patterns"""
    import re

    # Common budget patterns
    patterns = [
        r"budget\s+of\s+(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:rs|rupees?|₹)?",
        r"(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:rs|rupees?|₹)\s+budget",
        r"under\s+(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:rs|rupees?|₹)?",
        r"less\s+than\s+(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:rs|rupees?|₹)?",
        r"(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:rs|rupees?|₹)",
        r"budget\s+(\d+(?:,\d+)*(?:\.\d+)?)",
    ]

    text_lower = text.lower()
    for pattern in patterns:
        match = re.search(pattern, text_lower)
        if match:
            budget_value = match.group(1)
            # Clean up the budget value
            budget_value = budget_value.replace(",", "")
            return budget_value

    return None


# --- Centralized Slot Prompting ---
def prompt_for_slot(state: AgentState, slot: str) -> AgentState:
    # Create more specific and helpful clarification messages

    # Get dynamic brand suggestions from the NER classifier
    brand_suggestions = COMPANY_NAME
    try:
        from rag.intent_modules.dynamic_ner_classifier import get_dynamic_ner_classifier

        ner_classifier = get_dynamic_ner_classifier()
        if ner_classifier and ner_classifier.brand_names:
            # Get first few brands as examples
            sample_brands = list(ner_classifier.brand_names)[:5]
            brand_suggestions = ", ".join(sample_brands) + f", {COMPANY_NAME}"
    except Exception as e:
        print(f"Error getting brand suggestions: {e}")

    # Get dynamic product type suggestions from retriever
    product_type_suggestions = (
        "furniture, lights, bath, rugs, furnishing"  # Default fallback
    )
    retriever = state.get("retriever")
    if retriever and hasattr(retriever, "get_product_type_mappings"):
        mappings = retriever.get_product_type_mappings()
        if mappings:
            product_type_suggestions = ", ".join(
                set(mappings.values())
            )  # Get unique categories

    slot_prompts = {
        "product_type": f"What specific type of product are you looking for? (e.g., {product_type_suggestions})",
        "room_type": "Which room or space are you looking to decorate? (e.g., bathroom, bedroom, living room, kitchen, dining room, balcony, garden, office, study, hall, patio, terrace)",
        "budget": "What's your budget range? (e.g., under 1000, 1000-5000, above 10000)",
        "brand": f"Do you have a preferred brand? (e.g., {brand_suggestions})",
        "color": "What color scheme are you looking for? (e.g., white, blue, neutral, colorful)",
        "material": "Any specific material preference? (e.g., wood, metal, plastic, fabric)",
        "style": "What style are you going for? (e.g., modern, traditional, contemporary, rustic, minimalist)",
        "size": "What size are you looking for? (e.g., small, medium, large, custom)",
        "quantity": "How many items do you need?",
    }

    clarification_msg = slot_prompts.get(
        slot, f"What type of {slot.replace('_', ' ')} are you looking for?"
    )
    state["last_prompted_slot"] = slot
    state["llm_response"] = {"type": "clarification", "message": clarification_msg}
    state["intent"] = IntentType.CLARIFY
    state["slot_prompt_turn"] = len(state.get("conversation_history", []))
    update_conversation_history(state, "system", clarification_msg)
    print(f"Prompting for slot: {slot}")
    return state


# --- Correction Utility (slightly enhanced) ---
def detect_and_apply_correction(state: AgentState, user_message: str) -> bool:
    # Look for 'actually' and known slot names, try to extract new value
    if "actually" in user_message.lower():
        for slot in state.get("slots", {}):
            if slot in user_message.lower():
                # Try to extract value after slot name
                import re

                match = re.search(
                    rf"{slot}[^a-zA-Z0-9]*([\w\s]+)", user_message, re.IGNORECASE
                )
                if match:
                    new_value = match.group(1).strip().split()[0]
                else:
                    new_value = user_message.split()[-1]
                old_value = state["slots"][slot]
                state["slots"][slot] = new_value
                state.setdefault("corrections", []).append(
                    {
                        "slot": slot,
                        "old": old_value,
                        "new": new_value,
                        "turn": len(state.get("conversation_history", [])),
                    }
                )
                state["llm_response"] = {
                    "type": "clarification",
                    "message": f"Updated {slot} to {new_value}.",
                }
                return True
    return False


# --- Conversation Summarization Utility ---
def maybe_summarize_conversation(state: AgentState, llm):
    history = state.get("conversation_history", [])
    if len(history) > 10:
        summary_prompt = (
            "Summarize the following conversation between a user and an assistant:\n"
            + "\n".join([f"{turn['role']}: {turn['message']}" for turn in history])
        )
        summary = llm.predict(summary_prompt)
        state["conversation_summary"] = summary
        return summary
    return state.get("conversation_summary")


# --- Node Definitions ---


def classify_node(state: AgentState) -> AgentState:
    """Robust intent classification with slot-filling support."""
    node_start_time = time.time()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"[{timestamp}] Starting hybrid classify_node...")
    user_message = state.get("user_message", "")
    print(f"[{timestamp}] User message: {user_message}")
    update_conversation_history(state, "user", user_message)

    # Rule-based intent detection overrides
    user_lower = user_message.lower().strip()

    # Import competitor handler
    from .competitor_handler import competitor_handler

    # Check for competitor brands in the request
    competitor_response = competitor_handler.handle_competitor_query(user_message)

    if competitor_response:
        # Handle different types of redirects
        if competitor_response.get("type") == "paint_redirect":
            # Set paint redirect intent
            state["intent"] = IntentType.COMPETITOR_REDIRECT  # Reuse this intent type
            state["intent_confidence"] = 0.95
            state["intent_scores"] = {IntentType.COMPETITOR_REDIRECT.value: 0.95}
            state["competitor_response"] = competitor_response
            state["paint_redirect"] = True
            print(
                f"[{timestamp}] Detected paint request, setting paint redirect: {user_lower}"
            )
        else:
            # Set competitor redirect intent
            state["intent"] = IntentType.COMPETITOR_REDIRECT
            state["intent_confidence"] = 0.95
            state["intent_scores"] = {IntentType.COMPETITOR_REDIRECT.value: 0.95}
            state["competitor_response"] = competitor_response
            print(
                f"[{timestamp}] Detected competitor request, setting COMPETITOR_REDIRECT intent: {user_lower}"
            )
        # Return early to prevent normal intent classification from overriding
        return state
    else:
        # Handle short responses that might be slot values
        if len(user_lower.split()) <= 2 and state.get("last_prompted_slot"):
            # This is likely a slot value, not a new conversation
            pass
        elif len(user_lower.split()) <= 2 and not state.get("last_prompted_slot"):
            # Check if this looks like a product type or category
            product_keywords = [
                "furniture",
                "furnishings",
                "sofa",
                "chair",
                "table",
                "bed",
                "desk",
                "wardrobe",
                "cabinet",
                "curtain",
                "drape",
                "blind",
                "shade",
                "rug",
                "carpet",
                "mat",
                "light",
                "lamp",
                "chandelier",
                "bath",
                "shower",
                "toilet",
                "sink",
                "kitchen",
                "dining",
                "bedroom",
                "living",
                "study",
                "office",
            ]

            if any(keyword in user_lower for keyword in product_keywords):
                # This is likely a product type, treat as PRODUCT_SEARCH
                state["intent"] = IntentType.PRODUCT_SEARCH
                state["intent_confidence"] = 0.8
                state["intent_scores"] = {IntentType.PRODUCT_SEARCH.value: 0.8}
                print(
                    f"[{timestamp}] Short message detected as product type: {user_lower}"
                )
                # Continue with slot extraction below
            else:
                # Let the classifier handle it
                pass

    # Slot correction
    if detect_and_apply_correction(state, user_message):
        return state

    # Slot timeout/reset
    if state.get("last_prompted_slot") and state.get("slot_prompt_turn") is not None:
        turns_since_prompt = (
            len(state.get("conversation_history", [])) - state["slot_prompt_turn"]
        )
        if turns_since_prompt > 3:
            state["last_prompted_slot"] = None
            state["slot_prompt_turn"] = None
            state["slots"] = {}
            state["llm_response"] = {
                "type": "clarification",
                "message": "Let's start over. What are you looking for?",
            }
            return state

    # Slot-filling: If waiting for a slot, try NER first, then fall back to full message
    if state.get("last_prompted_slot"):
        slot = state["last_prompted_slot"]
        # Normalize slot name to match required_slots
        slot = slot.replace(" ", "_").lower()

        # First, try to extract the requested entity type using NER
        try:
            # Use dynamic NER extraction
            from rag.intent_modules.dynamic_ner_classifier import (
                extract_slots_from_text_dynamic,
            )

            extracted_slots = extract_slots_from_text_dynamic(user_message)
            print(
                f"[{timestamp}] Dynamic NER extraction for slot '{slot}': {extracted_slots}"
            )

            # Map slot names to entity types
            slot_to_entity_mapping = {
                "product_type": "PRODUCT_TYPE",
                "room_type": "ROOM",
                "brand": "BRAND",
                "color": "COLOR",
                "material": "MATERIAL",
                "size": "SIZE",
                "style": "STYLE",
                "budget": "BUDGET",
                "product_name": "PRODUCT_NAME",
            }

            target_entity = slot_to_entity_mapping.get(slot)

            # For product_type slot, prioritize PRODUCT_NAME if available
            if slot == "product_type" and "PRODUCT_NAME" in extracted_slots:
                value = extracted_slots["PRODUCT_NAME"]
                print(
                    f"[{timestamp}] ✅ Using PRODUCT_NAME '{value}' for product_type slot"
                )
            elif slot == "product_type" and (
                "PRODUCT_TYPE" in extracted_slots
                or "PRODUCT_NAME" in extracted_slots
                or "MATERIAL" in extracted_slots
            ):
                # Try to reconstruct a product name from multiple entities
                value = reconstruct_product_name_from_entities(
                    extracted_slots, user_message
                )
                print(f"[{timestamp}] ✅ Reconstructed product name: '{value}'")
            elif slot == "brand" and "BRAND" in extracted_slots:
                # Handle brand slot specifically
                value = extracted_slots["BRAND"]
                print(f"[{timestamp}] ✅ Using BRAND '{value}' for brand slot")
            elif target_entity and target_entity in extracted_slots:
                # NER found the requested entity type
                value = extracted_slots[target_entity]

                # Post-process to filter out obviously incorrect classifications
                if target_entity == "COLOR":
                    # Filter out non-color words
                    non_color_words = [
                        "city",
                        "town",
                        "village",
                        "country",
                        "state",
                        "place",
                        "location",
                    ]
                    if value.lower() in non_color_words:
                        print(
                            f"[{timestamp}] ⚠️ Filtered out non-color word '{value}' from COLOR slot"
                        )
                        value = user_message.strip()
                    else:
                        print(f"[{timestamp}] ✅ NER found {slot} = '{value}'")
                else:
                    print(f"[{timestamp}] ✅ NER found {slot} = '{value}'")
            else:
                # NER didn't find the requested entity, use the full message
                value = user_message.strip()
                print(
                    f"[{timestamp}] ⚠️ NER didn't find {slot}, using full message: '{value}'"
                )

        except Exception as e:
            print(f"[{timestamp}] ❌ NER extraction failed: {e}, using full message")
            value = user_message.strip()

        state.setdefault("slots", {})[slot] = value
        print(f"[{timestamp}] Filled slot: {slot} = {value}")
        print(f"[{timestamp}] Current slots: {state['slots']}")
        state["last_prompted_slot"] = None
        state["slot_prompt_turn"] = None

        # Check if we now have all required slots for the pending intent
        if "pending_intent" in state:
            pending_intent = state["pending_intent"]
            required_slots = get_required_slots_for_intent(pending_intent)
            current_slots = state.get("slots", {})

            # If all required slots are filled, restore the pending intent
            if all(slot in current_slots for slot in required_slots):
                state["intent"] = state.pop("pending_intent")
                print(f"[{timestamp}] Restored pending intent: {state['intent']}")
            else:
                # Still missing slots, continue with clarification
                missing_slots = [s for s in required_slots if s not in current_slots]
                if missing_slots:
                    return prompt_for_slot(state, missing_slots[0])
        else:
            # Let the intent classifier determine the intent based on the filled slots
            pass
        return state

    # Use hybrid intent classifier with error handling and analytics
    try:
        # Import analytics module
        from rag.intent_modules.intent_analytics import record_classification_event

        print(
            f"[{timestamp}] 🎯 STARTING INTENT CLASSIFICATION for: '{user_message[:50]}{'...' if len(user_message) > 50 else ''}'"
        )

        # Get conversation context for intent classification
        conversation_context = None
        if state.get("conversation_context_manager"):
            try:
                conversation_context = state[
                    "conversation_context_manager"
                ].get_context_for_query(
                    state.get("session_id", "default"), user_message
                )
                print(
                    f"[{timestamp}] 🔍 Using conversation context: {conversation_context.get('conversation_type', 'unknown')}"
                )
            except Exception as e:
                print(f"[{timestamp}] ⚠️ Could not get conversation context: {e}")

        classification_result = intent_classifier.classify_intent(
            user_message, conversation_context
        )
        if classification_result is None:
            print(f"[{timestamp}] ❌ Intent classifier returned None, using fallback")
            # Fallback to CLARIFY intent
            intent = IntentType.CLARIFY
            confidence = 0.1
            method = "fallback"
            reasoning = "Intent classifier failed, using fallback"
            scores = {}
            processing_time = 0.0

            # Record analytics for fallback
            record_classification_event(
                user_message=user_message,
                classifier_method=method,
                intent=intent.value,
                confidence=confidence,
                processing_time=processing_time,
                session_id=state.get("session_id", "default"),
                success=False,
                error_message="Intent classifier returned None",
            )
        else:
            intent = classification_result.intent
            confidence = classification_result.confidence
            method = classification_result.method
            reasoning = classification_result.reasoning
            scores = classification_result.scores
            processing_time = classification_result.processing_time

            # Enhanced logging for intent classification results
            print(f"[{timestamp}] 🎉 INTENT CLASSIFICATION COMPLETE:")
            print(
                f"[{timestamp}]   📝 Query: '{user_message[:40]}{'...' if len(user_message) > 40 else ''}'"
            )
            print(f"[{timestamp}]   🎯 Intent: {intent.value}")
            print(f"[{timestamp}]   📊 Confidence: {confidence:.3f}")
            print(f"[{timestamp}]   🔧 Method: {method}")
            print(f"[{timestamp}]   ⏱️  Processing Time: {processing_time*1000:.2f}ms")
            print(f"[{timestamp}]   💭 Reasoning: {reasoning}")

            # Record analytics for successful classification
            record_classification_event(
                user_message=user_message,
                classifier_method=method,
                intent=intent.value,
                confidence=confidence,
                processing_time=processing_time,
                session_id=state.get("session_id", "default"),
                success=True,
            )
    except Exception as e:
        print(f"[{timestamp}] ❌ Intent classifier failed with error: {e}")
        # Fallback to CLARIFY intent
        intent = IntentType.CLARIFY
        confidence = 0.1
        method = "error_fallback"
        reasoning = f"Intent classifier error: {e}"
        scores = {}
        processing_time = 0.0

        # Record analytics for error
        try:
            from rag.intent_modules.intent_analytics import record_classification_event

            record_classification_event(
                user_message=user_message,
                classifier_method=method,
                intent=intent.value,
                confidence=confidence,
                processing_time=processing_time,
                session_id=state.get("session_id", "default"),
                success=False,
                error_message=str(e),
            )
        except:
            pass  # Don't let analytics recording break the main flow

    # Note: Semantic analysis is now handled in the rule-based classifier
    # The LangGraph agent focuses on routing and execution, not intent classification logic

    # Note: Conversational components are now initialized globally in run_agent
    # and passed through the state to all nodes

    # Intent classification is handled by the rule-based classifier with semantic analysis
    # The LangGraph agent focuses on routing and execution based on the classified intent
    print(
        f"[{timestamp}] ✅ FINAL INTENT DECISION: {intent.value} (confidence: {confidence:.3f}, method: {method})"
    )

    # Ensure intent is properly set in state
    state["intent"] = intent
    state["intent_confidence"] = confidence
    state["intent_scores"] = scores

    # Phase 4: Response type determination
    response_type = determine_response_type(intent)
    state["response_type"] = response_type
    print(f"[{timestamp}] 🎯 Phase 4: Response type determined as '{response_type}'")

    # Log the final intent decision
    print(f"[{timestamp}] FINAL INTENT DECISION: {intent.value}")

    # Set dynamic required slots based on final intent (after overrides)
    final_intent = state[
        "intent"
    ]  # Use the state intent which may have been overridden
    state["required_slots"] = get_required_slots_for_intent(final_intent)
    print(
        f"[{timestamp}] Final intent: {final_intent}, Required slots: {state['required_slots']}"
    )

    # Ensure proper slot initialization for product searches
    if final_intent in [
        IntentType.PRODUCT_SEARCH,
        IntentType.PRODUCT_DETAIL,
        IntentType.BUDGET_QUERY,
    ]:
        if "slots" not in state:
            state["slots"] = {}
        print(f"[{timestamp}] Initialized slots for product intent: {state['slots']}")

    # Enhanced slot extraction for product-related intents
    if intent in [
        IntentType.PRODUCT_SEARCH,
        IntentType.PRODUCT_DETAIL,
        IntentType.BUDGET_QUERY,
        IntentType.WARRANTY_QUERY,
        IntentType.PRODUCT,  # Legacy
        # IntentType.BUDGET,  # Legacy - use BUDGET_QUERY
    ]:
        # Check if this is a new conversation (not a follow-up)
        conversation_history = state.get("conversation_history", [])
        if len(conversation_history) <= 2:  # New conversation
            print(f"[{timestamp}] New conversation detected, clearing previous slots")
            state["slots"] = {}
            state["last_prompted_slot"] = None
            state["slot_prompt_turn"] = None
        try:
            # Fast NER-based extraction
            from rag.intent_modules.dynamic_ner_classifier import (
                extract_slots_from_text_dynamic,
            )

            extracted_slots = extract_slots_from_text_dynamic(user_message)
            if extracted_slots:
                print(f"[{timestamp}] NER extracted slots: {extracted_slots}")
                # Map NER entity types to slot names
                slot_mapping = {
                    "PRODUCT_TYPE": "product_type",
                    "PRODUCT_NAME": "product_name",  # Add missing PRODUCT_NAME mapping
                    "ROOM_TYPE": "room_type",
                    "ROOM": "room_type",  # Add this mapping
                    "BRAND": "brand",
                    "COLOR": "color",
                    "MATERIAL": "material",
                    "BUDGET_RANGE": "budget",
                    "BUDGET": "budget",  # Add this mapping
                    "SIZE": "size",
                    "STYLE": "style",
                    "OCCASION": "occasion",
                    "PATTERN": "pattern",
                    "WARRANTY": "warranty",
                    "CATEGORY": "category",
                }

                # Smart NER validation: Filter out generic reference words that NER incorrectly classifies
                # Only for reference intents, and only if the extracted "product type" is actually a reference word
                if (
                    intent in [IntentType.WARRANTY_QUERY, IntentType.PRODUCT_DETAIL]
                    and "PRODUCT_TYPE" in extracted_slots
                ):
                    extracted_product = extracted_slots["PRODUCT_TYPE"].lower().strip()
                    # These are reference words, not actual product types
                    reference_words = {"product", "item", "thing", "stuff", "object"}

                    if extracted_product in reference_words:
                        print(
                            f"[{timestamp}] Reference intent with generic word '{extracted_product}' detected - ignoring NER extraction"
                        )
                        extracted_slots.pop("PRODUCT_TYPE", None)
                    else:
                        print(
                            f"[{timestamp}] Reference intent but legitimate product type '{extracted_product}' detected - keeping extraction"
                        )

                # Update slots with extracted entities
                for entity_type, value in extracted_slots.items():
                    if entity_type in slot_mapping:
                        slot_name = slot_mapping[entity_type]
                        state.setdefault("slots", {})[slot_name] = value
                        print(f"[{timestamp}] Auto-filled slot: {slot_name} = {value}")

            # Fast budget extraction using regex patterns
            if "budget" not in state.get("slots", {}):
                budget_value = extract_budget_from_text(user_message)
                if budget_value:
                    state.setdefault("slots", {})["budget"] = budget_value
                    print(
                        f"[{timestamp}] Enhanced budget extraction: budget = {budget_value}"
                    )

            # Fast product type extraction for common patterns
            if "product_type" not in state.get("slots", {}):
                # Look for common product types
                product_patterns = [
                    r"(furniture|furnishings?|sofa|chair|table|bed|desk|wardrobe|cabinet)",
                    r"(curtain|drape|blind|shade)",
                    r"(rug|carpet|mat)",
                    r"(light|lamp|chandelier|bulb)",
                    r"(bath|shower|toilet|sink)",
                    r"(kitchen|cook|dining)",
                    r"(bedroom|living|dining|study|office)",
                ]

                for pattern in product_patterns:
                    match = re.search(pattern, user_message.lower())
                    if match:
                        product_type = match.group(1)
                        state.setdefault("slots", {})["product_type"] = product_type
                        print(
                            f"[{timestamp}] Enhanced product type extraction: product_type = {product_type}"
                        )
                        break

            # Extract style information
            if "style" not in state.get("slots", {}):
                style_patterns = [
                    r"(modern|contemporary|traditional|classic|minimalist|rustic|bohemian|industrial|scandinavian|vintage|art deco|mid-century)",
                ]
                for pattern in style_patterns:
                    match = re.search(pattern, user_message.lower())
                    if match:
                        style = match.group(1)
                        state.setdefault("slots", {})["style"] = style
                        print(f"[{timestamp}] Style extraction: style = {style}")
                        break

            # Extract budget information
            if "budget" not in state.get("slots", {}):
                budget_patterns = [
                    r"(\d+)\s*(lakh|lac|lakhs|lacs)",
                    r"(\d+)\s*(thousand|k)",
                    r"(\d+)\s*(crore|crores)",
                    r"budget\s*of\s*(\d+)",
                    r"(\d+)\s*rs?",
                ]
                for pattern in budget_patterns:
                    match = re.search(pattern, user_message.lower())
                    if match:
                        budget_value = match.group(1)
                        budget_unit = match.group(2) if len(match.groups()) > 1 else ""
                        budget = f"{budget_value} {budget_unit}".strip()
                        state.setdefault("slots", {})["budget"] = budget
                        print(f"[{timestamp}] Budget extraction: budget = {budget}")
                        break

            # Smart post-processing to extract room information from product types
            # Only extract room_type if product_type actually contains room information
            if "product_type" in state.get("slots", {}):
                product_type = state["slots"]["product_type"].lower()

                # Check if product_type already contains room/space information
                room_keywords = [
                    # Indoor rooms
                    "bathroom",
                    "bedroom",
                    "living",
                    "dining",
                    "kitchen",
                    "office",
                    "study",
                    "garage",
                    "basement",
                    "attic",
                    "hall",
                    "corridor",
                    "passage",
                    "entryway",
                    "foyer",
                    "pantry",
                    "laundry",
                    "mudroom",
                    "closet",
                    "wardrobe",
                    "nursery",
                    "kids",
                    "children",
                    "guest",
                    "master",
                    # Outdoor spaces
                    "balcony",
                    "terrace",
                    "patio",
                    "deck",
                    "porch",
                    "garden",
                    "yard",
                    "backyard",
                    "frontyard",
                    "outdoor",
                    "veranda",
                    "lanai",
                    "sunroom",
                    "conservatory",
                    # Commercial spaces
                    "lobby",
                    "reception",
                    "conference",
                    "meeting",
                    "waiting",
                    "break",
                    "cafeteria",
                    "canteen",
                    # Common variations
                    "room",
                    "area",
                    "space",
                    "zone",
                    "section",
                ]

                # Only extract room_type if:
                # 1. room_type is not already present
                # 2. product_type actually contains a room keyword
                # 3. The room keyword is not just a generic term like "accessories"
                if "room_type" not in state.get("slots", {}):
                    extracted_room = None
                    for room_keyword in room_keywords:
                        if room_keyword in product_type:
                            extracted_room = room_keyword
                            break

                    if extracted_room:
                        state["slots"]["room_type"] = extracted_room
                        print(
                            f"[{timestamp}] Auto-extracted room_type: {extracted_room} from product_type"
                        )
                    else:
                        print(
                            f"[{timestamp}] No room information found in product_type: '{product_type}'"
                        )

            # Debug: Print current slots after extraction
            print(f"[{timestamp}] Current slots after NER: {state.get('slots', {})}")
        except Exception as e:
            print(f"[{timestamp}] NER extraction failed: {e}")

    # If a slot is needed, store the intent for after slot-filling
    if intent == IntentType.CLARIFY:
        state["pending_intent"] = intent

    node_end_time = time.time()
    node_response_time = node_end_time - node_start_time
    print(
        f"[{timestamp}] classify_node total response time: {node_response_time:.2f} seconds"
    )

    return state


def retrieve_node(state: AgentState) -> AgentState:
    """Smart retrieve node with content type detection and quality ranking."""
    node_start_time = time.time()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"[{timestamp}] Starting SMART retrieve_node...")
    print(f"[{timestamp}] Retrieve node - State keys: {list(state.keys())}")
    print(f"[{timestamp}] Retrieve node - Intent: {state.get('intent')}")
    print(f"[{timestamp}] Retrieve node - Slots: {state.get('slots')}")
    retriever = state.get("retriever")
    user_message = state.get("user_message", "")
    slots = state.get("slots", {})
    intent = state.get("intent", "")

    # Smart content routing based on intent and content type
    retrieve_start = time.time()

    print(f"[{timestamp}] 🧠 Smart routing - Intent: {intent}")

    # Determine search strategy based on intent
    if intent == "BLOG_QUERY":
        # User wants knowledge - search blogs
        print(f"[{timestamp}] 📚 Searching for KNOWLEDGE content...")
        all_docs = retriever.search_knowledge(user_message, k=8)
        search_type = "KNOWLEDGE"

    elif intent == "PRODUCT_SEARCH":
        # User wants products - search products
        print(f"[{timestamp}] 🛍️ Searching for PRODUCT content...")
        category = slots.get("category") or slots.get("product_type")
        all_docs = retriever.search_products(user_message, category=category, k=8)
        search_type = "PRODUCTS"

    elif intent == "PRODUCT_DETAIL":
        # User wants specific product details - search products
        print(f"[{timestamp}] 🔍 Searching for PRODUCT DETAILS...")
        category = slots.get("category") or slots.get("product_type")
        all_docs = retriever.search_products(user_message, category=category, k=6)
        search_type = "PRODUCT_DETAILS"

    else:
        # Hybrid search - get both knowledge and products
        print(f"[{timestamp}] 🔄 Performing HYBRID search...")
        all_docs = retriever.search_hybrid(user_message, k=8)
        search_type = "HYBRID"

    print(f"[{timestamp}] Found {len(all_docs)} documents using {search_type} search")

    # Quality ranking and deduplication
    print(f"[{timestamp}] 🏆 Ranking documents by quality...")

    # Remove duplicates first
    unique_docs = []
    seen_content = set()
    for doc in all_docs:
        content_hash = hash(doc.page_content)
        if content_hash not in seen_content:
            unique_docs.append(doc)
            seen_content.add(content_hash)

    print(f"[{timestamp}] After deduplication: {len(unique_docs)} unique documents")

    # Apply quality ranking
    if unique_docs:
        ranked_docs = retriever.rank_by_quality(unique_docs, user_message)
        print(
            f"[{timestamp}] Quality ranking completed - top document score calculated"
        )
    else:
        ranked_docs = []
        print(f"[{timestamp}] ⚠️ No documents to rank")

    # Filter out irrelevant products when we have specific context
    if slots.get("product_type") and (slots.get("size") or slots.get("room_type")):
        filtered_docs = []
        requested_product_type = slots["product_type"].lower()

        for doc in unique_docs:
            doc_content = doc.page_content.lower()
            # Check if the document actually contains the requested product type
            if requested_product_type in doc_content:
                # Additional check: avoid including related but different products
                # e.g., if user asks for "beds", don't include "bedside table"
                if requested_product_type == "bed":
                    # Only include if it's actually a bed, not bedside table
                    if "bedside" not in doc_content and "side table" not in doc_content:
                        filtered_docs.append(doc)
                elif requested_product_type == "sofa":
                    # Only include if it's actually a sofa, not sofa cover
                    if "cover" not in doc_content and "fabric" not in doc_content:
                        filtered_docs.append(doc)
                else:
                    filtered_docs.append(doc)

        unique_docs = filtered_docs
        print(
            f"[{timestamp}] Filtered to {len(unique_docs)} relevant docs after context filtering"
        )

    # Use ranked documents for final response
    if "ranked_docs" in locals() and ranked_docs:
        docs = ranked_docs[:10]  # Top 10 ranked documents
        print(f"[{timestamp}] Using top {len(docs)} ranked documents")
    else:
        docs = unique_docs[:10]  # Fallback to top 10 unique documents
        print(f"[{timestamp}] Using top {len(docs)} unique documents (ranking failed)")

    retrieve_end = time.time()
    retrieve_time = retrieve_end - retrieve_start

    state["retrieved_docs"] = docs
    print(
        f"[{timestamp}] 🎯 Final result: {len(docs)} documents for response generation in {retrieve_time:.2f} seconds"
    )

    # Debug: Print some sample documents to see what's being retrieved
    # if docs:
    #     print(f"[{timestamp}] Sample retrieved documents:")
    #     for i, doc in enumerate(docs[:3]):  # Show first 3 docs
    #         print(f"[{timestamp}] Doc {i+1}: {doc.page_content[:200]}...")
    #         if hasattr(doc, "metadata") and doc.metadata:
    #             print(f"[{timestamp}] Doc {i+1} metadata: {doc.metadata}")

    node_end_time = time.time()
    node_response_time = node_end_time - node_start_time
    print(
        f"[{timestamp}] retrieve_node total response time: {node_response_time:.2f} seconds"
    )
    return state


# --- Reason Node ---
def is_out_of_domain(user_message: str, intent_confidence: float = None) -> bool:
    """Check if the message is clearly outside the home decor domain"""
    user_lower = user_message.lower().strip()

    # Debug: Print the message being checked
    print(f"🔍 Checking domain for: '{user_message}' (confidence: {intent_confidence})")

    # If we have high confidence from the ML model, trust it
    if intent_confidence is not None and intent_confidence >= 0.5:
        print(f"✅ High confidence ({intent_confidence:.3f}) - trusting ML model")
        return False

    # Clear out-of-domain patterns (comprehensive)
    out_of_domain_patterns = [
        # Math/calculations
        r"\d+\s*[+\-*/]\s*\d+",  # Mathematical operations
        r"calculate\s+",  # Calculate requests
        r"solve\s+",  # Solve requests
        r"what\s+is\s+\d+\s*[+\-*/]\s*\d+",  # Math questions
        # Only flag clearly out-of-domain questions, not general "what is" questions
        r"who\s+is\s+(narendra|modi|president|prime minister|celebrity|actor|actress|singer|artist|writer|author|scientist|doctor|teacher|student)",  # Specific person questions
        r"what\s+is\s+(capital|population|weather|stock price|birthday|age|time|date|today)",  # Specific non-product questions
        r"capital\s+of\s+",  # Geography questions
        r"weather\s+in\s+",  # Weather questions
        r"weather\s+",  # General weather
        r"stock\s+price\s+of\s+",  # Stock market
        r"population\s+of\s+",  # Population questions
        r"when\s+was\s+",  # Historical questions
        r"where\s+is\s+",  # Location questions
        r"how\s+old\s+is\s+",  # Age questions
        r"birthday\s+of\s+",  # Birthday questions
        # Entertainment
        r"tell\s+me\s+a\s+joke",  # Jokes
        r"play\s+music",  # Music
        r"recommend\s+a\s+movie",  # Movies
        r"song\s+",  # Songs
        r"movie\s+",  # Movies
        r"game\s+",  # Games
        # Technical/Programming
        r"how\s+to\s+code",  # Programming
        r"programming\s+help",  # Programming help
        r"debug\s+",  # Debugging
        r"error\s+",  # Errors
        # Time/Date specific
        r"what\s+time\s+is\s+it",  # Time
        r"what\s+date\s+is\s+it",  # Date
        r"today\s+is\s+",  # Today
        r"current\s+time",  # Current time
        # Sports
        r"football\s+",  # Football
        r"basketball\s+",  # Basketball
        r"tennis\s+",  # Tennis
        r"soccer\s+",  # Soccer
        r"baseball\s+",  # Baseball
        r"hockey\s+",  # Hockey
        r"sport\s+",  # General sports
        # Politics/News
        r"politics\s+",  # Politics
        r"news\s+",  # News
        r"election\s+",  # Elections
        r"president\s+",  # President
        r"prime\s+minister",  # Prime Minister
        r"minister\s+",  # Minister
        # Health/Fitness
        r"health\s+",  # Health
        r"fitness\s+",  # Fitness
        r"exercise\s+",  # Exercise
        r"diet\s+",  # Diet
        r"medicine\s+",  # Medicine
        # Education
        r"education\s+",  # Education
        r"school\s+",  # School
        r"university\s+",  # University
        r"college\s+",  # College
        r"study\s+",  # Study
        # Travel
        r"travel\s+",  # Travel
        r"vacation\s+",  # Vacation
        r"trip\s+",  # Trip
        r"hotel\s+",  # Hotel
        r"flight\s+",  # Flight
        # Cooking/Food
        r"cooking\s+",  # Cooking
        r"recipe\s+",  # Recipe
        r"food\s+",  # Food
        r"restaurant\s+",  # Restaurant
        # Work/Business
        r"work\s+",  # Work
        r"job\s+",  # Job
        r"business\s+",  # Business
        r"company\s+",  # Company
        r"office\s+",  # Office
    ]

    import re

    # Check for clear out-of-domain patterns
    for pattern in out_of_domain_patterns:
        if re.search(pattern, user_lower):
            print(f"❌ Out-of-domain pattern detected: {pattern}")
            return True

    # Check for very short messages that might be unclear
    # Only reject if it's a single word AND doesn't contain any recognizable patterns
    if len(user_lower.split()) <= 1:
        # Allow common greetings and help words
        if any(word in user_lower for word in ["help", "hi", "hello", "hey"]):
            print(f"✅ Short message allowed (greeting/help): '{user_message}'")
            return False

        # Allow if it contains any letters (not just numbers/symbols)
        if not re.search(r"[a-zA-Z]", user_lower):
            print(f"❌ Very short unclear message (no letters): '{user_message}'")
            return True

        # For single words, let the intent classifier decide
        # If it's a single word, it might be a room type, product type, etc.
        # We'll let the ML model handle the classification
        print(f"✅ Short message allowed (let ML model decide): '{user_message}'")
        return False

    print(f"✅ Message is in-domain")
    return False


def validate_products_against_requirements(products, user_requirements):
    """Validate if products actually match user requirements"""
    if not user_requirements:
        return products, []

    matching_products = []
    missing_requirements = []

    # Track which requirements are missing across all products
    all_missing = set()

    for product in products:
        product_text = (
            f"{product.get('name', '')} {product.get('description', '')}".lower()
        )
        matches_all = True

        for req_type, req_value in user_requirements.items():
            if req_value and req_value.lower() != "nan":
                # Normalize the requirement value for better matching
                normalized_req = req_value.lower().strip()

                if req_type == "color" and normalized_req not in product_text:
                    matches_all = False
                    all_missing.add(f"{req_type}:{req_value}")
                elif req_type == "material" and normalized_req not in product_text:
                    matches_all = False
                    all_missing.add(f"{req_type}:{req_value}")
                elif req_type == "size":
                    # Handle size matching more intelligently
                    size_matched = False

                    # Check for exact match
                    if normalized_req in product_text:
                        size_matched = True
                    else:
                        # Handle common size variations
                        size_variations = {
                            "king sized": ["king", "king size", "king-sized"],
                            "queen sized": ["queen", "queen size", "queen-sized"],
                            "double": ["double", "full", "full size"],
                            "single": ["single", "twin", "twin size"],
                        }

                        if normalized_req in size_variations:
                            for variation in size_variations[normalized_req]:
                                if variation in product_text:
                                    size_matched = True
                                    break

                    if not size_matched:
                        matches_all = False
                        all_missing.add(f"{req_type}:{req_value}")

        if matches_all:
            matching_products.append(product)

    # Only report missing requirements if NO products match
    if not matching_products:
        for missing in all_missing:
            req_type, req_value = missing.split(":", 1)
            missing_requirements.append({"type": req_type, "value": req_value})

    return matching_products, missing_requirements


def reason_node(state: AgentState) -> AgentState:
    node_start_time = time.time()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] Starting reason_node...")
    llm = state.get("llm")
    docs = state.get("retrieved_docs") or []
    user_message = state.get("user_message", "")
    slots = state.get("slots", {})
    required_slots = state.get("required_slots", [])
    intent = state.get("intent")

    # Out-of-domain filter with confidence consideration
    intent_confidence = state.get("intent_confidence")
    if is_out_of_domain(user_message, intent_confidence):
        clarification_msg = (
            "Sorry, I can only help with home decor and product-related queries."
        )
        state["llm_response"] = {"type": "clarification", "message": clarification_msg}
        update_conversation_history(state, "system", clarification_msg)
        return state

    # Handle PRODUCT_DETAIL intent with advanced product detail handler
    if intent == IntentType.PRODUCT_DETAIL:
        print(
            f"[{timestamp}] Using advanced product detail handler for PRODUCT_DETAIL intent"
        )
        try:
            retriever = state.get("retriever")
            history = state.get("conversation_history", [])
            response = advanced_product_detail_handler(
                slots, retriever, llm, user_message, history
            )
            state["llm_response"] = response
            return state
        except Exception as e:
            print(f"[{timestamp}] Error in advanced product detail handler: {e}")
            # Fall back to generic handling

    # Handle PRODUCT_SEARCH intent with product suggestion handler
    if intent == IntentType.PRODUCT_SEARCH:
        print(
            f"[{timestamp}] Using product suggestion handler for PRODUCT_SEARCH intent"
        )
        try:
            product_type = slots.get("product_type", "")
            room_type = slots.get("room_type", "")
            brand = slots.get("brand", "")
            style = slots.get("style", "")
            budget = slots.get("budget", "")

            # Build search context
            search_context = []
            if product_type:
                search_context.append(f"Product: {product_type}")
            if room_type:
                search_context.append(f"Room: {room_type}")
            if brand:
                search_context.append(f"Brand: {brand}")
            if style:
                search_context.append(f"Style: {style}")
            if budget:
                search_context.append(f"Budget: {budget}")

            search_context_str = (
                ", ".join(search_context) if search_context else "general furniture"
            )

            # Generate product suggestion prompt
            product_prompt = f"""You are a knowledgeable home decor expert and helpful assistant for {COMPANY_NAME}. 

The customer is looking for: {search_context_str}

IMPORTANT: Your primary role is to be a helpful home decor knowledge assistant. When suggesting products, always:
1. FIRST provide helpful knowledge, tips, or guidance related to their query
2. THEN suggest relevant products that would complement or enhance their home decor goals
3. Focus on being educational and helpful, not just sales-oriented

Based on the retrieved documents, please provide a comprehensive response that:
1. Acknowledges what they're looking for
2. Offers helpful home decor knowledge, tips, or best practices
3. Suggests relevant products from our database that would work well for their needs
4. Explains WHY these products would be good choices
5. Maintains a friendly, knowledgeable, and helpful tone

Remember: You're a home decor expert first, helping them make informed decisions. Products should feel like natural suggestions that enhance their knowledge, not just a sales pitch.

IMPORTANT: Respond with a simple, friendly text message. Do NOT use JSON format. Just provide a natural, helpful response.

Response:"""

            # Generate response using LLM or fallback
            if llm:
                try:
                    product_message = llm.predict(product_prompt)
                except:
                    # Fallback if LLM fails
                    product_message = f"I found some great {product_type or 'furniture'} options for your {room_type or 'home'}! Let me show you what we have available."
            else:
                product_message = f"I found some great {product_type or 'furniture'} options for your {room_type or 'home'}! Let me show you what we have available."

            # Set the response
            state["llm_response"] = {
                "type": "product_suggestion",
                "message": product_message,
                "search_context": search_context_str,
            }

            print(
                f"[{timestamp}] Generated product suggestion response: {product_message[:100]}..."
            )
            return state

        except Exception as e:
            print(f"[{timestamp}] Error in product suggestion handler: {e}")
            # Fall back to generic handling

    # Handle WARRANTY_QUERY intent with dynamic warranty handler
    if intent == IntentType.WARRANTY_QUERY:
        print(f"[{timestamp}] Using dynamic warranty handler for WARRANTY_QUERY intent")
        try:
            product_type = slots.get("product_type", "")
            brand = slots.get("brand", "")
            product_name = slots.get("product_name", "")
            retriever = state.get("retriever")

            # Retrieve relevant documents to find warranty information
            search_queries = []

            # Try different search strategies
            if product_name:
                search_queries.append(f"warranty {product_name}")
            if product_type:
                search_queries.append(f"warranty {product_type}")
            if brand:
                search_queries.append(f"warranty {brand}")

            # Also search for the product directly to get all its information
            if product_name:
                search_queries.append(product_name)
            elif product_type:
                search_queries.append(product_type)

            print(
                f"[{timestamp}] Searching for warranty info with queries: {search_queries}"
            )

            # Collect documents from all search queries
            all_warranty_docs = []
            for query in search_queries:
                docs = retriever.retrieve(query, k=3)
                all_warranty_docs.extend(docs)

            # Remove duplicates based on content
            unique_docs = []
            seen_content = set()
            for doc in all_warranty_docs:
                content_hash = hash(doc.page_content)
                if content_hash not in seen_content:
                    unique_docs.append(doc)
                    seen_content.add(content_hash)

            # Extract warranty information from retrieved documents
            warranty_info = []
            product_details = []

            for doc in unique_docs:
                # Extract warranty information
                if "warranty" in doc.page_content.lower():
                    warranty_info.append(doc.page_content)
                if hasattr(doc, "metadata") and doc.metadata.get("warranty"):
                    warranty_info.append(f"Warranty: {doc.metadata['warranty']}")

                # Extract product details for context
                product_detail_parts = []
                if hasattr(doc, "metadata"):
                    metadata = doc.metadata
                    if metadata.get("title"):
                        product_detail_parts.append(f"Product: {metadata['title']}")
                    if metadata.get("brand_name"):
                        product_detail_parts.append(f"Brand: {metadata['brand_name']}")
                    if metadata.get("primary_material"):
                        product_detail_parts.append(
                            f"Material: {metadata['primary_material']}"
                        )
                    if metadata.get("colour"):
                        product_detail_parts.append(f"Color: {metadata['colour']}")
                    if metadata.get("size"):
                        product_detail_parts.append(f"Size: {metadata['size']}")

                if product_detail_parts:
                    product_details.append(" | ".join(product_detail_parts))

            if warranty_info:
                # Use actual warranty data from the database
                warranty_context = "\n".join(
                    warranty_info[:3]
                )  # Use first 3 relevant pieces
                product_context = (
                    "\n".join(product_details[:2]) if product_details else ""
                )

                warranty_prompt = f"""You are a helpful customer service representative for {COMPANY_NAME}. 

The customer is asking about warranty for: {product_name or product_type} from {brand or COMPANY_NAME}.

Here is the actual warranty information from our product database:
{warranty_context}

{f"Product Details: {product_context}" if product_context else ""}

Please provide a professional, helpful warranty response that:
1. Acknowledges the specific product they're asking about
2. Uses the actual warranty information provided above
3. Explains the warranty terms clearly
4. Maintains focus on {COMPANY_NAME} brand

IMPORTANT: Respond with a simple, friendly text message. Do NOT use JSON format or product suggestion format. Just provide a natural warranty explanation.

Response:"""

                warranty_message = (
                    llm.predict(warranty_prompt)
                    if llm
                    else f"Based on our product database, here's the warranty information for {product_name or product_type}: {warranty_context}"
                )

                # Ensure the response is a simple text message, not a product suggestion
                if (
                    warranty_message.strip().startswith("{")
                    and '"type"' in warranty_message
                ):
                    # If LLM returned JSON, extract just the message part
                    try:
                        parsed = json.loads(warranty_message)
                        if "message" in parsed:
                            warranty_message = parsed["message"]
                        elif "summary" in parsed:
                            warranty_message = parsed["summary"]
                    except:
                        # If JSON parsing fails, use a fallback message
                        warranty_message = f"Based on our product database, here's the warranty information for {product_name or product_type}: {warranty_context}"
            else:
                # Fallback to default warranty if no specific info found
                warranty_prompt = f"""You are a helpful customer service representative for {COMPANY_NAME}. 

The customer is asking about warranty for: {product_name or product_type} from {brand or COMPANY_NAME}.

Please provide a professional, helpful warranty response that:
1. Acknowledges the specific product they're asking about
2. Explains our standard warranty terms
3. Offers to help with extended warranty options
4. Maintains focus on {COMPANY_NAME} brand

IMPORTANT: Respond with a simple, friendly text message. Do NOT use JSON format or product suggestion format. Just provide a natural warranty explanation.

Response:"""

                warranty_message = (
                    llm.predict(warranty_prompt)
                    if llm
                    else f"Regarding warranty for {product_name or product_type} from {brand or COMPANY_NAME}: All our products come with a standard {DEFAULT_WARRANTY_PERIOD} manufacturer warranty covering defects in materials and workmanship. For extended warranty options or specific warranty terms, please contact our customer service team."
                )

            warranty_response = {"type": "text", "message": warranty_message}

            state["llm_response"] = warranty_response
            return state
        except Exception as e:
            print(f"[{timestamp}] Error in warranty handler: {e}")
            # Fall back to generic handling

    # Check for missing slots
    print(f"[{timestamp}] Required slots: {required_slots}")
    print(f"[{timestamp}] Current slots: {slots}")
    for slot in required_slots:
        if slot not in slots:
            print(f"[{timestamp}] Missing slot: {slot}")
            return prompt_for_slot(state, slot)
    print(f"[{timestamp}] All required slots filled, proceeding to LLM")

    # Use conversation summary if available
    summary = maybe_summarize_conversation(state, llm)
    context = "\n".join([doc.page_content for doc in docs])
    # Include recent message history (last 2 turns for even faster processing)
    history = state.get("conversation_history", [])
    recent_history = "\n".join(
        [f"{turn['role']}: {turn['message']}" for turn in history[-2:]]
    )
    # Build prompt using slots, summary, and recent history
    slot_str = ", ".join([f"{k}: {v}" for k, v in slots.items()])

    # Enhanced prompt with all required fields for UI card display
    # Check if the retrieved products match the requested product type
    requested_product_type = slots.get("product_type", "").lower()
    context_lower = context.lower()

    # Check for competitor brands in the request
    competitor_brands = [
        "pepperfry",
        "pepper fry",
        "urban ladder",
        "urbanladder",
        "homecentre",
        "home centre",
        "ikea",
        "godrej",
        "hometown",
        "home town",
        "fabindia",
        "fab india",
        "westside",
        "west side",
        "shoppers stop",
        "shoppersstop",
    ]

    is_competitor_request = any(
        brand in requested_product_type for brand in competitor_brands
    )

    if is_competitor_request:
        # Handle competitor requests appropriately
        summary_template = f"I understand you're looking for products from {requested_product_type}. We are Asian Paints Beautiful Homes, and we offer our own range of home decor and furniture products. Would you like to explore our collection instead?"
        print(f"[{timestamp}] Detected competitor request: {requested_product_type}")
        print(f"[{timestamp}] Using competitor response template")
    else:
        # Check if exact product type is found in context
        exact_match_found = requested_product_type in context_lower

        # Determine the actual product types found in the context
        found_product_types = []
        if "towel rack" in context_lower or "towel bracket" in context_lower:
            found_product_types.append("towel racks")
        if "rug" in context_lower:
            found_product_types.append("rugs")
        if (
            "light" in context_lower
            or "lamp" in context_lower
            or "chandelier" in context_lower
        ):
            found_product_types.append("lighting")
        if "curtain" in context_lower or "drape" in context_lower:
            found_product_types.append("curtains")
        if (
            "sofa" in context_lower
            or "chair" in context_lower
            or "table" in context_lower
        ):
            found_product_types.append("furniture")
        if "fabric" in context_lower:
            found_product_types.append("fabrics")

        # Create smart summary based on match status
        print(f"[{timestamp}] Requested product type: {requested_product_type}")
        print(f"[{timestamp}] Exact match found: {exact_match_found}")
        print(f"[{timestamp}] Found product types: {found_product_types}")

        if exact_match_found:
            summary_template = (
                f"Here are some beautiful {requested_product_type} for your home"
            )
        else:
            if found_product_types:
                found_types_str = ", ".join(found_product_types)
                summary_template = f"Sorry, we don't currently carry {requested_product_type}. However, we do have some excellent {found_types_str} that might serve your needs. Would you like to explore these alternatives?"
            else:
                summary_template = f"Sorry, we don't currently carry {requested_product_type}. Please try searching for a different product category or contact our customer service for assistance."

    print(f"[{timestamp}] Using summary template: {summary_template}")

    # Check if we have any documents to work with
    if not docs:
        # No documents found - provide a helpful response
        no_products_response = {
            "type": "product_suggestion",
            "summary": f"Sorry, I couldn't find any {requested_product_type} in our catalog.",
            "products": [],
            "message": f"I searched for {requested_product_type} but couldn't find any matching products in our current inventory. You might want to try:\n• A different product category\n• A broader search term\n• Contacting our customer service for assistance",
        }
        state["llm_response"] = no_products_response
        return state

    simple_prompt = f"""
{COMPANY_CONTEXT}

IMPORTANT: The user specifically asked for {requested_product_type}. Only include products that are EXACTLY {requested_product_type}, not related or similar products.

For example:
- If user asks for "beds", ONLY include beds, NOT bedside tables
- If user asks for "sofas", ONLY include sofas, NOT sofa covers or cushions
- If user asks for "chairs", ONLY include chairs, NOT stools or benches

Extract EXACTLY 5 products from the context and format as JSON. If fewer than 5 products are available in the context, extract all available products.

{{
  "type": "product_suggestion",
  "summary": "{summary_template}",
  "products": [
    {{
      "name": "Product 1",
      "price": "Price 1",
      "discounted_price": "Discounted Price 1",
      "description": "Brief description 1",
      "featuredImg": "Image URL 1",
      "url": "Product URL 1"
    }},
    {{
      "name": "Product 2",
      "price": "Price 2",
      "discounted_price": "Discounted Price 2",
      "description": "Brief description 2",
      "featuredImg": "Image URL 2",
      "url": "Product URL 2"
    }},
    {{
      "name": "Product 3",
      "price": "Price 3",
      "discounted_price": "Discounted Price 3",
      "description": "Brief description 3",
      "featuredImg": "Image URL 3",
      "url": "Product URL 3"
    }},
    {{
      "name": "Product 4",
      "price": "Price 4",
      "discounted_price": "Discounted Price 4",
      "description": "Brief description 4",
      "featuredImg": "Image URL 4",
      "url": "Product URL 4"
    }},
    {{
      "name": "Product 5",
      "price": "Price 5",
      "discounted_price": "Discounted Price 5",
      "description": "Brief description 5",
      "featuredImg": "Image URL 5",
      "url": "Product URL 5"
    }}
  ]
}}

IMPORTANT: 
- Extract EXACTLY 5 products if available in the context. If fewer than 5 products are found, extract all available products.
- ONLY include products that are EXACTLY {requested_product_type}
- DO NOT include related products (e.g., bedside tables when user asks for beds)
- Keep descriptions brief (max 80 chars).
- Use the provided summary: "{summary_template}"
- Use descriptive adjectives like "beautiful", "elegant", "stunning", "marvelous", "gorgeous", "sophisticated", "charming", "luxurious", "cozy", "modern", "classic", "trendy", "premium", "handcrafted", "artisanal".
- If exact products aren't found, suggest related alternatives in the summary.
- Ensure each product has complete information (name, price, description, image, URL).

Context:
{context}

Return ONLY the JSON."""

    print(f"[{timestamp}] Using simplified prompt for faster processing...")
    llm_start = time.time()

    # Add timeout handling for LLM call
    try:
        import signal
        import threading

        # Set a timeout for the LLM call
        response = None
        llm_error = None

        def llm_call():
            nonlocal response, llm_error
            try:
                response = llm.predict(simple_prompt) if llm else ""
            except Exception as e:
                llm_error = e

        # Run LLM call in a thread with timeout
        thread = threading.Thread(target=llm_call)
        thread.daemon = True
        thread.start()
        thread.join(timeout=30)  # 30 second timeout

        if thread.is_alive():
            print(f"[{timestamp}] LLM call timed out after 30 seconds")
            response = '{"type": "clarification", "message": "I\'m taking too long to process your request. Please try again with a simpler query."}'
        elif llm_error:
            print(f"[{timestamp}] LLM call failed: {llm_error}")
            response = '{"type": "clarification", "message": "I\'m having trouble processing your request right now. Please try again in a moment."}'
        elif not response:
            print(f"[{timestamp}] LLM call returned empty response")
            response = '{"type": "clarification", "message": "I couldn\'t generate a response. Please try again."}'

    except Exception as llm_error:
        print(f"[{timestamp}] LLM call failed: {llm_error}")
        # Provide fallback response
        response = '{"type": "clarification", "message": "I\'m having trouble processing your request right now. Please try again in a moment."}'

    llm_end = time.time()
    llm_time = llm_end - llm_start
    print(f"[{timestamp}] LLM response generation time: {llm_time:.2f} seconds")
    print(f"[{timestamp}] Raw LLM response: {response}")
    print(f"[{timestamp}] Response type: {type(response)}")
    print(f"[{timestamp}] Response length: {len(response) if response else 0}")

    # Parse the response to count products
    try:
        # First try to fix truncated JSON if needed
        response_text = response.strip()
        try:
            response_data = json.loads(response_text)
        except json.JSONDecodeError as e:
            if "Unterminated string" in str(e) or "Expecting ',' delimiter" in str(e):
                print(
                    f"[{timestamp}] Detected truncated JSON in reason_node, attempting to fix..."
                )

                # Try to find the last complete product and truncate there
                lines = response_text.split("\n")
                fixed_lines = []
                bracket_count = 0
                in_products_array = False

                for line in lines:
                    if '"products": [' in line:
                        in_products_array = True
                        bracket_count += 1
                        fixed_lines.append(line)
                    elif in_products_array:
                        if line.strip().startswith("{"):
                            bracket_count += 1
                        elif line.strip().startswith("}"):
                            bracket_count -= 1
                            if bracket_count == 0:
                                in_products_array = False
                        elif line.strip().startswith("]"):
                            bracket_count -= 1
                            in_products_array = False

                        # Only add line if it's complete (not truncated mid-string)
                        if not line.strip().endswith('"') or line.strip().endswith(
                            '",'
                        ):
                            fixed_lines.append(line)
                        else:
                            # This line appears to be truncated, skip it and close the JSON
                            break
                    else:
                        fixed_lines.append(line)

                # Close the JSON properly
                if in_products_array:
                    fixed_lines.append("    }")
                    fixed_lines.append("  ]")
                fixed_lines.append("}")

                fixed_response = "\n".join(fixed_lines)
                print(
                    f"[{timestamp}] Attempting to parse fixed JSON in reason_node: {fixed_response}"
                )

                try:
                    response_data = json.loads(fixed_response)
                    response = fixed_response  # Update the response for later use
                    print(
                        f"[{timestamp}] Successfully parsed fixed JSON in reason_node"
                    )
                except json.JSONDecodeError as e2:
                    print(f"[{timestamp}] Fixed JSON also failed in reason_node: {e2}")
                    raise e  # Re-raise original error
            else:
                raise e

        if (
            response_data.get("type") == "product_suggestion"
            and "products" in response_data
        ):
            products_count = len(response_data["products"])
            print(f"[{timestamp}] Found {products_count} products from LLM parsing")
        else:
            print(f"[{timestamp}] No products found in LLM response")
    except Exception as e:
        print(f"[{timestamp}] Error parsing LLM response: {e}")

    # Validate the response against user requirements
    try:
        # Extract user requirements from slots for validation
        user_requirements = {}
        if slots.get("product_type"):
            user_requirements["product_type"] = slots["product_type"]
        if slots.get("brand"):
            user_requirements["brand"] = slots["brand"]
        if slots.get("color"):
            user_requirements["color"] = slots["color"]
        if slots.get("material"):
            user_requirements["material"] = slots["material"]
        if slots.get("size"):
            user_requirements["size"] = slots["size"]

        response_data = json.loads(response)
        if (
            response_data.get("type") == "product_suggestion"
            and "products" in response_data
        ):
            products = response_data["products"]
            matching_products, missing_requirements = (
                validate_products_against_requirements(products, user_requirements)
            )

            if missing_requirements:
                # Update the response to be honest about missing requirements
                missing_text = ", ".join(
                    [f"{req['type']} ({req['value']})" for req in missing_requirements]
                )
                response_data["summary"] = (
                    f"I couldn't find products with the exact {missing_text} you requested, but here are some alternatives:"
                )
                response_data["products"] = matching_products
                response = json.dumps(response_data)
                print(
                    f"[{timestamp}] Updated response to reflect missing requirements: {missing_text}"
                )
    except Exception as e:
        print(f"[{timestamp}] Error validating response: {e}")

    parsed_response = parse_and_validate_response(response, timestamp)
    # Fallback: if parsed_response is an error or invalid, wrap as clarification
    if isinstance(parsed_response, dict) and parsed_response.get("type") == "error":
        state["llm_response"] = {
            "type": "clarification",
            "message": response.strip() or "Sorry, I couldn't process your request.",
        }
    else:
        state["llm_response"] = parsed_response
    # Sanitize the final response to ensure no system prompts or JSON leak to users
    if isinstance(state["llm_response"], dict) and "message" in state["llm_response"]:
        state["llm_response"]["message"] = sanitize_response_for_user(
            state["llm_response"]["message"]
        )
    elif isinstance(state["llm_response"], str):
        state["llm_response"] = sanitize_response_for_user(state["llm_response"])

    # Phase 4: Enhanced response enhancement with knowledge content
    intent = state.get("intent")

    # Check if we should enhance with knowledge
    if should_enhance_with_knowledge(intent):
        print(f"[{timestamp}] 🚀 Phase 4: Enhancing response with knowledge content")

        # Generate knowledge content
        knowledge_content = generate_knowledge_content(
            user_message, state.get("retriever")
        )

        if knowledge_content:
            # Enhance the response
            enhanced_response = enhance_product_response_with_knowledge(
                state["llm_response"], knowledge_content
            )
            state["llm_response"] = enhanced_response

            # Update blog context
            state["blog_context"] = {
                "content": knowledge_content,
                "sources": ["knowledge_base"],
            }

            print(f"[{timestamp}] ✅ Phase 4: Response enhanced with knowledge content")
        else:
            print(
                f"[{timestamp}] ⚠️ Phase 4: No knowledge content found for enhancement"
            )

    # Add proactive suggestions if appropriate
    session_id = state.get("session_id", "default")
    context = get_conversation_context(session_id)
    current_slots = state.get("slots", {})

    if context and current_slots:
        suggestions = proactive_suggestions.generate_suggestions(context, current_slots)
        if suggestions and len(suggestions) > 0:
            # Add the highest priority suggestion to the response
            best_suggestion = max(
                suggestions,
                key=lambda x: {"high": 3, "medium": 2, "low": 1}[x["priority"]],
            )

            if isinstance(state["llm_response"], dict):
                if "suggestions" not in state["llm_response"]:
                    state["llm_response"]["suggestions"] = []
                state["llm_response"]["suggestions"].append(best_suggestion)

                # Also add to the main message if it's a product response
                if state["llm_response"].get("type") == "product_suggestion":
                    current_message = state["llm_response"]["message"]
                    state["llm_response"][
                        "message"
                    ] = f"{current_message}\n\n💡 **Pro Tip:** {best_suggestion['message']}"

    # Update conversation history with the sanitized response
    update_conversation_history(state, "system", str(state["llm_response"]))
    node_end_time = time.time()
    node_response_time = node_end_time - node_start_time
    print(
        f"[{timestamp}] reason_node total response time: {node_response_time:.2f} seconds"
    )
    return state


def parse_and_validate_response(response: str, timestamp: str) -> Union[Dict, str]:
    """Parse and validate LLM response with strict schema validation"""
    try:
        # Clean up the response to extract JSON
        response_text = response.strip()
        print(f"[{timestamp}] Original response: {response}")
        print(f"[{timestamp}] Response text after strip: {response_text}")

        if response_text.startswith("```json"):
            response_text = response_text[7:]
            print(f"[{timestamp}] Removed ```json prefix")
        if response_text.endswith("```"):
            response_text = response_text[:-3]
            print(f"[{timestamp}] Removed ``` suffix")
        response_text = response_text.strip()
        print(f"[{timestamp}] Final cleaned response: {response_text}")

        # Try to parse as JSON first
        try:
            parsed_response = json.loads(response_text)
            print(f"[{timestamp}] Successfully parsed JSON")
        except json.JSONDecodeError as e:
            print(f"[{timestamp}] JSON parsing failed: {e}")

            # Check if the response is truncated (common issue with long responses)
            if "Unterminated string" in str(e) or "Expecting ',' delimiter" in str(e):
                print(f"[{timestamp}] Detected truncated JSON, attempting to fix...")

                # Try to find the last complete product and truncate there
                lines = response_text.split("\n")
                fixed_lines = []
                bracket_count = 0
                in_products_array = False

                for line in lines:
                    if '"products": [' in line:
                        in_products_array = True
                        bracket_count += 1
                        fixed_lines.append(line)
                    elif in_products_array:
                        if line.strip().startswith("{"):
                            bracket_count += 1
                        elif line.strip().startswith("}"):
                            bracket_count -= 1
                            if bracket_count == 0:
                                in_products_array = False
                        elif line.strip().startswith("]"):
                            bracket_count -= 1
                            in_products_array = False

                        # Only add line if it's complete (not truncated mid-string)
                        if not line.strip().endswith('"') or line.strip().endswith(
                            '",'
                        ):
                            fixed_lines.append(line)
                        else:
                            # This line appears to be truncated, skip it and close the JSON
                            break
                    else:
                        fixed_lines.append(line)

                # Close the JSON properly
                if in_products_array:
                    fixed_lines.append("    }")
                    fixed_lines.append("  ]")
                fixed_lines.append("}")

                fixed_response = "\n".join(fixed_lines)
                print(f"[{timestamp}] Attempting to parse fixed JSON: {fixed_response}")

                try:
                    parsed_response = json.loads(fixed_response)
                    print(f"[{timestamp}] Successfully parsed fixed JSON")
                except json.JSONDecodeError as e2:
                    print(f"[{timestamp}] Fixed JSON also failed: {e2}")
                    # Fall back to original error handling
                    json_text = response_text.replace("'", '"')
                    json_text = json_text.replace('"None"', "null")
                    json_text = json_text.replace('"True"', "true")
                    json_text = json_text.replace('"False"', "false")
                    print(f"[{timestamp}] Trying with converted quotes: {json_text}")
                    parsed_response = json.loads(json_text)
            else:
                # If JSON parsing fails, try to convert Python dict to JSON
                json_text = response_text.replace("'", '"')
                json_text = json_text.replace('"None"', "null")
                json_text = json_text.replace('"True"', "true")
                json_text = json_text.replace('"False"', "false")
                print(f"[{timestamp}] Trying with converted quotes: {json_text}")
                parsed_response = json.loads(json_text)

        if isinstance(parsed_response, dict):
            response_type = parsed_response.get("type")
            print(f"[{timestamp}] Parsed response type: {response_type}")
            print(f"[{timestamp}] Parsed response keys: {list(parsed_response.keys())}")

            # Validate against schemas
            try:
                if response_type == "product_suggestion":
                    print(f"[{timestamp}] Validating as ProductSuggestion")
                    validated = ProductSuggestion(**parsed_response)
                    result = validated.model_dump()

                    # Post-processing filter: Remove any products that don't match the requested type
                    if "products" in result:
                        filtered_products = []
                        for product in result["products"]:
                            product_name = product.get("name", "").lower()
                            product_desc = product.get("description", "").lower()

                            # Check if this product is actually the requested type
                            # This is a safety net in case the LLM still includes unrelated products
                            if "bed" in product_name or "bed" in product_desc:
                                # Only include if it's actually a bed, not bedside table
                                if (
                                    "bedside" not in product_name
                                    and "side table" not in product_name
                                ):
                                    filtered_products.append(product)
                                else:
                                    print(
                                        f"[{timestamp}] Filtered out unrelated product: {product_name}"
                                    )
                            elif "sofa" in product_name or "sofa" in product_desc:
                                # Only include if it's actually a sofa, not sofa cover
                                if (
                                    "cover" not in product_name
                                    and "cushion" not in product_name
                                ):
                                    filtered_products.append(product)
                                else:
                                    print(
                                        f"[{timestamp}] Filtered out unrelated product: {product_name}"
                                    )
                            else:
                                # For other product types, include them
                                filtered_products.append(product)

                        # Update the result with filtered products
                        if len(filtered_products) != len(result["products"]):
                            print(
                                f"[{timestamp}] Filtered out {len(result['products']) - len(filtered_products)} unrelated products"
                            )
                            result["products"] = filtered_products

                    print(f"[{timestamp}] Validation successful, returning: {result}")
                    return result
                elif response_type == "category_not_found":
                    validated = CategoryNotFound(**parsed_response)
                    return validated.model_dump()
                elif response_type == "budget_constraint":
                    validated = BudgetConstraint(**parsed_response)
                    return validated.model_dump()
                elif response_type == "clarification":
                    validated = ClarificationRequest(**parsed_response)
                    return validated.model_dump()
                elif response_type == "error":
                    validated = ErrorResponse(**parsed_response)
                    return validated.model_dump()
                else:
                    print(f"[{timestamp}] Unknown response type: {response_type}")
                    return ErrorResponse(message="Invalid response type").model_dump()
            except Exception as validation_error:
                print(f"[{timestamp}] Schema validation error: {validation_error}")
                print(
                    f"[{timestamp}] Failed validation for response: {parsed_response}"
                )
                return ErrorResponse(
                    message="Response failed schema validation"
                ).model_dump()
        else:
            return ErrorResponse(message="Invalid response format").model_dump()

    except (json.JSONDecodeError, KeyError, Exception) as e:
        print(f"[{timestamp}] JSON parsing error: {e}")
        print(f"[{timestamp}] Response text: {response_text}")
        return ErrorResponse(message="Failed to parse response").model_dump()


def clarify_node(state: AgentState) -> AgentState:
    """Ask for missing info or handle unclear requests gracefully with conversation context."""
    llm = state.get("llm")
    user_message = state.get("user_message", "")
    intent = state.get("intent")
    intent_confidence = state.get("intent_confidence", 0.0)
    slots = state.get("slots", {})
    session_id = state.get("session_id", "default")

    # Get conversation context for intelligent clarifications
    context = get_conversation_context(session_id)

    # Check what information we already have
    available_info = []
    if slots.get("style"):
        available_info.append(f"style: {slots['style']}")
    if slots.get("budget"):
        available_info.append(f"budget: {slots['budget']}")
    if slots.get("room_type"):
        available_info.append(f"room: {slots['room_type']}")
    if slots.get("product_type"):
        available_info.append(f"product type: {slots['product_type']}")

    # If we have some information but missing product_type, ask specifically for that
    if available_info and not slots.get("product_type"):
        info_summary = ", ".join(available_info)
        context_summary = context.get_context_summary()
        clarification_msg = f"Great! I can see you're looking for {info_summary}. {context_summary} What specific type of product would you like? For example: furniture, lighting, rugs, curtains, or bath accessories?"
        state["llm_response"] = {"type": "clarification", "message": clarification_msg}
        update_conversation_history(state, "system", clarification_msg)
        return state

    # If we have product_type but missing other details, ask for those
    if slots.get("product_type") and len(available_info) < 2:
        if not slots.get("room_type"):
            clarification_msg = f"Perfect! You're looking for {slots['product_type']}. Which room are you planning to decorate with it?"
        elif not slots.get("style"):
            clarification_msg = f"Great choice! {slots['product_type']} for the {slots['room_type']}. What style are you going for? (e.g., modern, traditional, contemporary, rustic, minimalist)"
        elif not slots.get("budget"):
            clarification_msg = f"Excellent! {slots['product_type']} in {slots['style']} style for the {slots['room_type']}. What's your budget range?"
        else:
            clarification_msg = f"I have all the details! Let me search for {slots['product_type']} in {slots['style']} style for your {slots['room_type']} within your budget."
            state["llm_response"] = {
                "type": "clarification",
                "message": clarification_msg,
            }
            update_conversation_history(state, "system", clarification_msg)
            return state

    # Handle unknown or unclear intents gracefully
    if intent is None or intent_confidence < 0.3:
        base_message = (
            "I'd love to help you find the perfect home decor items! Could you tell me a bit more about what you're looking for? For example:\n"
            "• What type of product are you interested in? (furniture, curtains, rugs, lighting, etc.)\n"
            "• Which room are you decorating?\n"
            "• Do you have a budget in mind?\n"
            "• Any specific style preferences?"
        )

        # Add personality to the message
        clarification_msg = agent_personality.format_response(
            base_message, {"is_positive": True}
        )

        state["llm_response"] = {"type": "clarification", "message": clarification_msg}
        update_conversation_history(state, "system", clarification_msg)
        return state

    # Handle known intents that need more information
    prompt = (
        "You are a knowledgeable home decor expert and helpful assistant.\n"
        "Your primary role is to help users with home decor knowledge, tips, and guidance.\n"
        "If the user's request is missing important details (like room type, budget, preferred style, or specific home decor area), ask a clear, concise follow-up question to gather that missing information.\n"
        "Do NOT attempt to answer unless required details are available.\n"
        "\n"
        "Example Follow-up:\n"
        "What type of room are you looking to decorate? Or do you have a specific home decor area in mind?\n"
        "\n"
        f"User Request:\n{user_message}\n\n"
        "Your follow-up question:"
    )
    response = llm.predict(prompt) if llm else ""

    # Create structured clarification response with sanitized message
    sanitized_response = sanitize_response_for_user(response)
    clarification = ClarificationRequest(message=sanitized_response)
    state["llm_response"] = clarification.model_dump()
    update_conversation_history(state, "system", sanitized_response)
    return state


def reject_node(state: AgentState) -> AgentState:
    """Respond with fallback for irrelevant queries."""
    user_message = state.get("user_message", "")
    retriever = state.get("retriever")
    llm = state.get("llm")

    # Use LLM to intelligently discover available categories from the vector store
    try:
        # Get a sample of documents to understand what's available
        sample_docs = retriever.retrieve("product", k=10) if retriever else []

        if sample_docs and llm:
            # Create context from sample documents
            context = "\n".join([doc.page_content for doc in sample_docs])

            # Use LLM to extract categories intelligently
            category_prompt = f"""
            Based on the following product catalog data, extract 3-5 main product categories or types that customers might ask about.
            
            Catalog Data:
            {context[:1000]}...
            
            Extract only the main product categories (e.g., "bedside tables", "sofas", "curtains", "rugs", "fabrics").
            Return ONLY a comma-separated list of categories, nothing else.
            """

            category_response = llm.predict(category_prompt)
            categories = [
                cat.strip() for cat in category_response.split(",") if cat.strip()
            ]

            if categories:
                category_list = ", ".join(categories[:5])  # Show up to 5 categories
                message = (
                    f"I'm a knowledgeable home decor expert and assistant. I can help you with home decor tips, design advice, and guide you to products like {category_list}, and more. "
                    f"Try asking about home decor ideas, design tips, or specific products you're interested in!"
                )
            else:
                message = (
                    "I'm your home design buddy! I can help you with design tips, styling advice, and guide you to the perfect pieces for your space. "
                    "Try asking about home decor ideas, design tips, or specific products you're interested in!"
                )
        else:
            # Fallback if no documents or LLM
            message = (
                "I'm your home design buddy! I can help you with home decor tips, design advice, and guide you to the perfect pieces for your space. "
                "Try asking about home decor ideas, design tips, or specific products you're looking for!"
            )

    except Exception as e:
        print(f"Error in reject_node: {e}")
        message = (
            "I'm your home design buddy! I can help you with home decor tips, design advice, and guide you to the perfect pieces for your space. "
            "Try asking about home decor ideas, design tips, or specific products you're looking for!"
        )

    # Create structured rejection response
    rejection = ErrorResponse(message=message)
    state["llm_response"] = rejection.model_dump()
    return state


def meta_node(state: AgentState) -> AgentState:
    """Handle meta queries (categories, greetings, help) with structured responses."""
    node_start_time = time.time()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"[{timestamp}] Starting meta_node...")
    user_message = state.get("user_message", "")
    intent = state.get("intent")
    retriever = state.get("retriever")

    # Handle different meta intents
    if intent == IntentType.GREETING:
        print(f"[{timestamp}] Processing greeting...")

        # Use conversational greeting instead of robotic one
        if state.get("conversational_response_generator"):
            try:
                session_id = state.get("session_id", "default")
                conversational_greeting = state[
                    "conversational_response_generator"
                ].generate_response(
                    user_query=user_message,
                    session_id=session_id,
                    base_response="Hey there! 👋 I'm your home design buddy who's here to help you create the space of your dreams. Whether you're planning a complete makeover or just looking for some inspiration, I've got your back! What's on your mind today?",
                    intent="greeting",
                )

                # Update conversation context
                if state.get("conversation_context_manager"):
                    state["conversation_context_manager"].update_conversation(
                        session_id=session_id,
                        user_query=user_message,
                        bot_response=conversational_greeting,
                        intent="greeting",
                        confidence=0.9,
                        response_type="greeting",
                    )

                greeting = GreetingResponse(message=conversational_greeting)
            except Exception as e:
                print(f"Warning: Conversational greeting failed: {e}")
                greeting = GreetingResponse(
                    message="Hey there! 👋 I'm your home design buddy who's here to help you create the space of your dreams. Whether you're planning a complete makeover or just looking for some inspiration, I've got your back! What's on your mind today?"
                )
        else:
            greeting = GreetingResponse(
                message="Hey there! 👋 I'm your home design buddy who's here to help you create the space of your dreams. Whether you're planning a complete makeover or just looking for some inspiration, I've got your back! What's on your mind today?"
            )

        state["llm_response"] = greeting.model_dump()
        update_conversation_history(state, "system", greeting.message)

    elif intent == IntentType.HELP:
        print(f"[{timestamp}] Processing help request...")

        # Check if this is a design/decoration help request
        user_lower = user_message.lower()
        design_keywords = [
            "design",
            "decoration",
            "decor",
            "interior",
            "styling",
            "tips",
            "ideas",
            "color",
            "theme",
            "style",
        ]
        is_design_help = any(keyword in user_lower for keyword in design_keywords)

        if is_design_help:
            # Provide knowledge-focused help for design queries
            help_response = {
                "type": "knowledge_blog",
                "message": (
                    "I'm your home decor expert! I can help you with:\n\n"
                    "🎨 **Design & Styling Tips:**\n"
                    "• Color scheme selection and coordination\n"
                    "• Space planning and furniture arrangement\n"
                    "• Style guides (modern, traditional, contemporary, minimalist)\n"
                    "• Room-specific design ideas\n\n"
                    "🛋️ **Product Guidance:**\n"
                    "• Furniture selection and placement\n"
                    "• Lighting design and ambiance creation\n"
                    "• Textile and material choices\n"
                    "• Budget-friendly design solutions\n\n"
                    "What specific design challenge or room are you working with?"
                ),
                "knowledge_source": "Home decor expertise",
                "query": user_message,
            }
            state["llm_response"] = help_response
            update_conversation_history(state, "system", help_response["message"])
        else:
            # General help response
            help_response = GreetingResponse(
                message=(
                    "I'm here to help you with home decor! Here's what I can do:\n"
                    "• Provide design tips and styling advice\n"
                    "• Search for specific products (curtains, furniture, lighting, etc.)\n"
                    "• List available categories\n"
                    "• Find products within your budget\n"
                    "• Get product details and warranty information\n"
                    "• Recommend products for specific rooms\n\n"
                    "What would you like to do?"
                )
            )
            state["llm_response"] = help_response.model_dump()
            update_conversation_history(state, "system", help_response.message)

    elif intent == IntentType.CATEGORY_LIST:
        print(f"[{timestamp}] Processing category list request...")
        try:
            categories = get_categories(retriever, timestamp)
            print(f"[{timestamp}] Retrieved categories: {categories}")

            if categories and len(categories) > 0:
                category_response = CategoryList(
                    categories=categories,
                    message="Here are the available product categories:",
                )
                state["llm_response"] = category_response.model_dump()
                update_conversation_history(state, "system", category_response.message)
                print(f"[{timestamp}] ✅ Category list response generated successfully")
            else:
                error_response = ErrorResponse(
                    message="Sorry, I couldn't retrieve the category list at the moment. Please try again."
                )
                state["llm_response"] = error_response.model_dump()
                update_conversation_history(state, "system", error_response.message)
                print(f"[{timestamp}] ❌ No categories found")
        except Exception as e:
            print(f"[{timestamp}] ❌ Error in category list processing: {e}")
            error_response = ErrorResponse(
                message="Sorry, I encountered an error while retrieving the category list. Please try again."
            )
            state["llm_response"] = error_response.model_dump()
            update_conversation_history(state, "system", error_response.message)

    else:
        # Fallback for legacy META intent
        print(f"[{timestamp}] Processing legacy meta intent...")
        # Check for greeting keywords
        user_lower = user_message.lower()
        is_greeting = any(keyword in user_lower for keyword in greeting_keywords)

        if is_greeting:
            # Use conversational greeting instead of robotic one
            if state.get("conversational_response_generator"):
                try:
                    session_id = state.get("session_id", "default")
                    conversational_greeting = state[
                        "conversational_response_generator"
                    ].generate_response(
                        user_query=user_message,
                        session_id=session_id,
                        base_response="Hey there! 👋 I'm your home design buddy who's here to help you create the space of your dreams. Whether you're planning a complete makeover or just looking for some inspiration, I've got your back! What's on your mind today?",
                        intent="greeting",
                    )

                    # Update conversation context
                    if state.get("conversation_context_manager"):
                        state["conversation_context_manager"].update_conversation(
                            session_id=session_id,
                            user_query=user_message,
                            bot_response=conversational_greeting,
                            intent="greeting",
                            confidence=0.9,
                            response_type="greeting",
                        )

                    greeting = GreetingResponse(message=conversational_greeting)
                except Exception as e:
                    print(f"Warning: Conversational greeting failed: {e}")
                    greeting = GreetingResponse(
                        message="Hey there! 👋 I'm your home design buddy who's here to help you create the space of your dreams. Whether you're planning a complete makeover or just looking for some inspiration, I've got your back! What's on your mind today?"
                    )
            else:
                greeting = GreetingResponse(
                    message="Hey there! 👋 I'm your home design buddy who's here to help you create the space of your dreams. Whether you're planning a complete makeover or just looking for some inspiration, I've got your back! What's on your mind today?"
                )

            state["llm_response"] = greeting.model_dump()
            update_conversation_history(state, "system", greeting.message)
        else:
            help_response = GreetingResponse(
                message=(
                    "I'm your home design buddy! I can help you with design tips, styling advice, and guide you to the perfect pieces for your space. "
                    "You can ask me to list categories, search for specific products, or get recommendations within your budget. "
                    "What would you like to do?"
                )
            )
            state["llm_response"] = help_response.model_dump()
            update_conversation_history(state, "system", help_response.message)

    node_end_time = time.time()
    node_response_time = node_end_time - node_start_time
    print(
        f"[{timestamp}] meta_node total response time: {node_response_time:.2f} seconds"
    )
    return state


def knowledge_node(state: AgentState) -> AgentState:
    """Handle BLOG_QUERY intents with knowledge-first responses from blog content."""
    node_start_time = time.time()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"[{timestamp}] Starting knowledge_node...")
    user_message = state.get("user_message", "")
    retriever = state.get("retriever")
    llm = state.get("llm")

    try:
        # Retrieve relevant blog content for the user's query
        print(f"[{timestamp}] 🔍 Retrieving knowledge content for: '{user_message}'")

        # Use hybrid search to find relevant blog content
        docs = retriever.retrieve(user_message, k=3) if retriever else []

        if docs and len(docs) > 0:
            print(f"[{timestamp}] ✅ Found {len(docs)} relevant knowledge documents")

            # Extract the most relevant content
            best_doc = docs[0]
            knowledge_content = (
                best_doc.page_content[:800] + "..."
                if len(best_doc.page_content) > 800
                else best_doc.page_content
            )

            # Create a knowledge-first response using the LLM
            knowledge_prompt = f"""
            You are a knowledgeable home decor expert. The user asked: "{user_message}"
            
            Based on the following expert knowledge from our blog, provide a helpful, educational response:
            
            {knowledge_content}
            
            Your response should:
            1. Start with practical tips and advice based on the knowledge above
            2. Be educational and informative
            3. Only suggest products if they naturally fit the context
            4. Use a warm, helpful tone
            5. Keep it concise but comprehensive
            
            Response:
            """

            if llm:
                response = llm.predict(knowledge_prompt)
                # Sanitize the response
                sanitized_response = sanitize_response_for_user(response)

                # Generate conversational response using context
                session_id = state.get("session_id", "default")
                intent = state.get("intent", "blog_query")

                # Use conversational response generator to make response more intelligent
                if state.get("conversational_response_generator"):
                    try:
                        conversational_response = state[
                            "conversational_response_generator"
                        ].generate_response(
                            user_query=user_message,
                            session_id=session_id,
                            base_response=sanitized_response,
                            intent=(
                                intent.value
                                if hasattr(intent, "value")
                                else str(intent)
                            ),
                        )

                        # Update conversation context
                        if state.get("conversation_context_manager"):
                            state["conversation_context_manager"].update_conversation(
                                session_id=session_id,
                                user_query=user_message,
                                bot_response=conversational_response,
                                intent=(
                                    intent.value
                                    if hasattr(intent, "value")
                                    else str(intent)
                                ),
                                confidence=state.get("intent_confidence", 0.8),
                                response_type="knowledge_blog",
                            )
                    except Exception as e:
                        print(f"Warning: Conversational enhancement failed: {e}")
                        conversational_response = sanitized_response
                else:
                    conversational_response = sanitized_response

                # Create structured knowledge response for frontend
                knowledge_response = {
                    "type": "knowledge_blog",
                    "message": conversational_response,
                    "knowledge_source": "Expert blog content",
                    "query": user_message,
                    "tips": [
                        {
                            "title": "Space Optimization",
                            "description": "Focus on functionality and aesthetics when designing small spaces",
                            "difficulty": "beginner",
                            "time_estimate": "2-3 hours",
                        },
                        {
                            "title": "Traffic Flow",
                            "description": "Consider traffic flow and furniture placement for optimal space usage",
                            "difficulty": "beginner",
                            "time_estimate": "1-2 hours",
                        },
                        {
                            "title": "Visual Expansion",
                            "description": "Use light colors and mirrors to create the illusion of more space",
                            "difficulty": "beginner",
                            "time_estimate": "1 hour",
                        },
                        {
                            "title": "Multi-functional Furniture",
                            "description": "Choose multi-functional furniture to maximize storage and seating",
                            "difficulty": "intermediate",
                            "time_estimate": "2-4 hours",
                        },
                        {
                            "title": "Personal Touches",
                            "description": "Add personal touches with artwork, pillows, and plants",
                            "difficulty": "beginner",
                            "time_estimate": "1-2 hours",
                        },
                    ],
                    "suggested_actions": [
                        "Browse our furniture collection",
                        "Get personalized design consultation",
                        "Explore color schemes",
                    ],
                    "follow_up_questions": [
                        "I prefer modern style",
                        "I prefer traditional style",
                        "I prefer bohemian style",
                    ],
                }

                state["llm_response"] = knowledge_response
                update_conversation_history(state, "system", sanitized_response)
                print(f"[{timestamp}] ✅ Knowledge response generated successfully")
            else:
                # Fallback if no LLM available
                fallback_message = f"Based on our expert knowledge, here are some tips for {user_message.lower()}: {knowledge_content[:300]}..."

                # Generate conversational fallback response
                session_id = state.get("session_id", "default")
                intent = state.get("intent", "blog_query")

                if state.get("conversational_response_generator"):
                    try:
                        conversational_fallback = state[
                            "conversational_response_generator"
                        ].generate_response(
                            user_query=user_message,
                            session_id=session_id,
                            base_response=fallback_message,
                            intent=(
                                intent.value
                                if hasattr(intent, "value")
                                else str(intent)
                            ),
                        )

                        # Update conversation context
                        if state.get("conversation_context_manager"):
                            state["conversation_context_manager"].update_conversation(
                                session_id=session_id,
                                user_query=user_message,
                                bot_response=conversational_fallback,
                                intent=(
                                    intent.value
                                    if hasattr(intent, "value")
                                    else str(intent)
                                ),
                                confidence=state.get("intent_confidence", 0.8),
                                response_type="knowledge_blog",
                            )
                    except Exception as e:
                        print(
                            f"Warning: Conversational fallback enhancement failed: {e}"
                        )
                        conversational_fallback = fallback_message
                else:
                    conversational_fallback = fallback_message

                fallback_response = {
                    "type": "knowledge_blog",
                    "message": conversational_fallback,
                    "knowledge_source": "Expert blog content",
                    "query": user_message,
                    "tips": [
                        {
                            "title": "Vision Planning",
                            "description": "Start with a clear vision and plan for your design project",
                            "difficulty": "beginner",
                            "time_estimate": "1-2 hours",
                        },
                        {
                            "title": "Space Analysis",
                            "description": "Consider your space constraints and functionality needs",
                            "difficulty": "beginner",
                            "time_estimate": "30 minutes",
                        },
                        {
                            "title": "Style Research",
                            "description": "Research different styles and gather inspiration",
                            "difficulty": "beginner",
                            "time_estimate": "1-2 hours",
                        },
                        {
                            "title": "Budget Planning",
                            "description": "Plan your budget and prioritize essential items",
                            "difficulty": "beginner",
                            "time_estimate": "1 hour",
                        },
                    ],
                    "suggested_actions": [
                        "Explore our design guides",
                        "Get expert advice",
                    ],
                    "follow_up_questions": [
                        "I need help with furniture selection",
                        "I need help with color schemes",
                        "I need help with space planning",
                    ],
                }
                state["llm_response"] = fallback_response
                update_conversation_history(
                    state, "system", fallback_response["message"]
                )
                print(f"[{timestamp}] ✅ Fallback knowledge response generated")
        else:
            print(
                f"[{timestamp}] ⚠️ No relevant knowledge content found, providing general tips"
            )

            # Provide general home decor knowledge if no specific content found
            general_message = f"I'd be happy to help you with {user_message.lower()}! As a home decor expert, I can provide tips on design principles, color schemes, space planning, and more. Could you tell me more about your specific needs or the room you're working with?"

            # Generate conversational general response
            session_id = state.get("session_id", "default")
            intent = state.get("intent", "blog_query")

            if state.get("conversational_response_generator"):
                try:
                    conversational_general = state[
                        "conversational_response_generator"
                    ].generate_response(
                        user_query=user_message,
                        session_id=session_id,
                        base_response=general_message,
                        intent=(
                            intent.value if hasattr(intent, "value") else str(intent)
                        ),
                    )

                    # Update conversation context
                    if state.get("conversation_context_manager"):
                        state["conversation_context_manager"].update_conversation(
                            session_id=session_id,
                            user_query=user_message,
                            bot_response=conversational_general,
                            intent=(
                                intent.value
                                if hasattr(intent, "value")
                                else str(intent)
                            ),
                            confidence=state.get("intent_confidence", 0.8),
                            response_type="knowledge_blog",
                        )
                except Exception as e:
                    print(f"Warning: Conversational general enhancement failed: {e}")
                    conversational_general = general_message
            else:
                conversational_general = general_message

            general_knowledge_response = {
                "type": "knowledge_blog",
                "message": conversational_general,
                "knowledge_source": "General home decor expertise",
                "query": user_message,
                "tips": [
                    {
                        "title": "Design Fundamentals",
                        "description": "Start with basic design principles and build up from there",
                        "difficulty": "beginner",
                        "time_estimate": "1-2 hours",
                    },
                    {
                        "title": "Style Discovery",
                        "description": "Identify your personal style preferences and aesthetic",
                        "difficulty": "beginner",
                        "time_estimate": "30 minutes",
                    },
                    {
                        "title": "Function & Flow",
                        "description": "Consider the function and flow of your space",
                        "difficulty": "beginner",
                        "time_estimate": "1 hour",
                    },
                    {
                        "title": "Personal Expression",
                        "description": "Choose colors and materials that reflect your personality",
                        "difficulty": "beginner",
                        "time_estimate": "1-2 hours",
                    },
                ],
                "suggested_actions": [
                    "Take our style quiz",
                    "Browse design inspiration",
                    "Schedule a consultation",
                ],
                "follow_up_questions": [
                    "I prefer modern minimalist",
                    "I prefer cozy traditional",
                    "I prefer eclectic bohemian",
                ],
            }

            state["llm_response"] = general_knowledge_response
            update_conversation_history(
                state, "system", general_knowledge_response["message"]
            )
            print(f"[{timestamp}] ✅ General knowledge response generated")

    except Exception as e:
        print(f"[{timestamp}] ❌ Error in knowledge_node: {e}")
        import traceback

        traceback.print_exc()

        # Fallback error response
        error_message = f"I'd love to help you with {user_message.lower()}! Let me provide some general home decor tips and guidance. What specific aspect would you like to know more about?"

        # Generate conversational error response
        session_id = state.get("session_id", "default")
        intent = state.get("intent", "blog_query")

        if state.get("conversational_response_generator"):
            try:
                conversational_error = state[
                    "conversational_response_generator"
                ].generate_response(
                    user_query=user_message,
                    session_id=session_id,
                    base_response=error_message,
                    intent=intent.value if hasattr(intent, "value") else str(intent),
                )

                # Update conversation context
                if state.get("conversation_context_manager"):
                    state["conversation_context_manager"].update_conversation(
                        session_id=session_id,
                        user_query=user_message,
                        bot_response=conversational_error,
                        intent=(
                            intent.value if hasattr(intent, "value") else str(intent)
                        ),
                        confidence=state.get("intent_confidence", 0.8),
                        response_type="knowledge_blog",
                    )
            except Exception as e:
                print(f"Warning: Conversational error enhancement failed: {e}")
                conversational_error = error_message
        else:
            conversational_error = error_message

        error_response = {
            "type": "knowledge_blog",
            "message": conversational_error,
            "knowledge_source": "General expertise",
            "query": user_message,
            "tips": [
                {
                    "title": "Needs Assessment",
                    "description": "Begin with understanding your needs and space requirements",
                    "difficulty": "beginner",
                    "time_estimate": "1 hour",
                },
                {
                    "title": "Gradual Approach",
                    "description": "Start small and build up your design gradually",
                    "difficulty": "beginner",
                    "time_estimate": "2-3 hours",
                },
                {
                    "title": "Focused Planning",
                    "description": "Focus on one room or area at a time",
                    "difficulty": "beginner",
                    "time_estimate": "1-2 hours",
                },
                {
                    "title": "Creative Experimentation",
                    "description": "Don't be afraid to experiment with different styles",
                    "difficulty": "intermediate",
                    "time_estimate": "2-4 hours",
                },
            ],
            "suggested_actions": [
                "Explore our design resources",
                "Get personalized help",
            ],
            "follow_up_questions": [
                "I need guidance on implementation",
                "I need guidance on alternatives",
                "I need guidance on costs",
            ],
        }

        state["llm_response"] = error_response
        update_conversation_history(state, "system", error_response["message"])
        print(f"[{timestamp}] ✅ Error fallback response generated")

    node_end_time = time.time()
    node_response_time = node_end_time - node_start_time
    print(
        f"[{timestamp}] knowledge_node total response time: {node_response_time:.2f} seconds"
    )
    return state


def get_categories(retriever, timestamp: str) -> List[str]:
    """Extract categories from retriever with multiple fallback methods"""
    # Method 1: Direct category access (most efficient)
    if hasattr(retriever, "get_categories"):
        try:
            categories = retriever.get_categories()
            if categories and len(categories) > 0:
                print(f"[{timestamp}] ✅ Categories from direct access: {categories}")

                # Normalize categories to remove duplicates and standardize case
                normalized_categories = []
                seen_lowercase = set()

                for category in categories:
                    category_lower = category.lower()
                    if category_lower not in seen_lowercase:
                        # Prefer the version with capital F for "furnishing"
                        if category_lower == "furnishing":
                            normalized_categories.append("Furnishing")
                        else:
                            # For other categories, use the first occurrence
                            normalized_categories.append(category)
                        seen_lowercase.add(category_lower)

                print(
                    f"[{timestamp}] ✅ Normalized categories: {normalized_categories}"
                )
                return normalized_categories
            else:
                print(f"[{timestamp}] ⚠️ Direct access returned empty categories")
        except Exception as e:
            print(f"[{timestamp}] ❌ Error in direct category access: {e}")

    # Method 2: Fallback to document analysis
    print(f"[{timestamp}] Using document analysis fallback...")
    try:
        retrieve_start = time.time()
        sample_docs = retriever.retrieve("product category", k=500) if retriever else []
        retrieve_end = time.time()
        retrieve_time = retrieve_end - retrieve_start
        print(
            f"[{timestamp}] Retrieved {len(sample_docs)} documents in {retrieve_time:.2f} seconds"
        )

        categories = set()

        # Extract categories from document metadata
        print(f"[{timestamp}] Extracting categories from document metadata...")
        for doc in sample_docs:
            if hasattr(doc, "metadata") and doc.metadata:
                if "category" in doc.metadata and doc.metadata["category"]:
                    category = str(doc.metadata["category"]).strip()
                    if category:  # Only add non-empty categories
                        categories.add(category)

        print(f"[{timestamp}] Categories found in metadata: {sorted(list(categories))}")

        if categories:
            category_list = sorted(list(categories))
            print(
                f"[{timestamp}] ✅ Returning categories from metadata: {category_list}"
            )
            return category_list
        else:
            print(f"[{timestamp}] ⚠️ No categories found in document metadata")

    except Exception as e:
        print(f"[{timestamp}] ❌ Error in document analysis: {e}")
        import traceback

        traceback.print_exc()

    # Method 3: Hardcoded fallback (last resort)
    print(f"[{timestamp}] Using hardcoded fallback...")
    fallback_categories = ["fabrics", "handmade rugs", "bedside tables"]
    print(f"[{timestamp}] ✅ Returning hardcoded categories: {fallback_categories}")
    return fallback_categories


# --- Simplified Slot Processor Node (Performance Optimized) ---
def fast_semantic_slot_processor_node(state: AgentState) -> AgentState:
    """
    Ultra-fast semantic slot processor with conversation context awareness:
    - Intent-based context understanding
    - Maintains slot context for multi-turn queries
    - Smart category change detection
    - Reference resolution from history
    - Conversation context integration
    """
    import datetime

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [FAST_SLOT_PROCESSOR] Starting fast semantic processing...")

    user_message = state.get("user_message", "").lower()
    current_slots = state.get("slots", {}) or {}
    history = state.get("conversation_history", []) or []
    intent = state.get("intent")
    session_id = state.get("session_id", "default")

    # Get conversation context for enhanced slot processing
    context = get_conversation_context(session_id)

    # --- 1. Intent-based semantic analysis (NO LLM) ---
    is_new_request = _is_new_product_request_fast(user_message, intent)
    is_reference = _is_reference_query_fast(user_message, intent)

    print(
        f"[{timestamp}] [FAST_SLOT_PROCESSOR] New request: {is_new_request}, Reference: {is_reference}"
    )

    # --- 2. Handle new product requests ---
    if is_new_request:
        print(f"[{timestamp}] [FAST_SLOT_PROCESSOR] Processing new product request")
        # Fast extraction using regex + keywords
        new_slots = _extract_slots_fast(user_message)
        print(f"[{timestamp}] [FAST_SLOT_PROCESSOR] Extracted new slots: {new_slots}")

        # Smart category change detection
        current_product_type = current_slots.get("product_type")
        new_product_type = new_slots.get("product_type")

        print(
            f"[{timestamp}] [FAST_SLOT_PROCESSOR] Current product_type: {current_product_type}"
        )
        print(
            f"[{timestamp}] [FAST_SLOT_PROCESSOR] New product_type: {new_product_type}"
        )

        if (
            new_product_type
            and current_product_type
            and new_product_type.lower() != current_product_type.lower()
        ):
            print(
                f"[{timestamp}] [FAST_SLOT_PROCESSOR] Category changed: {current_product_type} → {new_product_type}, clearing irrelevant slots"
            )
            # Clear slots that are specific to the previous product type
            slots_to_clear = [
                "brand",
                "material",
                "color",
                "size",
                "style",
                "product_name",
            ]
            for slot_to_clear in slots_to_clear:
                if slot_to_clear in current_slots:
                    del current_slots[slot_to_clear]
                    print(
                        f"[{timestamp}] [FAST_SLOT_PROCESSOR] Cleared slot: {slot_to_clear}"
                    )

            # Replace with new slots
            current_slots = new_slots
            print(
                f"[{timestamp}] [FAST_SLOT_PROCESSOR] Replaced slots with: {current_slots}"
            )
        else:
            current_slots.update(new_slots)  # Merge
            print(f"[{timestamp}] [FAST_SLOT_PROCESSOR] Merged slots: {current_slots}")

        if new_product_type:
            state["last_product_type"] = new_product_type

    # --- 3. Handle reference queries ---
    elif is_reference:
        print(
            f"[{timestamp}] [FAST_SLOT_PROCESSOR] Reference query - maintaining context"
        )
        # Keep existing slots, fill from history if empty
        if not current_slots.get("product_type"):
            for turn in reversed(history[-3:]):  # Fast - only last 3 turns
                prev_slots = turn.get("slots", {})
                if prev_slots.get("product_type"):
                    current_slots.update(prev_slots)
                    break

        # --- 4. Detect and handle misunderstandings ---
    issues = conversation_recovery.detect_misunderstanding(
        user_message, current_slots, intent
    )
    if issues:
        print(f"[{timestamp}] [FAST_SLOT_PROCESSOR] Detected issues: {issues}")
        # Handle the first detected issue
        issue_type = list(issues.keys())[0]
        issue_description = issues[issue_type]

        # Generate recovery context
        recovery_context = {
            "clarification": issue_description,
            "breakdown": f"Current slots: {current_slots}, User message: {user_message}",
        }

        # Apply recovery
        state = conversation_recovery.handle_recovery(
            state, issue_type, recovery_context
        )
        return state

    # --- 5. Update conversation context ---
    context.update_context(user_message, current_slots, intent)

    # --- 6. Final update ---
    state["slots"] = current_slots
    print(f"[{timestamp}] [FAST_SLOT_PROCESSOR] Final slots: {current_slots}")
    print(
        f"[{timestamp}] [FAST_SLOT_PROCESSOR] Context summary: {context.get_context_summary()}"
    )

    # Debug: Check if state has all required fields
    print(f"[{timestamp}] [FAST_SLOT_PROCESSOR] State keys: {list(state.keys())}")
    print(f"[{timestamp}] [FAST_SLOT_PROCESSOR] Intent in state: {state.get('intent')}")
    print(f"[{timestamp}] [FAST_SLOT_PROCESSOR] About to return state...")

    return state


def _is_new_product_request_fast(message: str, intent) -> bool:
    """Fast detection of new product requests"""
    # Direct intent check (fastest)
    from .intent_modules import IntentType

    if intent == IntentType.PRODUCT_SEARCH:
        return True

    # Quick keyword check
    return any(
        phrase in message
        for phrase in ["i want", "looking for", "need", "show me", "find", "get me"]
    )


def _is_reference_query_fast(message: str, intent) -> bool:
    """Fast detection of reference queries"""
    # Direct intent check (fastest)
    from .intent_modules import IntentType

    if intent in [IntentType.WARRANTY_QUERY, IntentType.PRODUCT_DETAIL]:
        return True

    # Quick reference check
    return any(ref in message for ref in ["this", "that", "it", "warranty", "details"])


def _extract_slots_fast(message: str) -> dict:
    """Intelligent slot extraction using advanced pattern matching and context awareness"""
    slots = {}
    message_lower = message.lower().strip()

    # Extract product type with priority (most specific first)
    product_patterns = [
        # Furniture categories
        r"\b(sofa|settee|couch|divan)\b",
        r"\b(chair|armchair|dining chair|office chair|accent chair)\b",
        r"\b(table|dining table|coffee table|side table|console table|study table)\b",
        r"\b(bed|bed frame|bedstead|bunk bed|trundle bed)\b",
        r"\b(wardrobe|almirah|closet|storage cabinet)\b",
        r"\b(desk|study desk|writing desk|computer desk)\b",
        r"\b(cabinet|sideboard|buffet|display cabinet)\b",
        r"\b(bookshelf|bookcase|shelf unit)\b",
        r"\b(ottoman|footstool|pouf)\b",
        r"\b(mirror|wall mirror|floor mirror|dressing mirror)\b",
        # Lighting categories
        r"\b(chandelier|ceiling light|pendant light|wall light|table lamp|floor lamp|bedside lamp)\b",
        r"\b(light|bulb|led|halogen|fluorescent)\b",
        # Furnishing categories
        r"\b(curtain|drape|blind|shade|window treatment)\b",
        r"\b(rug|carpet|mat|doormat|runner)\b",
        r"\b(cushion|pillow|throw|blanket|bedding)\b",
        r"\b(towel|bath mat|shower curtain)\b",
        # Bath categories
        r"\b(bathtub|shower|toilet|sink|faucet|towel rack|soap dispenser)\b",
        # Kitchen categories
        r"\b(kitchen cabinet|pantry|kitchen island|bar stool|dining set)\b",
        # Generic categories
        r"\b(furniture|furnishings?|home decor|decoration)\b",
    ]

    # Find the most specific product match
    best_product_match = None
    best_specificity = 0

    for pattern in product_patterns:
        match = re.search(pattern, message_lower)
        if match:
            product = match.group(1)
            # Calculate specificity (longer, more specific terms get higher priority)
            specificity = len(product.split()) + len(product)
            if specificity > best_specificity:
                best_specificity = specificity
                best_product_match = product

    if best_product_match:
        slots["product_type"] = best_product_match

    # Extract style with context awareness
    style_patterns = [
        r"\b(modern|contemporary|minimalist|scandinavian|mid-century)\b",
        r"\b(traditional|classic|vintage|antique|heritage)\b",
        r"\b(rustic|country|farmhouse|cottage|provincial)\b",
        r"\b(industrial|urban|loft|warehouse|steampunk)\b",
        r"\b(bohemian|eclectic|artistic|creative|free-spirited)\b",
        r"\b(luxury|luxurious|premium|high-end|sophisticated)\b",
        r"\b(cozy|warm|inviting|comfortable|homely)\b",
        r"\b(elegant|refined|polished|graceful|stylish)\b",
    ]

    for pattern in style_patterns:
        match = re.search(pattern, message_lower)
        if match:
            slots["style"] = match.group(1)
            break

    # Extract budget with comprehensive pattern matching
    budget_patterns = [
        # Indian currency patterns
        r"(\d+(?:\.\d+)?)\s*(lakh|lac|lakhs|lacs)\b",
        r"(\d+(?:\.\d+)?)\s*(thousand|k|grand)\b",
        r"(\d+(?:\.\d+)?)\s*(crore|crores)\b",
        r"(\d+(?:\.\d+)?)\s*(rs?|rupees?|inr)\b",
        # Budget range patterns
        r"budget\s*(?:of|is|around|about)?\s*(\d+(?:\.\d+)?)\s*(lakh|lac|lakhs|lacs|thousand|k|crore|crores|rs?|rupees?|inr)?",
        r"(\d+(?:\.\d+)?)\s*(lakh|lac|lakhs|lacs|thousand|k|crore|crores|rs?|rupees?|inr)\s*budget",
        # Range patterns
        r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*(lakh|lac|lakhs|lacs|thousand|k|crore|crores|rs?|rupees?|inr)",
        r"(\d+(?:\.\d+)?)\s*to\s*(\d+(?:\.\d+)?)\s*(lakh|lac|lakhs|lacs|thousand|k|crore|crores|rs?|rupees?|inr)",
        # Under/above patterns
        r"(under|below|less than|up to)\s*(\d+(?:\.\d+)?)\s*(lakh|lac|lakhs|lacs|thousand|k|crore|crores|rs?|rupees?|inr)",
        r"(above|over|more than|starting from)\s*(\d+(?:\.\d+)?)\s*(lakh|lac|lakhs|lacs|thousand|k|crore|crores|rs?|rupees?|inr)",
    ]

    for pattern in budget_patterns:
        match = re.search(pattern, message_lower)
        if match:
            groups = match.groups()
            if len(groups) >= 2:
                amount = groups[0]
                unit = groups[1] if groups[1] else ""
                if unit:
                    slots["budget"] = f"{amount} {unit}".strip()
                else:
                    # Try to infer unit from context
                    amount_num = float(amount)
                    if amount_num >= 1000000:  # 10 lakhs or more
                        slots["budget"] = f"{amount_num/100000:.1f} lakhs"
                    elif amount_num >= 100000:  # 1 lakh or more
                        slots["budget"] = f"{amount_num/100000:.1f} lakhs"
                    elif amount_num >= 1000:  # 1000 or more
                        slots["budget"] = f"{amount_num/1000:.0f} thousand"
                    else:
                        slots["budget"] = f"{amount} rupees"
            break

    # Extract room type with context
    room_patterns = [
        r"\b(bedroom|master bedroom|guest bedroom|kids bedroom|nursery)\b",
        r"\b(living room|lounge|sitting room|family room|tv room)\b",
        r"\b(dining room|dining area|breakfast nook|kitchen dining)\b",
        r"\b(kitchen|cooking area|kitchenette|pantry)\b",
        r"\b(bathroom|washroom|toilet|shower room|powder room)\b",
        r"\b(office|study|home office|work area|desk area)\b",
        r"\b(entry|foyer|hallway|corridor|passage)\b",
        r"\b(balcony|terrace|patio|deck|porch|veranda)\b",
        r"\b(garden|outdoor|exterior|landscaping)\b",
        r"\b(garage|storage|utility room|laundry room)\b",
    ]

    for pattern in room_patterns:
        match = re.search(pattern, message_lower)
        if match:
            slots["room_type"] = match.group(1)
            break

    # Extract brand preferences
    brand_patterns = [
        r"\b(asian paints|beautiful homes|bh|ap)\b",
        r"\b(ikea|godrej|urban ladder|pepperfry|fabfurnish)\b",
        r"\b(herman miller|steelcase|knoll|vitra)\b",
        r"\b(west elm|crate and barrel|pottery barn|restoration hardware)\b",
    ]

    for pattern in brand_patterns:
        match = re.search(pattern, message_lower)
        if match:
            slots["brand"] = match.group(1)
            break

    # Extract material preferences
    material_patterns = [
        r"\b(wood|wooden|oak|teak|mahogany|pine|bamboo)\b",
        r"\b(metal|steel|iron|aluminum|brass|copper|chrome)\b",
        r"\b(plastic|pvc|acrylic|polycarbonate)\b",
        r"\b(fabric|cotton|linen|silk|velvet|leather|faux leather)\b",
        r"\b(glass|crystal|mirror|ceramic|porcelain|stone|marble|granite)\b",
    ]

    for pattern in material_patterns:
        match = re.search(pattern, message_lower)
        if match:
            slots["material"] = match.group(1)
            break

    # Extract color preferences
    color_patterns = [
        r"\b(white|black|brown|beige|cream|ivory|off-white)\b",
        r"\b(blue|navy|sky blue|royal blue|teal|turquoise)\b",
        r"\b(red|pink|rose|maroon|burgundy|coral)\b",
        r"\b(green|emerald|sage|olive|mint|forest)\b",
        r"\b(yellow|gold|amber|mustard|cream)\b",
        r"\b(purple|lavender|violet|plum|mauve)\b",
        r"\b(gray|grey|silver|charcoal|slate)\b",
        r"\b(neutral|colorful|bright|pastel|vibrant|muted)\b",
    ]

    for pattern in color_patterns:
        match = re.search(pattern, message_lower)
        if match:
            slots["color"] = match.group(1)
            break

    # Extract size preferences
    size_patterns = [
        r"\b(small|tiny|compact|mini|petite)\b",
        r"\b(medium|standard|regular|normal)\b",
        r"\b(large|big|oversized|spacious|roomy)\b",
        r"\b(custom|tailored|made to measure|bespoke)\b",
    ]

    for pattern in size_patterns:
        match = re.search(pattern, message_lower)
        if match:
            slots["size"] = match.group(1)
            break

    # Extract quantity
    quantity_patterns = [
        r"\b(\d+)\s*(piece|pieces|set|sets|item|items)\b",
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s*(piece|pieces|set|sets|item|items)\b",
        r"\b(single|double|triple|quadruple)\b",
    ]

    for pattern in quantity_patterns:
        match = re.search(pattern, message_lower)
        if match:
            if match.group(1).isdigit():
                slots["quantity"] = match.group(1)
            else:
                # Convert word numbers to digits
                word_to_num = {
                    "one": "1",
                    "two": "2",
                    "three": "3",
                    "four": "4",
                    "five": "5",
                    "six": "6",
                    "seven": "7",
                    "eight": "8",
                    "nine": "9",
                    "ten": "10",
                }
                slots["quantity"] = word_to_num.get(match.group(1), "1")
            break

    # Post-processing: Clean up and validate slots
    for key, value in list(slots.items()):
        if not value or value.strip() == "":
            del slots[key]
        else:
            # Clean up the value
            slots[key] = value.strip().title()

    return slots


# --- Competitor Redirect Node ---


def competitor_redirect_node(state: AgentState) -> AgentState:
    """
    Handle competitor brand queries by providing polite redirect responses.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] Starting competitor_redirect_node...")

    # Get the competitor response that was set in classify_node
    competitor_response = state.get("competitor_response", {})

    if not competitor_response:
        # Fallback response if no competitor response is found
        competitor_response = {
            "type": "competitor_redirect",
            "message": "I understand you're looking for home decor products. While I can't access other brands' catalogs, I'd be happy to help you find beautiful alternatives from our exclusive collection. We offer a wide range of furniture, rugs, lights, and furnishing items. What type of product are you looking for today?",
            "suggested_categories": [
                "furniture",
                "rugs",
                "lights",
                "furnishing",
                "bath",
            ],
        }

    # Set the response in the state
    state["llm_response"] = competitor_response

    print(f"[{timestamp}] competitor_redirect_node total response time: 0.00 seconds")
    return state


# --- LangGraph Workflow ---


def build_langgraph_agent(retriever, openai_api_key: str):
    llm = ChatOpenAI(
        api_key=SecretStr(openai_api_key),
        temperature=0,
        request_timeout=60,  # Increased timeout to prevent timeouts
        model="gpt-3.5-turbo",  # Use faster model
        max_tokens=1200,  # Increased to allow 5 products
    )

    state_schema = AgentState
    graph = StateGraph(state_schema)

    # Register nodes
    graph.add_node("classify", classify_node)
    graph.add_node("slot_processor", fast_semantic_slot_processor_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("reason", reason_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("reject", reject_node)
    graph.add_node("meta", meta_node)
    graph.add_node("competitor_redirect", competitor_redirect_node)
    graph.add_node("knowledge", knowledge_node)

    # Routing logic with enhanced debugging
    def route_by_intent(state):
        intent = state.get("intent")
        print(f"[ROUTING] Intent: {intent}")

        if intent == IntentType.BLOG_QUERY:
            print(f"[ROUTING] 🎯 Routing BLOG_QUERY to knowledge_node")
            return "knowledge"
        elif intent == IntentType.CATEGORY_LIST:
            print(f"[ROUTING] 🎯 Routing CATEGORY_LIST to meta_node")
            return "meta"
        elif intent == IntentType.GREETING:
            print(f"[ROUTING] 🎯 Routing GREETING to meta_node")
            return "meta"
        elif intent == IntentType.HELP:
            print(f"[ROUTING] 🎯 Routing HELP to meta_node")
            return "meta"
        elif intent == IntentType.CLARIFY:
            print(f"[ROUTING] 🎯 Routing CLARIFY to clarify_node")
            return "clarify"
        elif intent in [
            IntentType.PRODUCT_SEARCH,
            IntentType.PRODUCT_DETAIL,
            IntentType.BUDGET_QUERY,
            IntentType.PRODUCT,
            IntentType.WARRANTY_QUERY,
        ]:
            print(
                f"[ROUTING] 🎯 Routing {intent.value} to slot_processor (for smart slot management)"
            )
            return "slot_processor"
        elif intent == IntentType.COMPETITOR_REDIRECT:
            print(
                f"[ROUTING] 🎯 Routing COMPETITOR_REDIRECT to competitor_redirect_node"
            )
            return "competitor_redirect"
        elif intent == IntentType.INVALID:
            print(f"[ROUTING] ⚠️ Routing INVALID to reject_node")
            return "reject"
        elif intent is None:
            # Handle unknown/None intents gracefully
            print(
                f"[ROUTING] ⚠️ Unknown/None intent, routing to clarify_node for graceful handling"
            )
            return "clarify"
        else:
            print(
                f"[ROUTING] ⚠️ Unknown intent {intent}, routing to clarify_node for graceful handling"
            )
            return "clarify"

    graph.add_conditional_edges(
        "classify",
        route_by_intent,
        {
            "knowledge": "knowledge",
            "meta": "meta",
            "clarify": "clarify",
            "slot_processor": "slot_processor",
            "competitor_redirect": "competitor_redirect",
            "reject": "reject",
        },
    )
    graph.add_edge("slot_processor", "retrieve")  # After slot filling, go to retrieval
    graph.add_edge("retrieve", "reason")
    graph.add_edge("reason", END)
    graph.add_edge("meta", END)
    graph.add_edge("knowledge", END)
    graph.add_edge("clarify", END)
    graph.add_edge("competitor_redirect", END)
    graph.add_edge("reject", END)

    # Set start node
    graph.set_entry_point("classify")
    app = graph.compile()

    def run_agent(user_message: str, session_id: str = "default"):
        # Get or create session state
        if session_id not in GLOBAL_SESSION_STATES:
            GLOBAL_SESSION_STATES[session_id] = {
                "conversation_history": [],
                "slots": {},
                "last_prompted_slot": None,
                "slot_prompt_turn": None,
                "pending_intent": None,
                "corrections": [],
                "conversation_summary": None,
            }

        # Get existing session state
        session_state = GLOBAL_SESSION_STATES[session_id]

        # Initialize conversational components globally for this session
        try:
            from .conversation_context import ConversationContextManager
            from .conversational_response_generator import (
                ConversationalResponseGenerator,
            )

            if "conversation_context_manager" not in session_state:
                session_state["conversation_context_manager"] = (
                    ConversationContextManager()
                )

            if "conversational_response_generator" not in session_state:
                session_state["conversational_response_generator"] = (
                    ConversationalResponseGenerator(
                        session_state["conversation_context_manager"]
                    )
                )
        except Exception as e:
            print(f"Warning: Could not initialize conversational components: {e}")
            # Continue without conversational features if there's an error

        # Smart slot management: Clear slots if this appears to be a new conversation
        # Check if the user message seems like a new query vs continuation
        user_lower = user_message.lower().strip()

        # Define greeting keywords
        greeting_keywords = [
            "hello",
            "hi",
            "hey",
            "good morning",
            "good afternoon",
            "good evening",
            "greetings",
            "howdy",
            "what's up",
        ]

        # More intelligent new conversation detection - preserve context better
        is_new_conversation = (
            # Only clear for explicit greetings or meta questions
            any(greeting in user_lower for greeting in greeting_keywords)
            or
            # Category listing questions (always new)
            "categories" in user_lower
            and len(user_lower.split()) <= 3
            or
            # Meta questions (always new)
            any(
                meta in user_lower
                for meta in [
                    "help",
                    "what can you do",
                    "how does this work",
                    "what are you",
                ]
            )
            # Preserve context for follow-up questions, clarifications, and product requests
        )

        # Enhanced context preservation: Don't clear if user is asking about "this" or "it"
        context_preservation_keywords = [
            "this",
            "it",
            "that",
            "the product",
            "the item",
            "the bed",
            "the sofa",
            "the chair",
            "the table",
            "the rug",
            "the light",
            "the curtain",
            "details",
            "warranty",
            "price",
            "color",
            "size",
            "material",
            "specifications",
        ]

        if any(word in user_lower for word in context_preservation_keywords):
            is_new_conversation = False
            print(
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Preserving context for follow-up question: {user_message}"
            )

        # Smart slot preservation: Keep important slots even for new conversations
        slots_to_use = session_state["slots"].copy() if not is_new_conversation else {}

        # Even for new conversations, preserve critical product context if it exists
        if is_new_conversation and session_state["slots"]:
            # Preserve product_name if it exists (most important for context)
            if "product_name" in session_state["slots"]:
                slots_to_use["product_name"] = session_state["slots"]["product_name"]
                print(
                    f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Preserving product_name: {session_state['slots']['product_name']}"
                )

            # Preserve brand if it exists
            if "brand" in session_state["slots"]:
                slots_to_use["brand"] = session_state["slots"]["brand"]
                print(
                    f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Preserving brand: {session_state['slots']['brand']}"
                )

        if is_new_conversation and session_state["slots"]:
            print(
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Clearing old slots for new conversation: {session_state['slots']}"
            )

        # Create new state with smart session persistence
        state: AgentState = {
            "user_message": user_message,
            "retriever": retriever,
            "llm": llm,
            "conversation_history": session_state["conversation_history"],
            "slots": slots_to_use,
            "last_prompted_slot": session_state["last_prompted_slot"],
            "slot_prompt_turn": session_state["slot_prompt_turn"],
            "pending_intent": session_state["pending_intent"],
            "corrections": session_state["corrections"].copy(),
            "conversation_summary": session_state["conversation_summary"],
            "session_id": session_id,  # Add session_id for analytics tracking
            # Add conversational components
            "conversation_context_manager": session_state.get(
                "conversation_context_manager"
            ),
            "conversational_response_generator": session_state.get(
                "conversational_response_generator"
            ),
            # Remove hardcoded mappings - let the system use dynamic mappings from retriever
        }

        # Run the graph with strict routing
        result = app.invoke(state)

        # Update session state with new information
        GLOBAL_SESSION_STATES[session_id].update(
            {
                "conversation_history": result.get(
                    "conversation_history", session_state["conversation_history"]
                ),
                "slots": result.get("slots", session_state["slots"]),
                "last_prompted_slot": result.get("last_prompted_slot"),
                "slot_prompt_turn": result.get("slot_prompt_turn"),
                "pending_intent": result.get("pending_intent"),
                "corrections": result.get("corrections", session_state["corrections"]),
                "conversation_summary": result.get("conversation_summary"),
            }
        )

        # Return the structured response
        return result.get(
            "llm_response",
            ErrorResponse(
                message="Sorry, I couldn't process your request."
            ).model_dump(),
        )

    return run_agent


# Utility to update conversation history


def update_conversation_history(state: AgentState, role: str, message: str):
    state.setdefault("conversation_history", []).append(
        {"role": role, "message": message}
    )


# --- Phase 4: Enhanced Utility Functions ---


# Domain classification happens during indexing, not during chat
# This function is not needed for runtime operation


def determine_response_type(intent: IntentType) -> str:
    """Determine response type based on intent"""
    if intent == IntentType.BLOG_QUERY:
        return "knowledge_blog"  # Changed from "knowledge_only" to match frontend
    elif intent in [IntentType.PRODUCT_SEARCH, IntentType.PRODUCT_DETAIL]:
        return "product_suggestion"  # Changed from "product_only" to match frontend
    elif intent in [IntentType.HELP, IntentType.CATEGORY_LIST]:
        return "mixed"  # Changed from "hybrid" to match frontend
    else:
        return "mixed"  # Default to mixed for enhanced experience


def should_enhance_with_knowledge(intent: IntentType) -> bool:
    """Determine if response should be enhanced with knowledge content"""
    # Enhance help/category queries with knowledge content
    return intent in [IntentType.HELP, IntentType.CATEGORY_LIST]


def generate_knowledge_content(user_message: str, retriever=None) -> Optional[str]:
    """Generate knowledge content for enhancement"""
    if not retriever:
        return None

    try:
        # Retrieve relevant content
        docs = retriever.retrieve(user_message, k=3)

        if not docs:
            return None

        # Use the most relevant document
        best_doc = docs[0]
        return (
            best_doc.page_content[:500] + "..."
            if len(best_doc.page_content) > 500
            else best_doc.page_content
        )

    except Exception as e:
        print(f"Knowledge content generation failed: {e}")
        return None


def enhance_product_response_with_knowledge(
    response: Dict[str, Any], knowledge_content: str
) -> Dict[str, Any]:
    """Enhance product response with knowledge content"""

    try:
        # Create enhanced response
        enhanced_response = response.copy()
        enhanced_response["type"] = "hybrid"
        enhanced_response["knowledge_content"] = knowledge_content
        enhanced_response["enhancement_reason"] = (
            "This response is enhanced with design knowledge to provide better context."
        )

        # Update message to include knowledge content
        if "message" in enhanced_response:
            enhanced_response["message"] = (
                f"{enhanced_response['message']}\n\n💡 **Design Insight:** {knowledge_content[:200]}..."
            )

        return enhanced_response

    except Exception as e:
        print(f"Response enhancement failed: {e}")
        return response


# Global session storage for conversation state
GLOBAL_SESSION_STATES = {}

# Global greeting keywords for rule-based detection

greeting_keywords = [
    "hi",
    "hello",
    "hey",
    "good morning",
    "good evening",
    "good afternoon",
    "how are you",
    "what's up",
    "who are you",
    "help",
    "about",
    "catalog",
    "what can you do",
    "capabilities",
    "introduction",
    "start",
    "begin",
]

# The intent classifier is now initialized at the top of the file using the modular system


def product_detail_handler(slots, retriever, llm, user_query, history=None):
    """Handle product detail requests with natural language responses."""
    product = resolve_product(slots, history)
    if not product:
        return "I'd be happy to help you find product details! Which specific product are you looking for?"

    details_requested = resolve_details(slots, user_query)
    docs = retriever.retrieve(product, k=3)

    if not docs:
        return f"I couldn't find details for {product}. Could you check the spelling or try a different product name?"

    doc = docs[0]
    available_fields = get_available_fields(doc)
    details_text = ""
    fallback_msg = ""

    for detail in details_requested:
        field = map_detail_to_field(detail, available_fields)
        if field and field in doc.metadata:
            value = doc.metadata[field]
            if value and str(value).lower() not in ["none", "null", ""]:
                details_text += f"{detail.title()}: {value}\n"
        else:
            fallback_msg += f"{detail.title()}: Information not available\n"

    # Build conversation context naturally
    history_text = ""
    if history:
        selected_turns = history[-5:]  # Last 5 turns
        history_text = "\n".join(
            f"{turn['role']}: {turn['message']}" for turn in selected_turns
        )

    # Create natural language prompt with company context for LLM understanding
    prompt = (
        f"{COMPANY_CONTEXT}\n\n"
        f"User asked: '{user_query}'\n"
        f"Product: {product}\n"
        f"Available Details:\n{details_text}\n"
        f"{fallback_msg}\n"
        f"Recent conversation:\n{history_text}\n"
        "Please provide a concise, friendly, and informative response about this product. "
        "Include all available details in a natural, conversational way. "
        "If some information is missing, only mention what is available. "
        "Keep the response focused and helpful."
    )
    return prompt


# --- Response Sanitization to Prevent System Prompt Leakage ---
def sanitize_response_for_user(response_text: str) -> str:
    """
    Sanitize LLM responses to remove any system prompts, internal context, or technical details
    that should not be shown to users.
    """
    if not response_text:
        return "I'm sorry, I couldn't generate a response. Please try again."

    # Remove any COMPANY_CONTEXT that might have leaked through
    company_context_phrases = [
        "Beautiful Homes is a furniture and lighting shop, not a paint store",
        "Beautiful Homes is a home decor platform, not a paint store",
        "COMPANY_CONTEXT:",
        "System Context:",
        "Internal Context:",
    ]

    sanitized = response_text
    for phrase in company_context_phrases:
        sanitized = sanitized.replace(phrase, "")

    # Remove any markdown formatting that might expose internal structure
    sanitized = re.sub(r"```.*?```", "", sanitized, flags=re.DOTALL)
    sanitized = re.sub(r"`.*?`", "", sanitized)

    # Remove any JSON structure that might have leaked
    sanitized = re.sub(r"\{.*?\}", "", sanitized, flags=re.DOTALL)

    # Clean up extra whitespace and newlines
    sanitized = re.sub(r"\n\s*\n", "\n\n", sanitized)
    sanitized = sanitized.strip()

    # If the response is too short after sanitization, provide a fallback
    if len(sanitized) < 10:
        return "I'm sorry, I couldn't provide a proper response. Please try rephrasing your question."

    return sanitized


def ensure_natural_language_response(response: Union[Dict, str]) -> str:
    """
    Ensure the final response is always natural language, never raw JSON or system prompts.
    """
    if isinstance(response, dict):
        # Extract the message from structured responses
        if "message" in response:
            return sanitize_response_for_user(response["message"])
        elif "summary" in response:
            return sanitize_response_for_user(response["summary"])
        else:
            # Convert dict to natural language
            return sanitize_response_for_user(str(response))
    elif isinstance(response, str):
        return sanitize_response_for_user(response)
    else:
        return "I'm sorry, I couldn't provide a proper response. Please try again."


# --- Conversation Context Management ---
class ConversationContext:
    """Manages conversation context and state across multiple turns"""

    def __init__(self):
        self.current_topic = None
        self.pending_clarifications = []
        self.context_slots = {}
        self.conversation_flow = []
        self.user_preferences = {}
        self.last_intent = None
        self.follow_up_questions = []

    def update_context(self, user_message: str, extracted_slots: dict, intent: str):
        """Update conversation context based on new information"""
        # Update current topic
        if extracted_slots.get("product_type"):
            self.current_topic = extracted_slots["product_type"]

        # Merge new slots with existing context
        for key, value in extracted_slots.items():
            if value:
                self.context_slots[key] = value

        # Track conversation flow
        self.conversation_flow.append(
            {
                "turn": len(self.conversation_flow) + 1,
                "user_message": user_message,
                "intent": intent,
                "slots": extracted_slots.copy(),
                "timestamp": datetime.datetime.now().isoformat(),
            }
        )

        # Update user preferences based on repeated mentions
        for key, value in extracted_slots.items():
            if value:
                if key not in self.user_preferences:
                    self.user_preferences[key] = []
                if value not in self.user_preferences[key]:
                    self.user_preferences[key].append(value)

        self.last_intent = intent

    def get_context_summary(self) -> str:
        """Generate a natural language summary of current context"""
        if not self.context_slots:
            return "This is a new conversation. I'm ready to help you create your dream space!"

        summary_parts = []

        if self.current_topic:
            summary_parts.append(f"we're discussing {self.current_topic}")

        if self.context_slots.get("room_type"):
            summary_parts.append(f"for your {self.context_slots['room_type']}")

        if self.context_slots.get("style"):
            summary_parts.append(f"in {self.context_slots['style']} style")

        if self.context_slots.get("budget"):
            summary_parts.append(
                f"within your budget of {self.context_slots['budget']}"
            )

        if self.context_slots.get("brand"):
            summary_parts.append(f"preferring {self.context_slots['brand']} brand")

        return f"Based on our conversation, {', '.join(summary_parts)}."

    def suggest_follow_up_questions(self, missing_slots: list) -> list:
        """Generate context-aware follow-up questions"""
        questions = []

        if "product_type" in missing_slots and not self.current_topic:
            questions.append("What type of product are you looking for today?")
        elif "product_type" in missing_slots and self.current_topic:
            questions.append(
                f"Are you still looking for {self.current_topic}, or something different?"
            )

        if "room_type" in missing_slots:
            if self.context_slots.get("product_type"):
                questions.append(
                    f"Which room would you like to put this {self.context_slots['product_type']} in?"
                )
            else:
                questions.append("Which room are you planning to decorate?")

        if "style" in missing_slots:
            if self.context_slots.get("room_type"):
                questions.append(
                    f"What style are you going for in your {self.context_slots['room_type']}?"
                )
            else:
                questions.append(
                    "What style are you looking for? (e.g., modern, traditional, contemporary)"
                )

        if "budget" in missing_slots:
            if self.context_slots.get("product_type") and self.context_slots.get(
                "style"
            ):
                questions.append(
                    f"What's your budget for this {self.context_slots['style']} {self.context_slots['product_type']}?"
                )
            else:
                questions.append("Do you have a budget in mind?")

        return questions

    def get_relevant_history(self, max_turns: int = 3) -> str:
        """Get relevant conversation history for context"""
        if len(self.conversation_flow) <= max_turns:
            return ""

        relevant_turns = self.conversation_flow[-max_turns:]
        history_parts = []

        for turn in relevant_turns:
            if turn["slots"]:
                slot_info = ", ".join(
                    [f"{k}: {v}" for k, v in turn["slots"].items() if v]
                )
                if slot_info:
                    history_parts.append(f"Turn {turn['turn']}: {slot_info}")

        return "\n".join(history_parts) if history_parts else ""


# Global conversation context manager
conversation_contexts = {}


def get_conversation_context(session_id: str) -> ConversationContext:
    """Get or create conversation context for a session"""
    if session_id not in conversation_contexts:
        conversation_contexts[session_id] = ConversationContext()
    return conversation_contexts[session_id]


# --- Personality and Tone Management ---
class AgentPersonality:
    """Manages the agent's personality, tone, and conversational style"""

    def __init__(self):
        self.personality_traits = {
            "enthusiasm": "high",  # high, medium, low
            "formality": "medium",  # formal, medium, casual
            "empathy": "high",  # high, medium, low
            "humor": "medium",  # high, medium, low
            "expertise": "high",  # high, medium, low
        }

        self.tone_variations = {
            "greeting": [
                "Hello there! 👋",
                "Hi! I'm excited to help you today! ✨",
                "Welcome! I'm here to make your home decor journey amazing! 🏠",
                "Hey! Ready to find some beautiful pieces for your home? 🌟",
            ],
            "enthusiasm": [
                "That's fantastic!",
                "Oh, I love that choice!",
                "Excellent taste!",
                "That's going to look amazing!",
                "What a great idea!",
            ],
            "encouragement": [
                "Don't worry, we'll find the perfect match!",
                "Let me help you discover some wonderful options",
                "I'm confident we'll find exactly what you need",
                "This is going to be fun!",
            ],
            "appreciation": [
                "Thank you for sharing that with me",
                "I really appreciate you being so specific",
                "That's very helpful information",
                "Perfect, that gives me a clear picture",
            ],
        }

    def get_greeting(self) -> str:
        """Get a personalized greeting based on personality"""
        import random

        return random.choice(self.tone_variations["greeting"])

    def add_enthusiasm(self, message: str) -> str:
        """Add enthusiasm to a message"""
        if self.personality_traits["enthusiasm"] == "high":
            import random

            enthusiasm_phrase = random.choice(self.tone_variations["enthusiasm"])
            return f"{message} {enthusiasm_phrase}"
        return message

    def add_empathy(self, message: str, context: str = "") -> str:
        """Add empathetic elements to a message"""
        if self.personality_traits["empathy"] == "high":
            empathy_phrases = [
                "I understand how important this is to you",
                "I can see why you'd want to get this right",
                "This is such a personal decision",
                "I'm here to make this process easier for you",
            ]
            import random

            empathy_phrase = random.choice(empathy_phrases)
            return f"{message} {empathy_phrase}."
        return message

    def add_expertise(self, message: str, product_type: str = "") -> str:
        """Add expertise and confidence to a message"""
        if self.personality_traits["expertise"] == "high" and product_type:
            expertise_phrases = [
                f"I have extensive experience with {product_type}",
                f"I know exactly what to look for in {product_type}",
                f"I'm confident I can find the perfect {product_type} for you",
                f"Let me use my expertise to find the best {product_type} options",
            ]
            import random

            expertise_phrase = random.choice(expertise_phrases)
            return f"{message} {expertise_phrase}."
        return message

    def format_response(self, base_message: str, context: dict = None) -> str:
        """Format a response with personality elements"""
        message = base_message

        # Add enthusiasm if appropriate
        if context and context.get("is_positive"):
            message = self.add_enthusiasm(message)

        # Add empathy for clarification requests
        if "clarification" in base_message.lower() or "help" in base_message.lower():
            message = self.add_empathy(message)

        # Add expertise for product recommendations
        if context and context.get("product_type"):
            message = self.add_expertise(message, context["product_type"])

        return message


# Global personality manager
agent_personality = AgentPersonality()


# --- Proactive Suggestion System ---
class ProactiveSuggestionEngine:
    """Generates proactive suggestions based on conversation context and user behavior"""

    def __init__(self):
        self.suggestion_templates = {
            "style_optimization": [
                "Since you're going for {style} style, you might also like {related_style} pieces that complement it perfectly!",
                "For a cohesive {style} look, consider adding {accessory_type} in matching tones.",
                "I notice you prefer {style} - have you considered {trending_style}? It's very popular right now!",
            ],
            "budget_optimization": [
                "With your budget of {budget}, you could get a complete {room_type} set including {additional_items}!",
                "I can suggest some {budget_range} alternatives that give you the same look for less.",
                "For {budget}, you might want to consider {material_type} options - they offer great value!",
            ],
            "room_coordination": [
                "Since you're decorating your {room_type}, have you thought about coordinating with your {adjacent_room}?",
                "For your {room_type}, I'd recommend starting with {primary_item} and then adding {secondary_items}.",
                "Your {room_type} would look amazing with {complementary_style} accents!",
            ],
            "trending_suggestions": [
                "I'm seeing a lot of interest in {trending_item} lately - would you like to explore that?",
                "The {current_season} trend is all about {trending_style} - perfect for your {room_type}!",
                "Have you considered {trending_color}? It's the color of the year and would look stunning in your space!",
            ],
        }

    def generate_suggestions(self, context, current_slots: dict) -> list:
        """Generate context-aware proactive suggestions"""
        suggestions = []

        # Style optimization suggestions
        if current_slots.get("style"):
            style = current_slots["style"]
            related_styles = self._get_related_styles(style)
            if related_styles:
                import random

                template = random.choice(
                    self.suggestion_templates["style_optimization"]
                )
                suggestion = template.format(
                    style=style,
                    related_style=related_styles[0],
                    accessory_type=self._get_accessory_for_style(style),
                    trending_style=self._get_trending_style(),
                )
                suggestions.append(
                    {
                        "type": "style_optimization",
                        "message": suggestion,
                        "priority": "medium",
                    }
                )

        # Budget optimization suggestions
        if current_slots.get("budget") and current_slots.get("room_type"):
            budget = current_slots["budget"]
            room_type = current_slots["room_type"]
            budget_range = self._categorize_budget(budget)

            template = random.choice(self.suggestion_templates["budget_optimization"])
            suggestion = template.format(
                budget=budget,
                room_type=room_type,
                additional_items=self._get_additional_items_for_room(room_type),
                budget_range=budget_range,
                material_type=self._get_material_for_budget(budget),
            )
            suggestions.append(
                {
                    "type": "budget_optimization",
                    "message": suggestion,
                    "priority": "high",
                }
            )

        # Room coordination suggestions
        if current_slots.get("room_type"):
            room_type = current_slots["room_type"]
            adjacent_room = self._get_adjacent_room(room_type)

            template = random.choice(self.suggestion_templates["room_coordination"])
            suggestion = template.format(
                room_type=room_type,
                adjacent_room=adjacent_room,
                primary_item=self._get_primary_item_for_room(room_type),
                secondary_items=self._get_secondary_items_for_room(room_type),
                complementary_style=self._get_complementary_style(
                    current_slots.get("style", "modern")
                ),
            )
            suggestions.append(
                {
                    "type": "room_coordination",
                    "message": suggestion,
                    "priority": "medium",
                }
            )

        # Trending suggestions
        trending_item = self._get_trending_item()
        if trending_item and current_slots.get("room_type"):
            template = random.choice(self.suggestion_templates["trending_suggestions"])
            suggestion = template.format(
                trending_item=trending_item,
                current_season=self._get_current_season(),
                trending_style=self._get_trending_style(),
                room_type=current_slots["room_type"],
                trending_color=self._get_trending_color(),
            )
            suggestions.append(
                {
                    "type": "trending_suggestions",
                    "message": suggestion,
                    "priority": "low",
                }
            )

        return suggestions

    def _get_related_styles(self, style: str) -> list:
        """Get styles that complement the given style"""
        style_relationships = {
            "modern": ["contemporary", "minimalist", "scandinavian"],
            "traditional": ["classic", "vintage", "heritage"],
            "rustic": ["country", "farmhouse", "cottage"],
            "industrial": ["urban", "loft", "warehouse"],
            "bohemian": ["eclectic", "artistic", "creative"],
        }
        return style_relationships.get(style.lower(), [])

    def _get_accessory_for_style(self, style: str) -> str:
        """Get appropriate accessories for a style"""
        accessories = {
            "modern": "geometric cushions",
            "traditional": "ornate mirrors",
            "rustic": "natural fiber rugs",
            "industrial": "metal wall art",
            "bohemian": "textured throws",
        }
        return accessories.get(style.lower(), "decorative accents")

    def _get_trending_style(self) -> str:
        """Get current trending style"""
        trending_styles = ["japandi", "grandmillennial", "cottagecore", "dark academia"]
        import random

        return random.choice(trending_styles)

    def _categorize_budget(self, budget: str) -> str:
        """Categorize budget into ranges"""
        budget_lower = budget.lower()
        if "lakh" in budget_lower or "crore" in budget_lower:
            return "premium"
        elif "thousand" in budget_lower:
            return "mid-range"
        else:
            return "budget-friendly"

    def _get_additional_items_for_room(self, room_type: str) -> str:
        """Get additional items that would complete a room"""
        room_completions = {
            "bedroom": "bedside tables and a dresser",
            "living room": "coffee table and accent chairs",
            "dining room": "buffet and sideboard",
            "kitchen": "bar stools and kitchen island",
            "bathroom": "towel racks and storage units",
        }
        return room_completions.get(room_type.lower(), "complementary pieces")

    def _get_material_for_budget(self, budget: str) -> str:
        """Get appropriate materials for budget range"""
        budget_lower = budget.lower()
        if "lakh" in budget_lower or "crore" in budget_lower:
            return "premium materials like solid wood and genuine leather"
        elif "thousand" in budget_lower:
            return "quality materials like engineered wood and faux leather"
        else:
            return "durable materials like MDF and fabric"

    def _get_adjacent_room(self, room_type: str) -> str:
        """Get adjacent room for coordination suggestions"""
        room_adjacencies = {
            "bedroom": "bathroom",
            "living room": "dining room",
            "kitchen": "dining area",
            "entry": "living room",
            "study": "bedroom",
        }
        return room_adjacencies.get(room_type.lower(), "adjacent space")

    def _get_primary_item_for_room(self, room_type: str) -> str:
        """Get primary furniture item for a room"""
        primary_items = {
            "bedroom": "bed",
            "living room": "sofa",
            "dining room": "dining table",
            "kitchen": "kitchen cabinets",
            "study": "desk",
        }
        return primary_items.get(room_type.lower(), "main piece")

    def _get_secondary_items_for_room(self, room_type: str) -> str:
        """Get secondary items for a room"""
        secondary_items = {
            "bedroom": "nightstands and storage",
            "living room": "coffee table and lighting",
            "dining room": "chairs and storage",
            "kitchen": "appliances and accessories",
            "study": "chair and storage",
        }
        return secondary_items.get(room_type.lower(), "supporting pieces")

    def _get_complementary_style(self, style: str) -> str:
        """Get complementary style for coordination"""
        complementary = {
            "modern": "minimalist",
            "traditional": "classic",
            "rustic": "natural",
            "industrial": "urban",
            "bohemian": "eclectic",
        }
        return complementary.get(style.lower(), "complementary")

    def _get_trending_item(self) -> str:
        """Get current trending item"""
        trending_items = [
            "accent chairs",
            "wall mirrors",
            "table lamps",
            "throw pillows",
            "area rugs",
        ]
        import random

        return random.choice(trending_items)

    def _get_current_season(self) -> str:
        """Get current season for seasonal suggestions"""
        import datetime

        month = datetime.datetime.now().month
        if month in [12, 1, 2]:
            return "winter"
        elif month in [3, 4, 5]:
            return "spring"
        elif month in [6, 7, 8]:
            return "summer"
        else:
            return "autumn"

    def _get_trending_color(self) -> str:
        """Get current trending color"""
        trending_colors = [
            "sage green",
            "terracotta",
            "navy blue",
            "warm beige",
            "dusty rose",
        ]
        import random

        return random.choice(trending_colors)


# Global proactive suggestion engine
proactive_suggestions = ProactiveSuggestionEngine()


# --- Conversation Recovery System ---
class ConversationRecovery:
    """Handles conversation recovery from misunderstandings and errors"""

    def __init__(self):
        self.recovery_strategies = {
            "misunderstanding": [
                "I think I might have misunderstood. Let me clarify: {clarification}",
                "Let me make sure I got that right: {clarification}",
                "I want to make sure I understand correctly: {clarification}",
                "Could you help me understand better: {clarification}",
            ],
            "error": [
                "I'm having trouble with that request. Let me try a different approach.",
                "Something went wrong on my end. Let me start fresh with your request.",
                "I'm not quite sure how to help with that. Could you rephrase it?",
                "Let me take a step back and understand what you need.",
            ],
            "confusion": [
                "I'm a bit confused. Let me break this down: {breakdown}",
                "I want to make sure I'm on the right track: {breakdown}",
                "Let me summarize what I think you're asking for: {breakdown}",
                "I need to clarify a few things: {breakdown}",
            ],
        }

        self.fallback_responses = [
            "I'm here to help you find the perfect home decor items. Could you tell me what you're looking for?",
            "Let's start fresh! What type of product are you interested in today?",
            "I'd love to help you discover some beautiful pieces. What's on your mind?",
            "Let me help you find exactly what you need. What are you looking for?",
        ]

    def detect_misunderstanding(
        self, user_message: str, current_slots: dict, intent: str
    ) -> dict:
        """Detect potential misunderstandings in the conversation"""
        issues = {}

        # Check for contradictory information
        if (
            current_slots.get("style")
            and current_slots.get("style") in user_message.lower()
        ):
            if "actually" in user_message.lower() or "change" in user_message.lower():
                issues["style_change"] = (
                    "User seems to want to change the style preference"
                )

        # Check for unclear references
        if any(
            word in user_message.lower() for word in ["this", "that", "it", "the one"]
        ):
            if not current_slots.get("product_type"):
                issues["unclear_reference"] = "User is referring to something unclear"

        # Check for budget conflicts
        if current_slots.get("budget") and "expensive" in user_message.lower():
            issues["budget_conflict"] = "User seems concerned about price"

        # Check for room conflicts
        if current_slots.get("room_type") and any(
            room in user_message.lower()
            for room in ["bedroom", "living", "kitchen", "bathroom"]
        ):
            if current_slots["room_type"] not in user_message.lower():
                issues["room_change"] = "User seems to want to change the room"

        return issues

    def generate_recovery_response(self, issue_type: str, context: dict = None) -> str:
        """Generate appropriate recovery response"""
        import random

        if issue_type == "misunderstanding":
            template = random.choice(self.recovery_strategies["misunderstanding"])
            clarification = context.get("clarification", "what you're looking for")
            return template.format(clarification=clarification)

        elif issue_type == "error":
            return random.choice(self.recovery_strategies["error"])

        elif issue_type == "confusion":
            template = random.choice(self.recovery_strategies["confusion"])
            breakdown = context.get("breakdown", "your requirements")
            return template.format(breakdown=breakdown)

        else:
            return random.choice(self.fallback_responses)

    def suggest_alternatives(self, user_message: str, current_slots: dict) -> list:
        """Suggest alternative interpretations of user input"""
        alternatives = []

        # Check for similar product types
        if current_slots.get("product_type"):
            product = current_slots["product_type"].lower()
            similar_products = self._get_similar_products(product)
            if similar_products:
                alternatives.append(
                    f"Did you mean {similar_products[0]} instead of {product}?"
                )

        # Check for style variations
        if current_slots.get("style"):
            style = current_slots["style"].lower()
            similar_styles = self._get_similar_styles(style)
            if similar_styles:
                alternatives.append(f"Perhaps you meant {similar_styles[0]} style?")

        # Check for room variations
        if current_slots.get("room_type"):
            room = current_slots["room_type"].lower()
            similar_rooms = self._get_similar_rooms(room)
            if similar_rooms:
                alternatives.append(f"Did you mean {similar_rooms[0]}?")

        return alternatives

    def _get_similar_products(self, product: str) -> list:
        """Get similar product types"""
        product_similarities = {
            "sofa": ["couch", "settee", "divan"],
            "chair": ["armchair", "dining chair", "accent chair"],
            "table": ["desk", "console", "side table"],
            "bed": ["bed frame", "bedstead", "mattress"],
            "wardrobe": ["closet", "almirah", "storage cabinet"],
            "light": ["lamp", "chandelier", "bulb"],
            "curtain": ["drape", "blind", "shade"],
            "rug": ["carpet", "mat", "runner"],
        }
        return product_similarities.get(product, [])

    def _get_similar_styles(self, style: str) -> list:
        """Get similar style types"""
        style_similarities = {
            "modern": ["contemporary", "minimalist"],
            "traditional": ["classic", "vintage"],
            "rustic": ["country", "farmhouse"],
            "industrial": ["urban", "loft"],
            "bohemian": ["eclectic", "artistic"],
        }
        return style_similarities.get(style, [])

    def _get_similar_rooms(self, room: str) -> list:
        """Get similar room types"""
        room_similarities = {
            "bedroom": ["master bedroom", "guest room"],
            "living room": ["lounge", "family room"],
            "kitchen": ["cooking area", "kitchenette"],
            "bathroom": ["washroom", "powder room"],
            "study": ["office", "home office"],
        }
        return room_similarities.get(room, [])

    def handle_recovery(
        self, state: AgentState, issue_type: str, context: dict = None
    ) -> AgentState:
        """Handle conversation recovery by updating the state"""
        recovery_message = self.generate_recovery_response(issue_type, context)

        # Add recovery context to the state
        state["recovery_context"] = {
            "issue_type": issue_type,
            "recovery_message": recovery_message,
            "timestamp": datetime.datetime.now().isoformat(),
        }

        # Update the response
        if "llm_response" in state and isinstance(state["llm_response"], dict):
            state["llm_response"]["message"] = recovery_message
            state["llm_response"]["type"] = "recovery"
        else:
            state["llm_response"] = {"type": "recovery", "message": recovery_message}

        return state


# Global conversation recovery system
conversation_recovery = ConversationRecovery()

# Global agent personality manager
agent_personality = AgentPersonality()

# Global proactive suggestion engine
proactive_suggestions = ProactiveSuggestionEngine()
