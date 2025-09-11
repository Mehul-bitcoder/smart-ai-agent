"""
Response Contract - Backend to Frontend Communication

This module defines the exact structure of responses that the backend sends to the frontend,
ensuring consistent communication and proper rendering of different response types.
"""

from typing import Dict, Any, List, Union, Optional
from dataclasses import dataclass
from enum import Enum


class ResponseType(str, Enum):
    """Valid response types that the frontend can render"""

    # Product-related responses
    PRODUCT_SUGGESTION = "product_suggestion"
    PRODUCT_DETAIL = "product_detail"

    # Knowledge and advice responses
    KNOWLEDGE_BLOG = "knowledge_blog"
    DESIGN_ADVICE = "design_advice"

    # Interactive responses
    CLARIFICATION = "clarification"
    GREETING = "greeting"

    # Mixed content responses
    MIXED = "mixed"

    # Fallback responses
    TEXT = "text"
    ERROR = "error"

    # Special responses
    CATEGORY_NOT_FOUND = "category_not_found"
    BUDGET_CONSTRAINT = "budget_constraint"
    CATEGORY_LIST = "category_list"
    WARRANTY_INFO = "warranty_info"
    HELP_CLARIFY = "help_clarify"
    COMPETITOR_REDIRECT = "competitor_redirect"
    INVALID_QUERY = "invalid_query"


@dataclass
class Product:
    """Product data structure for frontend rendering"""

    name: str
    price: str
    url: str
    featuredImg: Optional[str] = None
    discounted_price: Optional[str] = None
    discount_percentage: Optional[str] = None
    description: Optional[str] = None
    category: Optional[str] = None


@dataclass
class BlogContent:
    """Blog content structure for frontend rendering"""

    title: str
    content: str
    key_points: Optional[List[str]] = None
    url: Optional[str] = None
    category: Optional[str] = None


@dataclass
class ContentBlock:
    """Content block structure for frontend rendering"""

    type: str  # "tips", "products", "advice", etc.
    content: Union[List[Product], List[BlogContent], List[str], str]


@dataclass
class FrontendResponse:
    """Complete frontend response structure"""

    # Core response data
    response_type: ResponseType
    query: str
    intent: str
    confidence: float
    entities: Dict[str, Any]

    # Response content
    main_message: str
    content_blocks: List[ContentBlock]

    # Interactive elements
    needs_clarification: bool
    clarify_question: str
    suggested_actions: List[str]
    follow_up_questions: List[str]

    # Metadata
    prompt_type_used: str
    tokens_used: int
    response_time: float
    session_id: str

    # Conversation context
    conversation_context: Dict[str, Any]


class ResponseBuilder:
    """Builder class for constructing frontend responses"""

    @staticmethod
    def build_product_suggestion_response(
        query: str,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        products: List[Dict[str, Any]],
        blogs: List[Dict[str, Any]],
        main_message: str,
        response_time: float,
        session_id: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Build a product suggestion response"""

        # Build content blocks
        content_blocks = []

        # Add products block
        if products:
            content_blocks.append({"type": "products", "content": products})

        # Add tips block from blogs
        if blogs:
            tips = []
            for blog in blogs[:3]:  # Limit to 3 tips
                if isinstance(blog, dict):
                    title = blog.get("title", "Design Tip")
                    content = blog.get("content", "")
                    if content:
                        tips.append(
                            {
                                "title": title,
                                "description": (
                                    content[:150] + "..."
                                    if len(content) > 150
                                    else content
                                ),
                            }
                        )

            if tips:
                content_blocks.append({"type": "tips", "content": tips})

        return {
            "response_type": "product_suggestion",
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "message": main_message,  # Standardize on message field
            "content_blocks": content_blocks,
            "retrieval_products": products,  # Add this field
            "retrieval_blogs": blogs,  # Add this field
            "needs_clarification": kwargs.get("needs_clarification", False),
            "clarify_question": kwargs.get("clarify_question", ""),
            "suggested_actions": kwargs.get("suggested_actions", []),
            "follow_up_questions": kwargs.get("follow_up_questions", []),
            "prompt_type_used": "openai_unified_analysis",
            "tokens_used": kwargs.get("tokens_used", 0),
            "response_time": response_time,
            "session_id": session_id,
            "conversation_context": {
                "decision": kwargs.get("decision", {}),
                "retrieval_metadata": kwargs.get("retrieval_metadata", {}),
                "entities_used": entities,
            },
        }

    @staticmethod
    def build_knowledge_blog_response(
        query: str,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        blogs: List[Dict[str, Any]],
        main_message: str,
        response_time: float,
        session_id: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Build a knowledge blog response"""

        content_blocks = []

        if blogs:
            tips = []
            for blog in blogs[:5]:  # Limit to 5 tips
                if isinstance(blog, dict):
                    title = blog.get("title", "Design Tip")
                    content = blog.get("content", "")
                    if content:
                        tips.append(
                            {
                                "title": title,
                                "description": (
                                    content[:150] + "..."
                                    if len(content) > 150
                                    else content
                                ),
                            }
                        )

            if tips:
                content_blocks.append({"type": "tips", "content": tips})

        return {
            "response_type": "knowledge_blog",
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "message": main_message,  # Standardize on message field
            "content_blocks": content_blocks,
            "retrieval_blogs": blogs,  # Add this field
            "needs_clarification": kwargs.get("needs_clarification", False),
            "clarify_question": kwargs.get("clarify_question", ""),
            "suggested_actions": kwargs.get("suggested_actions", []),
            "follow_up_questions": kwargs.get("follow_up_questions", []),
            "prompt_type_used": "openai_unified_analysis",
            "tokens_used": kwargs.get("tokens_used", 0),
            "response_time": response_time,
            "session_id": session_id,
            "conversation_context": {
                "decision": kwargs.get("decision", {}),
                "retrieval_metadata": kwargs.get("retrieval_metadata", {}),
                "entities_used": entities,
            },
        }

    @staticmethod
    def build_greeting_response(
        query: str,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        main_message: str,
        response_time: float,
        session_id: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Build a greeting response"""

        return {
            "response_type": "greeting",
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "message": main_message,  # Standardize on message field
            "content_blocks": [],
            "retrieval_products": [],  # No products for greetings
            "retrieval_blogs": [],  # No blogs for greetings
            "needs_clarification": False,
            "clarify_question": "",
            "suggested_actions": [
                "Browse products",
                "Get design advice",
                "Ask questions",
            ],
            "follow_up_questions": [
                "What room are you working on?",
                "What's your style preference?",
                "What's your budget range?",
            ],
            "prompt_type_used": "openai_unified_analysis",
            "tokens_used": kwargs.get("tokens_used", 0),
            "response_time": response_time,
            "session_id": session_id,
            "conversation_context": {
                "decision": kwargs.get("decision", {}),
                "retrieval_metadata": kwargs.get("retrieval_metadata", {}),
                "entities_used": entities,
            },
        }

    @staticmethod
    def build_clarification_response(
        query: str,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        main_message: str,
        clarify_question: str,
        response_time: float,
        session_id: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Build a clarification response"""

        return {
            "response_type": "clarification",
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "message": main_message,  # Standardize on message field
            "content_blocks": [],
            "needs_clarification": True,
            "clarify_question": clarify_question,
            "suggested_actions": [],
            "follow_up_questions": [clarify_question],
            "prompt_type_used": "openai_unified_analysis",
            "tokens_used": kwargs.get("tokens_used", 0),
            "response_time": response_time,
            "session_id": session_id,
            "conversation_context": {
                "decision": kwargs.get("decision", {}),
                "retrieval_metadata": kwargs.get("retrieval_metadata", {}),
                "entities_used": entities,
            },
        }

    @staticmethod
    def build_text_response(
        query: str,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        main_message: str,
        response_time: float,
        session_id: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Build a simple text response"""

        return {
            "response_type": "text",
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "message": main_message,  # Standardize on message field
            "content_blocks": [],
            "needs_clarification": kwargs.get("needs_clarification", False),
            "clarify_question": kwargs.get("clarify_question", ""),
            "suggested_actions": kwargs.get("suggested_actions", []),
            "follow_up_questions": kwargs.get("follow_up_questions", []),
            "prompt_type_used": "openai_unified_analysis",
            "tokens_used": kwargs.get("tokens_used", 0),
            "response_time": response_time,
            "session_id": session_id,
            "conversation_context": {
                "decision": kwargs.get("decision", {}),
                "retrieval_metadata": kwargs.get("retrieval_metadata", {}),
                "entities_used": entities,
            },
        }

    @staticmethod
    def build_error_response(
        query: str, error_message: str, response_time: float, session_id: str, **kwargs
    ) -> Dict[str, Any]:
        """Build an error response"""

        return {
            "response_type": "error",
            "query": query,
            "intent": "error",
            "confidence": 0.0,
            "entities": {},
            "message": error_message,  # Standardize on message field
            "content_blocks": [],
            "retrieval_products": [],
            "retrieval_blogs": [],
            "needs_clarification": False,
            "clarify_question": "",
            "suggested_actions": ["Try again", "Rephrase your question"],
            "follow_up_questions": [],
            "prompt_type_used": "error_fallback",
            "tokens_used": 0,
            "response_time": response_time,
            "session_id": session_id,
            "conversation_context": {
                "decision": {"reason": "error"},
                "retrieval_metadata": {},
                "entities_used": {},
            },
        }

    @staticmethod
    def build_budget_constraint_response(
        query: str,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        main_message: str,
        response_time: float,
        session_id: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Build a budget constraint response"""

        # Extract products and blogs from kwargs
        products = kwargs.get("products", [])
        blogs = kwargs.get("blogs", [])

        # Build content blocks
        content_blocks = []

        # Add products block if available
        if products:
            content_blocks.append({"type": "products", "content": products})

        # Add budget tips block if available
        if blogs:
            tips = []
            for blog in blogs[:3]:  # Limit to 3 tips
                if isinstance(blog, dict):
                    title = blog.get("title", "Budget Tip")
                    content = blog.get("content", "")
                    if content:
                        tips.append(
                            {
                                "title": title,
                                "description": (
                                    content[:150] + "..."
                                    if len(content) > 150
                                    else content
                                ),
                            }
                        )

            if tips:
                content_blocks.append({"type": "budget_tips", "content": tips})

        return {
            "response_type": "budget_constraint",
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "message": main_message,  # Standardize on message field
            "content_blocks": content_blocks,
            "retrieval_products": products,
            "retrieval_blogs": blogs,
            "needs_clarification": False,
            "clarify_question": "",
            "suggested_actions": [
                "Adjust budget",
                "Browse affordable options",
                "Get financing advice",
                "See more categories",
            ],
            "follow_up_questions": [
                "What's your maximum budget?",
                "Would you consider financing?",
                "Are you open to used furniture?",
                "Which room are you furnishing?",
            ],
            "prompt_type_used": "openai_unified_analysis",
            "tokens_used": kwargs.get("tokens_used", 0),
            "response_time": response_time,
            "session_id": session_id,
            "conversation_context": {
                "decision": kwargs.get("decision", {}),
                "retrieval_metadata": kwargs.get("retrieval_metadata", {}),
                "entities_used": entities,
            },
        }

    @staticmethod
    def build_warranty_response(
        query: str,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        main_message: str,
        response_time: float,
        session_id: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Build a warranty response"""

        return {
            "response_type": "warranty_info",
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "message": main_message,  # Standardize on message field
            "content_blocks": [],
            "retrieval_products": [],
            "retrieval_blogs": [],
            "needs_clarification": False,
            "clarify_question": "",
            "suggested_actions": [
                "Check warranty terms",
                "Contact customer service",
                "Read warranty policy",
            ],
            "follow_up_questions": [
                "What product are you asking about?",
                "When did you purchase it?",
                "What's the issue?",
            ],
            "prompt_type_used": "openai_unified_analysis",
            "tokens_used": kwargs.get("tokens_used", 0),
            "response_time": response_time,
            "session_id": session_id,
            "conversation_context": {
                "decision": kwargs.get("decision", {}),
                "retrieval_metadata": kwargs.get("retrieval_metadata", {}),
                "entities_used": entities,
            },
        }

    @staticmethod
    def build_product_detail_response(
        query: str,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        products: List[Dict[str, Any]],
        main_message: str,
        response_time: float,
        session_id: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Build a product detail response"""

        # Extract clarification needs from kwargs
        needs_clarification = kwargs.get("needs_clarification", False)
        clarify_question = kwargs.get("clarify_question", "")
        retrieval_metadata = kwargs.get("retrieval_metadata", {})

        content_blocks = []
        if products:
            content_blocks.append({"type": "products", "content": products})

        # Build structured product details for frontend rendering
        product_details = {}
        if products and len(products) > 0:
            product = products[0]  # Use first product for details
            product_details = {
                "title": product.get("title", ""),
                "price": str(product.get("price", "")),
                "brand": product.get("metadata", {}).get("brand", ""),
                "material": product.get("metadata", {}).get("material", ""),
                "color": product.get("metadata", {}).get("color", ""),
                "size": product.get("metadata", {}).get("size", ""),
                "style": product.get("metadata", {}).get("style", ""),
                "category": product.get("category", ""),
                "warranty": product.get("metadata", {}).get("warranty", ""),
            }
            # Clean up "nan" values
            product_details = {
                k: v for k, v in product_details.items() if v and v != "nan"
            }

        return {
            "response_type": "product_detail",
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "message": main_message,  # Standardize on message field
            "product_name": product_details.get(
                "title", ""
            ),  # For frontend product_name field
            "details": product_details,  # Structured details for frontend rendering
            "content_blocks": content_blocks,
            "retrieval_products": products,
            "retrieval_blogs": [],
            "needs_clarification": needs_clarification,  # Use actual value from kwargs
            "clarify_question": clarify_question,  # Use actual value from kwargs
            "suggested_actions": [
                "Add to cart",
                "Compare with similar products",
                "Check availability",
            ],
            "follow_up_questions": [
                "Would you like to see similar products?",
                "Do you need installation help?",
                "What's your preferred delivery date?",
            ],
            "prompt_type_used": "openai_unified_analysis",
            "tokens_used": kwargs.get("tokens_used", 0),
            "response_time": response_time,
            "session_id": session_id,
            "conversation_context": {
                "decision": kwargs.get("decision", {}),
                "retrieval_metadata": retrieval_metadata,
                "entities_used": entities,
            },
        }

    @staticmethod
    def build_mixed_response(
        query: str,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        products: List[Dict[str, Any]],
        blogs: List[Dict[str, Any]],
        main_message: str,
        response_time: float,
        session_id: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Build a mixed content response with both products and tips"""

        content_blocks = []

        # Add products block
        if products:
            content_blocks.append({"type": "products", "content": products})

        # Add tips block from blogs
        if blogs:
            tips = []
            for blog in blogs[:3]:  # Limit to 3 tips
                if isinstance(blog, dict):
                    title = blog.get("title", "Design Tip")
                    content = blog.get("content", "")
                    if content:
                        tips.append(
                            {
                                "title": title,
                                "description": (
                                    content[:150] + "..."
                                    if len(content) > 150
                                    else content
                                ),
                            }
                        )

            if tips:
                content_blocks.append({"type": "tips", "content": tips})

        return {
            "response_type": "mixed",
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "message": main_message,  # Standardize on message field
            "content_blocks": content_blocks,
            "retrieval_products": products,
            "retrieval_blogs": blogs,
            "needs_clarification": False,
            "clarify_question": "",
            "suggested_actions": [
                "Browse more products",
                "Get more design tips",
                "Ask for recommendations",
            ],
            "follow_up_questions": [
                "Which style interests you most?",
                "Would you like budget-friendly options?",
                "Need help with room layout?",
            ],
            "prompt_type_used": "openai_unified_analysis",
            "tokens_used": kwargs.get("tokens_used", 0),
            "response_time": response_time,
            "session_id": session_id,
            "conversation_context": {
                "decision": kwargs.get("decision", {}),
                "retrieval_metadata": kwargs.get("retrieval_metadata", {}),
                "entities_used": entities,
            },
        }


# Convenience functions for easy access
def build_warranty_response(
    response: str,
    intent: str,
    confidence: float,
    processing_time: float,
    retrieval_products: List[Dict] = None,
    retrieval_blogs: List[Dict] = None,
    retrieval_metadata: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Build response for warranty queries"""
    return {
        "response_type": "warranty_info",
        "intent": intent,
        "confidence": confidence,
        "message": response,  # Standardize on message field
        "processing_time": processing_time,
        "retrieval_products": retrieval_products or [],
        "retrieval_blogs": retrieval_blogs or [],
        "needs_clarification": (
            retrieval_metadata.get("needs_clarification", False)
            if retrieval_metadata
            else False
        ),
        "clarify_question": (
            retrieval_metadata.get("clarify_question", "") if retrieval_metadata else ""
        ),
        "retrieval_metadata": retrieval_metadata or {},
    }


def build_help_clarify_response(
    response: str,
    intent: str,
    confidence: float,
    processing_time: float,
    retrieval_products: List[Dict] = None,
    retrieval_blogs: List[Dict] = None,
    retrieval_metadata: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Build response for help and clarify queries"""
    return {
        "response_type": "help_clarify",
        "query": "",
        "intent": intent,
        "confidence": confidence,
        "entities": {},
        "message": response,  # Standardize on message field
        "content_blocks": [],
        "needs_clarification": False,
        "clarify_question": "",
        "suggested_actions": [
            "Browse products",
            "Get design advice",
            "Ask specific questions",
        ],
        "follow_up_questions": [
            "What room are you working on?",
            "What's your style preference?",
            "What's your budget range?",
        ],
        "prompt_type_used": "help_clarify",
        "tokens_used": 0,
        "response_time": processing_time,
        "session_id": "",
        "conversation_context": {},
        "retrieval_products": retrieval_products or [],
        "retrieval_blogs": retrieval_blogs or [],
        "decision": {},
        "retrieval_metadata": retrieval_metadata or {},
    }


def build_category_list_response(
    response: str,
    intent: str,
    confidence: float,
    processing_time: float,
    retrieval_metadata: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Build response for category listing"""
    return {
        "response_type": "category_list",
        "intent": intent,
        "confidence": confidence,
        "message": response,  # Standardize on message field
        "processing_time": processing_time,
        "retrieval_products": [],
        "retrieval_blogs": [],
        "needs_clarification": False,
        "clarify_question": "",
        "retrieval_metadata": retrieval_metadata or {},
    }


def build_competitor_redirect_response(
    response: str,
    intent: str,
    confidence: float,
    processing_time: float,
    retrieval_metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a competitor redirect response for frontend rendering"""
    return {
        "response_type": "competitor_redirect",
        "query": "",
        "intent": intent,
        "confidence": confidence,
        "entities": {},
        "message": response,  # Standardize on message field
        "content_blocks": [],
        "needs_clarification": False,
        "clarify_question": "",
        "suggested_actions": [],
        "follow_up_questions": [],
        "prompt_type_used": "competitor_redirect",
        "tokens_used": 0,
        "response_time": processing_time,
        "session_id": "",
        "conversation_context": {},
        "retrieval_products": [],
        "retrieval_blogs": [],
        "decision": {},
        "retrieval_metadata": retrieval_metadata,
    }


def build_invalid_query_response(
    response: str,
    intent: str,
    confidence: float,
    processing_time: float,
    retrieval_metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Build an invalid query response for frontend rendering"""
    return {
        "response_type": "invalid_query",
        "query": "",
        "intent": intent,
        "confidence": confidence,
        "entities": {},
        "message": response,  # Standardize on message field
        "content_blocks": [],
        "needs_clarification": False,
        "clarify_question": "",
        "suggested_actions": [],
        "follow_up_questions": [],
        "prompt_type_used": "invalid_query",
        "tokens_used": 0,
        "response_time": processing_time,
        "session_id": "",
        "conversation_context": {},
        "retrieval_products": [],
        "retrieval_blogs": [],
        "decision": {},
        "retrieval_metadata": retrieval_metadata,
    }


def build_frontend_response(
    orchestrator_result: Dict[str, Any],
    query: str,
    response_time: float,
    session_id: str,
) -> Dict[str, Any]:
    """
    Build frontend response from orchestrator result

    Args:
        orchestrator_result: Result from orchestrator
        query: Original user query
        response_time: Total response time
        session_id: Session identifier

    Returns:
        Properly formatted frontend response
    """

    response_type = orchestrator_result.get("response_type", "text")
    intent = orchestrator_result.get("intent", "unknown")
    confidence = orchestrator_result.get("confidence", 0.0)
    entities = orchestrator_result.get("entities", {})
    main_message = (
        orchestrator_result.get("message", "")
        or orchestrator_result.get("main_message", "")
        or orchestrator_result.get("response", "")
    )

    # Extract products and blogs from content_blocks
    products = []
    blogs = []
    content_blocks = orchestrator_result.get("content_blocks", [])

    for block in content_blocks:
        if block.get("type") == "products":
            # Extract products from the products block
            block_content = block.get("content", [])
            if isinstance(block_content, list):
                products.extend(block_content)
        elif block.get("type") == "blogs":
            # Extract blogs from the blogs block
            block_content = block.get("content", [])
            if isinstance(block_content, list):
                blogs.extend(block_content)

    # Fallback: also check for direct retrieval_products/retrieval_blogs if they exist
    if not products:
        products = orchestrator_result.get("retrieval_products", [])
    if not blogs:
        blogs = orchestrator_result.get("retrieval_blogs", [])

    # Extract additional data
    decision = orchestrator_result.get("decision", {})
    needs_clarification = orchestrator_result.get("needs_clarification", False)
    clarify_question = orchestrator_result.get("clarify_question", "")

    # Build response based on type
    if response_type == "product_suggestion":
        return ResponseBuilder.build_product_suggestion_response(
            query=query,
            intent=intent,
            confidence=confidence,
            entities=entities,
            products=products,
            blogs=blogs,
            main_message=main_message,
            response_time=response_time,
            session_id=session_id,
            decision=decision,
            needs_clarification=needs_clarification,
            clarify_question=clarify_question,
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )

    elif response_type == "knowledge_blog":
        return ResponseBuilder.build_knowledge_blog_response(
            query=query,
            intent=intent,
            confidence=confidence,
            entities=entities,
            blogs=blogs,
            main_message=main_message,
            response_time=response_time,
            session_id=session_id,
            decision=decision,
            needs_clarification=needs_clarification,
            clarify_question=clarify_question,
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )

    elif response_type == "greeting":
        return ResponseBuilder.build_greeting_response(
            query=query,
            intent=intent,
            confidence=confidence,
            entities=entities,
            main_message=main_message,
            response_time=response_time,
            session_id=session_id,
            decision=decision,
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )

    elif response_type == "clarification":
        return ResponseBuilder.build_clarification_response(
            query=query,
            intent=intent,
            confidence=confidence,
            entities=entities,
            main_message=main_message,
            clarify_question=clarify_question,
            response_time=response_time,
            session_id=session_id,
            decision=decision,
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )

    elif response_type == "error":
        return ResponseBuilder.build_error_response(
            query=query,
            error_message=main_message,
            response_time=response_time,
            session_id=session_id,
        )

    elif response_type == "budget_constraint":
        return ResponseBuilder.build_budget_constraint_response(
            query=query,
            intent=intent,
            confidence=confidence,
            entities=entities,
            main_message=main_message,
            response_time=response_time,
            session_id=session_id,
            decision=decision,
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
            products=products,
            blogs=blogs,
        )

    elif response_type == "warranty_info":
        return build_warranty_response(
            response=orchestrator_result.get("response", ""),
            intent=orchestrator_result.get("intent", ""),
            confidence=orchestrator_result.get("confidence", 0.0),
            processing_time=orchestrator_result.get("processing_time", 0.0),
            retrieval_products=orchestrator_result.get("retrieval_products", []),
            retrieval_blogs=orchestrator_result.get("retrieval_blogs", []),
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )
    elif response_type == "help_clarify":
        return build_help_clarify_response(
            response=orchestrator_result.get("response", ""),
            intent=orchestrator_result.get("intent", ""),
            confidence=orchestrator_result.get("confidence", 0.0),
            processing_time=orchestrator_result.get("processing_time", 0.0),
            retrieval_products=orchestrator_result.get("retrieval_products", []),
            retrieval_blogs=orchestrator_result.get("retrieval_blogs", []),
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )
    elif response_type == "product_detail":
        return ResponseBuilder.build_product_detail_response(
            query=query,
            intent=intent,
            confidence=confidence,
            entities=entities,
            products=products,
            main_message=main_message,
            response_time=response_time,
            session_id=session_id,
            decision=decision,
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
            needs_clarification=needs_clarification,
            clarify_question=clarify_question,
        )
    elif response_type == "category_list":
        return build_category_list_response(
            response=orchestrator_result.get("response", ""),
            intent=orchestrator_result.get("intent", ""),
            confidence=orchestrator_result.get("confidence", 0.0),
            processing_time=orchestrator_result.get("processing_time", 0.0),
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )
    elif response_type == "competitor_redirect":
        return build_competitor_redirect_response(
            response=orchestrator_result.get("response", ""),
            intent=orchestrator_result.get("intent", ""),
            confidence=orchestrator_result.get("confidence", 0.0),
            processing_time=orchestrator_result.get("processing_time", 0.0),
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )
    elif response_type == "invalid_query":
        return build_invalid_query_response(
            response=orchestrator_result.get("response", ""),
            intent=orchestrator_result.get("intent", ""),
            confidence=orchestrator_result.get("confidence", 0.0),
            processing_time=orchestrator_result.get("processing_time", 0.0),
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )
    elif response_type == "mixed":
        return ResponseBuilder.build_mixed_response(
            query=query,
            intent=intent,
            confidence=confidence,
            entities=entities,
            products=products,
            blogs=blogs,
            main_message=main_message,
            response_time=response_time,
            session_id=session_id,
            decision=decision,
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )

    else:
        # Default to text response
        return ResponseBuilder.build_text_response(
            query=query,
            intent=intent,
            confidence=confidence,
            entities=entities,
            main_message=main_message,
            response_time=response_time,
            session_id=session_id,
            decision=decision,
            retrieval_metadata=orchestrator_result.get("retrieval_metadata", {}),
        )
