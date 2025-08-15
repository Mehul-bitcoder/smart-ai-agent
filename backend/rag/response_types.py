"""
Response Types for Frontend UI Templates

This module defines the structured response formats that the frontend will receive
for different types of queries (blog, knowledge, product suggestions, etc.)
"""

from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, asdict
from enum import Enum
import json


class ResponseType(Enum):
    """Types of responses the frontend can render"""

    KNOWLEDGE_BLOG = "knowledge_blog"
    PRODUCT_SUGGESTION = "product_suggestion"
    CLARIFICATION = "clarification"
    GREETING = "greeting"
    HELP = "help"
    ERROR = "error"
    MIXED = "mixed"  # Knowledge + Products


class ContentType(Enum):
    """Types of content within responses"""

    TEXT = "text"
    TIPS = "tips"
    STEPS = "steps"
    PRODUCT_CARD = "product_card"
    IMAGE = "image"
    VIDEO = "video"
    INTERACTIVE = "interactive"


@dataclass
class KnowledgeTip:
    """Individual knowledge tip or advice"""

    title: str
    description: str
    icon: Optional[str] = None
    difficulty: Optional[str] = None  # "beginner", "intermediate", "advanced"
    time_estimate: Optional[str] = None
    materials: Optional[List[str]] = None


@dataclass
class ProductSuggestion:
    """Product suggestion with context"""

    product_id: str
    name: str
    description: str
    price: Optional[float] = None
    image_url: Optional[str] = None
    why_relevant: str  # Why this product helps implement the knowledge
    category: str
    rating: Optional[float] = None


@dataclass
class ContentBlock:
    """A block of content (text, tips, products, etc.)"""

    type: ContentType
    title: Optional[str] = None
    content: Union[str, List[KnowledgeTip], List[ProductSuggestion]]
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class AIResponse:
    """Main response structure sent to frontend"""

    response_type: ResponseType
    query: str
    intent: str
    confidence: float

    # Main response content
    main_message: str
    content_blocks: List[ContentBlock]

    # Metadata for frontend rendering
    suggested_actions: Optional[List[str]] = None
    follow_up_questions: Optional[List[str]] = None

    # Performance metrics
    prompt_type_used: str
    tokens_used: int
    response_time: float

    # Context for future interactions
    conversation_context: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)

    def to_json(self) -> str:
        """Convert to JSON string"""
        return json.dumps(self.to_dict(), indent=2, default=str)


# ============================================================================
# RESPONSE TEMPLATES FOR DIFFERENT UI COMPONENTS
# ============================================================================


class ResponseTemplates:
    """Templates for creating different types of responses"""

    @staticmethod
    def create_knowledge_blog_response(
        query: str,
        intent: str,
        confidence: float,
        knowledge_content: str,
        tips: List[KnowledgeTip],
        products: Optional[List[ProductSuggestion]] = None,
        **kwargs
    ) -> AIResponse:
        """Create a knowledge-first blog response"""

        content_blocks = [
            ContentBlock(
                type=ContentType.TEXT,
                title="Knowledge & Guidance",
                content=knowledge_content,
            ),
            ContentBlock(
                type=ContentType.TIPS, title="Practical Tips & Advice", content=tips
            ),
        ]

        # Add product suggestions if available
        if products:
            content_blocks.append(
                ContentBlock(
                    type=ContentType.PRODUCT_CARD,
                    title="Products to Help You",
                    content=products,
                )
            )

        return AIResponse(
            response_type=(
                ResponseType.KNOWLEDGE_BLOG if not products else ResponseType.MIXED
            ),
            query=query,
            intent=intent,
            confidence=confidence,
            main_message=knowledge_content,
            content_blocks=content_blocks,
            suggested_actions=[
                "Save these tips for later",
                "Ask for more specific advice",
                "Explore related products",
            ],
            follow_up_questions=[
                "Would you like more details on any of these tips?",
                "Do you need help implementing these suggestions?",
                "Are you interested in similar topics?",
            ],
            **kwargs
        )

    @staticmethod
    def create_product_suggestion_response(
        query: str,
        intent: str,
        confidence: float,
        knowledge_context: str,
        products: List[ProductSuggestion],
        **kwargs
    ) -> AIResponse:
        """Create a product suggestion response with knowledge context"""

        content_blocks = [
            ContentBlock(
                type=ContentType.TEXT,
                title="Knowledge Context",
                content=knowledge_context,
            ),
            ContentBlock(
                type=ContentType.PRODUCT_CARD,
                title="Recommended Products",
                content=products,
            ),
        ]

        return AIResponse(
            response_type=ResponseType.PRODUCT_SUGGESTION,
            query=query,
            intent=intent,
            confidence=confidence,
            main_message=knowledge_context,
            content_blocks=content_blocks,
            suggested_actions=[
                "View product details",
                "Compare products",
                "Get more recommendations",
            ],
            follow_up_questions=[
                "Do you need help choosing between these options?",
                "Would you like to see more alternatives?",
                "Need help with installation or setup?",
            ],
            **kwargs
        )

    @staticmethod
    def create_clarification_response(
        query: str,
        intent: str,
        confidence: float,
        clarification_question: str,
        **kwargs
    ) -> AIResponse:
        """Create a clarification response"""

        content_blocks = [
            ContentBlock(
                type=ContentType.TEXT,
                title="Need More Information",
                content=clarification_question,
            )
        ]

        return AIResponse(
            response_type=ResponseType.CLARIFICATION,
            query=query,
            intent=intent,
            confidence=confidence,
            main_message=clarification_question,
            content_blocks=content_blocks,
            suggested_actions=[
                "Provide more details",
                "Ask a different question",
                "Browse related topics",
            ],
            **kwargs
        )

    @staticmethod
    def create_greeting_response(
        query: str, intent: str, confidence: float, greeting_message: str, **kwargs
    ) -> AIResponse:
        """Create a greeting response"""

        content_blocks = [
            ContentBlock(
                type=ContentType.TEXT, title="Welcome", content=greeting_message
            )
        ]

        return AIResponse(
            response_type=ResponseType.GREETING,
            query=query,
            intent=intent,
            confidence=confidence,
            main_message=greeting_message,
            content_blocks=content_blocks,
            suggested_actions=[
                "Ask about home decor tips",
                "Get product recommendations",
                "Learn about design principles",
            ],
            follow_up_questions=[
                "What room are you decorating?",
                "What's your design style?",
                "What's your budget range?",
            ],
            **kwargs
        )


# ============================================================================
# FRONTEND RENDERING HELPERS
# ============================================================================


class FrontendHelpers:
    """Helper functions for frontend rendering"""

    @staticmethod
    def get_ui_template(response_type: ResponseType) -> str:
        """Get the UI template name for a response type"""
        template_mapping = {
            ResponseType.KNOWLEDGE_BLOG: "knowledge-blog-template",
            ResponseType.PRODUCT_SUGGESTION: "product-suggestion-template",
            ResponseType.MIXED: "mixed-knowledge-products-template",
            ResponseType.CLARIFICATION: "clarification-template",
            ResponseType.GREETING: "greeting-template",
            ResponseType.HELP: "help-template",
            ResponseType.ERROR: "error-template",
        }
        return template_mapping.get(response_type, "default-template")

    @staticmethod
    def get_content_block_template(content_type: ContentType) -> str:
        """Get the template for a specific content block"""
        template_mapping = {
            ContentType.TEXT: "text-block",
            ContentType.TIPS: "tips-list",
            ContentType.STEPS: "steps-list",
            ContentType.PRODUCT_CARD: "product-grid",
            ContentType.IMAGE: "image-block",
            ContentType.VIDEO: "video-block",
            ContentType.INTERACTIVE: "interactive-widget",
        }
        return template_mapping.get(content_type, "default-block")

    @staticmethod
    def format_response_for_frontend(response: AIResponse) -> Dict[str, Any]:
        """Format response for easy frontend consumption"""
        return {
            "ui_template": FrontendHelpers.get_ui_template(response.response_type),
            "response_data": response.to_dict(),
            "rendering_hints": {
                "show_knowledge_first": response.response_type
                in [ResponseType.KNOWLEDGE_BLOG, ResponseType.MIXED],
                "show_products": response.response_type
                in [ResponseType.PRODUCT_SUGGESTION, ResponseType.MIXED],
                "show_actions": bool(response.suggested_actions),
                "show_follow_up": bool(response.follow_up_questions),
            },
        }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================


def example_usage():
    """Example of how to use the response system"""

    # Create knowledge tips
    tips = [
        KnowledgeTip(
            title="Layer Your Lighting",
            description="Use ambient, task, and accent lighting for depth",
            difficulty="beginner",
            time_estimate="30 minutes",
            materials=["table lamps", "floor lamps", "string lights"],
        ),
        KnowledgeTip(
            title="Choose Warm Colors",
            description="Opt for warm tones like cream, beige, and soft grays",
            difficulty="beginner",
            time_estimate="15 minutes",
            materials=["paint samples", "color swatches"],
        ),
    ]

    # Create product suggestions
    products = [
        ProductSuggestion(
            product_id="lamp001",
            name="Modern Table Lamp",
            description="Elegant table lamp with adjustable brightness",
            price=89.99,
            why_relevant="Perfect for implementing layered lighting strategy",
            category="lighting",
            rating=4.5,
        )
    ]

    # Create response
    response = ResponseTemplates.create_knowledge_blog_response(
        query="How do I create a cozy bedroom atmosphere?",
        intent="BLOG_QUERY",
        confidence=0.85,
        knowledge_content="Creating a cozy bedroom atmosphere involves thoughtful lighting, color selection, and texture layering...",
        tips=tips,
        products=products,
        prompt_type_used="standard_optimized",
        tokens_used=150,
        response_time=3.2,
    )

    # Format for frontend
    frontend_data = FrontendHelpers.format_response_for_frontend(response)

    print("Frontend Template:", frontend_data["ui_template"])
    print("Rendering Hints:", frontend_data["rendering_hints"])

    return response, frontend_data


if __name__ == "__main__":
    example_usage()
