"""
Response Type Classifier - The Brain for Frontend Response Decision Making

This module centralizes all logic for determining the appropriate response type
based on model output and content availability. Keeps main.py clean and
provides transparent, debuggable decision-making.
"""

from typing import Dict, Any, List
import logging


class ResponseTypeClassifier:
    """
    Centralized brain for response type classification.

    Responsibilities:
    - Determine appropriate response_type for frontend
    - Apply business logic based on intent, content, and query analysis
    - Provide transparent decision reasoning
    """

    def __init__(self):
        self.logger = logging.getLogger("ResponseTypeClassifier")

        # Configuration for query analysis
        self.tips_indicators = [
            "tips",
            "advice",
            "ideas",
            "suggestions",
            "guide",
            "how to",
            "design",
            "help",
            "ways to",
            "methods",
        ]

        self.product_indicators = [
            "furniture",
            "products",
            "options",
            "items",
            "show me",
            "want to see",
            "recommend",
            "suggest",
            "find",
            "buy",
            "purchase",
            "shopping",
            "catalog",
            "list",
        ]

    def classify_response_type(
        self,
        intent: str,
        confidence: float,
        decision: Dict[str, Any],
        products: List[Dict],
        blogs: List[Dict],
        query: str,
        needs_clarification: bool = False,
    ) -> Dict[str, Any]:
        """
        Main brain function to determine response type.

        Returns:
            {
                "response_type": str,
                "reasoning": str,
                "debug_info": Dict
            }
        """

        # Check if model already provided response_type (single source of truth)
        model_response_type = decision.get("response_type")
        if model_response_type:
            return {
                "response_type": model_response_type,
                "reasoning": "Model explicitly specified response_type",
                "debug_info": {
                    "source": "model_decision",
                    "model_response_type": model_response_type,
                },
            }

        # Prepare analysis data
        has_products = len(products) > 0
        has_blogs = len(blogs) > 0
        product_allowed = bool(decision.get("product_suggestion_allowed", False))

        debug_info = {
            "source": "backend_logic",
            "intent": intent,
            "confidence": confidence,
            "has_products": has_products,
            "has_blogs": has_blogs,
            "product_allowed": product_allowed,
            "query_analysis": self._analyze_query(query),
        }

        # Apply decision logic
        response_type, reasoning = self._apply_decision_logic(
            intent, has_products, has_blogs, product_allowed, query, needs_clarification
        )

        return {
            "response_type": response_type,
            "reasoning": reasoning,
            "debug_info": debug_info,
        }

    def _apply_decision_logic(
        self,
        intent: str,
        has_products: bool,
        has_blogs: bool,
        product_allowed: bool,
        query: str,
        needs_clarification: bool,
    ) -> tuple[str, str]:
        """Apply business logic to determine response type."""

        # Priority 1: Fixed intents
        if intent == "greeting":
            return "greeting", "User greeting detected"

        if needs_clarification:
            return "clarification", "Clarification needed from user"

        # Priority 2: Mixed content detection for product_search
        if intent == "product_search":
            if has_products and has_blogs and self._wants_both_tips_and_products(query):
                return "mixed", "User explicitly requests both tips and products"
            elif has_products and product_allowed:
                return (
                    "product_suggestion",
                    "Pure product search with products available",
                )
            elif has_blogs:
                return "knowledge_blog", "Product search but only blogs available"

        # Priority 3: General content-based decisions
        if has_products and product_allowed and has_blogs:
            return "mixed", "Both products and blogs available"

        if has_products and product_allowed:
            return "product_suggestion", "Products available and allowed"

        if has_blogs:
            return "knowledge_blog", "Blog content available"

        # Fallback
        return "text", "No specific content available"

    def _wants_both_tips_and_products(self, query: str) -> bool:
        """
        Detect if user explicitly asks for both information and products.

        Examples:
        - "I need bedroom tips and want to see furniture" → True
        - "Show me modern sofas" → False
        - "Design advice and product recommendations" → True
        """
        query_lower = query.lower()

        has_tips_request = any(tip in query_lower for tip in self.tips_indicators)
        has_product_request = any(
            prod in query_lower for prod in self.product_indicators
        )

        return has_tips_request and has_product_request

    def _analyze_query(self, query: str) -> Dict[str, Any]:
        """Analyze query for debugging purposes."""
        query_lower = query.lower()

        found_tips_indicators = [
            tip for tip in self.tips_indicators if tip in query_lower
        ]
        found_product_indicators = [
            prod for prod in self.product_indicators if prod in query_lower
        ]

        return {
            "query": query,
            "found_tips_indicators": found_tips_indicators,
            "found_product_indicators": found_product_indicators,
            "wants_both": self._wants_both_tips_and_products(query),
        }

    def add_tips_indicator(self, indicator: str) -> None:
        """Add new tips indicator for business logic updates."""
        if indicator not in self.tips_indicators:
            self.tips_indicators.append(indicator)
            self.logger.info(f"Added tips indicator: {indicator}")

    def add_product_indicator(self, indicator: str) -> None:
        """Add new product indicator for business logic updates."""
        if indicator not in self.product_indicators:
            self.product_indicators.append(indicator)
            self.logger.info(f"Added product indicator: {indicator}")

    def get_configuration(self) -> Dict[str, List[str]]:
        """Get current configuration for debugging."""
        return {
            "tips_indicators": self.tips_indicators.copy(),
            "product_indicators": self.product_indicators.copy(),
        }


# Global instance for the application
response_type_classifier = ResponseTypeClassifier()


def classify_response_type(
    intent: str,
    confidence: float,
    decision: Dict[str, Any],
    products: List[Dict],
    blogs: List[Dict],
    query: str,
    needs_clarification: bool = False,
) -> Dict[str, Any]:
    """
    Convenience function for response type classification.

    This is the main "brain" function that should be called from main.py
    """
    return response_type_classifier.classify_response_type(
        intent, confidence, decision, products, blogs, query, needs_clarification
    )
