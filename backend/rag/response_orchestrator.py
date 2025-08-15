"""
Phase 5: Response Orchestrator

This module orchestrates the complete response generation pipeline:
- Coordinates knowledge response generation
- Manages content processing workflow
- Integrates product suggestions
- Provides unified response interface
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

from .response_generator import (
    KnowledgeResponseGenerator,
    ProductIntegrator,
    ResponseTemplateManager,
    ProcessedContent,
    ProductSuggestion,
)

logger = logging.getLogger(__name__)


@dataclass
class OrchestratedResponse:
    """Complete orchestrated response with knowledge and products"""

    knowledge_response: Dict[str, Any]
    product_suggestions: List[ProductSuggestion]
    combined_text: str
    confidence_score: float
    response_type: str
    processing_metadata: Dict[str, Any]


class ResponseOrchestrator:
    """Main orchestrator for response generation pipeline - prioritizes knowledge over products"""

    def __init__(self, openai_api_key: str, retriever):
        self.knowledge_generator = KnowledgeResponseGenerator(openai_api_key)
        self.product_integrator = ProductIntegrator(retriever)
        self.template_manager = ResponseTemplateManager()

        # Configuration - Knowledge First, Products Second
        self.enable_product_integration = True
        self.max_product_suggestions = 3  # Keep products as contextual suggestions
        self.min_knowledge_confidence = 0.6
        self.knowledge_first_priority = (
            True  # New flag to ensure knowledge is prioritized
        )

    def generate_complete_response(
        self,
        raw_content: str,
        user_query: str,
        content_type: str = "BLOG",
        include_products: bool = True,
    ) -> OrchestratedResponse:
        """Generate complete response with knowledge and optional products"""
        try:
            # Step 1: Generate knowledge response
            knowledge_response = self.knowledge_generator.generate_response(
                raw_content, user_query, content_type
            )

            # Step 2: Generate product suggestions if enabled
            product_suggestions = []
            if include_products and self.enable_product_integration:
                product_suggestions = self._generate_product_suggestions(
                    raw_content, user_query, knowledge_response
                )

            # Step 3: Format responses
            formatted_knowledge = self.template_manager.format_knowledge_response(
                knowledge_response
            )

            formatted_products = self.template_manager.format_product_suggestions(
                product_suggestions
            )

            # Step 4: Combine responses
            combined_text = self.template_manager.format_combined_response(
                formatted_knowledge, formatted_products
            )

            # Step 5: Calculate overall confidence
            confidence_score = self._calculate_overall_confidence(
                knowledge_response, product_suggestions
            )

            # Step 6: Create orchestrated response
            response = OrchestratedResponse(
                knowledge_response=knowledge_response,
                product_suggestions=product_suggestions,
                combined_text=combined_text,
                confidence_score=confidence_score,
                response_type=(
                    "KNOWLEDGE_WITH_PRODUCTS"
                    if product_suggestions
                    else "KNOWLEDGE_ONLY"
                ),
                processing_metadata={
                    "content_type": content_type,
                    "include_products": include_products,
                    "product_count": len(product_suggestions),
                    "processing_success": True,
                },
            )

            logger.info(
                f"Generated complete response with confidence: {confidence_score:.2f}"
            )
            return response

        except Exception as e:
            logger.error(f"Error in response orchestration: {e}")
            return self._generate_error_response(user_query, str(e))

    def _generate_product_suggestions(
        self, raw_content: str, user_query: str, knowledge_response: Dict[str, Any]
    ) -> List[ProductSuggestion]:
        """Generate product suggestions based on content and knowledge"""
        try:
            # Use cleaned content from knowledge response if available
            content_for_products = raw_content
            if "content_summary" in knowledge_response:
                sections = knowledge_response["content_summary"].get("sections", [])
                if sections:
                    content_for_products = " ".join(sections)

            # Generate product suggestions
            suggestions = self.product_integrator.suggest_products(
                content_for_products, user_query, self.max_product_suggestions
            )

            # Filter by minimum relevance
            filtered_suggestions = [s for s in suggestions if s.relevance_score > 0.3]

            logger.info(f"Generated {len(filtered_suggestions)} product suggestions")
            return filtered_suggestions

        except Exception as e:
            logger.error(f"Error generating product suggestions: {e}")
            return []

    def _calculate_overall_confidence(
        self,
        knowledge_response: Dict[str, Any],
        product_suggestions: List[ProductSuggestion],
    ) -> float:
        """Calculate overall confidence score"""
        try:
            # Base confidence from knowledge response
            knowledge_confidence = knowledge_response.get("confidence", 0.5)

            # Product confidence (if available)
            product_confidence = 0.0
            if product_suggestions:
                avg_product_relevance = sum(
                    p.relevance_score for p in product_suggestions
                ) / len(product_suggestions)
                product_confidence = (
                    avg_product_relevance * 0.3
                )  # Weight products less than knowledge

            # Content quality boost
            content_quality = knowledge_response.get("content_quality", {})
            quality_boost = content_quality.get("overall_score", 0.5) * 0.2

            # Calculate final confidence
            final_confidence = (
                (knowledge_confidence * 0.7) + product_confidence + quality_boost
            )

            return min(final_confidence, 1.0)

        except Exception as e:
            logger.warning(f"Error calculating confidence: {e}")
            return 0.5

    def _generate_error_response(
        self, user_query: str, error_message: str
    ) -> OrchestratedResponse:
        """Generate error response when orchestration fails"""
        error_knowledge = {
            "type": "ERROR_RESPONSE",
            "user_query": user_query,
            "content_quality": {
                "overall_score": 0.0,
                "practical_value": 0.0,
                "readability": 0.0,
                "word_count": 0,
            },
            "insights": {
                "main_topic": "Unable to process your request",
                "key_takeaways": ["Please try again later"],
                "practical_tips": ["Contact support if the issue persists"],
                "difficulty_level": "INTERMEDIATE",
                "time_estimate": "Unknown",
                "materials_needed": [],
            },
            "content_summary": {
                "sections": ["Error occurred during processing"],
                "content_type": "ERROR",
            },
            "confidence": 0.0,
            "error": error_message,
        }

        error_text = f"""
❌ **Unable to Process Request**

We encountered an error while processing your query: "{user_query}"

**Error Details:**
{error_message}

**What to do:**
• Please try again in a few moments
• If the problem persists, contact our support team
• Make sure your query is clear and specific

We apologize for the inconvenience.
        """.strip()

        return OrchestratedResponse(
            knowledge_response=error_knowledge,
            product_suggestions=[],
            combined_text=error_text,
            confidence_score=0.0,
            response_type="ERROR",
            processing_metadata={
                "content_type": "ERROR",
                "include_products": False,
                "product_count": 0,
                "processing_success": False,
                "error": error_message,
            },
        )

    def generate_knowledge_only_response(
        self, raw_content: str, user_query: str, content_type: str = "BLOG"
    ) -> OrchestratedResponse:
        """Generate knowledge-only response without products"""
        return self.generate_complete_response(
            raw_content, user_query, content_type, include_products=False
        )

    def generate_quick_response(self, raw_content: str, user_query: str) -> str:
        """Generate quick response without full orchestration"""
        try:
            # Simple content processing
            from .response_generator import ContentProcessor

            processor = ContentProcessor()
            processed = processor.process_content(raw_content)

            # Basic response formatting
            if processed.quality_score > 0.7:
                return f"✅ **High-quality content found!**\n\n{processed.cleaned_text[:300]}..."
            elif processed.quality_score > 0.4:
                return f"📝 **Content available**\n\n{processed.cleaned_text[:200]}..."
            else:
                return "❌ **Low-quality content detected**\n\nThis content may not be suitable for your needs."

        except Exception as e:
            logger.error(f"Error in quick response: {e}")
            return "Unable to generate quick response at this time."

    def get_response_analytics(self, response: OrchestratedResponse) -> Dict[str, Any]:
        """Get analytics about the generated response"""
        try:
            knowledge = response.knowledge_response
            products = response.product_suggestions

            analytics = {
                "response_type": response.response_type,
                "confidence_score": response.confidence_score,
                "knowledge_quality": {
                    "overall_score": knowledge.get("content_quality", {}).get(
                        "overall_score", 0
                    ),
                    "practical_value": knowledge.get("content_quality", {}).get(
                        "practical_value", 0
                    ),
                    "readability": knowledge.get("content_quality", {}).get(
                        "readability", 0
                    ),
                },
                "product_integration": {
                    "suggestions_count": len(products),
                    "avg_relevance": (
                        sum(p.relevance_score for p in products) / len(products)
                        if products
                        else 0
                    ),
                    "top_relevance": (
                        max(p.relevance_score for p in products) if products else 0
                    ),
                },
                "processing_metadata": response.processing_metadata,
            }

            return analytics

        except Exception as e:
            logger.error(f"Error generating analytics: {e}")
            return {"error": str(e)}


class ResponseQualityController:
    """Controls response quality and provides feedback"""

    def __init__(self):
        self.quality_thresholds = {
            "min_confidence": 0.6,
            "min_content_quality": 0.5,
            "min_product_relevance": 0.4,
        }

    def assess_response_quality(self, response: OrchestratedResponse) -> Dict[str, Any]:
        """Assess the quality of a generated response"""
        try:
            knowledge = response.knowledge_response
            products = response.product_suggestions

            # Quality metrics
            confidence_ok = (
                response.confidence_score >= self.quality_thresholds["min_confidence"]
            )
            content_quality_ok = (
                knowledge.get("content_quality", {}).get("overall_score", 0)
                >= self.quality_thresholds["min_content_quality"]
            )

            product_quality_ok = True
            if products:
                avg_relevance = sum(p.relevance_score for p in products) / len(products)
                product_quality_ok = (
                    avg_relevance >= self.quality_thresholds["min_product_relevance"]
                )

            # Overall assessment
            overall_quality = (
                "HIGH"
                if all([confidence_ok, content_quality_ok, product_quality_ok])
                else "MEDIUM" if any([confidence_ok, content_quality_ok]) else "LOW"
            )

            # Recommendations
            recommendations = []
            if not confidence_ok:
                recommendations.append(
                    "Consider regenerating response with different parameters"
                )
            if not content_quality_ok:
                recommendations.append(
                    "Content may need better preprocessing or filtering"
                )
            if not product_quality_ok and products:
                recommendations.append(
                    "Product suggestions may need relevance threshold adjustment"
                )

            return {
                "overall_quality": overall_quality,
                "confidence_ok": confidence_ok,
                "content_quality_ok": content_quality_ok,
                "product_quality_ok": product_quality_ok,
                "recommendations": recommendations,
                "thresholds_met": {
                    "confidence": response.confidence_score
                    >= self.quality_thresholds["min_confidence"],
                    "content_quality": knowledge.get("content_quality", {}).get(
                        "overall_score", 0
                    )
                    >= self.quality_thresholds["min_content_quality"],
                    "product_relevance": not products
                    or all(
                        p.relevance_score
                        >= self.quality_thresholds["min_product_relevance"]
                        for p in products
                    ),
                },
            }

        except Exception as e:
            logger.error(f"Error assessing response quality: {e}")
            return {"overall_quality": "UNKNOWN", "error": str(e)}

    def should_regenerate_response(self, response: OrchestratedResponse) -> bool:
        """Determine if response should be regenerated"""
        assessment = self.assess_response_quality(response)
        return assessment.get("overall_quality") == "LOW"

    def get_quality_improvement_suggestions(
        self, response: OrchestratedResponse
    ) -> List[str]:
        """Get suggestions for improving response quality"""
        assessment = self.assess_response_quality(response)
        return assessment.get("recommendations", [])
