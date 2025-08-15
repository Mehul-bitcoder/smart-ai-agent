"""
Smart Prompt Selector

This module automatically selects the most appropriate prompt based on:
- Query complexity and type
- Confidence levels
- Optimization goals (speed vs quality)
- Token usage targets
- Cost efficiency requirements
"""

import time
from typing import Dict, Any, Optional, Tuple
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class PromptType(Enum):
    """Types of prompts available"""

    ULTRA_OPTIMIZED = "ultra_optimized"
    STANDARD_OPTIMIZED = "standard_optimized"
    COMPLEX_OPTIMIZED = "complex_optimized"
    FALLBACK = "fallback"


class QueryComplexity(Enum):
    """Query complexity levels"""

    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"


class SmartPromptSelector:
    """Intelligent prompt selection based on query analysis"""

    def __init__(self):
        # Import optimized prompts
        from optimized_prompts import (
            ULTRA_KNOWLEDGE_EXTRACTION,
            ULTRA_PRODUCT_SUGGESTION,
            ULTRA_CLARIFICATION,
            KNOWLEDGE_EXTRACTION_OPTIMIZED,
            KNOWLEDGE_RESPONSE_OPTIMIZED,
            CONTEXTUAL_PRODUCT_OPTIMIZED,
            CLARIFICATION_OPTIMIZED,
            GREETING_OPTIMIZED,
            HELP_OPTIMIZED,
            CATEGORY_LIST_OPTIMIZED,
            BUDGET_GUIDANCE_OPTIMIZED,
            WARRANTY_GUIDANCE_OPTIMIZED,
            KNOWLEDGE_FIRST_FORMAT_OPTIMIZED,
            FALLBACK_KNOWLEDGE_OPTIMIZED,
        )

        # Prompt registry
        self.prompts = {
            PromptType.ULTRA_OPTIMIZED: {
                "knowledge_extraction": ULTRA_KNOWLEDGE_EXTRACTION,
                "product_suggestion": ULTRA_PRODUCT_SUGGESTION,
                "clarification": ULTRA_CLARIFICATION,
                "avg_tokens": 75,
                "quality_score": 8.0,
                "response_time": 2.5,
            },
            PromptType.STANDARD_OPTIMIZED: {
                "knowledge_extraction": KNOWLEDGE_EXTRACTION_OPTIMIZED,
                "knowledge_response": KNOWLEDGE_RESPONSE_OPTIMIZED,
                "product_suggestion": CONTEXTUAL_PRODUCT_OPTIMIZED,
                "clarification": CLARIFICATION_OPTIMIZED,
                "greeting": GREETING_OPTIMIZED,
                "help": HELP_OPTIMIZED,
                "category_list": CATEGORY_LIST_OPTIMIZED,
                "budget_guidance": BUDGET_GUIDANCE_OPTIMIZED,
                "warranty_guidance": WARRANTY_GUIDANCE_OPTIMIZED,
                "avg_tokens": 150,
                "quality_score": 9.0,
                "response_time": 3.5,
            },
            PromptType.COMPLEX_OPTIMIZED: {
                "knowledge_extraction": KNOWLEDGE_EXTRACTION_OPTIMIZED,
                "knowledge_response": KNOWLEDGE_RESPONSE_OPTIMIZED,
                "product_suggestion": CONTEXTUAL_PRODUCT_OPTIMIZED,
                "formatting": KNOWLEDGE_FIRST_FORMAT_OPTIMIZED,
                "avg_tokens": 250,
                "quality_score": 9.5,
                "response_time": 4.5,
            },
            PromptType.FALLBACK: {
                "generic": FALLBACK_KNOWLEDGE_OPTIMIZED,
                "avg_tokens": 100,
                "quality_score": 7.0,
                "response_time": 2.0,
            },
        }

        # Performance tracking
        self.performance_metrics = {
            "total_queries": 0,
            "prompt_usage": {pt.value: 0 for pt in PromptType},
            "avg_response_time": {pt.value: 0.0 for pt in PromptType},
            "quality_scores": {pt.value: [] for pt in PromptType},
            "token_usage": {pt.value: [] for pt in PromptType},
        }

        # Configuration
        self.optimization_mode = "balanced"  # "speed", "quality", "balanced", "cost"
        self.max_tokens_target = 200
        self.min_quality_threshold = 8.0
        self.max_response_time = 4.0

    def select_prompt(
        self,
        query: str,
        intent: str,
        confidence: float,
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, PromptType, Dict[str, Any]]:
        """
        Select the most appropriate prompt based on query analysis

        Args:
            query: User query text
            intent: Detected intent type
            confidence: Intent confidence score
            context: Additional context information

        Returns:
            Tuple of (prompt_text, prompt_type, metadata)
        """
        start_time = time.time()

        try:
            # Analyze query complexity
            complexity = self._analyze_query_complexity(query, intent, context)

            # Determine confidence level
            confidence_level = self._get_confidence_level(confidence)

            # Select prompt type based on analysis
            prompt_type = self._select_prompt_type(
                complexity, confidence_level, context
            )

            # Get specific prompt for the intent
            prompt_text = self._get_prompt_for_intent(
                prompt_type, intent, query, context
            )

            # Calculate expected performance
            expected_performance = self._calculate_expected_performance(
                prompt_type, complexity
            )

            # Update performance tracking
            self._update_performance_metrics(prompt_type, start_time)

            metadata = {
                "prompt_type": prompt_type.value,
                "complexity": complexity.value,
                "confidence_level": confidence_level,
                "expected_tokens": expected_performance["tokens"],
                "expected_quality": expected_performance["quality"],
                "expected_time": expected_performance["time"],
                "optimization_mode": self.optimization_mode,
                "selection_reason": self._get_selection_reason(
                    prompt_type, complexity, confidence_level
                ),
            }

            logger.info(
                f"Selected {prompt_type.value} prompt for {intent} (complexity: {complexity.value}, confidence: {confidence_level})"
            )

            return prompt_text, prompt_type, metadata

        except Exception as e:
            logger.error(f"Error in prompt selection: {e}")
            # Fallback to standard prompt
            fallback_prompt = self.prompts[PromptType.STANDARD_OPTIMIZED][
                "knowledge_response"
            ]
            return fallback_prompt, PromptType.STANDARD_OPTIMIZED, {"error": str(e)}

    def _analyze_query_complexity(
        self, query: str, intent: str, context: Optional[Dict[str, Any]] = None
    ) -> QueryComplexity:
        """Analyze query complexity based on multiple factors"""

        # Base complexity from query length
        query_length = len(query.split())

        # Intent complexity mapping
        intent_complexity = {
            "GREETING": 1,
            "HELP": 1,
            "CATEGORY_LIST": 1,
            "CLARIFY": 2,
            "BUDGET_QUERY": 2,
            "WARRANTY_QUERY": 2,
            "PRODUCT_SEARCH": 3,
            "PRODUCT_DETAIL": 3,
            "BLOG_QUERY": 4,
        }

        # Context complexity
        context_complexity = 0
        if context:
            if context.get("slots"):
                context_complexity += len(context["slots"])
            if context.get("conversation_history"):
                context_complexity += min(len(context["conversation_history"]), 5)

        # Calculate overall complexity score
        complexity_score = (
            (query_length * 0.3)
            + (intent_complexity.get(intent, 2) * 0.4)
            + (context_complexity * 0.3)
        )

        # Map to complexity level
        if complexity_score <= 2.0:
            return QueryComplexity.SIMPLE
        elif complexity_score <= 4.0:
            return QueryComplexity.MEDIUM
        else:
            return QueryComplexity.COMPLEX

    def _get_confidence_level(self, confidence: float) -> str:
        """Get confidence level category"""
        if confidence >= 0.8:
            return "high"
        elif confidence >= 0.6:
            return "medium"
        elif confidence >= 0.4:
            return "low"
        else:
            return "very_low"

    def _select_prompt_type(
        self,
        complexity: QueryComplexity,
        confidence_level: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> PromptType:
        """Select prompt type based on complexity and confidence"""

        # Optimization mode logic
        if self.optimization_mode == "speed":
            # Prioritize speed over quality
            if complexity == QueryComplexity.SIMPLE and confidence_level in [
                "high",
                "medium",
            ]:
                return PromptType.ULTRA_OPTIMIZED
            elif complexity == QueryComplexity.MEDIUM:
                return PromptType.STANDARD_OPTIMIZED
            else:
                return PromptType.STANDARD_OPTIMIZED

        elif self.optimization_mode == "quality":
            # Prioritize quality over speed
            if complexity == QueryComplexity.COMPLEX:
                return PromptType.COMPLEX_OPTIMIZED
            elif complexity == QueryComplexity.MEDIUM:
                return PromptType.STANDARD_OPTIMIZED
            else:
                return PromptType.STANDARD_OPTIMIZED

        elif self.optimization_mode == "cost":
            # Prioritize cost efficiency
            if confidence_level in ["high", "medium"]:
                return PromptType.ULTRA_OPTIMIZED
            elif confidence_level == "low":
                return PromptType.STANDARD_OPTIMIZED
            else:
                return PromptType.STANDARD_OPTIMIZED

        else:  # balanced mode
            # Balance speed, quality, and cost
            if complexity == QueryComplexity.SIMPLE and confidence_level == "high":
                return PromptType.ULTRA_OPTIMIZED
            elif (
                complexity == QueryComplexity.COMPLEX or confidence_level == "very_low"
            ):
                return PromptType.COMPLEX_OPTIMIZED
            else:
                return PromptType.STANDARD_OPTIMIZED

    def _get_prompt_for_intent(
        self,
        prompt_type: PromptType,
        intent: str,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Get the specific prompt for the given intent and prompt type"""

        prompts = self.prompts[prompt_type]

        # Intent-specific prompt mapping
        if intent == "GREETING":
            return prompts.get(
                "greeting", prompts.get("generic", "Hello! How can I help you?")
            )
        elif intent == "HELP":
            return prompts.get(
                "help", prompts.get("generic", "I'm here to help! What do you need?")
            )
        elif intent == "CATEGORY_LIST":
            categories = (
                context.get("categories", ["furniture", "decor", "lighting"])
                if context
                else ["furniture", "decor", "lighting"]
            )
            return prompts.get(
                "category_list", "Available categories: {categories}"
            ).format(categories=", ".join(categories))
        elif intent == "CLARIFY":
            return prompts.get(
                "clarification",
                "Missing details in: {query}\nAsk ONE follow-up question.",
            ).format(query=query)
        elif intent == "BUDGET_QUERY":
            return prompts.get(
                "budget_guidance", "Budget guidance for: {query}"
            ).format(query=query)
        elif intent == "WARRANTY_QUERY":
            return prompts.get(
                "warranty_guidance", "Warranty guidance for: {query}"
            ).format(query=query)
        elif intent == "BLOG_QUERY":
            return prompts.get(
                "knowledge_extraction", "Analyze content for: {query}"
            ).format(query=query)
        elif intent in ["PRODUCT_SEARCH", "PRODUCT_DETAIL"]:
            search_context = context.get("search_context", query) if context else query
            return prompts.get(
                "product_suggestion", "Product suggestion for: {search_context}"
            ).format(search_context=search_context)
        else:
            # Default to knowledge response
            return prompts.get("knowledge_response", "Help with: {query}").format(
                query=query
            )

    def _calculate_expected_performance(
        self, prompt_type: PromptType, complexity: QueryComplexity
    ) -> Dict[str, Any]:
        """Calculate expected performance metrics for the selected prompt"""

        base_metrics = self.prompts[prompt_type]

        # Adjust based on complexity
        complexity_multiplier = {
            QueryComplexity.SIMPLE: 0.8,
            QueryComplexity.MEDIUM: 1.0,
            QueryComplexity.COMPLEX: 1.3,
        }

        multiplier = complexity_multiplier[complexity]

        return {
            "tokens": int(base_metrics["avg_tokens"] * multiplier),
            "quality": min(
                10.0, base_metrics["quality_score"] * (1.0 + (0.1 * (1 - multiplier)))
            ),
            "time": base_metrics["response_time"] * multiplier,
        }

    def _get_selection_reason(
        self,
        prompt_type: PromptType,
        complexity: QueryComplexity,
        confidence_level: str,
    ) -> str:
        """Get human-readable reason for prompt selection"""

        reasons = {
            PromptType.ULTRA_OPTIMIZED: "Simple query with high confidence - using ultra-optimized prompt for speed",
            PromptType.STANDARD_OPTIMIZED: "Balanced approach - good quality with reasonable speed",
            PromptType.COMPLEX_OPTIMIZED: "Complex query or low confidence - prioritizing quality",
            PromptType.FALLBACK: "Fallback prompt due to low confidence or errors",
        }

        return reasons.get(prompt_type, "Standard selection")

    def _update_performance_metrics(self, prompt_type: PromptType, start_time: float):
        """Update performance tracking metrics"""

        response_time = time.time() - start_time

        self.performance_metrics["total_queries"] += 1
        self.performance_metrics["prompt_usage"][prompt_type.value] += 1
        self.performance_metrics["avg_response_time"][prompt_type.value] = (
            self.performance_metrics["avg_response_time"][prompt_type.value]
            + response_time
        ) / 2

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary"""

        total_queries = self.performance_metrics["total_queries"]
        if total_queries == 0:
            return {"error": "No queries processed yet"}

        summary = {
            "total_queries": total_queries,
            "prompt_distribution": {},
            "average_metrics": {},
            "optimization_mode": self.optimization_mode,
            "targets": {
                "max_tokens": self.max_tokens_target,
                "min_quality": self.min_quality_threshold,
                "max_response_time": self.max_response_time,
            },
        }

        # Calculate prompt distribution
        for prompt_type, count in self.performance_metrics["prompt_usage"].items():
            summary["prompt_distribution"][prompt_type] = {
                "count": count,
                "percentage": (count / total_queries) * 100,
            }

        # Calculate average metrics
        for prompt_type in PromptType:
            prompt_type_str = prompt_type.value
            if self.performance_metrics["prompt_usage"][prompt_type_str] > 0:
                summary["average_metrics"][prompt_type_str] = {
                    "avg_response_time": self.performance_metrics["avg_response_time"][
                        prompt_type_str
                    ],
                    "usage_count": self.performance_metrics["prompt_usage"][
                        prompt_type_str
                    ],
                }

        return summary

    def set_optimization_mode(self, mode: str):
        """Set optimization mode"""
        valid_modes = ["speed", "quality", "balanced", "cost"]
        if mode in valid_modes:
            self.optimization_mode = mode
            logger.info(f"Optimization mode set to: {mode}")
        else:
            logger.warning(f"Invalid optimization mode: {mode}. Using 'balanced'")
            self.optimization_mode = "balanced"

    def adjust_thresholds(
        self,
        max_tokens: Optional[int] = None,
        min_quality: Optional[float] = None,
        max_response_time: Optional[float] = None,
    ):
        """Adjust performance thresholds"""

        if max_tokens is not None:
            self.max_tokens_target = max_tokens
        if min_quality is not None:
            self.min_quality_threshold = min_quality
        if max_response_time is not None:
            self.max_response_time = max_response_time

        logger.info(
            f"Thresholds updated: tokens={self.max_tokens_target}, quality={self.min_quality_threshold}, time={self.max_response_time}"
        )


# Global instance
smart_prompt_selector = SmartPromptSelector()


def get_optimized_prompt(
    query: str, intent: str, confidence: float, context: Optional[Dict[str, Any]] = None
) -> Tuple[str, PromptType, Dict[str, Any]]:
    """
    Convenience function to get optimized prompt

    Args:
        query: User query text
        intent: Detected intent type
        confidence: Intent confidence score
        context: Additional context information

    Returns:
        Tuple of (prompt_text, prompt_type, metadata)
    """
    return smart_prompt_selector.select_prompt(query, intent, confidence, context)


def set_global_optimization_mode(mode: str):
    """Set global optimization mode"""
    smart_prompt_selector.set_optimization_mode(mode)


def get_performance_summary() -> Dict[str, Any]:
    """Get global performance summary"""
    return smart_prompt_selector.get_performance_summary()
