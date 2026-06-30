"""
LLM-based Query Analysis for Facet Extraction

This module implements learned, query-driven routing by extracting facets
and generating soft scoring weights for retrieval alignment.
"""

import os
import json
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)


@dataclass
class QueryFacets:
    """Extracted facets from a user query."""

    audience: str  # Target audience (e.g., "teenagers", "adults", "families")
    room: str  # Target room (e.g., "bedroom", "living room", "kitchen")
    topic_verbs: (
        str  # Action/topic verbs (e.g., "decorating", "organizing", "designing")
    )
    facet_weights: Dict[str, float]  # Soft scoring weights (0-1) for each facet


class LLMQueryAnalyzer:
    """Analyzes user queries to extract facets and generate scoring weights."""

    def __init__(self, openai_api_key: str = None):
        """Initialize the LLM query analyzer."""
        if not openai_api_key:
            openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError("OpenAI API key is required")

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",  # Cost-effective model for analysis
            temperature=0.1,  # Low temperature for consistent analysis
            openai_api_key=openai_api_key,
        )

        # System prompt for query analysis
        self.query_analysis_prompt = """You are an expert query analyzer for interior design search.

For each user query, extract facets and generate soft scoring weights in JSON format:
{
  "audience": "primary target audience (e.g., teenagers, kids, adults, families, couples, general)",
  "room": "target room type (e.g., bedroom, living room, kitchen, bathroom, office, general)",
  "topic_verbs": "main action/topic verbs (e.g., decorating, organizing, designing, choosing, styling)",
  "facet_weights": {
    "audience": 0.0-1.0,  // importance weight for audience matching
    "room": 0.0-1.0,      // importance weight for room matching  
    "topic": 0.0-1.0,     // importance weight for topic matching
    "purpose": 0.0-1.0    // importance weight for content purpose matching
  }
}

Guidelines for facet extraction:
- audience: Infer from query context, age mentions, or style preferences
- room: Extract explicitly mentioned or implied room types
- topic_verbs: Focus on action words and intent verbs
- facet_weights: Assign weights based on query specificity and emphasis

Weight assignment rules:
- If audience is explicitly mentioned or strongly implied: audience weight = 0.7-0.9
- If room is explicitly mentioned: room weight = 0.8-1.0  
- If topic/action is specific: topic weight = 0.6-0.8
- If purpose is clear (how-to, inspiration, etc.): purpose weight = 0.5-0.7
- If facet is general/unclear: weight = 0.1-0.3

Example:
Query: "teenage bedroom decor ideas"
- audience: "teenagers" (weight: 0.9 - explicitly mentioned)
- room: "bedroom" (weight: 1.0 - explicitly mentioned)
- topic_verbs: "decorating" (weight: 0.7 - clear intent)
- purpose weight: 0.6 (implies inspiration/ideas)

Respond ONLY with valid JSON. No additional text."""

    def analyze_query(self, query: str) -> QueryFacets:
        """
        Analyze a user query to extract facets and weights.

        Args:
            query: User search query

        Returns:
            QueryFacets with extracted information and weights
        """
        try:
            # Get LLM analysis
            messages = [
                SystemMessage(content=self.query_analysis_prompt),
                HumanMessage(content=f"Query: {query}"),
            ]

            response = self.llm.invoke(messages)
            analysis_json = response.content.strip()

            # Parse JSON response
            analysis = json.loads(analysis_json)

            # Validate and normalize weights
            facet_weights = analysis.get("facet_weights", {})

            # Ensure weights are in [0,1] range
            for key in ["audience", "room", "topic", "purpose"]:
                weight = facet_weights.get(key, 0.5)
                facet_weights[key] = max(0.0, min(1.0, float(weight)))

            return QueryFacets(
                audience=analysis.get("audience", "general"),
                room=analysis.get("room", "general"),
                topic_verbs=analysis.get("topic_verbs", "interior design"),
                facet_weights=facet_weights,
            )

        except Exception as e:
            logger.warning(f"LLM query analysis failed for '{query}': {e}")
            # Return conservative fallback
            return QueryFacets(
                audience="general",
                room="general",
                topic_verbs="interior design",
                facet_weights={
                    "audience": 0.3,
                    "room": 0.5,
                    "topic": 0.6,
                    "purpose": 0.4,
                },
            )

    def extract_query_context(self, query: str) -> Dict[str, Any]:
        """
        Extract additional context from query for retrieval optimization.

        Args:
            query: User search query

        Returns:
            Dictionary with extracted context information
        """
        query_lower = query.lower()

        # Extract specific patterns
        context = {
            "has_budget_mention": any(
                term in query_lower
                for term in ["budget", "cheap", "affordable", "expensive", "cost"]
            ),
            "has_style_mention": any(
                term in query_lower
                for term in [
                    "modern",
                    "traditional",
                    "minimalist",
                    "rustic",
                    "contemporary",
                ]
            ),
            "has_color_mention": any(
                term in query_lower
                for term in [
                    "color",
                    "colour",
                    "blue",
                    "red",
                    "green",
                    "white",
                    "black",
                ]
            ),
            "has_size_mention": any(
                term in query_lower
                for term in ["small", "large", "big", "compact", "spacious"]
            ),
            "is_how_to_query": any(
                term in query_lower
                for term in ["how to", "how do", "steps", "guide", "tutorial"]
            ),
            "is_inspiration_query": any(
                term in query_lower
                for term in ["ideas", "inspiration", "examples", "designs"]
            ),
            "query_length": len(query.split()),
            "specificity_score": self._calculate_specificity_score(query),
        }

        return context

    def _calculate_specificity_score(self, query: str) -> float:
        """Calculate how specific a query is (0.0 = very general, 1.0 = very specific)."""
        score = 0.0
        query_lower = query.lower()

        # Length factor (longer queries tend to be more specific)
        words = query.split()
        score += min(0.3, len(words) * 0.05)

        # Specific terms boost
        specific_terms = [
            "teenage",
            "kids",
            "children",
            "master",
            "guest",  # Audience specificity
            "small",
            "large",
            "modern",
            "traditional",  # Style specificity
            "organize",
            "decorate",
            "design",
            "choose",  # Action specificity
            "budget",
            "luxury",
            "diy",
            "professional",  # Context specificity
        ]

        matches = sum(1 for term in specific_terms if term in query_lower)
        score += min(0.4, matches * 0.1)

        # Numbers indicate specificity
        if any(char.isdigit() for char in query):
            score += 0.2

        # Multiple facets indicate specificity
        facet_indicators = ["bedroom", "living room", "kitchen", "bathroom", "office"]
        room_matches = sum(
            1 for indicator in facet_indicators if indicator in query_lower
        )
        if room_matches == 1:
            score += 0.1  # Single room is specific
        elif room_matches > 1:
            score -= 0.1  # Multiple rooms is less specific

        return min(1.0, score)


# Utility function for integration
def analyze_query_facets(query: str, openai_api_key: str = None) -> QueryFacets:
    """
    Convenience function to analyze query facets.

    Args:
        query: User search query
        openai_api_key: OpenAI API key

    Returns:
        QueryFacets with extracted information
    """
    analyzer = LLMQueryAnalyzer(openai_api_key)
    return analyzer.analyze_query(query)
