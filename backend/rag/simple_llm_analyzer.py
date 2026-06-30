"""
Simple LLM Analyzer using OpenAI directly (bypasses LangChain SSL issues)

This module provides the same functionality as llm_query_analyzer.py but uses
OpenAI directly to avoid the SSL import issues in the current environment.
"""

import os
import json
import logging
from typing import Dict, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    import openai

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI not available, using fallback logic")


@dataclass
class QueryFacets:
    """Extracted facets from a user query."""

    audience: str  # Target audience (e.g., "teenagers", "adults", "families")
    room: str  # Target room (e.g., "bedroom", "living room", "kitchen")
    topic_verbs: (
        str  # Action/topic verbs (e.g., "decorating", "organizing", "designing")
    )
    facet_weights: Dict[str, float]  # Soft scoring weights (0-1) for each facet


class SimpleLLMAnalyzer:
    """Simple LLM analyzer using OpenAI directly."""

    def __init__(self, openai_api_key: str = None):
        """Initialize the analyzer."""
        if not openai_api_key:
            openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError("OpenAI API key is required")

        self.api_key = openai_api_key

        if OPENAI_AVAILABLE:
            openai.api_key = self.api_key

        # System prompt for query analysis
        self.query_analysis_prompt = """You are an expert query analyzer for interior design search.

For each user query, extract facets and generate soft scoring weights in JSON format:
{
  "audience": "primary target audience (e.g., teenagers, kids, adults, families, couples, general)",
  "room": "target room type (e.g., bedroom, living room, kitchen, bathroom, office, general)",
  "topic_verbs": "main action/topic verbs (e.g., decorating, organizing, designing, choosing, styling)",
  "facet_weights": {
    "audience": 0.8,  // importance weight for audience matching (0.0-1.0)
    "room": 1.0,      // importance weight for room matching (0.0-1.0)
    "topic": 0.7,     // importance weight for topic matching (0.0-1.0)
    "purpose": 0.6    // importance weight for content purpose matching (0.0-1.0)
  }
}

Guidelines:
- audience: Infer from query context, age mentions, or style preferences
- room: Extract explicitly mentioned or implied room types
- topic_verbs: Focus on action words and intent verbs
- facet_weights: Assign weights based on query specificity and emphasis

Weight rules:
- If audience explicitly mentioned: audience weight = 0.7-0.9
- If room explicitly mentioned: room weight = 0.8-1.0
- If topic/action specific: topic weight = 0.6-0.8
- If purpose clear: purpose weight = 0.5-0.7
- If general/unclear: weight = 0.1-0.3

Respond ONLY with valid JSON."""

    def analyze_query(self, query: str) -> QueryFacets:
        """Analyze query to extract facets."""
        if OPENAI_AVAILABLE:
            try:
                return self._analyze_with_openai(query)
            except Exception as e:
                logger.warning(f"OpenAI analysis failed: {e}")

        # Fallback to rule-based analysis
        return self._analyze_with_rules(query)

    def _analyze_with_openai(self, query: str) -> QueryFacets:
        """Use OpenAI for analysis."""
        try:
            response = openai.ChatCompletion.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": self.query_analysis_prompt},
                    {"role": "user", "content": f"Query: {query}"},
                ],
                temperature=0.1,
                max_tokens=200,
            )

            analysis_json = response.choices[0].message.content.strip()
            analysis = json.loads(analysis_json)

            # Validate weights
            facet_weights = analysis.get("facet_weights", {})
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
            logger.warning(f"OpenAI API call failed: {e}")
            return self._analyze_with_rules(query)

    def _analyze_with_rules(self, query: str) -> QueryFacets:
        """Fallback rule-based analysis."""
        query_lower = query.lower()

        # Audience detection
        audience = "general"
        audience_weight = 0.3
        if any(term in query_lower for term in ["teenage", "teen"]):
            audience = "teenagers"
            audience_weight = 0.9
        elif any(term in query_lower for term in ["kids", "children", "child"]):
            audience = "kids"
            audience_weight = 0.9
        elif any(term in query_lower for term in ["family", "families"]):
            audience = "families"
            audience_weight = 0.7

        # Room detection
        room = "general"
        room_weight = 0.3
        if "bedroom" in query_lower:
            room = "bedroom"
            room_weight = 1.0
        elif "living room" in query_lower:
            room = "living room"
            room_weight = 1.0
        elif "kitchen" in query_lower:
            room = "kitchen"
            room_weight = 1.0
        elif "study room" in query_lower:
            room = "study room"
            room_weight = 1.0
        elif "bathroom" in query_lower:
            room = "bathroom"
            room_weight = 1.0

        # Topic detection
        topic_verbs = "interior design"
        topic_weight = 0.5
        if any(term in query_lower for term in ["ideas", "inspiration"]):
            topic_verbs = "decorating"
            topic_weight = 0.7
        elif any(term in query_lower for term in ["tips", "advice"]):
            topic_verbs = "organizing"
            topic_weight = 0.7
        elif any(term in query_lower for term in ["organization", "organize"]):
            topic_verbs = "organizing"
            topic_weight = 0.8
        elif any(term in query_lower for term in ["design", "designing"]):
            topic_verbs = "designing"
            topic_weight = 0.8

        # Purpose weight
        purpose_weight = 0.6
        if any(term in query_lower for term in ["how to", "guide", "tutorial"]):
            purpose_weight = 0.8
        elif any(term in query_lower for term in ["ideas", "inspiration"]):
            purpose_weight = 0.7

        return QueryFacets(
            audience=audience,
            room=room,
            topic_verbs=topic_verbs,
            facet_weights={
                "audience": audience_weight,
                "room": room_weight,
                "topic": topic_weight,
                "purpose": purpose_weight,
            },
        )
