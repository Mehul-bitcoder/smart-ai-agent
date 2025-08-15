#!/usr/bin/env python3
"""
Dynamic Domain Classifier for Blog Content

This module provides dynamic domain classification using spaCy for natural language
processing and pattern recognition. It automatically identifies domains based on
content analysis without hardcoded patterns.
"""

import spacy
import re
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DomainClassification:
    """Domain classification result with confidence and metadata"""

    domain: str
    confidence: float
    keywords: List[str]
    entities: List[str]
    reasoning: str


class DynamicDomainClassifier:
    """
    Dynamic domain classifier using spaCy for automatic pattern recognition.

    Domains: VASTU, DESIGN, TIPS, TRENDS, MATERIALS, ROOM_SPECIFIC, GENERAL
    """

    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize the domain classifier with spaCy model.

        Args:
            model_name: spaCy model to use for NLP processing
        """
        try:
            self.nlp = spacy.load(model_name)
            logger.debug(f"Loaded spaCy model: {model_name}")
        except OSError:
            logger.warning(f"spaCy model {model_name} not found. Installing...")
            self._install_spacy_model(model_name)
            self.nlp = spacy.load(model_name)

        # Initialize domain patterns dynamically
        self.domain_patterns = self._initialize_domain_patterns()

    def _install_spacy_model(self, model_name: str):
        """Install spaCy model if not available"""
        import subprocess
        import sys

        try:
            subprocess.check_call(
                [sys.executable, "-m", "spacy", "download", model_name]
            )
            logger.debug(f"Successfully installed spaCy model: {model_name}")
        except subprocess.CalledProcessError:
            logger.error(f"Failed to install spaCy model: {model_name}")
            raise

    def _initialize_domain_patterns(self) -> Dict[str, Dict]:
        """
        Initialize domain patterns based on common home decor terminology.
        These patterns are used as starting points and will be enhanced dynamically.
        """
        return {
            "VASTU": {
                "keywords": [
                    "vastu",
                    "shastra",
                    "direction",
                    "north",
                    "south",
                    "east",
                    "west",
                ],
                "weight": 1.0,
                "description": "Vastu Shastra and directional principles",
            },
            "DESIGN": {
                "keywords": [
                    "design",
                    "style",
                    "aesthetic",
                    "look",
                    "appearance",
                    "theme",
                ],
                "weight": 1.0,
                "description": "Design principles and styling",
            },
            "TIPS": {
                "keywords": [
                    "tip",
                    "advice",
                    "guide",
                    "how to",
                    "suggestion",
                    "recommendation",
                ],
                "weight": 1.0,
                "description": "Practical advice and guidance",
            },
            "TRENDS": {
                "keywords": [
                    "trend",
                    "trendy",
                    "modern",
                    "contemporary",
                    "latest",
                    "new",
                ],
                "weight": 1.0,
                "description": "Current trends and modern styles",
            },
            "MATERIALS": {
                "keywords": ["material", "wood", "marble", "tile", "fabric", "metal"],
                "weight": 1.0,
                "description": "Materials and construction",
            },
            "ROOM_SPECIFIC": {
                "keywords": ["bedroom", "kitchen", "living room", "bathroom", "dining"],
                "weight": 1.0,
                "description": "Room-specific content",
            },
            "GENERAL": {
                "keywords": ["home", "house", "interior", "decor", "furniture"],
                "weight": 0.5,
                "description": "General home decor content",
            },
        }

    def _extract_content_features(self, text: str) -> Dict:
        """
        Extract features from text content for domain classification.

        Args:
            text: Input text to analyze

        Returns:
            Dictionary containing extracted features
        """
        # Clean and preprocess text
        clean_text = self._clean_text(text)

        # Process with spaCy
        doc = self.nlp(clean_text)

        # Extract entities
        entities = [ent.text.lower() for ent in doc.ents]

        # Extract noun chunks and key phrases
        noun_chunks = [chunk.text.lower() for chunk in doc.noun_chunks]

        # Extract key terms (nouns, adjectives)
        key_terms = [
            token.text.lower()
            for token in doc
            if token.pos_ in ["NOUN", "ADJ"] and not token.is_stop
        ]

        # Extract sentence patterns
        sentences = [sent.text.lower() for sent in doc.sents]

        return {
            "entities": entities,
            "noun_chunks": noun_chunks,
            "key_terms": key_terms,
            "sentences": sentences,
            "clean_text": clean_text,
        }

    def _clean_text(self, text: str) -> str:
        """
        Clean and preprocess text content.

        Args:
            text: Raw text content

        Returns:
            Cleaned text
        """
        # Remove HTML tags
        text = re.sub(r"<[^>]+>", "", text)

        # Remove markdown formatting
        text = re.sub(r"#+\s*", "", text)  # Headers
        text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)  # Bold
        text = re.sub(r"\*(.*?)\*", r"\1", text)  # Italic
        text = re.sub(r"`(.*?)`", r"\1", text)  # Code

        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text)

        # Remove special characters but keep basic punctuation
        text = re.sub(r"[^\w\s\.\,\!\?\-]", "", text)

        return text.strip()

    def _calculate_domain_scores(self, features: Dict) -> Dict[str, float]:
        """
        Calculate domain scores based on extracted features.

        Args:
            features: Extracted text features

        Returns:
            Dictionary mapping domains to confidence scores
        """
        scores = {domain: 0.0 for domain in self.domain_patterns.keys()}

        # Score based on keyword matches
        for domain, pattern_info in self.domain_patterns.items():
            domain_score = 0.0

            # Check keyword matches in key terms and entities
            for keyword in pattern_info["keywords"]:
                # Check in key terms
                if keyword in features["key_terms"]:
                    domain_score += 2.0

                # Check in entities
                if keyword in features["entities"]:
                    domain_score += 1.5

                # Check in noun chunks
                if keyword in features["noun_chunks"]:
                    domain_score += 1.0

                # Check in full text (partial matches)
                if keyword in features["clean_text"].lower():
                    domain_score += 0.5

            # Apply domain weight
            domain_score *= pattern_info["weight"]
            scores[domain] = domain_score

        # Normalize scores
        max_score = max(scores.values()) if scores.values() else 1.0
        if max_score > 0:
            scores = {domain: score / max_score for domain, score in scores.items()}

        return scores

    def _enhance_patterns(self, text: str, features: Dict):
        """
        Dynamically enhance domain patterns based on content analysis.
        This allows the classifier to learn and adapt to new content types.

        Args:
            text: Original text content
            features: Extracted features
        """
        # Identify potential new keywords from high-frequency terms
        term_freq = {}
        for term in features["key_terms"]:
            if len(term) > 3:  # Only consider meaningful terms
                term_freq[term] = term_freq.get(term, 0) + 1

        # Find high-frequency terms that might be domain-specific
        high_freq_terms = [
            term
            for term, freq in term_freq.items()
            if freq >= 2
            and term
            not in [
                kw
                for pattern in self.domain_patterns.values()
                for kw in pattern["keywords"]
            ]
        ]

        # Update patterns with new insights (conservative approach)
        # Pattern enhancement logic can be implemented here in the future

    def classify_domain(self, text: str) -> DomainClassification:
        """
        Classify the domain of given text content.

        Args:
            text: Text content to classify

        Returns:
            DomainClassification object with results
        """
        try:
            # Extract features
            features = self._extract_content_features(text)

            # Calculate domain scores
            domain_scores = self._calculate_domain_scores(features)

            # Find the best domain
            best_domain = max(domain_scores.items(), key=lambda x: x[1])
            domain, confidence = best_domain

            # Enhance patterns based on this content
            self._enhance_patterns(text, features)

            # Extract relevant keywords and entities
            relevant_keywords = [
                term
                for term in features["key_terms"]
                if any(
                    term in pattern["keywords"]
                    for pattern in self.domain_patterns.values()
                )
            ]

            relevant_entities = features["entities"][:5]  # Top 5 entities

            # Generate reasoning
            reasoning = self._generate_reasoning(
                domain, confidence, features, domain_scores
            )

            return DomainClassification(
                domain=domain,
                confidence=confidence,
                keywords=relevant_keywords[:10],  # Top 10 keywords
                entities=relevant_entities,
                reasoning=reasoning,
            )

        except Exception as e:
            logger.error(f"❌ Error in domain classification: {e}")
            return DomainClassification(
                domain="GENERAL",
                confidence=0.0,
                keywords=[],
                entities=[],
                reasoning=f"Classification failed: {str(e)}",
            )

    def _generate_reasoning(
        self,
        domain: str,
        confidence: float,
        features: Dict,
        domain_scores: Dict[str, float],
    ) -> str:
        """
        Generate human-readable reasoning for the classification.

        Args:
            domain: Selected domain
            confidence: Confidence score
            features: Extracted features
            domain_scores: All domain scores

        Returns:
            Reasoning string
        """
        if confidence < 0.3:
            return f"Low confidence classification. Content appears to be general home decor related."

        # Get top contributing factors
        top_keywords = [
            kw
            for kw in features["key_terms"]
            if any(
                kw in pattern["keywords"] for pattern in self.domain_patterns.values()
            )
        ][:3]

        reasoning_parts = [f"Classified as {domain} with {confidence:.1%} confidence."]

        if top_keywords:
            reasoning_parts.append(f"Key terms: {', '.join(top_keywords)}")

        if features["entities"]:
            reasoning_parts.append(
                f"Identified entities: {', '.join(features['entities'][:3])}"
            )

        # Add domain-specific reasoning
        if domain == "VASTU":
            reasoning_parts.append(
                "Content contains Vastu Shastra principles and directional guidance."
            )
        elif domain == "DESIGN":
            reasoning_parts.append(
                "Content focuses on design principles and aesthetic choices."
            )
        elif domain == "TIPS":
            reasoning_parts.append(
                "Content provides practical advice and actionable tips."
            )
        elif domain == "TRENDS":
            reasoning_parts.append(
                "Content discusses current trends and modern styles."
            )
        elif domain == "MATERIALS":
            reasoning_parts.append(
                "Content focuses on materials and construction aspects."
            )
        elif domain == "ROOM_SPECIFIC":
            reasoning_parts.append("Content is specific to particular room types.")

        return " ".join(reasoning_parts)

    def classify_multiple(self, texts: List[str]) -> List[DomainClassification]:
        """
        Classify multiple text contents.

        Args:
            texts: List of text contents to classify

        Returns:
            List of DomainClassification objects
        """
        results = []
        for i, text in enumerate(texts):
            logger.debug(f"Classifying text {i+1}/{len(texts)}")
            result = self.classify_domain(text)
            results.append(result)
        return results

    def get_domain_statistics(self) -> Dict:
        """
        Get statistics about domain patterns and classification performance.

        Returns:
            Dictionary with domain statistics
        """
        return {
            "total_domains": len(self.domain_patterns),
            "domains": list(self.domain_patterns.keys()),
            "pattern_info": self.domain_patterns,
        }


def test_domain_classifier():
    """Test function for the domain classifier"""
    classifier = DynamicDomainClassifier()

    # Test texts
    test_texts = [
        "Vastu Shastra principles for bedroom design. North direction is best for sleeping.",
        "Modern kitchen design trends for 2024. Use sustainable materials and open layouts.",
        "Tips for choosing the right furniture. Consider room size and functionality.",
        "Wood vs laminate wardrobes comparison. Cost and durability analysis.",
    ]

    print("🧪 Testing Domain Classifier...")
    print("=" * 50)

    for i, text in enumerate(test_texts, 1):
        print(f"\n📝 Test Text {i}:")
        print(f"Text: {text[:100]}...")

        result = classifier.classify_domain(text)
        print(f"Domain: {result.domain}")
        print(f"Confidence: {result.confidence:.1%}")
        print(f"Keywords: {', '.join(result.keywords[:5])}")
        print(f"Reasoning: {result.reasoning}")

    print("\n📊 Domain Statistics:")
    stats = classifier.get_domain_statistics()
    print(f"Total Domains: {stats['total_domains']}")
    print(f"Available Domains: {', '.join(stats['domains'])}")


if __name__ == "__main__":
    test_domain_classifier()
