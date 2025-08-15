"""
Enhanced Content Indexer with Pre-Classification

This module pre-classifies content domains and intents during indexing using spaCy,
storing optimized metadata for fast retrieval during queries.
"""

import logging
import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from pathlib import Path

from .domain_classifier import DynamicDomainClassifier, DomainClassification
from .intent_modules.rule_based_classifier import RuleBasedIntentClassifier

logger = logging.getLogger(__name__)


@dataclass
class ContentItem:
    """Content item to be indexed"""

    id: str
    title: str
    content: str
    url: str
    author: Optional[str] = None
    publish_date: Optional[str] = None
    category: Optional[str] = None
    tags: Optional[List[str]] = None


@dataclass
class IndexedContent:
    """Indexed content with optimized metadata"""

    id: str
    title: str
    content: str
    url: str
    author: Optional[str] = None
    publish_date: Optional[str] = None
    category: Optional[str] = None
    tags: Optional[List[str]] = None

    # Pre-classified domain information
    domain: str = ""
    domain_score: int = 0  # 0-100
    domain_keywords: str = ""  # Comma-separated
    domain_entities: str = ""  # Comma-separated
    domain_reasoning: str = ""  # Compressed text
    domain_score_breakdown: str = ""  # Compact format

    # Pre-classified intent information
    intent_type: str = ""
    intent_score: int = 0  # 0-100
    intent_keywords: str = ""  # Comma-separated
    intent_patterns: str = ""  # Comma-separated
    intent_reasoning: str = ""  # Compressed text

    # Search and categorization
    search_keywords: str = ""  # Comma-separated
    semantic_tags: str = ""  # Comma-separated
    content_summary: str = ""  # Compressed
    categories: Dict[str, str] = None  # Primary + comma-separated secondary
    indexed_tags: str = ""  # Comma-separated

    # Performance metrics
    difficulty_level: str = ""
    estimated_read_time: int = 0  # Minutes

    # Timestamps
    indexed_at: str = ""
    last_updated: str = ""

    def __post_init__(self):
        """Initialize default values for complex types"""
        if self.categories is None:
            self.categories = {}


class EnhancedContentIndexer:
    """
    Enhanced content indexer that pre-classifies domains and intents during indexing.

    Uses spaCy for domain classification and enhanced intent classifier for intent classification.
    Stores optimized metadata for fast retrieval during queries.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the enhanced content indexer

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}

        # Initialize domain classifier (spaCy-based)
        self.domain_classifier = None
        try:
            model_name = self.config.get("domain_classifier_model", "en_core_web_sm")
            self.domain_classifier = DynamicDomainClassifier(model_name)
            logger.debug(f"Domain classifier initialized with model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize domain classifier: {e}")
            raise

        # Initialize intent classifier using centralized configuration
        try:
            from .config import get_intent_config

            intent_config = get_intent_config()
        except ImportError:
            # Fallback to basic configuration
            intent_config = None

        if intent_config:
            self.intent_classifier = RuleBasedIntentClassifier(intent_config.__dict__)
        else:
            # Create basic rule-based classifier without config
            self.intent_classifier = RuleBasedIntentClassifier()

        # Performance tracking
        self._total_indexed = 0
        self._total_time = 0.0

        logger.debug("Enhanced content indexer initialized successfully")

    def index_content(self, content_items: List[ContentItem]) -> List[IndexedContent]:
        """
        Index multiple content items with pre-classification

        Args:
            content_items: List of content items to index

        Returns:
            List of indexed content with optimized metadata
        """
        start_time = time.time()
        indexed_items = []

        logger.debug(f"Starting indexing of {len(content_items)} content items...")

        for i, item in enumerate(content_items, 1):
            try:
                logger.debug(
                    f"Indexing item {i}/{len(content_items)}: {item.title[:50]}..."
                )

                # Index single item
                indexed_item = self._index_single_content(item)
                indexed_items.append(indexed_item)

                logger.debug(
                    f"Indexed: {item.title[:50]} (Domain: {indexed_item.domain}, Intent: {indexed_item.intent_type})"
                )

            except Exception as e:
                logger.error(f"Failed to index item {i}: {e}")
                continue

        # Calculate performance metrics
        total_time = time.time() - start_time
        self._total_indexed += len(indexed_items)
        self._total_time += total_time

        avg_time = total_time / len(content_items) if content_items else 0

        logger.info(
            f"Indexing completed: {len(indexed_items)}/{len(content_items)} items in {total_time:.2f}s (avg: {avg_time:.2f}s)"
        )

        return indexed_items

    def _index_single_content(self, item: ContentItem) -> IndexedContent:
        """
        Index a single content item with pre-classification

        Args:
            item: Content item to index

        Returns:
            Indexed content with optimized metadata
        """
        # Step 1: Domain classification using spaCy
        domain_info = self._classify_domain(item.content)

        # Step 2: Intent classification
        intent_info = self._classify_intent(item.content, domain_info)

        # Step 3: Extract search and categorization info
        search_info = self._extract_search_info(item, domain_info, intent_info)

        # Step 4: Create optimized metadata
        indexed_content = IndexedContent(
            id=item.id,
            title=item.title,
            content=item.content,
            url=item.url,
            author=item.author,
            publish_date=item.publish_date,
            category=item.category,
            tags=",".join(item.tags) if item.tags else "",
            # Domain information (optimized)
            domain=domain_info["domain"],
            domain_score=int(domain_info["confidence"] * 100),
            domain_keywords=",".join(domain_info["keywords"][:10]),  # Top 10 keywords
            domain_entities=",".join(domain_info["entities"][:5]),  # Top 5 entities
            domain_reasoning=self._compress_text(domain_info["reasoning"]),
            domain_score_breakdown=self._compact_score_breakdown(
                domain_info.get("score_breakdown", {})
            ),
            # Intent information (optimized)
            intent_type=intent_info["intent_type"],
            intent_score=int(intent_info["confidence"] * 100),
            intent_keywords=",".join(intent_info["keywords"][:8]),  # Top 8 keywords
            intent_patterns=",".join(intent_info["patterns"][:5]),  # Top 5 patterns
            intent_reasoning=self._compress_text(intent_info["reasoning"]),
            # Search and categorization (optimized)
            search_keywords=",".join(search_info["search_keywords"]),
            semantic_tags=",".join(search_info["semantic_tags"]),
            content_summary=self._compress_text(search_info["content_summary"]),
            categories=search_info["categories"],
            indexed_tags=",".join(search_info["tags"]),
            # Performance metrics
            difficulty_level=search_info["difficulty_level"],
            estimated_read_time=search_info["estimated_read_time"],
            # Timestamps
            indexed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            last_updated=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

        return indexed_content

    def _classify_domain(self, content: str) -> Dict[str, Any]:
        """
        Classify the domain of content using spaCy

        Args:
            content: Content to classify

        Returns:
            Domain classification information
        """
        try:
            # Use spaCy-based domain classifier
            domain_result = self.domain_classifier.classify_domain(content)

            # Extract domain keywords and entities
            doc = self.domain_classifier.nlp(content)

            # Get top keywords (nouns and adjectives)
            keywords = []
            for token in doc:
                if (
                    token.pos_ in ["NOUN", "ADJ"]
                    and not token.is_stop
                    and len(token.text) > 3
                ):
                    keywords.append(token.text.lower())

            # Get top entities
            entities = [ent.text.lower() for ent in doc.ents[:5]]

            # Get score breakdown if available
            score_breakdown = {}
            if hasattr(domain_result, "domain_scores"):
                score_breakdown = domain_result.domain_scores

            return {
                "domain": domain_result.domain,
                "confidence": domain_result.confidence,
                "keywords": keywords[:10],  # Top 10 keywords
                "entities": entities,  # Top 5 entities
                "reasoning": domain_result.reasoning,
                "score_breakdown": score_breakdown,
            }

        except Exception as e:
            logger.warning(f"Domain classification failed: {e}")
            return {
                "domain": "GENERAL",
                "confidence": 0.5,
                "keywords": [],
                "entities": [],
                "reasoning": "Domain classification failed",
                "score_breakdown": {},
            }

    def _classify_intent(
        self, content: str, domain_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Classify the intent of content

        Args:
            content: Content to classify
            domain_info: Domain classification information

        Returns:
            Intent classification information
        """
        try:
            # Use enhanced intent classifier
            result = self.intent_classifier.classify_intent(content)

            # Extract intent keywords and patterns
            intent_keywords = self._extract_intent_keywords(content)
            intent_patterns = self._extract_intent_patterns(content)

            return {
                "intent_type": result.intent.value,
                "confidence": result.confidence,
                "keywords": intent_keywords,
                "patterns": intent_patterns,
                "reasoning": result.reasoning,
            }

        except Exception as e:
            logger.warning(f"Intent classification failed: {e}")
            return {
                "intent_type": "BLOG_QUERY",
                "confidence": 0.87,  # Default to BLOG_QUERY probability
                "keywords": [],
                "patterns": [],
                "reasoning": "Intent classification failed",
            }

    def _extract_intent_keywords(self, content: str) -> List[str]:
        """Extract keywords relevant to intent classification"""
        keywords = []
        content_lower = content.lower()

        # Intent-specific keywords
        intent_keywords = {
            "BLOG_QUERY": [
                "how",
                "what",
                "why",
                "when",
                "where",
                "tips",
                "advice",
                "guide",
            ],
            "PRODUCT_SEARCH": [
                "buy",
                "purchase",
                "shop",
                "find",
                "search",
                "product",
                "item",
            ],
            "BUDGET_QUERY": [
                "budget",
                "cost",
                "price",
                "expensive",
                "cheap",
                "affordable",
            ],
            "PRODUCT_DETAIL": [
                "specification",
                "detail",
                "feature",
                "material",
                "size",
            ],
            "WARRANTY_QUERY": ["warranty", "guarantee", "return", "refund", "damage"],
        }

        # Check for keywords in content
        for intent, words in intent_keywords.items():
            for word in words:
                if word in content_lower:
                    keywords.append(word)

        return keywords[:8]  # Top 8 keywords

    def _extract_intent_patterns(self, content: str) -> List[str]:
        """Extract patterns relevant to intent classification"""
        patterns = []
        content_lower = content.lower()

        # Pattern detection
        if "?" in content:
            patterns.append("question_mark")

        if any(
            word in content_lower for word in ["how", "what", "why", "when", "where"]
        ):
            patterns.append("question_word")

        if any(
            word in content_lower
            for word in ["show", "display", "list", "find", "search"]
        ):
            patterns.append("command_word")

        if any(word in content_lower for word in ["hello", "hi", "hey"]):
            patterns.append("greeting")

        if any(word in content_lower for word in ["help", "support", "assist"]):
            patterns.append("help_request")

        return patterns[:5]  # Top 5 patterns

    def _extract_search_info(
        self,
        item: ContentItem,
        domain_info: Dict[str, Any],
        intent_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Extract search and categorization information

        Args:
            item: Content item
            domain_info: Domain classification information
            intent_info: Intent classification information

        Returns:
            Search and categorization information
        """
        # Combine keywords from different sources
        all_keywords = []
        if domain_info.get("keywords"):
            all_keywords.extend(domain_info["keywords"])
        if intent_info.get("keywords"):
            all_keywords.extend(intent_info["keywords"])
        if item.tags:
            all_keywords.extend([tag.lower() for tag in item.tags])

        # Remove duplicates and limit
        search_keywords = list(set(all_keywords))[:10]

        # Generate semantic tags
        semantic_tags = self._generate_semantic_tags(item, domain_info, intent_info)

        # Generate content summary
        content_summary = self._generate_content_summary(item.title, search_keywords)

        # Determine difficulty level
        difficulty_level = self._determine_difficulty_level(item.content)

        # Estimate read time
        estimated_read_time = self._estimate_read_time(item.content)

        # Create categories
        categories = {
            "primary": item.category or "General",
            "secondary": ",".join(semantic_tags[:3]),  # Top 3 semantic tags
        }

        # Create tags list
        tags = []
        if item.tags:
            tags.extend(item.tags)
        tags.extend(search_keywords[:5])  # Add top 5 search keywords

        return {
            "search_keywords": search_keywords,
            "semantic_tags": semantic_tags,
            "content_summary": content_summary,
            "categories": categories,
            "tags": list(set(tags)),  # Remove duplicates
            "difficulty_level": difficulty_level,
            "estimated_read_time": estimated_read_time,
        }

    def _generate_semantic_tags(
        self,
        item: ContentItem,
        domain_info: Dict[str, Any],
        intent_info: Dict[str, Any],
    ) -> List[str]:
        """Generate semantic tags for content"""
        tags = []

        # Domain-based tags
        if domain_info.get("domain"):
            domain = domain_info["domain"]
            if domain == "DESIGN":
                tags.extend(["interior design", "home decor", "styling"])
            elif domain == "VASTU":
                tags.extend(["vastu shastra", "traditional", "principles"])
            elif domain == "TIPS":
                tags.extend(["advice", "guidance", "tips"])
            elif domain == "TRENDS":
                tags.extend(["trends", "modern", "contemporary"])
            elif domain == "MATERIALS":
                tags.extend(["materials", "construction", "durability"])

        # Intent-based tags
        if intent_info.get("intent_type"):
            intent = intent_info["intent_type"]
            if intent == "BLOG_QUERY":
                tags.extend(["knowledge", "information", "guide"])
            elif intent == "PRODUCT_SEARCH":
                tags.extend(["shopping", "products", "purchase"])
            elif intent == "BUDGET_QUERY":
                tags.extend(["pricing", "budget", "cost"])

        # Content-based tags
        if "furniture" in item.content.lower():
            tags.append("furniture")
        if "kitchen" in item.content.lower():
            tags.append("kitchen")
        if "bedroom" in item.content.lower():
            tags.append("bedroom")
        if "living room" in item.content.lower():
            tags.append("living room")

        return list(set(tags))[:8]  # Top 8 unique tags

    def _generate_content_summary(self, title: str, keywords: List[str]) -> str:
        """Generate a concise content summary"""
        # Use title and keywords to create summary
        summary_parts = [title]

        if keywords:
            summary_parts.append(f"Covers topics: {', '.join(keywords[:5])}")

        summary = ". ".join(summary_parts)

        # Limit length
        if len(summary) > 150:
            summary = summary[:147] + "..."

        return summary

    def _determine_difficulty_level(self, content: str) -> str:
        """Determine the difficulty level of content"""
        word_count = len(content.split())

        if word_count < 300:
            return "beginner"
        elif word_count < 800:
            return "intermediate"
        else:
            return "advanced"

    def _estimate_read_time(self, content: str) -> int:
        """Estimate reading time in minutes"""
        word_count = len(content.split())
        words_per_minute = 200  # Average reading speed
        read_time = max(1, round(word_count / words_per_minute))
        return read_time

    def _compress_text(self, text: str) -> str:
        """Compress text while preserving meaning"""
        if not text:
            return ""

        # Remove redundant words and phrases
        compressed = text

        # Common compressions
        compressions = {
            "Content focuses on": "",
            "Content is about": "",
            "This content": "",
            "The content": "",
            "User appears to be": "User",
            "User is": "User",
            "User wants to": "User wants",
            "User needs": "User needs",
        }

        for phrase, replacement in compressions.items():
            if compressed.startswith(phrase):
                compressed = compressed[len(phrase) :].strip()
                if replacement:
                    compressed = replacement + " " + compressed

        # Limit length
        if len(compressed) > 100:
            compressed = compressed[:97] + "..."

        return compressed

    def _compact_score_breakdown(self, score_breakdown: Dict[str, float]) -> str:
        """Convert score breakdown to compact format"""
        if not score_breakdown:
            return ""

        # Convert to compact format: "DOMAIN:SCORE,DOMAIN:SCORE"
        compact_parts = []
        for domain, score in score_breakdown.items():
            if score > 0.1:  # Only include significant scores
                compact_parts.append(f"{domain}:{int(score * 100)}")

        return ",".join(compact_parts)

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        avg_time = (
            self._total_time / self._total_indexed if self._total_indexed > 0 else 0.0
        )

        return {
            "total_indexed": self._total_indexed,
            "total_time": self._total_time,
            "avg_time_per_item": avg_time,
            "items_per_minute": (
                (self._total_indexed / (self._total_time / 60))
                if self._total_time > 0
                else 0.0
            ),
        }


def test_enhanced_indexer():
    """Test function for the enhanced content indexer"""

    # Test content items
    test_items = [
        ContentItem(
            id="blog_001",
            title="How to Choose the Right Furniture for Your Living Room",
            content="When selecting furniture for your living room, consider the room's size, layout, and your personal style. Start by measuring the space and creating a floor plan. Choose pieces that complement your existing decor and provide both comfort and functionality.",
            url="/blog/living-room-furniture-guide",
            author="Interior Design Expert",
            category="Furniture Guide",
            tags=["living room", "furniture", "design tips"],
        ),
        ContentItem(
            id="blog_002",
            title="Vastu Shastra Principles for Kitchen Design",
            content="According to Vastu Shastra, the kitchen should be located in the southeast direction. The cooking area should face east, and the stove should be positioned in the southeast corner. This ensures positive energy flow and prosperity.",
            url="/blog/vastu-kitchen-design",
            author="Vastu Expert",
            category="Vastu Guide",
            tags=["vastu", "kitchen", "design", "principles"],
        ),
    ]

    # Initialize indexer
    config = {"domain_classifier_model": "en_core_web_sm"}
    indexer = EnhancedContentIndexer(config)

    # Index content
    print("🚀 Testing Enhanced Content Indexer...")
    print("=" * 60)

    indexed_items = indexer.index_content(test_items)

    # Display results
    for item in indexed_items:
        print(f"\n📝 Indexed: {item.title}")
        print(f"   Domain: {item.domain} (Score: {item.domain_score})")
        print(f"   Intent: {item.intent_type} (Score: {item.intent_score})")
        print(f"   Keywords: {item.domain_keywords}")
        print(f"   Summary: {item.content_summary}")

    # Display performance stats
    print(f"\n📊 Performance Statistics:")
    stats = indexer.get_performance_stats()
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"   {key}: {value:.3f}")
        else:
            print(f"   {key}: {value}")


if __name__ == "__main__":
    test_enhanced_indexer()
