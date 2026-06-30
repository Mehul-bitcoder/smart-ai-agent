"""
Zero-LLM Retrieval Enhancement

This module implements retrieval improvements with ZERO additional API calls:
- Better content chunking by sections
- Deterministic facet extraction from keywords
- Smart scoring boosts based on query-content alignment
- Navigation content detection via simple rules
"""

import os
import re
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from langchain.docstore.document import Document

logger = logging.getLogger(__name__)


@dataclass
class ContentFacets:
    """Deterministically extracted facets from content."""

    audience: str  # e.g., "teenagers", "kids", "adults", "families"
    room: str  # e.g., "bedroom", "living room", "kitchen"
    topic: str  # e.g., "decor", "organization", "design"
    purpose: str  # e.g., "ideas", "tips", "guide"
    confidence: float  # 0-1 confidence in extraction


class DeterministicFacetExtractor:
    """Extract facets using keyword matching and patterns."""

    def __init__(self):
        """Initialize with predefined facet vocabularies."""
        # Load existing catalog lexicon
        self.catalog_lexicon = self._load_catalog_lexicon()

        # Define facet keywords
        self.audience_keywords = {
            "teenagers": ["teen", "teenage", "adolescent", "young adult"],
            "kids": ["kid", "child", "children", "toddler", "baby"],
            "adults": ["adult", "master", "parent", "grown-up"],
            "families": ["family", "household", "home"],
        }

        self.room_keywords = {
            "bedroom": [
                "bedroom",
                "bed room",
                "sleeping",
                "master bedroom",
                "guest bedroom",
            ],
            "living room": ["living room", "lounge", "family room", "sitting room"],
            "kitchen": ["kitchen", "cooking", "dining", "pantry"],
            "bathroom": ["bathroom", "bath", "shower", "washroom"],
            "study": ["study", "office", "workspace", "desk", "work"],
            "kids room": ["nursery", "playroom", "kids room", "children room"],
        }

        self.topic_keywords = {
            "decor": ["decor", "decoration", "decorating", "style", "styling"],
            "design": ["design", "interior", "layout", "planning"],
            "organization": ["organization", "storage", "organize", "tidy"],
            "ideas": ["ideas", "inspiration", "theme", "concept"],
            "tips": ["tips", "advice", "guide", "how to", "tutorial"],
        }

        # Navigation/boilerplate patterns
        self.navigation_patterns = [
            r"navigation",
            r"menu",
            r"search",
            r"subscribe",
            r"newsletter",
            r"cookie",
            r"privacy",
            r"terms",
            r"contact us",
            r"about us",
            r"follow us",
            r"social media",
            r"share this",
            r"related posts",
            r"home\s*>\s*blog",
            r"breadcrumb",
            r"pagination",
        ]

    def _load_catalog_lexicon(self) -> Dict[str, Any]:
        """Load existing catalog lexicon if available."""
        try:
            lexicon_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "data_source",
                "catalog_lexicon.json",
            )
            if os.path.exists(lexicon_path):
                with open(lexicon_path, "r") as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load catalog lexicon: {e}")
        return {}

    def extract_content_facets(self, content: str, title: str = "") -> ContentFacets:
        """
        Extract facets from content using deterministic keyword matching.

        Args:
            content: Blog content text
            title: Blog title

        Returns:
            ContentFacets with extracted information
        """
        # Combine title and content for analysis
        full_text = f"{title} {content}".lower()

        # Extract audience
        audience = "general"
        audience_confidence = 0.0
        for aud_type, keywords in self.audience_keywords.items():
            for keyword in keywords:
                if keyword in full_text:
                    audience = aud_type
                    audience_confidence = max(audience_confidence, 0.8)
                    break
            if audience != "general":
                break

        # Extract room
        room = "general"
        room_confidence = 0.0
        for room_type, keywords in self.room_keywords.items():
            for keyword in keywords:
                if keyword in full_text:
                    room = room_type
                    room_confidence = max(room_confidence, 0.9)
                    break
            if room != "general":
                break

        # Extract topic/purpose
        topic = "design"
        purpose = "ideas"
        topic_confidence = 0.0

        for topic_type, keywords in self.topic_keywords.items():
            for keyword in keywords:
                if keyword in full_text:
                    if topic_type in ["decor", "design", "organization"]:
                        topic = topic_type
                    else:
                        purpose = topic_type
                    topic_confidence = max(topic_confidence, 0.7)

        # Overall confidence
        overall_confidence = (
            audience_confidence + room_confidence + topic_confidence
        ) / 3

        return ContentFacets(
            audience=audience,
            room=room,
            topic=topic,
            purpose=purpose,
            confidence=overall_confidence,
        )

    def is_navigation_content(self, content: str) -> bool:
        """Detect navigation/boilerplate content using simple patterns."""
        content_lower = content.lower()

        # Check against navigation patterns
        for pattern in self.navigation_patterns:
            if re.search(pattern, content_lower):
                return True

        # Check for very short content (likely navigation)
        if len(content.strip()) < 50:
            return True

        # Check for repetitive content (breadcrumbs, etc)
        words = content_lower.split()
        if len(words) < 10:
            return True

        return False


class ZeroLLMSectionProcessor:
    """Process blog sections without additional LLM calls."""

    def __init__(self):
        """Initialize section processor."""
        self.facet_extractor = DeterministicFacetExtractor()

    def split_blog_by_headers(self, content: str, title: str) -> List[Dict[str, Any]]:
        """
        Split blog content by H2/H3 headers.

        Args:
            content: Full blog content
            title: Blog title

        Returns:
            List of section dictionaries with title, content, and metadata
        """
        sections = []

        # Split by H2 and H3 headers
        header_pattern = r"^(#{2,3})\s+(.+?)$"

        current_section = {"level": 1, "title": title, "content": "", "start_index": 0}

        lines = content.split("\n")

        for i, line in enumerate(lines):
            header_match = re.match(header_pattern, line.strip())

            if header_match:
                # Save current section if it has content
                if current_section["content"].strip():
                    sections.append(current_section)

                # Start new section
                level = len(header_match.group(1))
                section_title = header_match.group(2).strip()

                current_section = {
                    "level": level,
                    "title": section_title,
                    "content": "",
                    "start_index": i,
                }
            else:
                # Add line to current section
                current_section["content"] += line + "\n"

        # Add final section
        if current_section["content"].strip():
            sections.append(current_section)

        # If no sections found, treat whole content as one section
        if not sections:
            sections = [
                {"level": 1, "title": title, "content": content, "start_index": 0}
            ]

        return sections

    def process_blog_sections(
        self, blog_file: str, content: str, title: str
    ) -> List[Document]:
        """
        Process blog into enhanced sections with facet metadata.

        Args:
            blog_file: Path to blog file
            content: Cleaned blog content
            title: Blog title

        Returns:
            List of Document objects for each section
        """
        # Split into sections
        sections = self.split_blog_by_headers(content, title)

        documents = []
        filename = os.path.basename(blog_file)

        for i, section in enumerate(sections):
            section_title = section["title"]
            section_content = section["content"].strip()

            # Skip very short sections
            if len(section_content) < 100:
                continue

            # Extract facets for this section
            facets = self.facet_extractor.extract_content_facets(
                section_content, section_title
            )

            # Check if navigation content
            is_navigation = self.facet_extractor.is_navigation_content(section_content)

            # Create enhanced content with title prefix
            if section_title != title:  # Don't duplicate main title
                enhanced_content = f"{title} - {section_title}\n\n{section_content}"
            else:
                enhanced_content = f"{title}\n\n{section_content}"

            # Create document with rich metadata
            doc = Document(
                page_content=enhanced_content,
                metadata={
                    "content_type": "blog_section",
                    "filename": filename,
                    "title": title,
                    "section_title": section_title,
                    "section_index": i,
                    "section_level": section["level"],
                    "file_path": blog_file,
                    "priority": 2,
                    "source": "beautifulhomes_asianpaints_com",
                    "url": f"/blog/{filename}#section-{i}",
                    # Facet metadata (deterministic)
                    "audience": facets.audience,
                    "room": facets.room,
                    "topic": facets.topic,
                    "purpose": facets.purpose,
                    "facet_confidence": facets.confidence,
                    # Navigation detection
                    "is_navigation_or_boilerplate": is_navigation,
                    # For facet alignment scoring
                    "summary_text": f"audience: {facets.audience}, room: {facets.room}, topic: {facets.topic}, purpose: {facets.purpose}",
                },
            )

            documents.append(doc)

        return documents


class ZeroLLMQueryEnhancer:
    """Enhance query processing without additional LLM calls."""

    def __init__(self):
        """Initialize query enhancer."""
        self.facet_extractor = DeterministicFacetExtractor()

    def extract_query_facets(self, query: str) -> ContentFacets:
        """Extract facets from query using keyword matching."""
        return self.facet_extractor.extract_content_facets(query, "")

    def compute_facet_alignment_score(
        self, query_facets: ContentFacets, doc_facets: ContentFacets
    ) -> float:
        """
        Compute alignment score between query and document facets.

        Args:
            query_facets: Facets extracted from query
            doc_facets: Facets from document metadata

        Returns:
            Alignment score 0-1
        """
        score = 0.0

        # Audience alignment (30% weight)
        if query_facets.audience == doc_facets.audience:
            score += 0.3
        elif query_facets.audience == "general" or doc_facets.audience == "general":
            score += 0.1  # Partial match for general content

        # Room alignment (40% weight)
        if query_facets.room == doc_facets.room:
            score += 0.4
        elif query_facets.room == "general" or doc_facets.room == "general":
            score += 0.1

        # Topic alignment (20% weight)
        if query_facets.topic == doc_facets.topic:
            score += 0.2

        # Purpose alignment (10% weight)
        if query_facets.purpose == doc_facets.purpose:
            score += 0.1

        return min(1.0, score)


class ZeroLLMRetriever:
    """
    Enhanced retriever with zero additional LLM calls.

    Fixes core issues using:
    - Title inclusion in embeddings (already fixed)
    - Section-aware chunking
    - Deterministic facet extraction
    - Smart re-ranking
    """

    def __init__(self, vectorstore, navigation_penalty: float = 0.7):
        """Initialize zero-LLM retriever."""
        self.vectorstore = vectorstore
        self.navigation_penalty = navigation_penalty
        self.query_enhancer = ZeroLLMQueryEnhancer()

        logger.info("Zero-LLM retriever initialized")

    def retrieve_enhanced(self, query: str, k: int = 8) -> List[Tuple[Document, float]]:
        """
        Enhanced retrieval with deterministic facet boosting.

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of (document, score) tuples
        """
        # Step 1: Get base similarity results (larger pool)
        candidate_k = max(50, k * 6)

        try:
            # Get similarity search with scores
            if hasattr(self.vectorstore, "similarity_search_with_score"):
                base_results = self.vectorstore.similarity_search_with_score(
                    query, k=candidate_k
                )
            else:
                docs = self.vectorstore.similarity_search(query, k=candidate_k)
                base_results = [
                    (doc, 1.0 - (i / len(docs))) for i, doc in enumerate(docs)
                ]
        except Exception as e:
            logger.error(f"Base retrieval failed: {e}")
            return []

        # Step 2: Extract query facets
        query_facets = self.query_enhancer.extract_query_facets(query)
        logger.info(
            f"Query facets: audience={query_facets.audience}, room={query_facets.room}, topic={query_facets.topic}"
        )

        # Step 3: Re-rank with facet alignment + penalties
        enhanced_results = []

        for doc, base_score in base_results:
            # Get document facets from metadata
            metadata = doc.metadata
            doc_facets = ContentFacets(
                audience=metadata.get("audience", "general"),
                room=metadata.get("room", "general"),
                topic=metadata.get("topic", "design"),
                purpose=metadata.get("purpose", "ideas"),
                confidence=metadata.get("facet_confidence", 0.5),
            )

            # Compute facet alignment
            facet_score = self.query_enhancer.compute_facet_alignment_score(
                query_facets, doc_facets
            )

            # Apply lexical boost for exact keyword matches
            lexical_boost = self._compute_lexical_boost(query, doc.page_content)

            # Combine scores: 60% base similarity + 30% facet + 10% lexical
            combined_score = (
                (0.6 * base_score) + (0.3 * facet_score) + (0.1 * lexical_boost)
            )

            # Apply navigation penalty
            if metadata.get("is_navigation_or_boilerplate", False):
                combined_score *= self.navigation_penalty

            enhanced_results.append((doc, combined_score))

        # Sort by enhanced score and return top k
        enhanced_results.sort(key=lambda x: x[1], reverse=True)
        return enhanced_results[:k]

    def _compute_lexical_boost(self, query: str, content: str) -> float:
        """Compute lexical boost based on exact keyword matches."""
        query_words = set(query.lower().split())
        content_words = set(content.lower().split())

        # Compute overlap ratio
        overlap = len(query_words.intersection(content_words))
        overlap_ratio = overlap / len(query_words) if query_words else 0.0

        return min(1.0, overlap_ratio)


class ZeroLLMReranker:
    """Re-rank Documents using deterministic facets computed on-the-fly."""

    def __init__(self, navigation_penalty: float = 0.7):
        self.facet_extractor = DeterministicFacetExtractor()
        self.navigation_penalty = navigation_penalty
        self.query_enhancer = ZeroLLMQueryEnhancer()

    def rerank(
        self,
        query: str,
        docs: List[Document],
        base_scores: Optional[Dict[int, float]] = None,
        top_k: int = 10,
    ) -> List[Tuple[Document, float]]:
        """
        Re-rank provided docs using facet alignment, lexical overlap, and navigation penalty.
        - base_scores: optional mapping from doc index to base similarity score
        - If base_scores is None, uses a decaying rank-based base score.
        """
        if not docs:
            return []

        # Extract query facets once
        query_facets = self.query_enhancer.extract_query_facets(query)

        results: List[Tuple[Document, float]] = []
        total_docs = len(docs)

        for idx, doc in enumerate(docs):
            title = str(doc.metadata.get("title", ""))
            content = doc.page_content or ""

            # Compute doc facets from title+content (no metadata required)
            doc_facets = self.facet_extractor.extract_content_facets(content, title)

            # Compute facet alignment
            facet_score = self.query_enhancer.compute_facet_alignment_score(
                query_facets, doc_facets
            )

            # Lexical overlap boost
            lexical_boost = self._compute_lexical_boost(query, f"{title} {content}")

            # Base score from similarity (if provided) else rank-based
            if base_scores and idx in base_scores:
                base_score = float(base_scores[idx])
            else:
                base_score = 1.0 - (idx / max(1, total_docs - 1))

            # Combine scores
            combined = (
                (0.55 * base_score) + (0.35 * facet_score) + (0.10 * lexical_boost)
            )

            # Apply navigation penalty if needed (heuristic)
            if self.facet_extractor.is_navigation_content(content):
                combined *= self.navigation_penalty

            results.append((doc, combined))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def _compute_lexical_boost(self, query: str, text: str) -> float:
        q = set(query.lower().split())
        t = set(text.lower().split())
        if not q:
            return 0.0
        overlap = len(q.intersection(t)) / len(q)
        return min(1.0, overlap)


# Utility functions for integration
def create_zero_llm_retriever(vectorstore) -> ZeroLLMRetriever:
    """Factory function to create zero-LLM retriever."""
    return ZeroLLMRetriever(vectorstore)


def process_blog_with_sections(
    blog_file: str, content: str, title: str
) -> List[Document]:
    """
    Process a blog into sections using zero-LLM approach.

    Args:
        blog_file: Path to blog file
        content: Cleaned blog content
        title: Blog title

    Returns:
        List of Document objects for each section
    """
    processor = ZeroLLMSectionProcessor()
    return processor.process_blog_sections(blog_file, content, title)
