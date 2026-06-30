#!/usr/bin/env python3
"""
Enhanced Index Builder with LLM-Driven Section Processing

This script builds an enhanced FAISS index using:
- Section-aware embedding with LLM summaries
- Dual vector storage (section text + summary embeddings)
- LLM-based navigation/boilerplate detection
- No hardcoded rules - all learned behavior
"""

import os
import json
import time
import logging
import math
from glob import glob
from typing import List, Dict, Any
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load environment and config
from env_loader import load_environment_vars

load_environment_vars()

from config import get_openai_key, validate_openai_key
from rag.llm_section_processor import LLMSectionProcessor

# Verify API key
if not validate_openai_key():
    logger.error("OpenAI API key validation failed")
    exit(1)

OPENAI_API_KEY = get_openai_key()
logger.info("OpenAI API key loaded successfully")

# Paths
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
BLOGS_DIR = os.path.join(DATA_DIR, "cleaned_blogs")
ENHANCED_INDEX_DIR = os.path.join(
    os.path.dirname(__file__), "data_source", "faiss_enhanced"
)
os.makedirs(ENHANCED_INDEX_DIR, exist_ok=True)

# Configuration
BATCH_SIZE = 80  # Optimal for API efficiency
TEST_MODE_MAX_FILES = 50  # For initial testing


class DualVectorStore:
    """
    Vector store that maintains both section text and summary embeddings.
    """

    def __init__(self, embeddings: OpenAIEmbeddings):
        self.embeddings = embeddings
        self.section_vectorstore = None
        self.summary_vectorstore = None

    def build_from_documents(self, documents: List[Document]) -> None:
        """
        Build dual vector stores from processed section documents.

        Args:
            documents: List of section documents with dual content
        """
        logger.info(
            f"Building dual vector stores from {len(documents)} section documents"
        )

        # Separate documents for section text vs summary embeddings
        section_docs = []
        summary_docs = []

        for doc in documents:
            # Section text embedding (full content)
            section_doc = Document(
                page_content=doc.page_content,  # Full embedding text
                metadata=doc.metadata.copy(),
            )
            section_docs.append(section_doc)

            # Summary embedding (just the summary for facet alignment)
            summary_text = doc.metadata.get("summary_text", "")
            if summary_text:
                summary_doc = Document(
                    page_content=summary_text, metadata=doc.metadata.copy()
                )
                summary_docs.append(summary_doc)

        # Build section vectorstore (main retrieval)
        if section_docs:
            logger.info("Building section text vectorstore...")
            self.section_vectorstore = self._build_vectorstore_in_batches(
                section_docs, "section"
            )

        # Build summary vectorstore (facet alignment)
        if summary_docs:
            logger.info("Building summary vectorstore...")
            self.summary_vectorstore = self._build_vectorstore_in_batches(
                summary_docs, "summary"
            )

        logger.info("Dual vector stores built successfully")

    def _build_vectorstore_in_batches(
        self, documents: List[Document], store_type: str
    ) -> FAISS:
        """Build vectorstore in optimal batches."""
        logger.info(
            f"Building {store_type} vectorstore with {len(documents)} documents"
        )

        # Start with first batch
        first_batch = documents[:BATCH_SIZE]
        vectorstore = FAISS.from_documents(first_batch, self.embeddings)
        logger.info(f"First batch ({len(first_batch)} docs) processed for {store_type}")

        # Process remaining batches
        batch_num = 2
        i = BATCH_SIZE

        while i < len(documents):
            batch = documents[i : i + BATCH_SIZE]
            logger.info(
                f"Processing batch {batch_num}: {len(batch)} documents for {store_type}"
            )

            try:
                vectorstore.add_documents(batch)
                logger.info(f"Batch {batch_num} added successfully")
                time.sleep(0.5)  # Rate limiting

            except Exception as e:
                logger.warning(f"Error processing batch {batch_num}: {e}")

            batch_num += 1
            i += BATCH_SIZE

        return vectorstore

    def save(self, base_dir: str) -> None:
        """Save both vector stores."""
        if self.section_vectorstore:
            section_dir = os.path.join(base_dir, "section")
            os.makedirs(section_dir, exist_ok=True)
            self.section_vectorstore.save_local(section_dir)
            logger.info(f"Section vectorstore saved to {section_dir}")

        if self.summary_vectorstore:
            summary_dir = os.path.join(base_dir, "summary")
            os.makedirs(summary_dir, exist_ok=True)
            self.summary_vectorstore.save_local(summary_dir)
            logger.info(f"Summary vectorstore saved to {summary_dir}")

    @classmethod
    def load(cls, base_dir: str, embeddings: OpenAIEmbeddings) -> "DualVectorStore":
        """Load dual vector stores from disk."""
        instance = cls(embeddings)

        # Load section vectorstore
        section_dir = os.path.join(base_dir, "section")
        if os.path.exists(os.path.join(section_dir, "index.faiss")):
            instance.section_vectorstore = FAISS.load_local(
                section_dir, embeddings, allow_dangerous_deserialization=True
            )
            logger.info(f"Section vectorstore loaded from {section_dir}")

        # Load summary vectorstore
        summary_dir = os.path.join(base_dir, "summary")
        if os.path.exists(os.path.join(summary_dir, "index.faiss")):
            instance.summary_vectorstore = FAISS.load_local(
                summary_dir, embeddings, allow_dangerous_deserialization=True
            )
            logger.info(f"Summary vectorstore loaded from {summary_dir}")

        return instance


def build_enhanced_blog_index(max_files: int = None):
    """
    Build enhanced blog index with LLM-processed sections.

    Args:
        max_files: Optional limit for testing (None for full processing)
    """
    logger.info(f"Building Enhanced Blog Index (max_files: {max_files})")

    # Clean existing enhanced index
    for file in [
        "section/index.faiss",
        "section/index.pkl",
        "summary/index.faiss",
        "summary/index.pkl",
    ]:
        file_path = os.path.join(ENHANCED_INDEX_DIR, file)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                logger.info(f"Removed existing {file}")
            except Exception as e:
                logger.warning(f"Could not remove {file}: {e}")

    # Get blog files
    blog_files = glob(os.path.join(BLOGS_DIR, "*.md"))
    if not blog_files:
        logger.error(f"No blog files found in {BLOGS_DIR}")
        return

    if max_files:
        blog_files = blog_files[:max_files]
        logger.info(f"Processing {len(blog_files)} blog files (limited for testing)")
    else:
        logger.info(f"Processing all {len(blog_files)} blog files")

    # Process blogs with LLM section analysis
    logger.info("Starting LLM-based section processing...")
    processor = LLMSectionProcessor(OPENAI_API_KEY)

    all_section_documents = processor.process_blog_batch(blog_files, max_files)

    if not all_section_documents:
        logger.error("No section documents created")
        return

    logger.info(
        f"Created {len(all_section_documents)} section documents from {len(blog_files)} blogs"
    )

    # Analyze section distribution
    content_stats = analyze_section_distribution(all_section_documents)
    logger.info(f"Section distribution: {content_stats}")

    # Initialize embeddings
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

    # Build dual vector stores
    logger.info("Building dual vector stores...")
    dual_store = DualVectorStore(embeddings)
    dual_store.build_from_documents(all_section_documents)

    # Save vector stores
    dual_store.save(ENHANCED_INDEX_DIR)

    # Save metadata
    save_enhanced_metadata(all_section_documents, content_stats, len(blog_files))

    logger.info(f"Enhanced index build complete!")
    logger.info(f"Total sections: {len(all_section_documents)}")
    logger.info(f"Index saved to: {ENHANCED_INDEX_DIR}")


def analyze_section_distribution(documents: List[Document]) -> Dict[str, Any]:
    """Analyze the distribution of facets across processed sections."""
    stats = {
        "total_sections": len(documents),
        "audience_distribution": {},
        "room_distribution": {},
        "topic_distribution": {},
        "purpose_distribution": {},
        "navigation_count": 0,
        "content_count": 0,
    }

    for doc in documents:
        metadata = doc.metadata

        # Count distributions
        audience = metadata.get("audience", "unknown")
        room = metadata.get("room", "unknown")
        topic = metadata.get("topic", "unknown")
        purpose = metadata.get("purpose", "unknown")
        is_nav = metadata.get("is_navigation_or_boilerplate", False)

        stats["audience_distribution"][audience] = (
            stats["audience_distribution"].get(audience, 0) + 1
        )
        stats["room_distribution"][room] = stats["room_distribution"].get(room, 0) + 1
        stats["topic_distribution"][topic] = (
            stats["topic_distribution"].get(topic, 0) + 1
        )
        stats["purpose_distribution"][purpose] = (
            stats["purpose_distribution"].get(purpose, 0) + 1
        )

        if is_nav:
            stats["navigation_count"] += 1
        else:
            stats["content_count"] += 1

    return stats


def save_enhanced_metadata(
    documents: List[Document], content_stats: Dict[str, Any], blog_count: int
):
    """Save enhanced index metadata."""
    metadata = {
        "index_type": "enhanced_llm_sections",
        "description": "Enhanced index with LLM-processed sections and dual embeddings",
        "total_blogs_processed": blog_count,
        "total_sections": len(documents),
        "content_distribution": content_stats,
        "features": [
            "LLM section summaries",
            "Dual vector storage (text + summary)",
            "Facet extraction (audience/room/topic/purpose)",
            "Navigation detection",
            "No hardcoded rules",
        ],
        "build_timestamp": time.time(),
    }

    metadata_file = os.path.join(ENHANCED_INDEX_DIR, "enhanced_metadata.json")
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"Enhanced metadata saved to {metadata_file}")


if __name__ == "__main__":
    import sys

    # Check for test mode
    test_mode = "--test" in sys.argv or os.getenv("TEST_MODE", "").lower() == "true"

    if test_mode:
        logger.info("Running in TEST MODE - processing limited files")
        max_files = TEST_MODE_MAX_FILES
    else:
        logger.info("Running in FULL MODE - processing all files")
        max_files = None

    try:
        build_enhanced_blog_index(max_files)
        logger.info("✅ Enhanced index build completed successfully!")

    except Exception as e:
        logger.error(f"❌ Enhanced index build failed: {e}")
        raise
