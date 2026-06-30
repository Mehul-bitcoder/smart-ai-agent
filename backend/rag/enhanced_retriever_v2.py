"""
Enhanced Retriever v2 - Integration Wrapper

This module provides a wrapper that integrates the new LLM-driven retrieval
approach with the existing system, maintaining backward compatibility.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from langchain.docstore.document import Document
from langchain_openai import OpenAIEmbeddings

from .enhanced_retrieval_v2 import EnhancedRetrieverV2, RetrievalResult

logger = logging.getLogger(__name__)


class EnhancedRetrieverWrapper:
    """
    Wrapper that provides enhanced retrieval while maintaining compatibility
    with existing ExcelRetriever interface.
    """

    def __init__(self, openai_api_key: str = None):
        """Initialize enhanced retriever wrapper."""
        if not openai_api_key:
            openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError("OpenAI API key is required")

        self.openai_api_key = openai_api_key

        # Enhanced index directory
        self.enhanced_index_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data_source", "faiss_enhanced"
        )

        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=openai_api_key,
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        )

        # Load dual vector stores
        self.dual_store = self._load_dual_vectorstore()

        # Initialize enhanced retriever
        if self.dual_store and self.dual_store.section_vectorstore:
            self.enhanced_retriever = EnhancedRetrieverV2(
                self.dual_store.section_vectorstore, openai_api_key
            )
        else:
            self.enhanced_retriever = None
            logger.warning(
                "Enhanced retriever not available - dual vectorstore not found"
            )

    def _load_dual_vectorstore(self):
        """Load the dual vector store from disk."""
        try:
            # Import DualVectorStore from the build script
            import sys

            sys.path.append(os.path.dirname(os.path.dirname(__file__)))
            from build_enhanced_index import DualVectorStore

            return DualVectorStore.load(self.enhanced_index_dir, self.embeddings)

        except Exception as e:
            logger.warning(f"Could not load dual vectorstore: {e}")
            return None

    def is_available(self) -> bool:
        """Check if enhanced retrieval is available."""
        return self.enhanced_retriever is not None

    def search_knowledge_enhanced(
        self, query: str, k: int = 8, return_scores: bool = False
    ) -> List[Document] | RetrievalResult:
        """
        Enhanced knowledge search using LLM-driven approach.

        Args:
            query: Search query
            k: Number of results to return
            return_scores: Whether to return full RetrievalResult with scores

        Returns:
            List of documents or RetrievalResult with scoring breakdown
        """
        if not self.enhanced_retriever:
            raise RuntimeError("Enhanced retriever not available")

        result = self.enhanced_retriever.retrieve(query, k)

        if return_scores:
            return result
        else:
            return result.documents

    def search_with_quality_gate(self, query: str, k: int = 8) -> Dict[str, Any]:
        """
        Search with quality gate and refinement suggestions.

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            Dictionary with results, quality info, and potential suggestions
        """
        if not self.enhanced_retriever:
            raise RuntimeError("Enhanced retriever not available")

        result = self.enhanced_retriever.retrieve(query, k)

        response = {
            "documents": result.documents,
            "quality_gate_passed": result.quality_gate_passed,
            "top_score": result.top_score,
            "threshold": result.scores.get("quality_threshold", 0.15),
            "suggestion": None,
        }

        # Add refinement suggestion if quality gate failed
        if not result.quality_gate_passed:
            suggestion = self.enhanced_retriever.suggest_query_refinement(query, result)
            response["suggestion"] = suggestion

        return response

    def get_facet_distribution(self, query: str, k: int = 20) -> Dict[str, Any]:
        """
        Get facet distribution for a query to understand result diversity.

        Args:
            query: Search query
            k: Number of results to analyze

        Returns:
            Facet distribution statistics
        """
        if not self.enhanced_retriever:
            raise RuntimeError("Enhanced retriever not available")

        result = self.enhanced_retriever.retrieve(query, k)
        distribution = self.enhanced_retriever.get_facet_distribution(result.documents)

        return {
            "query": query,
            "total_results": len(result.documents),
            "distribution": distribution,
            "quality_score": result.top_score,
        }

    def search_with_fallback(
        self, query: str, k: int = 8, fallback_retriever=None
    ) -> List[Document]:
        """
        Search with fallback to existing retriever if enhanced is unavailable.

        Args:
            query: Search query
            k: Number of results to return
            fallback_retriever: Fallback retriever to use

        Returns:
            List of documents
        """
        try:
            if self.is_available():
                return self.search_knowledge_enhanced(query, k)
            elif fallback_retriever:
                logger.info("Using fallback retriever")
                return fallback_retriever.search_knowledge(query, k)
            else:
                logger.warning("No retriever available")
                return []

        except Exception as e:
            logger.error(f"Enhanced search failed: {e}")
            if fallback_retriever:
                logger.info("Falling back to existing retriever")
                return fallback_retriever.search_knowledge(query, k)
            return []

    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the enhanced index."""
        stats = {
            "enhanced_available": self.is_available(),
            "index_directory": self.enhanced_index_dir,
        }

        if self.dual_store:
            if self.dual_store.section_vectorstore:
                stats["section_documents"] = (
                    self.dual_store.section_vectorstore.index.ntotal
                )
            if self.dual_store.summary_vectorstore:
                stats["summary_documents"] = (
                    self.dual_store.summary_vectorstore.index.ntotal
                )

        # Load metadata if available
        metadata_file = os.path.join(self.enhanced_index_dir, "enhanced_metadata.json")
        if os.path.exists(metadata_file):
            try:
                with open(metadata_file, "r") as f:
                    metadata = json.load(f)
                stats.update(metadata)
            except Exception as e:
                logger.warning(f"Could not load metadata: {e}")

        return stats


# Factory function for easy integration
def create_enhanced_retriever_wrapper(
    openai_api_key: str = None,
) -> EnhancedRetrieverWrapper:
    """
    Factory function to create enhanced retriever wrapper.

    Args:
        openai_api_key: OpenAI API key

    Returns:
        Configured EnhancedRetrieverWrapper instance
    """
    return EnhancedRetrieverWrapper(openai_api_key)
