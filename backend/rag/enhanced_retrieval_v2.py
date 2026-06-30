"""
Enhanced Retrieval System v2 - LLM-Driven Approach

This module implements the new retrieval approach with:
- Section-aware embedding with LLM summaries 
- Learned, query-driven routing with soft scoring
- Generic hub/noise handling via LLM
- Quality gates with learned thresholds
"""

import os
import json
import math
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from langchain.docstore.document import Document
from langchain_openai import OpenAIEmbeddings

from .llm_query_analyzer import LLMQueryAnalyzer, QueryFacets
from .rank_fusion import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Result from enhanced retrieval with scoring breakdown."""
    documents: List[Document]
    scores: Dict[str, Any]  # Breakdown of scores for analysis
    quality_gate_passed: bool
    top_score: float
    

class EnhancedRetrieverV2:
    """
    Enhanced retrieval system using LLM-driven approach without hardcoded rules.
    """
    
    def __init__(
        self, 
        vectorstore,
        openai_api_key: str = None,
        quality_threshold: float = 0.15,  # Global tau threshold
        navigation_penalty: float = 0.85   # Soft penalty for navigation content
    ):
        """Initialize enhanced retriever."""
        if not openai_api_key:
            openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError("OpenAI API key is required")
            
        self.vectorstore = vectorstore
        self.openai_api_key = openai_api_key
        self.quality_threshold = quality_threshold
        self.navigation_penalty = navigation_penalty
        
        # Initialize LLM components
        self.query_analyzer = LLMQueryAnalyzer(openai_api_key)
        
        # Initialize embeddings for facet alignment computation
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=openai_api_key,
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        )
        
        # BM25 component (optional)
        self._bm25 = None
        self._initialize_bm25()
        
        logger.info("Enhanced Retriever v2 initialized with LLM-driven approach")

    def _initialize_bm25(self):
        """Initialize BM25 retriever for lexical scoring."""
        try:
            from .bm25_retriever import InMemoryBM25Retriever
            
            # Sample documents for BM25 corpus building
            sample_docs = self.vectorstore.similarity_search("", k=1000)
            if sample_docs:
                corpus_texts = [doc.page_content for doc in sample_docs if doc.page_content]
                if corpus_texts:
                    self._bm25 = InMemoryBM25Retriever(corpus_texts)
                    logger.info(f"BM25 initialized with {len(corpus_texts)} documents")
            
        except Exception as e:
            logger.warning(f"BM25 initialization failed: {e}")
            self._bm25 = None

    def _compute_dense_scores(self, query: str, k: int = 100) -> List[Tuple[Document, float]]:
        """Get dense retrieval scores."""
        try:
            # Use similarity_search_with_score for explicit scores
            if hasattr(self.vectorstore, 'similarity_search_with_score'):
                results = self.vectorstore.similarity_search_with_score(query, k=k)
                return [(doc, float(score)) for doc, score in results]
            else:
                # Fallback to regular search
                docs = self.vectorstore.similarity_search(query, k=k)
                # Assign decreasing scores
                return [(doc, 1.0 - (i / max(1, len(docs)))) for i, doc in enumerate(docs)]
                
        except Exception as e:
            logger.error(f"Dense scoring failed: {e}")
            return []

    def _compute_lexical_scores(self, query: str, candidate_docs: List[Document]) -> Dict[Document, float]:
        """Compute lexical/BM25 scores for candidate documents."""
        lexical_scores = {}
        
        if self._bm25 is None:
            # Fallback: simple token overlap scoring
            query_tokens = set(query.lower().split())
            for doc in candidate_docs:
                content_tokens = set(doc.page_content.lower().split())
                overlap = len(query_tokens.intersection(content_tokens))
                lexical_scores[doc] = overlap / max(1, len(content_tokens))
        else:
            # Use BM25 scoring
            try:
                for doc in candidate_docs:
                    # Find document in BM25 corpus and get score
                    content = doc.page_content
                    doc_index = -1
                    
                    # Find closest match in BM25 corpus
                    for i, corpus_text in enumerate(self._bm25._corpus_texts):
                        if content[:200] in corpus_text or corpus_text[:200] in content:
                            doc_index = i
                            break
                    
                    if doc_index >= 0:
                        # Get BM25 score for this document
                        scores = self._bm25.top_n_indices(query, k=len(self._bm25._corpus_texts))
                        rank = scores.index(doc_index) if doc_index in scores else len(scores)
                        lexical_scores[doc] = 1.0 - (rank / max(1, len(scores)))
                    else:
                        # Fallback to token overlap
                        query_tokens = set(query.lower().split())
                        content_tokens = set(content.lower().split())
                        overlap = len(query_tokens.intersection(content_tokens))
                        lexical_scores[doc] = overlap / max(1, len(content_tokens))
                        
            except Exception as e:
                logger.warning(f"BM25 scoring failed, using token overlap: {e}")
                # Fallback to token overlap for all
                query_tokens = set(query.lower().split())
                for doc in candidate_docs:
                    content_tokens = set(doc.page_content.lower().split())
                    overlap = len(query_tokens.intersection(content_tokens))
                    lexical_scores[doc] = overlap / max(1, len(content_tokens))
        
        return lexical_scores

    def _compute_facet_alignment_scores(self, query_facets: QueryFacets, candidate_docs: List[Document]) -> Dict[Document, float]:
        """
        Compute facet alignment scores using embeddings similarity.
        
        Args:
            query_facets: Extracted query facets
            candidate_docs: Documents to score
            
        Returns:
            Dictionary mapping documents to alignment scores
        """
        alignment_scores = {}
        
        try:
            # Create query facet vector by embedding the facet description
            query_facet_text = f"audience: {query_facets.audience}, room: {query_facets.room}, topic: {query_facets.topic_verbs}"
            query_facet_embedding = self.embeddings.embed_query(query_facet_text)
            
            # Get embeddings for document summaries
            doc_summary_texts = []
            for doc in candidate_docs:
                # Extract summary from metadata (if available) or create from content
                summary = doc.metadata.get("summary_text", "")
                if not summary:
                    # Fallback: create summary from metadata facets
                    audience = doc.metadata.get("audience", "general")
                    room = doc.metadata.get("room", "general")
                    topic = doc.metadata.get("topic", "interior design")
                    summary = f"audience: {audience}, room: {room}, topic: {topic}"
                
                doc_summary_texts.append(summary)
            
            # Get embeddings for all document summaries
            doc_embeddings = self.embeddings.embed_documents(doc_summary_texts)
            
            # Compute cosine similarity between query facets and doc summaries
            for doc, doc_embedding in zip(candidate_docs, doc_embeddings):
                similarity = self._cosine_similarity(query_facet_embedding, doc_embedding)
                alignment_scores[doc] = float(similarity)
                
        except Exception as e:
            logger.warning(f"Facet alignment computation failed: {e}")
            # Fallback: simple metadata matching
            for doc in candidate_docs:
                score = 0.0
                metadata = doc.metadata
                
                # Simple text matching fallback
                if query_facets.audience.lower() in str(metadata.get("audience", "")).lower():
                    score += 0.3
                if query_facets.room.lower() in str(metadata.get("room", "")).lower():
                    score += 0.4
                if any(verb in str(metadata.get("topic", "")).lower() for verb in query_facets.topic_verbs.lower().split()):
                    score += 0.3
                    
                alignment_scores[doc] = score
        
        return alignment_scores

    def _cosine_similarity(self, vec_a: List[float], vec_b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
            
        dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
            
        return dot_product / (norm_a * norm_b)

    def _apply_navigation_penalty(self, doc: Document, base_score: float) -> float:
        """Apply soft penalty for navigation/boilerplate content."""
        is_nav = doc.metadata.get("is_navigation_or_boilerplate", False)
        if is_nav:
            return base_score * self.navigation_penalty
        return base_score

    def _fuse_scores_with_rrf(
        self, 
        dense_scores: List[Tuple[Document, float]],
        lexical_scores: Dict[Document, float],
        facet_scores: Dict[Document, float],
        query_facets: QueryFacets,
        k: int = 50
    ) -> List[Tuple[Document, float]]:
        """
        Fuse scores using Reciprocal Rank Fusion with facet weighting.
        
        Args:
            dense_scores: Dense retrieval results with scores
            lexical_scores: BM25/lexical scores by document
            facet_scores: Facet alignment scores by document  
            query_facets: Query facets with weights
            k: Number of results to keep
            
        Returns:
            Fused results ranked by combined score
        """
        # Prepare ranking lists for RRF
        dense_ranking = [(doc, score) for doc, score in dense_scores]
        
        # Convert lexical scores to ranking
        lexical_ranking = sorted(lexical_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Convert facet scores to ranking  
        facet_ranking = sorted(facet_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Apply RRF to base rankings
        try:
            # Convert to format expected by reciprocal_rank_fusion
            dense_list = [(f"dense_{i}", score) for i, (doc, score) in enumerate(dense_ranking)]
            lexical_list = [(f"dense_{i}", lexical_scores.get(doc, 0.0)) for i, (doc, _) in enumerate(dense_ranking)]
            facet_list = [(f"dense_{i}", facet_scores.get(doc, 0.0)) for i, (doc, _) in enumerate(dense_ranking)]
            
            # RRF fusion
            rrf_results = reciprocal_rank_fusion([dense_list, lexical_list, facet_list], k=k)
            
            # Map back to documents and apply final weighting
            final_results = []
            for doc_id, rrf_score in rrf_results:
                doc_index = int(doc_id.replace("dense_", ""))
                if doc_index < len(dense_ranking):
                    doc, dense_score = dense_ranking[doc_index]
                    
                    # Weight the RRF score by query facet importance
                    weighted_score = rrf_score
                    
                    # Apply facet weights to boost alignment
                    facet_align = facet_scores.get(doc, 0.0)
                    facet_weight = sum(query_facets.facet_weights.values()) / len(query_facets.facet_weights)
                    weighted_score += facet_weight * facet_align * 0.3  # 30% boost for facet alignment
                    
                    # Apply navigation penalty
                    final_score = self._apply_navigation_penalty(doc, weighted_score)
                    
                    final_results.append((doc, final_score))
            
            return sorted(final_results, key=lambda x: x[1], reverse=True)
            
        except Exception as e:
            logger.warning(f"RRF fusion failed, using weighted sum: {e}")
            
            # Fallback: Simple weighted combination
            final_results = []
            for doc, dense_score in dense_ranking:
                lexical_score = lexical_scores.get(doc, 0.0)
                facet_score = facet_scores.get(doc, 0.0)
                
                # Weighted combination
                combined_score = (
                    0.4 * dense_score +
                    0.3 * lexical_score + 
                    0.3 * facet_score
                )
                
                # Apply navigation penalty
                final_score = self._apply_navigation_penalty(doc, combined_score)
                final_results.append((doc, final_score))
            
            return sorted(final_results, key=lambda x: x[1], reverse=True)[:k]

    def retrieve(self, query: str, k: int = 8) -> RetrievalResult:
        """
        Main retrieval method using the new LLM-driven approach.
        
        Args:
            query: User search query
            k: Number of results to return
            
        Returns:
            RetrievalResult with documents and scoring breakdown
        """
        # Step 1: Extract query facets and weights
        query_facets = self.query_analyzer.analyze_query(query)
        logger.info(f"Query facets: audience={query_facets.audience}, room={query_facets.room}, topic={query_facets.topic_verbs}")
        
        # Step 2: Get dense retrieval candidates (larger pool for fusion)
        candidate_k = max(100, k * 10)  # Get larger candidate pool
        dense_results = self._compute_dense_scores(query, k=candidate_k)
        
        if not dense_results:
            return RetrievalResult(
                documents=[], 
                scores={"error": "No dense results found"},
                quality_gate_passed=False,
                top_score=0.0
            )
        
        candidate_docs = [doc for doc, _ in dense_results]
        
        # Step 3: Compute lexical scores
        lexical_scores = self._compute_lexical_scores(query, candidate_docs)
        
        # Step 4: Compute facet alignment scores  
        facet_scores = self._compute_facet_alignment_scores(query_facets, candidate_docs)
        
        # Step 5: Fuse scores with RRF
        fused_results = self._fuse_scores_with_rrf(
            dense_results, lexical_scores, facet_scores, query_facets, k=k*2
        )
        
        # Step 6: Apply quality gate
        top_score = fused_results[0][1] if fused_results else 0.0
        quality_gate_passed = top_score >= self.quality_threshold
        
        if not quality_gate_passed:
            logger.info(f"Quality gate failed: top_score={top_score:.3f} < threshold={self.quality_threshold}")
        
        # Step 7: Return final results
        final_docs = [doc for doc, score in fused_results[:k]]
        
        scoring_breakdown = {
            "query_facets": {
                "audience": query_facets.audience,
                "room": query_facets.room,
                "topic_verbs": query_facets.topic_verbs,
                "weights": query_facets.facet_weights
            },
            "candidate_count": len(candidate_docs),
            "top_score": top_score,
            "quality_threshold": self.quality_threshold,
            "dense_count": len(dense_results),
            "lexical_available": self._bm25 is not None,
            "facet_alignment_computed": len(facet_scores) > 0
        }
        
        return RetrievalResult(
            documents=final_docs,
            scores=scoring_breakdown,
            quality_gate_passed=quality_gate_passed,
            top_score=top_score
        )

    def _compute_lexical_scores(self, query: str, candidate_docs: List[Document]) -> Dict[Document, float]:
        """Compute lexical/BM25 scores for candidate documents."""
        lexical_scores = {}
        
        if self._bm25 is None:
            # Fallback: simple token overlap scoring
            query_tokens = set(query.lower().split())
            for doc in candidate_docs:
                content_tokens = set(doc.page_content.lower().split())
                overlap = len(query_tokens.intersection(content_tokens))
                lexical_scores[doc] = overlap / max(1, len(content_tokens))
        else:
            # Use BM25 scoring
            try:
                for doc in candidate_docs:
                    # Find document in BM25 corpus and get score
                    content = doc.page_content
                    doc_index = -1
                    
                    # Find closest match in BM25 corpus
                    for i, corpus_text in enumerate(self._bm25._corpus_texts):
                        if content[:200] in corpus_text or corpus_text[:200] in content:
                            doc_index = i
                            break
                    
                    if doc_index >= 0:
                        # Get BM25 score for this document
                        scores = self._bm25.top_n_indices(query, k=len(self._bm25._corpus_texts))
                        rank = scores.index(doc_index) if doc_index in scores else len(scores)
                        lexical_scores[doc] = 1.0 - (rank / max(1, len(scores)))
                    else:
                        # Fallback to token overlap
                        query_tokens = set(query.lower().split())
                        content_tokens = set(content.lower().split())
                        overlap = len(query_tokens.intersection(content_tokens))
                        lexical_scores[doc] = overlap / max(1, len(content_tokens))
                        
            except Exception as e:
                logger.warning(f"BM25 scoring failed, using token overlap: {e}")
                # Fallback to token overlap for all
                query_tokens = set(query.lower().split())
                for doc in candidate_docs:
                    content_tokens = set(doc.page_content.lower().split())
                    overlap = len(query_tokens.intersection(content_tokens))
                    lexical_scores[doc] = overlap / max(1, len(content_tokens))
        
        return lexical_scores

    def suggest_query_refinement(self, query: str, retrieval_result: RetrievalResult) -> Optional[str]:
        """
        Suggest query refinement when quality gate fails.
        
        Args:
            query: Original query
            retrieval_result: Failed retrieval result
            
        Returns:
            Suggested follow-up question or None
        """
        if retrieval_result.quality_gate_passed:
            return None
            
        # Analyze query for refinement suggestions
        context = self.query_analyzer.extract_query_context(query)
        
        suggestions = []
        
        # Suggest being more specific if query is too general
        if context["specificity_score"] < 0.3:
            suggestions.append("Could you be more specific about the room or style you're interested in?")
        
        # Suggest clarifying audience if unclear
        if not any(term in query.lower() for term in ["teen", "kid", "child", "master", "guest", "family"]):
            suggestions.append("Are you designing for a specific age group or family member?")
        
        # Suggest clarifying intent if unclear
        if not context["is_how_to_query"] and not context["is_inspiration_query"]:
            suggestions.append("Are you looking for design ideas, how-to guides, or product recommendations?")
        
        # Return first suggestion or generic fallback
        if suggestions:
            return suggestions[0]
        else:
            return "Could you provide more details about what you're looking for?"

    def get_facet_distribution(self, documents: List[Document]) -> Dict[str, Dict[str, int]]:
        """
        Analyze facet distribution in a set of documents.
        
        Args:
            documents: Documents to analyze
            
        Returns:
            Dictionary with facet distribution statistics
        """
        distribution = {
            "audience": {},
            "room": {},
            "topic": {},
            "purpose": {}
        }
        
        for doc in documents:
            metadata = doc.metadata
            
            for facet in distribution.keys():
                value = metadata.get(facet, "unknown")
                distribution[facet][value] = distribution[facet].get(value, 0) + 1
        
        return distribution


# Utility function for integration
def create_enhanced_retriever_v2(vectorstore, openai_api_key: str = None, **kwargs) -> EnhancedRetrieverV2:
    """
    Factory function to create enhanced retriever v2.
    
    Args:
        vectorstore: Vector store instance
        openai_api_key: OpenAI API key
        **kwargs: Additional configuration options
        
    Returns:
        Configured EnhancedRetrieverV2 instance
    """
    return EnhancedRetrieverV2(vectorstore, openai_api_key, **kwargs)
