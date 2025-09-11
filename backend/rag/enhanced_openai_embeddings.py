"""
Enhanced OpenAI Embeddings with caching, rate limiting, and retries
"""

import os
import time
import json
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path
import numpy as np
from diskcache import Cache
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from openai import RateLimitError, APIError, Timeout
from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)


class EnhancedOpenAIEmbeddings:
    """
    Enhanced OpenAI embeddings with:
    - Local disk caching
    - Rate limiting
    - Exponential backoff retries
    - Batch optimization
    - Error handling
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        model: str = None,
        batch_size: int = 100,
        cache_ttl: int = 604800,  # 1 week in seconds
    ):
        """
        Initialize enhanced embeddings.

        Args:
            cache_dir: Directory for caching embeddings. If None, uses backend/data/embedding_cache
            model: OpenAI embedding model to use
            batch_size: Maximum batch size for embedding requests
            cache_ttl: Time-to-live for cache entries in seconds
        """
        # Resolve model via env or default
        if not model:
            self.model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        else:
            self.model = model
        self.batch_size = batch_size
        self.cache_ttl = cache_ttl

        # Setup caching
        if cache_dir is None:
            cache_dir = str(Path(__file__).parent.parent / "data" / "embedding_cache")
        os.makedirs(cache_dir, exist_ok=True)
        self.cache = Cache(cache_dir)

        # Initialize OpenAI embeddings
        # Ensure env vars are loaded for OpenAI auth
        try:
            from env_loader import load_environment_vars

            load_environment_vars()
        except Exception:
            pass

        self.embeddings = OpenAIEmbeddings(model=self.model)

        # Rate limiting state
        self.last_request_time = 0
        self.min_request_interval = 0.1  # 100ms between requests
        self.requests_per_minute = 3500  # OpenAI's rate limit
        self.request_count = 0
        self.request_reset_time = time.time() + 60

        logger.info(
            f"Enhanced OpenAI Embeddings initialized with cache at {cache_dir} | model={self.model}"
        )

        # Startup health check: embed a test string and log dimension
        try:
            test_vec = self.embed_query("health check string")
            logger.info(
                f"Embeddings health check passed: model={self.model} dim={len(test_vec)}"
            )
        except Exception as e:
            logger.warning(f"Embeddings health check failed: {e}")

    def _get_cache_key(self, text: str) -> str:
        """Get cache key for text, including model version"""
        import hashlib

        # Include model in key to handle model updates
        text_with_model = f"{self.model}:{text}"
        return hashlib.sha256(text_with_model.encode()).hexdigest()

    def _check_rate_limit(self):
        """Check and enforce rate limits"""
        current_time = time.time()

        # Enforce minimum interval between requests
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.min_request_interval:
            time.sleep(self.min_request_interval - time_since_last)

        # Check requests per minute
        if current_time > self.request_reset_time:
            # Reset counter for new minute
            self.request_count = 0
            self.request_reset_time = current_time + 60

        if self.request_count >= self.requests_per_minute:
            sleep_time = self.request_reset_time - current_time
            logger.warning(f"Rate limit reached, sleeping for {sleep_time:.2f}s")
            time.sleep(sleep_time)
            self.request_count = 0
            self.request_reset_time = time.time() + 60

        self.request_count += 1
        self.last_request_time = time.time()

    @retry(
        retry=retry_if_exception_type((RateLimitError, APIError, Timeout)),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(5),
    )
    def _get_embeddings_with_retry(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings with retry logic"""
        self._check_rate_limit()
        return self.embeddings.embed_documents(texts)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Get embeddings for multiple texts with caching and batching.

        Args:
            texts: List of texts to embed

        Returns:
            List of embeddings as float arrays
        """
        all_embeddings = []
        cache_hits = 0
        cache_misses = 0

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            batch_embeddings = []

            # Check cache for each text
            texts_to_embed = []
            cache_indices = []

            for j, text in enumerate(batch):
                cache_key = self._get_cache_key(text)
                cached_embedding = self.cache.get(cache_key)

                if cached_embedding is not None:
                    batch_embeddings.append(cached_embedding)
                    cache_hits += 1
                else:
                    texts_to_embed.append(text)
                    cache_indices.append(j)
                    cache_misses += 1

            # Get embeddings for cache misses
            if texts_to_embed:
                try:
                    new_embeddings = self._get_embeddings_with_retry(texts_to_embed)

                    # Insert new embeddings and cache them
                    for text, embedding, idx in zip(
                        texts_to_embed, new_embeddings, cache_indices
                    ):
                        cache_key = self._get_cache_key(text)
                        self.cache.set(cache_key, embedding, expire=self.cache_ttl)
                        batch_embeddings.insert(idx, embedding)

                except Exception as e:
                    logger.error(f"Error getting embeddings: {e}")
                    # Return zeros for failed embeddings
                    embedding_dim = 1536  # ada-002 dimension
                    for idx in cache_indices:
                        batch_embeddings.insert(idx, [0.0] * embedding_dim)

            all_embeddings.extend(batch_embeddings)

        logger.info(
            f"Embedded {len(texts)} texts (cache hits: {cache_hits}, misses: {cache_misses})"
        )
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """
        Get embedding for a single query text.

        Args:
            text: Text to embed

        Returns:
            Embedding as float array
        """
        cache_key = self._get_cache_key(text)
        cached_embedding = self.cache.get(cache_key)

        if cached_embedding is not None:
            logger.debug("Cache hit for query embedding")
            return cached_embedding

        try:
            self._check_rate_limit()
            embedding = self.embeddings.embed_query(text)
            self.cache.set(cache_key, embedding, expire=self.cache_ttl)
            logger.debug("Cached new query embedding")
            return embedding

        except Exception as e:
            logger.error(f"Error getting query embedding: {e}")
            # Return zeros for failed embedding
            return [0.0] * 1536  # ada-002 dimension

    def get_statistics(self) -> Dict[str, Any]:
        """Get embedding statistics"""
        try:
            cache_stats = self.cache.stats()
            return {
                "model": self.model,
                "cache_size": len(self.cache),
                "cache_hits": cache_stats.get("hits", 0),
                "cache_misses": cache_stats.get("misses", 0),
                "requests_last_minute": self.request_count,
                "cache_directory": str(self.cache.directory),
            }
        except Exception as e:
            logger.error(f"Error getting statistics: {e}")
            return {"error": str(e)}

    def clear_cache(self):
        """Clear the embedding cache"""
        try:
            self.cache.clear()
            logger.info("Cleared embedding cache")
        except Exception as e:
            logger.error(f"Error clearing cache: {e}")
