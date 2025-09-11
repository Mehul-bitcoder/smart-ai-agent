from __future__ import annotations

from typing import List, Sequence

try:
    # Lightweight, pure-Python BM25 implementation
    from rank_bm25 import BM25Okapi
except Exception:  # pragma: no cover - optional dependency
    BM25Okapi = None  # type: ignore


class InMemoryBM25Retriever:
    """
    Simple in-memory BM25 retriever built over an existing corpus.

    - Tokenizes using a basic whitespace + lowercasing approach (fast, dependency-free)
    - Accepts an optional custom tokenizer if needed later
    - Designed to be constructed once and reused across queries
    """

    def __init__(self, corpus_texts: Sequence[str] | None):
        self._is_available = BM25Okapi is not None and corpus_texts is not None
        self._bm25 = None
        self._corpus_tokens: List[List[str]] = []
        self._corpus_texts: List[str] = list(corpus_texts or [])

        if self._is_available and len(self._corpus_texts) > 0:
            self._build_index()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return text.lower().split()

    def _build_index(self) -> None:
        self._corpus_tokens = [self._tokenize(t) for t in self._corpus_texts]
        self._bm25 = BM25Okapi(self._corpus_tokens) if BM25Okapi else None

    def is_ready(self) -> bool:
        return self._bm25 is not None

    def top_n_indices(self, query: str, k: int = 10) -> List[int]:
        if not self.is_ready():
            return []
        tokens = self._tokenize(query)
        scores = self._bm25.get_scores(tokens)
        # Return indices of top-k scores
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return ranked[: max(0, k)]

    def top_n_texts(self, query: str, k: int = 10) -> List[str]:
        indices = self.top_n_indices(query, k)
        return [self._corpus_texts[i] for i in indices]
