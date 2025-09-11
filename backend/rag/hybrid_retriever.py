from __future__ import annotations

from typing import List

try:
    from langchain.docstore.document import Document
except Exception:  # pragma: no cover
    Document = object  # type: ignore


class HybridRetriever:
    """
    Thin wrapper over ExcelRetriever to expose a single entrypoint that
    automatically selects hybrid RRF or plain dense retrieval based on config.
    """

    def __init__(self, excel_retriever: "ExcelRetriever"):
        self._base = excel_retriever

    def search(self, query: str, k: int = 8) -> List[Document]:
        # Use hybrid if enabled; else fallback to dense-only retriever
        if getattr(self._base, "_cfg_hybrid_enabled", True):
            return self._base.hybrid_rrf(query, final_k=k)
        return self._base.retrieve(query, k=k)
