from __future__ import annotations

from typing import Any, Callable, Dict, List


def build_retrieval_tool(
    enhanced_retriever: Any,
) -> Callable[[List[str], Dict[str, Any], str], List[Dict[str, Any]]]:
    """Create a retrieval tool adapter around the existing EnhancedRetriever.

    The adapter signature matches the executor's expectations.
    """

    def _tool(
        search_terms: List[str], entities: Dict[str, Any], intent: str
    ) -> List[Dict[str, Any]]:
        if not enhanced_retriever:
            return []

        clean_query = " ".join(search_terms or [])
        try:
            # Knowledge intents should prefer blogs via hybrid (BM25 + dense + RRF)
            knowledge_intents = {"design_advice", "blog_query"}
            if (intent or "").lower() in knowledge_intents:
                try:
                    # Use HybridRetriever over the base ExcelRetriever to leverage Phase-1 RRF
                    from rag.hybrid_retriever import HybridRetriever  # lazy import

                    base = getattr(enhanced_retriever, "base_retriever", None)
                    if base is not None:
                        hybrid = HybridRetriever(base)
                        docs = hybrid.search(clean_query, k=8)
                        blog_items: List[Dict[str, Any]] = []
                        for d in docs or []:
                            content = getattr(d, "page_content", "")
                            meta = getattr(d, "metadata", {}) or {}
                            blog_items.append(
                                {
                                    "content_type": "blog",
                                    "content": content,
                                    "metadata": meta,
                                }
                            )
                        if blog_items:
                            return blog_items
                except Exception:
                    # Fall back to enhanced retriever pathway
                    pass

            # Default path: use EnhancedRetriever intent-aware pipeline
            retrieval_result = enhanced_retriever.retrieve_for_openai(
                query=clean_query,
                intent=intent or "product_search",
                entities=entities or {},
                conversation_history="",
            )

            items: List[Dict[str, Any]] = []
            # Products
            if getattr(retrieval_result, "product_suggestions", None):
                for product in retrieval_result.product_suggestions:
                    if hasattr(product, "__dict__"):
                        item = {
                            "content_type": "product",
                            "title": getattr(product, "title", "Unknown Product"),
                            "price": getattr(product, "price", "nan"),
                            "category": getattr(product, "category", ""),
                            "description": getattr(product, "description", ""),
                            "relevance_score": getattr(product, "relevance_score", 0.0),
                            "why_relevant": getattr(product, "why_relevant", ""),
                            "metadata": {
                                "product_id": getattr(product, "product_id", ""),
                                "brand": getattr(product, "brand", ""),
                                "material": getattr(product, "material", ""),
                                "color": getattr(product, "color", ""),
                                "style": getattr(product, "style", ""),
                                "room_type": getattr(product, "room_type", ""),
                            },
                        }
                        items.append(item)
                    elif isinstance(product, dict):
                        product.setdefault("content_type", "product")
                        items.append(product)

            # Blogs
            if getattr(retrieval_result, "blog_content", None):
                for blog in retrieval_result.blog_content:
                    if isinstance(blog, dict):
                        blog["content_type"] = "blog"
                        items.append(blog)
                    else:
                        items.append({"content_type": "blog", "content": str(blog)})

            # Intent-specific filtering: keep blogs only for knowledge intents
            if (intent or "").lower() in knowledge_intents:
                items = [it for it in items if it.get("content_type") == "blog"]

            return items
        except Exception:
            return []

    return _tool
