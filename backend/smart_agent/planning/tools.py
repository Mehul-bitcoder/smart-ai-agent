from __future__ import annotations

from typing import Any, Callable, Dict, List
from smart_agent.memory.store import SessionMemory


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

        # Prefer the longest multi-word term (likely the original user query);
        # fallback to joining tokens
        clean_query = " ".join(search_terms or [])
        try:
            if search_terms:
                multi = [s for s in search_terms if isinstance(s, str) and (" " in s)]
                if multi:
                    clean_query = max(multi, key=lambda s: len(s))
        except Exception:
            pass
        # First priority: Router-style knowledge search when attributes/paraphrases/terms present on entities payload
        attributes = entities.get("attributes") if isinstance(entities, dict) else None
        paraphrases = (
            entities.get("paraphrases") if isinstance(entities, dict) else None
        )
        terms = entities.get("terms") if isinstance(entities, dict) else None

        # Debug: Check what entities look like and whether router signals exist
        try:
            print(
                f"[retrieval] entities_type={type(entities)} entities_keys={list(entities.keys()) if isinstance(entities, dict) else 'not_dict'}"
            )
            print(
                f"[retrieval] router_signals: attributes={bool(attributes)} paraphrases={bool(paraphrases)} terms={bool(terms)}"
            )
        except Exception:
            pass

        retrieval_result = None
        if attributes or paraphrases or terms:
            # Strict intent routing: product intents → product index; blog/design → knowledge index
            try:
                base = getattr(enhanced_retriever, "base_retriever", None)
                intent_l = (intent or "").lower()
                if any(t in intent_l for t in ("product_search", "product_detail")):
                    # Product-focused search
                    prod_docs = []
                    if hasattr(enhanced_retriever, "search_products"):
                        prod_docs = enhanced_retriever.search_products(clean_query, k=8)
                    elif hasattr(enhanced_retriever, "search_intent_aware"):
                        prod_docs = enhanced_retriever.search_intent_aware(
                            query=clean_query, intent="product_search", k=8
                        )
                    items: List[Dict[str, Any]] = []
                    for d in prod_docs or []:
                        content = getattr(d, "page_content", "")
                        meta = getattr(d, "metadata", {}) or {}
                        items.append(
                            {
                                "content_type": "product",
                                "content": content,
                                "metadata": meta,
                                "title": meta.get("title", ""),
                            }
                        )
                    try:
                        print(
                            f"[retrieval] path=products found={len(items)} titles={[it.get('title') for it in items[:3]]}"
                        )
                    except Exception:
                        pass
                    return items

                # Knowledge-focused search (blogs) for design/blog intents
                if base is not None and hasattr(base, "search_knowledge"):
                    # pick best_phrase: prefer first paraphrase if present
                    best_phrase = (
                        (paraphrases or [clean_query])[0]
                        if isinstance(paraphrases, list) and paraphrases
                        else clean_query
                    )
                    try:
                        print(
                            f"[retrieval] path=search_knowledge best_phrase={best_phrase} attrs={(attributes or {})} paraphrases={(paraphrases or [])} terms={(terms or {})}"
                        )
                    except Exception:
                        pass
                    docs = base.search_knowledge(
                        best_phrase,
                        k=8,
                        attributes=attributes or {},
                        paraphrases=paraphrases or [],
                        terms=terms
                        or {"must_have": [], "nice_to_have": [], "avoid": []},
                    )
                    items: List[Dict[str, Any]] = []
                    for d in docs or []:
                        content = getattr(d, "page_content", "")
                        meta = getattr(d, "metadata", {}) or {}
                        items.append(
                            {
                                "content_type": "blog",
                                "content": content,
                                "metadata": meta,
                                "title": meta.get("title", ""),
                            }
                        )
                    try:
                        print(
                            f"[retrieval] path=knowledge found={len(items)} titles={[it.get('title') for it in items[:3]]}"
                        )
                    except Exception:
                        pass
                    return items
            except Exception:
                pass

        # Default path: use EnhancedRetriever intent-aware pipeline
        try:
            try:
                print(
                    f"[retrieval] path=enhanced_retriever query={clean_query} intent={intent}"
                )
            except Exception:
                pass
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

            # Always filter to blogs for knowledge intents in this path
            if (intent or "").lower() in {"design_advice", "blog_query"}:
                items = [it for it in items if it.get("content_type") == "blog"]

            return items
        except Exception:
            return []

    return _tool


def build_default_toolset(enhanced_retriever: Any) -> Dict[str, Callable[..., Any]]:
    """Provide a complete toolset with LLM-backed tools for production use."""

    retrieve_tool = build_retrieval_tool(enhanced_retriever)

    # Always use LLM-backed tools directly
    from .llm_tools import (
        llm_analyze,
        llm_generate_response,
        llm_generate_followups,
        llm_generate_complements,
        llm_classify_or_greet,
    )

    def analyze(
        query: str, conversation_history: str, session_id: str
    ) -> Dict[str, Any]:
        result = llm_analyze(query, conversation_history, session_id)
        # Always propagate entities to session memory after analysis
        mem = SessionMemory.get()
        mem.merge_entities(session_id, result.get("entities", {}))
        return result

    def classify_or_greet(query: str, session_id: str) -> Dict[str, Any]:
        return llm_classify_or_greet(query, session_id)

    def generate_response(
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        session_id: str,
    ) -> str:
        return llm_generate_response(query, intent, entities, retrieved, session_id)

    def generate_followups(
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        session_id: str,
    ) -> List[str]:
        return llm_generate_followups(query, intent, entities, retrieved, session_id)

    def generate_complements(
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        session_id: str,
    ) -> List[str]:
        return llm_generate_complements(query, intent, entities, retrieved, session_id)

    def propagate_entities(entities: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        # Merge into memory and return consolidated view
        mem = SessionMemory.get()
        return mem.merge_entities(session_id, entities or {})

    def build_final_response(
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        response: str,
        session_id: str,
    ) -> Dict[str, Any]:
        """Build frontend-compatible response following response_contract.py structure"""

        # Determine response type based on intent
        response_type = (
            "design_advice" if intent == "blog_query" else "product_suggestion"
        )

        # Split retrieved content
        blogs = [x for x in (retrieved or []) if x.get("content_type") == "blog"]
        products = [x for x in (retrieved or []) if x.get("content_type") == "product"]

        # Build content blocks
        content_blocks = []

        # Add blog/tips content
        if blogs:
            tips = []
            for blog in blogs[:3]:
                if isinstance(blog, dict):
                    title = blog.get("title", "Design Tip")
                    content = blog.get("content", "")
                    if content:
                        tips.append(
                            {
                                "title": title,
                                "description": (
                                    content[:150] + "..."
                                    if len(content) > 150
                                    else content
                                ),
                            }
                        )
            if tips:
                content_blocks.append({"type": "tips", "content": tips})

        # Add products if available
        if products:
            content_blocks.append({"type": "products", "content": products[:5]})

        # Use new streamlined response contract
        try:
            # Import the new response builder
            import sys
            import os

            parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            if parent_dir not in sys.path:
                sys.path.insert(0, parent_dir)

            from response_contract import ResponseBuilder

            # Use new unified response builder
            return ResponseBuilder.build_response(
                query=query,
                intent=intent,
                message=response,
                session_id=session_id,
                blogs=blogs,
                products=products,
                follow_ups=[],  # Will be populated by executor
                complements=[],  # Will be populated by executor
                style_compatibility={},  # Will be populated by executor
                confidence=0.8,  # Will be updated by executor
                entities=entities,
                response_time_ms=0.0,
                tokens_used=0,
            )
        except ImportError:
            # Fallback to simplified structure
            return {
                "message": response,
                "query": query,
                "intent": intent,
                "entities": entities,
                "content_items": blogs + products,
                "retrieved_count": len(retrieved or []),
                "meta": {},
            }

    # --- Optional hooks with safe defaults ---

    def compute_style_compatibility(
        entities: Dict[str, Any], passages: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        try:
            from config.feature_flags import LLM_STYLE_COMPAT_ENABLED
        except Exception:
            LLM_STYLE_COMPAT_ENABLED = False

        if LLM_STYLE_COMPAT_ENABLED:
            try:
                from .llm_tools import _llm_tools  # reuse client

                return _llm_tools.compute_style_compatibility_llm(entities, passages)
            except Exception:
                return {}

        # Fallback disabled by default: return empty to avoid rule-based answers
        return {}

    def style_linking(
        entities: Dict[str, Any], passages: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        filters: Dict[str, Any] = {}
        if entities.get("style"):
            filters["style"] = [entities["style"]]
        if entities.get("room"):
            filters["room_type"] = [entities["room"]]
        return {"filters": filters} if filters else {"filters": {}}

    def retrieve_products_by_filters(filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        # Best-effort: derive a query from filters and ask the underlying retriever for products
        try:
            base = getattr(enhanced_retriever, "base_retriever", None)
            if base is None:
                return []
            tokens: List[str] = []
            for v in (filters or {}).values():
                if isinstance(v, (list, tuple)):
                    tokens.extend([str(x) for x in v])
                elif isinstance(v, str):
                    tokens.append(v)
            query = " ".join(tokens) or "product"
            docs = base.search_products(query=query, k=5)
            # Ensure dicts
            items: List[Dict[str, Any]] = []
            for d in docs or []:
                if isinstance(d, dict):
                    d.setdefault("content_type", "product")
                    items.append(d)
            return items
        except Exception:
            return []

    # Shared tools (not LLM-dependent)
    def propagate_entities(entities: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        mem = SessionMemory.get()
        return mem.merge_entities(session_id, entities or {})

    def build_final_response(
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        response: str,
        session_id: str,
    ) -> Dict[str, Any]:
        # Ensure we consistently use the unified ResponseBuilder path
        try:
            import sys, os

            parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            if parent_dir not in sys.path:
                sys.path.insert(0, parent_dir)
            from response_contract import ResponseBuilder

            blogs = [x for x in (retrieved or []) if x.get("content_type") == "blog"]
            products = [
                x for x in (retrieved or []) if x.get("content_type") == "product"
            ]

            return ResponseBuilder.build_response(
                query=query,
                intent=intent,
                message=response,
                session_id=session_id,
                blogs=blogs,
                products=products,
                follow_ups=[],
                complements=[],
                style_compatibility={},
                confidence=0.8,
                entities=entities,
                response_time_ms=0.0,
                tokens_used=0,
            )
        except Exception:
            return {
                "message": response,
                "query": query,
                "intent": intent,
                "entities": entities,
                "content_items": (retrieved or []),
                "retrieved_count": len(retrieved or []),
            }

    def compute_style_compatibility(
        entities: Dict[str, Any], passages: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        base = entities.get("style") or "unknown"
        compat = {
            "modern": ["minimal", "industrial"],
            "scandinavian": ["minimal", "japandi"],
        }
        return {
            "base_style": base,
            "compatible_with": compat.get(str(base), ["minimal"]),
            "confidence": 0.6,
        }

    def style_linking(
        entities: Dict[str, Any], passages: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        filters: Dict[str, Any] = {}
        if entities.get("style"):
            filters["style"] = [entities["style"]]
        if entities.get("room"):
            filters["room_type"] = [entities["room"]]
        return {"filters": filters} if filters else {"filters": {}}

    def retrieve_products_by_filters(filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        try:
            base = getattr(enhanced_retriever, "base_retriever", None)
            if base is None:
                return []
            tokens: List[str] = []
            for v in (filters or {}).values():
                if isinstance(v, (list, tuple)):
                    tokens.extend([str(x) for x in v])
                elif isinstance(v, str):
                    tokens.append(v)
            query = " ".join(tokens) or "product"
            docs = base.search_products(query=query, k=5)
            items: List[Dict[str, Any]] = []
            for d in docs or []:
                if isinstance(d, dict):
                    d.setdefault("content_type", "product")
                    items.append(d)
            return items
        except Exception:
            return []

    return {
        "analyze": analyze,
        "classify_or_greet": classify_or_greet,
        "propagate_entities": propagate_entities,
        "retrieve": retrieve_tool,
        "generate_response": generate_response,
        "build_final_response": build_final_response,
        "get_context_manager": lambda sid: SessionMemory.get(),
        "generate_followups": generate_followups,
        "generate_complements": generate_complements,
        "compute_style_compatibility": compute_style_compatibility,
        "style_linking": style_linking,
        "retrieve_products_by_filters": retrieve_products_by_filters,
    }
