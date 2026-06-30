from __future__ import annotations

"""
Run a quick end-to-end demo of the Agentic RAG flow using
PlannerExecutorCriticOrchestrator + build_default_toolset.

Usage:
  python scripts/run_agentic_demo.py "small living room storage ideas"
"""

import sys
from pathlib import Path
from typing import Any, Dict

# Ensure project root on path
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from env_loader import load_environment_vars
from smart_agent.planning.orchestrator import PlannerExecutorCriticOrchestrator
from smart_agent.planning.tools import build_default_toolset


class _EnhancedRetrieverAdapter:
    """Minimal adapter to satisfy build_default_toolset's expectations.

    It wraps rag.retriever.ExcelRetriever and provides a retrieve_for_openai method
    that returns a simple dict-like namespace for blogs/products.
    """

    def __init__(self) -> None:
        from rag.retriever import ExcelRetriever  # lazy import
        import os

        # Let ExcelRetriever auto-load OPENAI_API_KEY from env (.env recommended)
        self.base_retriever = ExcelRetriever(
            data_dir=str(backend_root / "data"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )
        # Preload reranker to avoid first-request cost
        try:
            self.base_retriever.preload_cross_encoder()
        except Exception:
            pass

    def retrieve_for_openai(
        self,
        query: str,
        intent: str,
        entities: Dict[str, Any],
        conversation_history: str = "",
    ):
        # Use routed_search for generality
        docs = self.base_retriever.routed_search(query, k=8)

        # Build a tiny result object with attributes expected by tools.build_retrieval_tool
        class _R:
            pass

        r = _R()
        r.blog_content = []
        r.product_suggestions = []
        for d in docs or []:
            meta = getattr(d, "metadata", {}) or {}
            content = getattr(d, "page_content", "")
            if self.base_retriever._is_product_document(d):
                r.product_suggestions.append(
                    {
                        "title": meta.get("title") or meta.get("name") or "Product",
                        "price": meta.get("price"),
                        "category": meta.get("category"),
                        "description": content[:500],
                        "relevance_score": meta.get("alignment", 0.0),
                        "why_relevant": "matched by hybrid",
                        "metadata": meta,
                    }
                )
            else:
                r.blog_content.append(
                    {
                        "title": meta.get("title", ""),
                        "content": content,
                        "metadata": meta,
                    }
                )
        return r


def main() -> None:
    # Ensure .env is loaded before any API/model usage
    try:
        load_environment_vars()
    except Exception:
        pass
    query = (
        sys.argv[1] if len(sys.argv) > 1 else "ideas for living room with blue theme"
    )

    enhanced = _EnhancedRetrieverAdapter()
    toolset = build_default_toolset(enhanced)

    import logging

    logging.basicConfig(level=logging.INFO)

    orch = PlannerExecutorCriticOrchestrator(
        toolset=toolset, max_retries=1, logger=logging.getLogger()
    )
    print(f"Running agentic flow for: '{query}'")
    out = orch.run(query=query, session_id="demo", conversation_history="")
    print("=== DEBUG ORCHESTRATOR OUTPUT ===")
    print("ok:", out.get("ok"))
    print("attempts:", len(out.get("attempts", [])))

    # Debug each attempt
    for i, attempt in enumerate(out.get("attempts", [])):
        print(f"\n--- Attempt {i} ---")
        plan = attempt.get("plan")
        print("plan steps:", [s.action for s in plan.steps] if plan else [])
        print("exec_logs:", attempt.get("exec_logs", []))
        artifacts = attempt.get("artifacts", {})
        print("analysis:", artifacts.get("analysis", {}))
        print("retrieved_count:", len(artifacts.get("retrieved_content", [])))
        resp_preview = (artifacts.get("response_text") or "")[:200]
        print("response_text:", resp_preview)
        validation = attempt.get("validation")
        if validation:
            print(
                "validation:",
                getattr(validation, "is_valid", None),
                getattr(validation, "feedback", ""),
            )

    final = out.get("final") or {}
    print("text:", (final.get("text") or final.get("response") or "")[:400])
    print("meta:", (final.get("meta") or {}))


if __name__ == "__main__":
    main()
