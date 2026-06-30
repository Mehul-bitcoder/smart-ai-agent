from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import List, Dict


# Ensure backend root on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_examples() -> List[Dict]:
    """Return the 4-query end-to-end eval set for the Router pipeline."""
    return [
        {
            "id": "teen_boy_bedroom",
            "query": "teenage boy bedroom design ideas",
            "must_include": ["bedroom"],
            "should_exclude": ["girl", "female", "feminine"],
        },
        {
            "id": "teen_bedroom_generic",
            "query": "teenage bedroom theme ideas",
            "must_include": ["bedroom"],
            "should_exclude": [],
        },
        {
            "id": "teen_room_ideas",
            "query": "teenage room ideas",
            "must_include": ["room", "bedroom"],
            "should_exclude": [],
        },
        {
            "id": "boy_bedroom_design",
            "query": "boy bedroom design",
            "must_include": ["bedroom"],
            "should_exclude": ["girl", "female"],
        },
    ]


def text_contains_any(text: str, tokens: List[str]) -> bool:
    low = (text or "").lower()
    return any(t.lower() in low for t in tokens)


def doc_text(doc) -> str:
    try:
        return getattr(doc, "page_content", "") or ""
    except Exception:
        return ""


def _graded_relevance(text: str, must: List[str], exclude: List[str]) -> float:
    low = (text or "").lower()
    must_hits = sum(1 for t in must if t.lower() in low) if must else 0
    excl_hits = sum(1 for t in exclude if t.lower() in low) if exclude else 0
    return float(max(0, must_hits - excl_hits))


def _ndcg_at_k(
    texts: List[str], must: List[str], exclude: List[str], k: int = 10
) -> float:
    k = max(1, k)
    gains = [_graded_relevance(t, must, exclude) for t in texts[:k]]

    def dcg(gs: List[float]) -> float:
        import math

        return sum((g / math.log2(i + 2)) for i, g in enumerate(gs))

    dcg_val = dcg(gains)
    ideal = sorted(gains, reverse=True)
    idcg_val = dcg(ideal)
    return float(dcg_val / idcg_val) if idcg_val > 0 else 0.0


def _contradiction_rate(texts: List[str], exclude: List[str]) -> float:
    if not texts:
        return 0.0
    num = sum(1 for t in texts if text_contains_any(t, exclude)) if exclude else 0
    return float(num) / float(len(texts))


def evaluate_example(
    excel_retriever, example: Dict, k: int = 8, ndcg_k: int = 10
) -> Dict:
    query = example["query"]
    must_include = example.get("must_include", [])
    should_exclude = example.get("should_exclude", [])

    # Routed end-to-end via LLM Router
    hybrid_docs = []
    trace = {}
    try:
        # Use the dedicated Router->Retriever path by importing our test entrypoint
        from smart_agent.llm_router.llm_router import LLMToolRouter
        from openai import OpenAI

        client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"), timeout=20.0, max_retries=1
        )
        router = LLMToolRouter(openai_client=client)
        # ExcelRetriever instance is passed through a minimal shim in test_via_router; here we reuse directly
        if hasattr(excel_retriever, "as_router_shim"):
            router.set_enhanced_retriever(excel_retriever.as_router_shim())
        else:

            class _Shim:
                def __init__(self, base):
                    self.base_retriever = base

            router.set_enhanced_retriever(_Shim(excel_retriever))

        result = router.route_and_execute(query=query, context={})
        trace = result.get("telemetry", {})
        hybrid_docs = result.get("sources", [])
    except Exception:
        pass

    def compute_simple_metrics(docs) -> Dict:
        texts = [doc_text(d) for d in docs]
        satisfied_must = (
            any(text_contains_any(t, must_include) for t in texts)
            if must_include
            else True
        )
        has_contradictions = (
            any(text_contains_any(t, should_exclude) for t in texts)
            if should_exclude
            else False
        )
        ndcg = _ndcg_at_k(texts, must_include, should_exclude, k=ndcg_k)
        contr_rate = _contradiction_rate(texts, should_exclude)
        return {
            "size": len(docs),
            "must_satisfied": satisfied_must,
            "contradiction_present": has_contradictions,
            f"ndcg@{ndcg_k}": round(ndcg, 4),
            "contradiction_rate": round(contr_rate, 4),
        }

    result = {
        "id": example["id"],
        "query": query,
        "hybrid": compute_simple_metrics(hybrid_docs),
    }
    if trace:
        result["trace"] = trace
        # Eval gate: if SPEC route and must-haves exist, ensure guardrail note present when unmet
        route = trace.get("route")
        musts = trace.get("must_haves", [])
        if route == "SPEC" and musts:
            # derive unmet by checking must_satisfied
            if not result["hybrid"]["must_satisfied"]:
                note = trace.get("guardrail_note", "")
                result["hybrid"]["guardrail_note"] = note or "MISSING_GUARDRAIL_NOTE"
    return result


def sweep_parameters() -> List[Dict]:
    """Grid of parameter combinations to try."""
    rrf_constants = [30, 60, 90]
    keep_ks = [40, 60, 80]
    contradiction_thresholds = [0.2, 0.3, 0.4]

    grid = []
    for rrf_c in rrf_constants:
        for keep_k in keep_ks:
            for cth in contradiction_thresholds:
                grid.append(
                    {
                        "RRF_CONSTANT": rrf_c,
                        "RRF_KEEP_K": keep_k,
                        "CONTRADICTION_THRESHOLD": cth,
                    }
                )
    return grid


def main():
    # Lazy import after path setup
    from rag.retriever import ExcelRetriever
    from env_loader import load_environment_vars

    load_environment_vars()
    examples = load_examples()
    print(f"Running Router eval on {len(examples)} queries...", flush=True)

    # Initialize retriever once; override runtime config on the instance per sweep
    excel = ExcelRetriever(
        data_dir=str(ROOT / "data_source"), openai_api_key=os.getenv("OPENAI_API_KEY")
    )

    # Run a single, representative parameter set for a fast eval
    param_grid = [
        {"RRF_CONSTANT": 60.0, "RRF_KEEP_K": 60, "CONTRADICTION_THRESHOLD": 0.3}
    ]

    results: List[Dict] = []
    for params in param_grid:
        if hasattr(excel, "_cfg_rrf_constant"):
            excel._cfg_rrf_constant = params["RRF_CONSTANT"]  # type: ignore
        if hasattr(excel, "_cfg_rrf_keep_k"):
            excel._cfg_rrf_keep_k = params["RRF_KEEP_K"]  # type: ignore
        if hasattr(excel, "_cfg_contradiction_thresh"):
            excel._cfg_contradiction_thresh = params["CONTRADICTION_THRESHOLD"]  # type: ignore

        evals: List[Dict] = []
        for ex in examples:
            ev = evaluate_example(excel, ex, k=8, ndcg_k=10)
            evals.append(ev)
            print(
                f"- {ev['id']}: ndcg@10={ev['hybrid']['ndcg@10']} contr_rate={ev['hybrid']['contradiction_rate']} must={ev['hybrid']['must_satisfied']}",
                flush=True,
            )

        summary = {
            "avg_hybrid_ndcg@10": round(
                sum(ev["hybrid"]["ndcg@10"] for ev in evals) / len(evals), 4
            ),
            "avg_hybrid_contradiction_rate": round(
                sum(ev["hybrid"]["contradiction_rate"] for ev in evals) / len(evals), 4
            ),
            "hybrid_must_coverage": f"{sum(1 for ev in evals if ev['hybrid']['must_satisfied'])}/{len(evals)}",
        }

        results.append({"params": params, "evals": evals, "summary": summary})

    print(json.dumps({"sweep_results": results}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback

        print(f"Eval failed: {e}")
        traceback.print_exc()
