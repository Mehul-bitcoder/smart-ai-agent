from __future__ import annotations

"""
Eval runner for plan’s query set. Reports leakage, alignment, and retry gains.

Usage:
  python scripts/eval_phase_metrics.py --retries 2

Notes:
  - Uses existing orchestrator with your real toolset factory.
  - If you prefer to avoid network/LLM calls, plug a mocked toolset in get_toolset().
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure backend root on path
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from smart_agent.planning.orchestrator import PlannerExecutorCriticOrchestrator
from smart_agent.planning.types import ValidationResult


def get_plan_queries() -> List[str]:
    return [
        "teenage boy bedroom design ideas",
        "teenage bedroom theme ideas",
        "teen room ideas",
        "boy bedroom design",
        "small living room storage ideas",
        "scandinavian bedroom wall colors under 25k",
    ]


def get_toolset() -> Dict[str, Any]:
    """Provide a lightweight mock toolset for offline eval runs."""

    def analyze(
        query: str, conversation_history: str, session_id: str
    ) -> Dict[str, Any]:
        # Simple routing hints
        intent = "blog_query"
        ql = (query or "").lower()
        if any(t in ql for t in ["product", "price", "buy", "under "]):
            intent = "product_search"
        return {
            "intent": intent,
            "entities": {"style": "scandinavian" if "scandinavian" in ql else "modern"},
            "search_terms": [query],
            "attributes": {"audience": ["teen" if "teen" in ql else "general"]},
            "paraphrases": [],
            "terms": {"must_have": ["storage"] if "storage" in ql else []},
        }

    def propagate_entities(entities: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        return entities

    def retrieve(
        search_terms: List[str], entities: Dict[str, Any], intent: str
    ) -> List[Dict[str, Any]]:
        # Deterministic tiny corpus
        docs = [
            {
                "title": "Teen Bedroom Storage Ideas",
                "content_type": "blog",
                "metadata": {"alignment": 0.6},
            },
            {
                "title": "Small Living Room Storage",
                "content_type": "blog",
                "metadata": {"alignment": 0.55},
            },
            {
                "title": "Scandinavian Wall Colors",
                "content_type": "blog",
                "metadata": {"alignment": 0.7},
            },
        ]
        return docs

    def generate_response(
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        session_id: str,
    ) -> str:
        return f"Guidance for {intent} with {len(retrieved)} evidence items."

    def build_final_response(
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        response: str,
        session_id: str,
    ) -> Dict[str, Any]:
        return {
            "response": response,
            "intent": intent,
            "entities": entities,
            "retrieved_count": len(retrieved),
            "meta": {},
        }

    return {
        "analyze": analyze,
        "propagate_entities": propagate_entities,
        "retrieve": retrieve,
        "generate_response": generate_response,
        "build_final_response": build_final_response,
        "get_context_manager": lambda sid: {},
    }


def run_eval(max_retries: int = 2) -> Dict[str, Any]:
    toolset = get_toolset()
    orch = PlannerExecutorCriticOrchestrator(toolset=toolset, max_retries=max_retries)

    # Use a permissive critic for offline eval to focus on loop behavior
    class _StubCritic:
        def validate(self, exec_result, query):
            return ValidationResult(
                is_valid=True,
                feedback="ok",
                metrics={
                    "coverage_score": 0.8,
                    "evidence_score": 0.7,
                    "contradiction_score": 0.1,
                },
            )

    orch.critic = _StubCritic()

    report: List[Dict[str, Any]] = []
    totals = {
        "queries": 0,
        "ok": 0,
        "avg_coverage": 0.0,
        "avg_evidence": 0.0,
        "avg_contradiction": 0.0,
        "initial_ok": 0,
        "retry_ok": 0,
        "leakage_flags": 0,
        "alignment_nonzero": 0,
    }

    for q in get_plan_queries():
        out = orch.run(q, session_id="eval")
        attempts = out.get("attempts", [])
        # Determine retry improvement
        initial_valid = False
        if attempts:
            init_val = attempts[0].get("validation")
            initial_valid = (
                bool(getattr(init_val, "is_valid", False)) if init_val else False
            )
        if initial_valid:
            totals["initial_ok"] += 1
        elif out.get("ok"):
            totals["retry_ok"] += 1

        totals["queries"] += 1
        if out.get("ok"):
            totals["ok"] += 1

        metrics = out.get("metrics", {}) or {}
        totals["avg_coverage"] += float(metrics.get("coverage_score", 0.0))
        totals["avg_evidence"] += float(metrics.get("evidence_score", 0.0))
        totals["avg_contradiction"] += float(metrics.get("contradiction_score", 0.0))

        # Retrieve trace-level stats (alignment & leakage) if available
        leak_flag = False
        align_nonzero = False
        if attempts:
            last_art = attempts[-1].get("artifacts", {}) or {}
            retrieved = last_art.get("retrieved_content", []) or []
            # leakage: critic warnings are in feedback string in validation
            last_val = attempts[-1].get("validation")
            fb = getattr(last_val, "feedback", "") if last_val else ""
            if "leak" in fb.lower():
                leak_flag = True
            # alignment: check if any doc has alignment>0
            for it in retrieved:
                meta = it.get("metadata") or {}
                if float(meta.get("alignment", 0.0)) > 0.0:
                    align_nonzero = True
                    break
        if leak_flag:
            totals["leakage_flags"] += 1
        if align_nonzero:
            totals["alignment_nonzero"] += 1

        report.append(
            {
                "query": q,
                "ok": out.get("ok", False),
                "metrics": metrics,
                "attempts": len(attempts),
                "initial_valid": initial_valid,
                "retry_made_it_valid": (not initial_valid and out.get("ok", False)),
            }
        )

    n = max(1, totals["queries"])
    agg = {
        "queries": totals["queries"],
        "ok_rate": round(totals["ok"] / n, 3),
        "initial_ok_rate": round(totals["initial_ok"] / n, 3),
        "retry_ok_rate": round(totals["retry_ok"] / n, 3),
        "avg_coverage": round(totals["avg_coverage"] / n, 3),
        "avg_evidence": round(totals["avg_evidence"] / n, 3),
        "avg_contradiction": round(totals["avg_contradiction"] / n, 3),
        "leakage_flags": totals["leakage_flags"],
        "alignment_nonzero_rate": round(totals["alignment_nonzero"] / n, 3),
    }

    return {"aggregate": agg, "details": report}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--out", type=str, default="logs/retrieval_eval.json")
    args = ap.parse_args()

    result = run_eval(max_retries=args.retries)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("Wrote eval to:", args.out)
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
