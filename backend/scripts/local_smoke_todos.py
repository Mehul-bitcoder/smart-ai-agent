from __future__ import annotations

"""
Local smoke tests for recently added features:
- Proactive guidance: follow-up generation in Planner/Executor flow
- Feedback learning: adaptive route weight APIs in SessionMemory

This script avoids network/LLM calls by mocking toolset functions.
Run: python scripts/local_smoke_todos.py
"""

from typing import Any, Dict, List

import sys
from pathlib import Path

# Ensure project root is on sys.path when invoked directly
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from smart_agent.planning.orchestrator import PlannerExecutorCriticOrchestrator
from smart_agent.planning.types import ValidationResult
from smart_agent.memory.store import SessionMemory


def mock_analyze(
    query: str, conversation_history: str, session_id: str
) -> Dict[str, Any]:
    return {
        "intent": "blog_query",
        "entities": {"room": "living room", "style": "modern", "color": "blue"},
        "search_terms": [query, "modern living room", "blue decor"],
    }


def mock_propagate_entities(
    entities: Dict[str, Any], session_id: str
) -> Dict[str, Any]:
    # Pretend we enrich with brand preference from memory
    entities = dict(entities)
    entities.setdefault("brand", "BH")
    return entities


def mock_retrieve(
    search_terms: List[str], entities: Dict[str, Any], intent: str
) -> List[Dict[str, Any]]:
    # Return small dummy set; avoid any external calls
    return [
        {"id": "doc1", "title": "Modern Living Room Ideas", "score": 0.9},
        {"id": "doc2", "title": "Blue Accents in Decor", "score": 0.8},
    ]


def mock_generate_response(
    query: str,
    intent: str,
    entities: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
    session_id: str,
) -> str:
    return f"Answer about {entities.get('style')} {entities.get('room')} with {len(retrieved)} refs."


def mock_build_final_response(
    query: str,
    intent: str,
    entities: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
    response: str,
    session_id: str,
) -> Dict[str, Any]:
    return {
        "text": response,
        "intent": intent,
        "entities": entities,
        "retrieved_count": len(retrieved),
        "meta": {},
    }


def mock_generate_followups(
    query: str,
    intent: str,
    entities: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
    session_id: str,
):
    # Return concise, diverse follow-ups
    return [
        "What budget should we target?",
        "Which size fits your space?",
        "Prefer minimalist or cozy look?",
    ]


def mock_generate_complements(
    query: str,
    intent: str,
    entities: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
    session_id: str,
):
    # Complementary suggestions (non-questions) to guide next steps
    return [
        "Consider warm lighting to balance cool blue accents",
        "Pair a natural wood coffee table for contrast",
    ]


def mock_compute_style_compatibility(
    entities: Dict[str, Any], passages: List[Dict[str, Any]]
):
    # Minimal, deterministic compatibility map for smoke test
    style = entities.get("style", "unknown")
    return {
        "base_style": style,
        "compatible_with": ["scandinavian", "minimal"],
        "confidence": 0.72,
    }


def run_followup_flow_smoke() -> None:
    toolset = {
        "analyze": mock_analyze,
        "propagate_entities": mock_propagate_entities,
        "retrieve": mock_retrieve,
        "generate_response": mock_generate_response,
        "build_final_response": mock_build_final_response,
        "get_context_manager": lambda sid: {},
        "generate_followups": mock_generate_followups,
        "generate_complements": mock_generate_complements,
        "compute_style_compatibility": mock_compute_style_compatibility,
    }
    orch = PlannerExecutorCriticOrchestrator(toolset=toolset, max_retries=0)

    # Stub critic to always validate in smoke test
    class _StubCritic:
        def validate(self, exec_result, query):
            return ValidationResult(is_valid=True, feedback="", metrics={})

    orch.critic = _StubCritic()
    out = orch.run("ideas for living room with blue theme", session_id="smoke")
    assert out["ok"] is True, "Orchestrator did not return ok=True"
    final = out["final"] or {}
    followups = ((final or {}).get("meta") or {}).get("followups")
    assert (
        followups and isinstance(followups, list) and len(followups) >= 2
    ), "Followups missing from final response"
    # Phase 2 hooks should attach to meta
    complements = ((final or {}).get("meta") or {}).get("complements")
    assert (
        complements and isinstance(complements, list) and len(complements) >= 1
    ), "Complements missing from final response"
    compat = ((final or {}).get("meta") or {}).get("style_compatibility")
    assert (
        compat and isinstance(compat, dict) and "compatible_with" in compat
    ), "Style compatibility missing from final response"
    print("[OK] Follow-ups:", followups)
    print("[OK] Complements:", complements)
    print("[OK] Style compatibility:", compat)


def run_feedback_learning_smoke() -> None:
    mem = SessionMemory.get()
    # Check defaults
    w_style_before = mem.get_route_weights("STYLE")
    w_spec_before = mem.get_route_weights("SPEC")
    # Apply feedback leaning dense for STYLE and bm25 for SPEC
    mem.record_weight_feedback(route="STYLE", preferred="dense", strength=1.0)
    mem.record_weight_feedback(route="SPEC", preferred="bm25", strength=1.0)
    w_style_after = mem.get_route_weights("STYLE")
    w_spec_after = mem.get_route_weights("SPEC")
    assert (
        w_style_after["dense"] > w_style_before["dense"]
    ), "STYLE dense weight did not increase"
    assert (
        w_spec_after["bm25"] > w_spec_before["bm25"]
    ), "SPEC bm25 weight did not increase"
    print(
        "[OK] Feedback learning updated weights:",
        {"STYLE": w_style_after, "SPEC": w_spec_after},
    )


if __name__ == "__main__":
    run_followup_flow_smoke()
    run_feedback_learning_smoke()
    print("All local smoke tests passed.")
