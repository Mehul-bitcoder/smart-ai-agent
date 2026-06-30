from __future__ import annotations

from typing import Any, Dict, List

from .types import ExecutionPlan, ExecutionStep


class SmartPlanner:
    """Minimal planner for Phase 2.

    Emits a small, deterministic plan that maps to existing orchestrator helpers.
    """

    def create_plan(self, query: str, context: Dict[str, Any]) -> ExecutionPlan:
        """Create a plan. If the analyzer (context) indicates greeting/help intents,
        short-circuit to a minimal plan for fast response.
        """
        # Always begin with a routing step. The executor will short-circuit
        # greeting/help intents, or provide cached analysis for downstream.
        steps: List[ExecutionStep] = [
            ExecutionStep("route", {"query": query}),
            ExecutionStep("analyze", {"query": query}),
            ExecutionStep("retrieve", {}),
            ExecutionStep("respond", {}),
            ExecutionStep("followup", {}),
            ExecutionStep("validate", {}),
        ]
        return ExecutionPlan(steps=steps, metadata={"version": "v0.1"})

    def revise_plan(self, plan: ExecutionPlan, feedback: str) -> ExecutionPlan:
        # Heuristic revise: react to critic feedback to improve retrieval
        needs_more_evidence = any(
            kw in (feedback or "")
            for kw in [
                "no_evidence_for_request",
                "insufficient_product_evidence",
                "thin_explanation",
            ]
        )

        revised_steps: List[ExecutionStep] = []
        for step in plan.steps:
            if step.action == "retrieve":
                params = dict(step.params)
                params["boost_attributes"] = True
                if needs_more_evidence:
                    params["expand_query_terms"] = True
                revised_steps.append(ExecutionStep("retrieve", params))
            else:
                revised_steps.append(step)

        # Carry forward metadata with revision reason
        meta = dict(plan.metadata or {})
        meta["revised"] = True
        meta["reason"] = feedback
        return ExecutionPlan(steps=revised_steps, metadata=meta)
