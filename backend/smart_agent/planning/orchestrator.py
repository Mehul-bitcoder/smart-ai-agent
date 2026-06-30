from __future__ import annotations

from typing import Any, Dict, Tuple

from .planner import SmartPlanner
from .executor import SmartExecutor
from .critic import SmartCritic
from .types import ExecutionPlan, ExecutionResult, ValidationResult


class PlannerExecutorCriticOrchestrator:
    """Planner → Executor → Critic retry loop (bounded, generic).

    Responsibilities:
    - Create an initial plan from the Planner
    - Execute plan via Executor (using injected toolset)
    - Validate via Critic
    - If invalid, revise plan using Critic feedback and retry (bounded)
    - Return final response, trace and validator metrics
    """

    def __init__(
        self,
        toolset: Dict[str, Any],
        max_retries: int = 2,
        logger: Any | None = None,
    ) -> None:
        self.planner = SmartPlanner()
        self.executor = SmartExecutor(toolset=toolset, logger=logger)
        self.critic = SmartCritic()
        self.max_retries = max(0, int(max_retries))
        self.logger = logger

    def _log(self, msg: str) -> None:
        if self.logger:
            try:
                self.logger.info(f"[ORCH] {msg}")
            except Exception:
                pass

    def run(
        self, query: str, session_id: str = "default", conversation_history: str = ""
    ) -> Dict[str, Any]:
        import time

        start_time = time.time()

        runtime = {
            "query": query,
            "session_id": session_id,
            "conversation_history": conversation_history,
        }

        plan_start = time.time()
        # IMPORTANT: Avoid any blocking LLM calls before plan creation.
        # Use a simple heuristic to detect obvious greetings and let the executor
        # handle the rest with minimal steps.
        ql = (query or "").lower()
        quick_intent = (
            "greeting"
            if any(
                token in ql
                for token in [
                    "hi",
                    "hello",
                    "hey",
                    "good morning",
                    "good evening",
                    "how are you",
                    "how is your day",
                    "what's up",
                ]
            )
            and len(ql) < 80
            else ""
        )

        plan: ExecutionPlan = self.planner.create_plan(
            query, context={"intent": quick_intent}
        )
        plan_time = time.time() - plan_start
        print(f"[timing] planner: {plan_time:.2f}s")

        attempts: list[Dict[str, Any]] = []

        for attempt in range(self.max_retries + 1):
            self._log(f"attempt={attempt}")

            # Execute
            exec_start = time.time()
            exec_result: ExecutionResult = self.executor.execute(plan, runtime)
            exec_time = time.time() - exec_start
            print(f"[timing] executor attempt {attempt}: {exec_time:.2f}s")

            # Validate
            critic_start = time.time()
            validation: ValidationResult = self.critic.validate(exec_result, query)
            critic_time = time.time() - critic_start
            print(f"[timing] critic attempt {attempt}: {critic_time:.2f}s")

            attempts.append(
                {
                    "attempt": attempt,
                    "plan": plan,
                    "exec_logs": exec_result.logs,
                    "artifacts": exec_result.artifacts,
                    "validation": validation,
                }
            )

            if validation.is_valid:
                # Success path
                total_time = time.time() - start_time
                print(f"[timing] TOTAL: {total_time:.2f}s (success)")
                return {
                    "ok": True,
                    "final": exec_result.response,
                    "metrics": validation.metrics,
                    "attempts": attempts,
                }

            # Retry decision (bounded): only retry on critical failures
            if not validation.is_valid:
                fb = (validation.feedback or "").lower()
                critical = any(
                    key in fb
                    for key in [
                        "no_evidence_for_request",
                        "contradiction",
                        "missing_final_response",
                    ]
                )
                if critical and attempt < self.max_retries:
                    feedback = validation.feedback or ""
                    plan = self.planner.revise_plan(plan, feedback)
                    continue

        # Exhausted retries
        last = attempts[-1] if attempts else {}
        return {
            "ok": False,
            "final": last.get("artifacts", {}).get("final_response"),
            "metrics": getattr(last.get("validation", {}), "metrics", {}),
            "attempts": attempts,
        }

    def health_check(self) -> Dict[str, Any]:
        """Basic health status for orchestrator and components."""
        try:
            status = {
                "status": "healthy",
                "components": {
                    "planner": self.planner.__class__.__name__,
                    "executor": self.executor.__class__.__name__,
                    "critic": self.critic.__class__.__name__,
                },
                "max_retries": self.max_retries,
            }
            return status
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}
