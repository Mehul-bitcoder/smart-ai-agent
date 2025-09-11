from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
import time

from .types import ExecutionPlan, ExecutionResult, ExecutionStep


class SmartExecutor:
    """Executes planning steps using injected tool callbacks.

    Expected tools in toolset:
    - analyze(query, conversation_history, session_id) -> Dict
    - propagate_entities(entities, session_id) -> Dict
    - retrieve(search_terms, entities, intent) -> List[Dict]
    - generate_response(query, intent, entities, retrieved_content, session_id) -> str
    - build_final_response(query, intent, entities, retrieved_content, response, session_id) -> Dict
    - get_context_manager(session_id) -> Any
    """

    def __init__(
        self, toolset: Dict[str, Callable[..., Any]], logger: Any | None = None
    ):
        self.toolset = toolset
        self.logger = logger

    def _log(self, message: str) -> None:
        if self.logger:
            try:
                self.logger.info(f"[EXECUTOR] {message}")
            except Exception:
                pass

    def execute(self, plan: ExecutionPlan, runtime: Dict[str, Any]) -> ExecutionResult:
        logs: List[str] = []
        artifacts: Dict[str, Any] = {}
        trace: List[Dict[str, Any]] = []

        query: str = runtime["query"]
        session_id: str = runtime.get("session_id", "default")
        conversation_history: str = runtime.get("conversation_history", "")

        analysis: Optional[Dict[str, Any]] = None
        retrieved: List[Dict[str, Any]] = []
        response_text: Optional[str] = None
        final_response: Optional[Dict[str, Any]] = None

        for step in plan.steps:
            start = time.time()
            status = "ok"
            self._log(f"start action={step.action}")
            try:
                if step.action == "analyze":
                    analysis = self.toolset["analyze"](
                        query, conversation_history, session_id
                    )
                    logs.append("analyzed")
                    artifacts["analysis"] = analysis

                    # Propagate entities
                    ctx = self.toolset["get_context_manager"](session_id)
                    analysis["entities"] = self.toolset["propagate_entities"](
                        analysis.get("entities", {}), session_id
                    )

                elif step.action == "retrieve":
                    if not analysis:
                        raise RuntimeError("retrieve depends on analyze")
                    search_terms = analysis.get("search_terms") or [query]
                    entities = analysis.get("entities") or {}
                    intent = analysis.get("intent") or "blog_query"
                    boost = (
                        step.params.get("boost_attributes") if step.params else False
                    )
                    expand = (
                        step.params.get("expand_query_terms") if step.params else False
                    )
                    if boost:
                        # Prepend simple attribute strings into search terms
                        for k, v in list(entities.items()):
                            if v and isinstance(v, str) and v not in search_terms:
                                search_terms.insert(0, v)
                    if expand:
                        # Add simple expansions from entities keys and intent for broader search
                        for key in ["room", "style", "product_type", "brand"]:
                            val = entities.get(key)
                            if val and isinstance(val, str) and val not in search_terms:
                                search_terms.append(val)
                        if intent and intent not in search_terms:
                            search_terms.append(intent)
                    retrieved = self.toolset["retrieve"](search_terms, entities, intent)
                    logs.append(f"retrieved:{len(retrieved)}")
                    artifacts["retrieved_content"] = retrieved

                elif step.action == "respond":
                    if analysis is None:
                        raise RuntimeError("respond depends on analyze")
                    intent = analysis.get("intent") or "blog_query"
                    entities = analysis.get("entities") or {}
                    response_text = self.toolset["generate_response"](
                        query, intent, entities, retrieved, session_id
                    )
                    final_response = self.toolset["build_final_response"](
                        query, intent, entities, retrieved, response_text, session_id
                    )
                    logs.append("responded")
                    artifacts["response_text"] = response_text
                    artifacts["final_response"] = final_response

                elif step.action == "validate":
                    # Nothing to do here; the critic will validate artifacts
                    logs.append("validated")

                else:
                    logs.append(f"skipped_unknown_action:{step.action}")

            except Exception as e:
                status = "error"
                self._log(f"error action={step.action} err={e}")
                raise
            finally:
                dur = time.time() - start
                trace.append(
                    {
                        "action": step.action,
                        "duration_sec": round(dur, 4),
                        "status": status,
                        "info": {
                            "retrieved_count": (
                                len(retrieved) if step.action == "retrieve" else None
                            ),
                        },
                    }
                )
                self._log(f"done action={step.action} dur={dur:.3f}s status={status}")

        artifacts["trace"] = trace
        artifacts["logs"] = logs
        return ExecutionResult(response=final_response, artifacts=artifacts, logs=logs)
