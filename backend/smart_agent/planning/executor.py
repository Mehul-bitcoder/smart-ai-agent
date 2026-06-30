from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
import time
from concurrent.futures import ThreadPoolExecutor, Future

from .types import ExecutionPlan, ExecutionResult, ExecutionStep
from smart_agent.memory.store import SessionMemory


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
        # Background pool for long-running optional tasks (e.g., followups)
        self._bg_pool = ThreadPoolExecutor(max_workers=4)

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
        followups_future: Optional[Future] = None

        for step in plan.steps:
            start = time.time()
            status = "ok"
            self._log(f"start action={step.action}")
            try:
                if step.action == "route":
                    # Single-call fast path for greetings/help: classify + respond + followups
                    result = self.toolset["classify_or_greet"](query, session_id)
                    logs.append("routed")
                    artifacts["analysis"] = result.get("analysis", {})
                    response_text = result.get("message", "")
                    final_response = self.toolset["build_final_response"](
                        query,
                        result.get("intent", "greeting"),
                        result.get("entities", {}),
                        [],
                        response_text,
                        session_id,
                    )
                    # Attach followups if returned - only in enhancements for consistency
                    if isinstance(final_response, dict) and result.get(
                        "follow_up_questions"
                    ):
                        # Only put in enhancements for consistency
                        final_response.setdefault("enhancements", {})
                        final_response["enhancements"]["follow_up_questions"] = result[
                            "follow_up_questions"
                        ]
                        artifacts["followups"] = result["follow_up_questions"]
                    artifacts["final_response"] = final_response
                    logs.append("responded")
                    # Short-circuit for lightweight intents
                    intent_fast = str(result.get("intent", "")).lower()
                    if intent_fast in {"greeting", "help", "clarification"}:
                        # Record timing for the route step and return immediately
                        dur = time.time() - start
                        print(f"[timing] step {step.action}: {dur:.2f}s")
                        trace.append(
                            {
                                "action": step.action,
                                "duration_sec": round(dur, 4),
                                "status": status,
                                "info": {"short_circuit": True},
                            }
                        )
                        self._log(
                            f"done action={step.action} dur={dur:.3f}s status={status}"
                        )
                        artifacts["trace"] = trace
                        artifacts["logs"] = logs
                        return ExecutionResult(
                            response=final_response, artifacts=artifacts, logs=logs
                        )
                    continue
                if step.action == "analyze":
                    analysis = self.toolset["analyze"](
                        query, conversation_history, session_id
                    )
                    logs.append("analyzed")
                    artifacts["analysis"] = analysis
                    # Debug: record search terms used for retrieval
                    try:
                        st = (analysis or {}).get("search_terms") or []
                        self._log(f"analyze search_terms={st}")
                        logs.append(f"search_terms:{'|'.join([str(x) for x in st])}")
                    except Exception:
                        pass
                    # Router telemetry: capture attributes/paraphrases/terms if analyzer/router provides them
                    try:
                        router_guidance = {
                            "attributes": (analysis or {}).get("attributes"),
                            "paraphrases": (analysis or {}).get("paraphrases"),
                            "terms": (analysis or {}).get("terms"),
                        }
                        # Only add if any signal present
                        if any(v for v in router_guidance.values()):
                            artifacts["router_guidance"] = router_guidance
                            logs.append("router_guidance_captured")
                            # Inject router guidance into entities so retrieve can consume
                            try:
                                if isinstance(analysis.get("entities"), dict):
                                    ent = analysis["entities"]
                                    if router_guidance.get("attributes") is not None:
                                        ent["attributes"] = router_guidance[
                                            "attributes"
                                        ]
                                    if router_guidance.get("paraphrases") is not None:
                                        ent["paraphrases"] = router_guidance[
                                            "paraphrases"
                                        ]
                                    if router_guidance.get("terms") is not None:
                                        ent["terms"] = router_guidance["terms"]
                            except Exception:
                                pass
                    except Exception:
                        pass

                    # Propagate entities
                    ctx = self.toolset["get_context_manager"](session_id)
                    # Merge with session memory and tool-based propagation
                    mem = SessionMemory.get()
                    prior_entities = mem.get_entities(session_id)
                    merged = dict(prior_entities)
                    merged.update(analysis.get("entities", {}) or {})
                    propagated = self.toolset["propagate_entities"](merged, session_id)
                    final_entities = mem.merge_entities(session_id, propagated)
                    analysis["entities"] = final_entities

                    # Launch followups generation in background right after analysis to maximize overlap
                    try:
                        if (
                            "generate_followups" in self.toolset
                            and analysis is not None
                            and followups_future is None
                        ):
                            intent_bg = analysis.get("intent") or "blog_query"
                            entities_bg = analysis.get("entities") or {}
                            # We may not have retrieval yet; pass empty snippets for early start
                            retrieved_snippets_bg: List[Dict[str, Any]] = []
                            followups_future = self._bg_pool.submit(
                                self.toolset["generate_followups"],
                                query,
                                intent_bg,
                                entities_bg,
                                retrieved_snippets_bg,
                                session_id,
                            )
                            logs.append("followups_bg_started")
                    except Exception:
                        logs.append("followups_bg_error")

                elif step.action == "retrieve":
                    if not analysis:
                        raise RuntimeError("retrieve depends on analyze")
                    search_terms = analysis.get("search_terms") or [query]
                    entities = analysis.get("entities") or {}
                    intent = analysis.get("intent") or "blog_query"
                    # Strategy selection by intent (generic)
                    strategy = "blogs_hybrid"
                    if "product" in intent:
                        strategy = "products_hybrid"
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
                    # Quality gate: if weak retrieval, expand once (no hardcoding)
                    if (not retrieved or len(retrieved) < 1) and not expand:
                        # Use preferences and entities to expand terms generically
                        prefs = self.toolset["get_context_manager"](session_id)
                        # We don't introspect prefs here; rely on propagate/analyze to enrich entities
                        # Add intent token to search terms for broader recall
                        if intent and intent not in search_terms:
                            search_terms.append(intent)
                        retrieved = self.toolset["retrieve"](
                            search_terms, entities, intent
                        )
                    logs.append(f"retrieved:{len(retrieved)}")
                    artifacts["retrieved_content"] = retrieved
                    artifacts["strategy"] = strategy
                    # Debug: surface first two retrieved titles for observability
                    try:
                        titles = []
                        for it in (retrieved or [])[:2]:
                            t = it.get("title") or it.get("metadata", {}).get("title")
                            if t:
                                titles.append(str(t))
                        self._log(f"retrieved_titles={titles}")
                    except Exception:
                        pass
                    # Launch followups generation in background to overlap with respond
                    try:
                        if (
                            "generate_followups" in self.toolset
                            and analysis is not None
                            and followups_future is None
                        ):
                            intent_bg = analysis.get("intent") or "blog_query"
                            entities_bg = analysis.get("entities") or {}
                            retrieved_snippets_bg = retrieved[:5]
                            followups_future = self._bg_pool.submit(
                                self.toolset["generate_followups"],
                                query,
                                intent_bg,
                                entities_bg,
                                retrieved_snippets_bg,
                                session_id,
                            )
                            logs.append("followups_bg_started")
                    except Exception:
                        logs.append("followups_bg_error")

                elif step.action == "respond":
                    if analysis is None:
                        raise RuntimeError("respond depends on analyze")
                    intent = analysis.get("intent") or "blog_query"
                    entities = analysis.get("entities") or {}

                    # Prepare a helper to compute style_linking and optional product linking in parallel
                    def _run_style_linking_and_products() -> Dict[str, Any]:
                        result: Dict[str, Any] = {}
                        if "style_linking" in self.toolset and intent in (
                            "blog_query",
                            "design_advice",
                        ):
                            try:
                                style_out = self.toolset["style_linking"](
                                    entities=entities, passages=retrieved[:5]
                                )
                                # Coerce to structured dict
                                style_struct: Dict[str, Any]
                                if isinstance(style_out, dict) and style_out.get("raw"):
                                    import json as _json

                                    raw = style_out.get("raw", "")
                                    try:
                                        style_struct = _json.loads(raw)
                                    except Exception:
                                        style_struct = {"text": raw}
                                elif isinstance(style_out, dict):
                                    style_struct = style_out
                                else:
                                    style_struct = {"data": style_out}
                                result["style_linking"] = style_struct

                                # Optional product linking when filters present
                                filters = (
                                    style_struct.get("filters")
                                    if isinstance(style_struct, dict)
                                    else None
                                )
                                linked_products: List[Dict[str, Any]] = []
                                if filters and intent in (
                                    "product_search",
                                    "product_detail",
                                    "mixed",
                                ):
                                    try:
                                        if (
                                            "retrieve_products_by_filters"
                                            in self.toolset
                                        ):
                                            linked_products = self.toolset[
                                                "retrieve_products_by_filters"
                                            ](filters)
                                        elif "retrieve" in self.toolset:
                                            tokens: List[str] = []
                                            for v in filters.values():
                                                if isinstance(v, (list, tuple)):
                                                    tokens.extend([str(x) for x in v])
                                                elif isinstance(v, str):
                                                    tokens.append(v)
                                            search_terms = tokens or ["product"]
                                            linked_products = self.toolset["retrieve"](
                                                search_terms, entities, "product_search"
                                            )
                                    except Exception:
                                        linked_products = []
                                if linked_products:
                                    result["linked_products"] = linked_products
                            except Exception:
                                pass
                        return result

                    # Compute simple confidence signal before generation
                    retrieved_count = len(retrieved or [])
                    base_conf = (
                        0.85
                        if retrieved_count >= 3
                        else (
                            0.65
                            if retrieved_count == 2
                            else (0.45 if retrieved_count == 1 else 0.25)
                        )
                    )
                    # Penalize if SPEC intent but low evidence
                    if (
                        intent in ("product_detail", "product_search")
                        and retrieved_count < 1
                    ):
                        base_conf = min(base_conf, 0.2)
                    # Parallelize response generation, complements, style compatibility, and style linking
                    resp_future: Optional[Future] = None
                    comp_future: Optional[Future] = None
                    compat_future: Optional[Future] = None
                    style_future: Optional[Future] = None
                    with ThreadPoolExecutor(max_workers=3) as exec_pool:
                        try:
                            resp_future = exec_pool.submit(
                                self.toolset["generate_response"],
                                query,
                                intent,
                                entities,
                                retrieved,
                                session_id,
                            )
                        except Exception:
                            resp_future = None
                        try:
                            if "generate_complements" in self.toolset:
                                comp_future = exec_pool.submit(
                                    self.toolset["generate_complements"],
                                    query,
                                    intent,
                                    entities,
                                    retrieved[:5],
                                    session_id,
                                )
                        except Exception:
                            comp_future = None
                        try:
                            if "compute_style_compatibility" in self.toolset:
                                compat_future = exec_pool.submit(
                                    self.toolset["compute_style_compatibility"],
                                    entities,
                                    retrieved[:5],
                                )
                        except Exception:
                            compat_future = None
                        try:
                            style_future = self._bg_pool.submit(
                                _run_style_linking_and_products
                            )
                        except Exception:
                            style_future = None

                        # Wait only for the main response; others will be attached when ready
                        if resp_future is not None:
                            response_text = resp_future.result()
                        else:
                            response_text = self.toolset["generate_response"](
                                query, intent, entities, retrieved, session_id
                            )

                    # Guard: if LLM returned an empty/too-short response, synthesize a minimal helpful reply
                    try:
                        # Respect feature flag to avoid rule-based synthesis
                        from config.feature_flags import ALLOW_MINIMAL_SYNTHESIS

                        if (
                            not response_text or len(str(response_text).strip()) < 40
                        ) and ALLOW_MINIMAL_SYNTHESIS:
                            top_titles = [
                                (it.get("title") or it.get("metadata", {}).get("title"))
                                for it in (retrieved or [])
                                if isinstance(it, dict)
                            ]
                            top_titles = [t for t in top_titles if t][:3]
                            tips = (
                                ", ".join([t for t in top_titles])
                                or "our curated articles"
                            )
                            room = entities.get("room") or "your space"
                            response_text = (
                                f"Here are some quick ideas for {room} inspired by {tips}. "
                                f"Try mixing textures, layering lighting, and balancing your color palette."
                            )
                    except Exception:
                        pass

                    final_response = self.toolset["build_final_response"](
                        query, intent, entities, retrieved, response_text, session_id
                    )
                    # Collect parallel style_linking/products if available and attach
                    try:
                        if style_future is not None:
                            style_payload = style_future.result()
                            if style_payload.get("style_linking"):
                                artifacts["style_linking"] = style_payload[
                                    "style_linking"
                                ]
                                if isinstance(final_response, dict):
                                    final_response["style_linking"] = artifacts[
                                        "style_linking"
                                    ]
                            if style_payload.get("linked_products"):
                                artifacts["linked_products"] = style_payload[
                                    "linked_products"
                                ]
                                if isinstance(final_response, dict):
                                    final_response["linked_products"] = artifacts[
                                        "linked_products"
                                    ]
                    except Exception:
                        pass
                    # Collect parallel complements result if available
                    try:
                        if comp_future is not None:
                            complements = comp_future.result()
                            artifacts["complements"] = complements
                            if isinstance(final_response, dict):
                                final_response.setdefault("meta", {})
                                final_response["meta"]["complements"] = complements
                            logs.append("complements_generated")
                    except Exception:
                        logs.append("complements_error")
                    # Collect parallel style compatibility result if available
                    try:
                        if compat_future is not None:
                            compat = compat_future.result()
                            artifacts["style_compatibility"] = compat
                            if isinstance(final_response, dict):
                                final_response.setdefault("meta", {})
                                final_response["meta"]["style_compatibility"] = compat
                            logs.append("style_compatibility_added")
                    except Exception:
                        logs.append("style_compatibility_error")
                    # Attach confidence and graceful degradation note when weak evidence
                    try:
                        if isinstance(final_response, dict):
                            final_response.setdefault("meta", {})
                            final_response["meta"]["confidence"] = round(
                                float(base_conf), 2
                            )
                            if base_conf <= 0.3:
                                final_response["meta"][
                                    "degrade_note"
                                ] = "Results are limited; offering general guidance. Try refining your request or adding details."
                    except Exception:
                        pass
                    logs.append("responded")
                    artifacts["response_text"] = response_text
                    artifacts["final_response"] = final_response

                elif step.action == "followup":
                    # Optional concise follow-up generator; attach to final response if available
                    try:
                        if followups_future is not None:
                            followups = followups_future.result()
                        elif (
                            "generate_followups" in self.toolset
                            and analysis is not None
                        ):
                            intent = analysis.get("intent") or "blog_query"
                            entities = analysis.get("entities") or {}
                            retrieved_snippets = retrieved[:5]
                            followups = self.toolset["generate_followups"](
                                query=query,
                                intent=intent,
                                entities=entities,
                                retrieved=retrieved_snippets,
                                session_id=session_id,
                            )
                            artifacts["followups"] = followups
                            if isinstance(final_response, dict):
                                final_response.setdefault("meta", {})
                                final_response["meta"]["followups"] = followups
                            logs.append("followups_generated")
                        else:
                            logs.append("followups_skipped")
                    except Exception:
                        logs.append("followups_error")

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
                print(f"[timing] step {step.action}: {dur:.2f}s")
                trace.append(
                    {
                        "action": step.action,
                        "duration_sec": round(dur, 4),
                        "status": status,
                        "info": {
                            "retrieved_count": (
                                len(retrieved) if step.action == "retrieve" else None
                            ),
                            "bg_followups": (
                                True
                                if step.action == "retrieve"
                                and "followups_bg_started" in logs
                                else False
                            ),
                        },
                    }
                )
                self._log(f"done action={step.action} dur={dur:.3f}s status={status}")

        artifacts["trace"] = trace
        artifacts["logs"] = logs
        return ExecutionResult(response=final_response, artifacts=artifacts, logs=logs)
