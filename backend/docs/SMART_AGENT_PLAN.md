# Smart Decor Agent – Planner → Executor → Critic (Agentic RAG)

Goal: Transform the assistant into a domain-aware, planner-driven, self-correcting agent that delivers reliable, conversational home-decor recommendations.

## Architecture Overview

- Router (LLM function-calling): Extracts attributes, paraphrases, and terms; decides route; emits tool_calls
- Retriever: Hybrid dense fusion + semantic alignment (generic, LLM-driven); no hardcoded rules
- Planner → Executor → Critic loop: Plans actions, executes tools, validates outcomes, revises when needed
- Memory: Session entities, short-term context, emerging user preferences
- Observability: Telemetry for attributes/paraphrases/terms, per-result scores, trace

## Phase 1 – Agentic Loop Completion (Now)

1. Router → Retriever coupling

- Ensure Router function-call emits: attributes, paraphrases, terms
- Pass these to search_knowledge(query, k, attributes, paraphrases, terms)

2. Telemetry & Debug

- Log Router guidance (attributes/paraphrases/terms) in blog search results
- Capture top-k results and alignment scores

3. Complete Planner → Critic → Revise

- Wire SmartPlanner.revise_plan() to Critic feedback and re-run retrieval when flagged
- Add retry orchestration: if Critic says low evidence/coverage → revise plan and re-execute

Success criteria

- Stable Router JSON (no parse issues)
- Attributes clearly affect retrieval (logged)
- Critic-triggered retry improves results on weak first pass

## Phase 2 – Domain Intelligence (Short-Term)

1. Style and compatibility intelligence

- LLM-inferred style compatibility matrix
- Product-advice linking: when advice mentions a design element → map to product facets

2. Proactive guidance

- Follow-up question generator (LLM prompts)
- Complementary suggestions based on style/constraints

3. Retrieval intelligence

- Optional BM25 fusion (RRF) to guarantee exact-term recall (config-gated)
- Optional cross-encoder re-ranking for top-50 → top-15 (config-gated)

Success criteria

- Lower leakage for audience-specific queries (measured)
- Higher alignment scores and better user-perceived relevance

### Status (Implemented)

- Follow-up question generator step in Planner/Executor (via optional `generate_followups` tool)
- Complementary suggestions hook in Executor (optional `generate_complements` tool)
- Product–advice linking hook (optional `style_linking` and product filters)
- Hybrid retrieval with RRF, optional reranker, alignment scoring, facet backoff

### Optional Enhancements (Next Up)

- Enable real eval with `scripts/eval_phase_metrics.py` wired to real toolset and `SmartCritic`
- Feed live signals to trends/weights: call `record_trend_event` and `record_weight_feedback`
- Surface UI affordances: chips for `meta.followups`, subtle tips for `meta.complements`, render `linked_products`
- Ensure Router emits `attributes/paraphrases/terms` into `analysis` for telemetry in `artifacts.router_guidance`
- Add integration tests for followups/complements presence, trend boosts, adaptive BM25/Dense weights
- Simple style compatibility cache/model to refine `style_linking` filters
- Persist `SessionMemory` (e.g., Redis/SQLite) for durability

## Phase 3 – Memory & Learning (Mid-Term)

1. Memory stack

- Session entity propagation and durable preferences (style, budget)
- Multi-turn constraint accumulation and conflict resolution

2. Feedback learning

- Capture user satisfaction (implicit/explicit) and tune weights accordingly

3. Performance intelligence

- Confidence-based responses and graceful degradation

Success criteria

- Better continuity across turns; fewer clarifications needed
- Improved retrieval and response quality over recurring sessions

## End-to-End Agentic RAG (Target Flow after Phase 3)

We will standardize on the Planner → Executor → Critic loop using `smart_agent.planning.orchestrator.PlannerExecutorCriticOrchestrator` as the primary entrypoint. The legacy OpenAI orchestrator path remains optional.

### Runtime Flow

1. Entry & Session
   - API receives query, session_id, conversation_history
   - Instantiate `PlannerExecutorCriticOrchestrator(toolset=..., max_retries=2, logger=...)`
2. Plan (Planner)
   - `SmartPlanner.create_plan()` emits steps: analyze → retrieve → respond → followup → validate
   - On critic feedback, `revise_plan()` adjusts retrieval params and retries (bounded)
3. Execute (Executor)
   - analyze: LLM/router extracts `intent`, `entities`, `search_terms`; telemetry captures optional `attributes/paraphrases/terms`
   - retrieve: toolset calls our retriever (blogs/products hybrid, RRF, optional reranker, alignment, contradiction guardrails)
   - respond: toolset generates response; optional hooks enrich `final_response.meta`:
     - `generate_complements`, `compute_style_compatibility`, `style_linking` (+ optional `retrieve_products_by_filters`)
   - followup: optional `generate_followups` produces 2–4 concise next-step chips
4. Validate (Critic)
   - `SmartCritic.validate()` computes coverage/evidence/contradiction; if invalid, planner revises and re-executes
5. Learn (Memory)
   - UI emits `record_weight_feedback(route, preferred, strength)` and `record_trend_event(attributes, weight)`
   - `SessionMemory` adapts BM25/Dense fusion weights per route and maintains trend boosts with decay

### Components & Tech

- Orchestrator: `PlannerExecutorCriticOrchestrator`
- Planner: `SmartPlanner` (deterministic steps + revise heuristics)
- Executor: `SmartExecutor` (toolset-driven, optional hooks, telemetry to artifacts)
- Critic: `SmartCritic` (coverage, evidence alignment, contradictions)
- Memory: `SessionMemory` (entities/preferences, global trend signals, adaptive route weights)
- Retriever: `rag/retriever.ExcelRetriever` (FAISS + optional BM25, RRF, reranker, alignment, backoff, contradiction checks)
- Embeddings: OpenAI `text-embedding-3-small` (configurable)
- Optional LLM tools: OpenAI chat completions (for followups/complements/style linking/compatibility)
- Persistence (Phase 3): Redis/SQLite for `SessionMemory`

### Toolset Contracts (Executor)

- Required:
  - `analyze(query, conversation_history, session_id) -> {intent, entities, search_terms, ...}`
  - `propagate_entities(entities, session_id) -> dict`
  - `retrieve(search_terms, entities, intent) -> list[dict]`
  - `generate_response(query, intent, entities, retrieved, session_id) -> str`
  - `build_final_response(query, intent, entities, retrieved, response, session_id) -> dict`
  - `get_context_manager(session_id) -> Any`
- Optional hooks:
  - `generate_followups(...) -> list[str]`
  - `generate_complements(...) -> list[str]`
  - `compute_style_compatibility(entities, passages) -> dict`
  - `style_linking(entities, passages) -> {filters: ...}` (+ `retrieve_products_by_filters(filters) -> list[dict]`)

### Telemetry & Eval

- Artifacts capture: `analysis`, `router_guidance`, `retrieved_content`, `style_linking`, `linked_products`, `complements`, `followups`, `trace`, `logs`
- Eval script: `scripts/eval_phase_metrics.py` (ok rate, initial vs retry, coverage/evidence/contradiction, leakage flags, alignment presence)

### Deployment Notes

- Default path: use the Planner→Executor→Critic orchestrator. The OpenAI orchestrator is optional/legacy.
- Configure environment for embeddings/LLM; swap stub tools for LLM-backed ones as needed.

## Feature Flags & Config

- ALIGNMENT_WEIGHT, ALIGNMENT_MIN
- Enable/disable paraphrases reuse; per-view k for candidate pooling
- Optional BM25 fusion, cross-encoder re-ranker

## Observability Checklist

- Router attributes/paraphrases/terms per request
- Top-k with scores: RRF, alignment, final
- Critic flags and revision reasons
- Execution trace: actions, durations, statuses

## Evaluation Set (Weekly)

- teenage boy bedroom design ideas
- teenage bedroom theme ideas
- teen room ideas
- boy bedroom design
- small living room storage ideas
- scandinavian bedroom wall colors under 25k

Metrics

- Leakage rate (off-audience in boy queries)
- Coverage score (critic)
- Evidence alignment score
- User engagement (clicks/acceptance, if available)

## Current TODOs (Live)

- Router telemetry: log attributes/paraphrases/terms (in progress)
- Router eval: run 4-query eval via Router and inspect top-5 & leakage
- Replace tests with scripts/test_via_router.py as entrypoint
- Feature flags consolidation (weights, paraphrases, per-view k)
- Optional: BM25 fusion & cross-encoder hooks (behind flags)
- Descriptor caching in metadata for faster alignment
- Wire Planner-Critic retry loop
- Add session-based memory & preferences

## Operating Principles

- No hardcoded business rules in retrieval
- Push reasoning into LLM prompts and function-calling
- Keep code-side guardrails minimal (types/structure), not domain filters
- Prefer semantic alignment and domain intelligence over keyword tricks
- Measure, iterate, and keep the loop tight
