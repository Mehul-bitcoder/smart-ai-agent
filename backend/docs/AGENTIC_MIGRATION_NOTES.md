## Agentic RAG Migration Notes

This document summarizes code changes across the three phases and the response format/endpoint updates needed for the frontend.

### Phase 1 — Parallel Execution

- smart_agent/planning/executor.py
  - Parallelized respond step using ThreadPoolExecutor:
    - `generate_response`, `generate_complements`, `compute_style_compatibility` run concurrently.
  - Launched `generate_followups` in background after analyze/retrieve and attached result later.
  - Added trace timing and logs; added guard to synthesize a minimal helpful reply when LLM returns too-short output.
- docs/PERFORMANCE.md
  - Added Phase 1 status and timing guidance.

Impact:

- Cut sequential LLM latency; typical respond went from ~4–7s to ~1–2s steady-state.

### Phase 2 — Caching Optimization

- rag/retriever.py
  - Switched to `EnhancedOpenAIEmbeddings` with disk cache for embeddings (still LangChain-compatible for FAISS load).
  - Added `preload_cross_encoder()` to avoid first-request reranker load.
- smart_agent/planning/llm_tools.py
  - Added disk-backed analysis cache keyed by normalized query + coarse history bucket.
- scripts/warm_trending_cache.py
  - Warm-up script to precompute analysis and embeddings; now calls `preload_cross_encoder()` and uses `routed_search` to warm embeddings.
- docs/PERFORMANCE.md
  - Updated with Phase 2 implementation notes and testing guidance.

Impact:

- Analyze often ~0.01–0.02s (cache hit). Retrieve improved for repeated queries. Steady-state end-to-end ~2–5s depending on path.

### Phase 3 — Progressive Experience

- smart_agent/planning/llm_tools.py
  - Added `generate_response_stream(...) -> Iterator[str]` to stream tokens from the model.
- scripts/run_streaming_demo.py
  - Demo for streaming; adjusted import order to load env before importing tools.
- main.py (server)
  - Switched to agentic orchestrator (`PlannerExecutorCriticOrchestrator`) with `build_default_toolset`.
  - Added POST `/chat/stream` endpoint to stream response text while reusing agentic retrieval/analysis context.
  - Preloads reranker on startup to amortize latency.
- docs/PERFORMANCE.md
  - Phase 3 notes added.

Impact:

- Perceived latency improved via early tokens; background complements/style metadata still attached for non-streaming path.

### Server/Endpoint Changes

- main.py now uses the agentic orchestrator:
  - Previously: factory-created OpenAI orchestrator via `orchestrator.process_query(...)`.
  - Now: `PlannerExecutorCriticOrchestrator(toolset).run(query, session_id, conversation_history)`. Toolset built with `build_default_toolset(enhanced_retriever)`.

Endpoints:

- POST `/chat`
  - Request: `{ "message": string, "session_id": string }`
  - Response (frontend contract via `response_contract.build_frontend_response`):
    - `response_type`: string
    - `text` (or `response`), `intent`, `entities`
    - `retrieved_count`: number
    - `meta`: may include `complements`, `style_compatibility`, `followups`, `confidence`
- POST `/chat/stream`
  - Same request body.
  - Returns `text/plain` stream of response tokens.
  - Server prepares analysis/entities/retrieved via agentic run, then streams tokens from `generate_response_stream`.

### Response Format Notes

- Non-streaming (`/chat`):
  - Uses response_contract to normalize; final payload contains `text` (alias of `response`), `meta` map for complements/style/followups.
- Streaming (`/chat/stream`):
  - Plain text token stream; frontend should accumulate into a single string. If needed, a parallel fetch to `/chat` can retrieve metadata (complements, style compatibility) after the stream completes.

### Frontend Integration Checklist

1. Point chat calls to POST `/chat` (existing UI path) for complete response payloads.
2. For streaming UX, use POST `/chat/stream` and render tokens incrementally; optionally call `/chat` afterward to fetch metadata.
3. Expect `meta.complements`, `meta.style_compatibility`, and `meta.followups` when available.
4. Provide a `session_id` per conversation so server can manage context/memory.

### Known Considerations

- First-run cold start may still include FAISS load; mitigated by keeping the process warm and calling `preload_cross_encoder()` at startup or via warm-up script.
- If OpenAI quota is exhausted, streaming falls back with a short message; non-streaming path has a guard for too-short LLM outputs.

### Files Touched (summary)

- Core logic: `smart_agent/planning/executor.py`, `smart_agent/planning/llm_tools.py`, `smart_agent/planning/tools.py`, `smart_agent/planning/orchestrator.py`
- Retrieval: `rag/retriever.py`, `rag/enhanced_openai_embeddings.py` (used), `openai_orchestrator/enhanced_retriever.py` (adapter)
- Server: `main.py`
- Scripts: `scripts/run_agentic_demo.py`, `scripts/run_streaming_demo.py`, `scripts/warm_trending_cache.py`
- Docs: `docs/PERFORMANCE.md`, `docs/AGENTIC_MIGRATION_NOTES.md`
