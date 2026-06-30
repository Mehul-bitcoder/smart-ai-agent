Mehul Nair — AI Product Engineer | ex-React Engineer
Mumbai, India | mehulnair32@gmail.com | 9004174559 | github.io/Mehul-bitcoder

## Summary

AI Product Engineer transitioning from React, specializing in agentic RAG, embeddings/vector search, and conversational AI. Delivered brand-specific assistants for Beautiful Homes by Asian Paints and CEAT Tyres. Focused on building reliable, grounded systems with strong retrieval, validation, and streaming conversational experiences, from prototype to production-ready APIs.

## Core Skills

- LLMs & RAG: OpenAI GPT, LangChain, FAISS, BM25, RRF, prompt engineering
- Embeddings & Vectors: text-embedding-3-small, index builds, alignment scoring
- Orchestration: Planner → Executor → Critic loop, session memory, grounding & validation
- Backend & Infra: FastAPI, Redis, Python, Pandas, NumPy, pytest
- Frontend: React, Next.js, TypeScript, AEM integration

## Experience

Tekno Point / Dept — Senior Software Engineer → AI Product Engineer (2023–Present), Mumbai

- Built domain-specific conversational agents for Beautiful Homes by Asian Paints and CEAT Tyres, integrating agentic RAG (Planner → Executor → Critic), hybrid retrieval (FAISS + BM25 with RRF), and session memory for grounded, brand-aligned responses.
- Designed streaming chat endpoints, unified response contracts, and follow-up generation tailored to each brand’s catalog and advisory tone.
- Implemented leakage/coverage checks and contradiction/budget guardrails to ensure safe, relevant advice for home-decor and tyre selection journeys.
- Eliminated unnecessary LLM calls by including titles in embeddings and normalizing titles during index builds, improving perfect-match rankings with zero extra API calls.
- Added telemetry for Router guidance, top-k fusion scores, alignment metrics, and critic outcomes; built evaluation scripts for recall/precision and leakage detection.
- Shipped production FastAPI services with health/ready/debug endpoints and session-aware responses.

Tekno Point — Junior Software Engineer (2022–2023), Mumbai

- Built a hiring portal reducing agency spend by 30% for 1,000+ candidates.
- Consolidated multiple React web stores; contributed to Tata AIA Buy-Online journey (React + AEM).

## Selected AI/ML Projects

- Conversational Agent — Beautiful Homes by Asian Paints:
  - Agentic RAG with router-driven facet extraction (room, style, budget); hybrid retrieval with RRF; critic-validated coverage and grounding; streaming UX and follow-ups.
- Conversational Agent — CEAT Tyres:
  - Retrieval tuned for vehicle fitment and terrain/use-case facets; contradiction/budget guardrails; telemetry for top-k and alignment; reduced off-fit suggestions via critic-driven retries.
- Retrieval Enhancements:
  - Title-in-embedding fix and normalization; semantic alignment scoring; evaluation harness for target queries and leakage prevention.

## Local Model Training & Inference

- Worked with local/open-source LLMs and embedding models; set up fine-tuning/quantization for constrained hardware.
- Built data curation, training, and evaluation pipelines; optimized local inference (CPU/GPU), batching, and caching for low-latency responses.
- Exposed local inference via scripts/services; integrated fallbacks and health checks. (No containerization.)

## Education

- University of Mumbai — B.Sc. IT

## Notable Outcomes

- Improved perfect-match ranking from #13+ to #1 after embedding/title fixes
- Sub-5s response time for complex agentic flows
