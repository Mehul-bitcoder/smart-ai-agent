# OpenAI Agentic RAG Orchestrator

This guide explains the OpenAI-only agentic RAG system for home decor advice and product recommendations.

## Architecture

```
[User Query]
    ↓
[Tool Router LLM] ← Function calling to select tools
    ├─ Tool: hybrid_search_blogs(query, filters)
    ├─ Tool: hybrid_search_products(query, filters)
    ├─ Tool: style_match(advice → product_filters)
    ├─ Tool: rerank_results(results, query)
    ├─ Tool: validate_contradictions(query, results)
    └─ Tool: compose_response(advice, products, citations)
    ↓
[Critic LLM] ← Outcome-based validation
    ├─ Evidence coverage check
    ├─ Contradiction detection
    └─ Response quality scoring
    ↓
[Memory Manager] ← Cross-turn context
    ├─ User preferences (budget, style, room)
    ├─ Referenced products
    └─ Conversation history
    ↓
[Final Response] ← Structured, cited, actionable
```

## Configuration

### Environment Variables

Set these in your `.env` file:

```bash
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
OPENAI_MAX_TOKENS=300
OPENAI_TEMPERATURE=0.1
OPENAI_TIMEOUT=30

# Agentic Pipeline Flags
USE_PLANNING=true
USE_CRITIC=true
USE_MEMORY=true

# Retrieval Configuration
BLOG_EVIDENCE_THRESHOLD=0.6
PRODUCT_MATCH_THRESHOLD=0.55
MAX_BLOG_CHUNKS=6
MAX_PRODUCTS=6
```

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# .env
OPENAI_API_KEY=your_api_key_here
USE_PLANNING=true
```

### 3. Run Smoke Test

```bash
cd backend
python scripts/smoke_test_planning.py
```

## Features

### Blog-First Policy

- All advice queries default to blog retrieval first
- Products only suggested when explicitly requested or when advice implies categories
- Evidence threshold: 95%+ of advice must cite blog sources

### Tool Router

- Deterministic routing based on query patterns
- Confidence gates for early stopping
- Parallel execution for ambiguous queries

### Hybrid Retrieval

- BM25 + dense embeddings + RRF fusion
- Cross-encoder reranking for precision
- Evidence scoring for quality control

### Memory System

- Session memory for entities (room, style, budget)
- Opt-in long-term preferences
- Cross-turn context propagation

### Response Schema

```json
{
  "plan": ["...", "...", "..."],
  "why": "Short grounded rationale.",
  "products": [
    {
      "product_id": "AP-12345",
      "name": "Oslo 3-Seater Sofa",
      "pdp_url": "...",
      "image_url": "...",
      "price": 34999,
      "badges": ["compact", "Scandinavian"],
      "rationale": "Compact depth and light fabric suit small 1BHK living rooms."
    }
  ],
  "sources": [
    { "id": "s1", "title": "1BHK Interior Design Ideas", "url": "..." },
    { "id": "s2", "title": "Vastu for 1BHK House Plan", "url": "..." }
  ],
  "telemetry": {
    "evidence_score": 0.74,
    "router": "blogs_first",
    "filters": {
      "category": ["Sofa", "Rug"],
      "colors": ["beige", "oak"],
      "price_band": "mid"
    }
  }
}
```

## Testing

### Smoke Test Scenarios

1. **Design Advice**: "I want design suggestions for teenage boy room"
2. **Product Query**: "Show me sofas under 50000"
3. **Follow-up**: "Tell me more about it"

### Regression Tests

- Advice-first queries (blogs + optional products)
- Product-explicit queries (products + supporting blogs)
- Ambiguous queries (parallel retrieval)
- Budget-constrained queries
- Vastu-specific queries
- Follow-up with memory

## Performance Metrics

### Quality Targets

- **Faithfulness**: 95%+ of claims backed by citations
- **Helpfulness**: 4.5+ user rating (1-5 scale)
- **Product Fit**: 90%+ style compatibility score
- **Contradiction Rate**: <5% conflicting information

### Performance Targets

- **Response Time**: <3 seconds end-to-end
- **Retrieval Hit Rate**: 90%+ relevant results
- **Tool Success Rate**: 95%+ successful tool calls
- **Critic Accuracy**: 90%+ validation correctness

## Troubleshooting

### Common Issues

1. **No Evidence Found**: Check blog index and query expansion
2. **Product Mismatch**: Verify style matching and filters
3. **Memory Issues**: Check session persistence
4. **Slow Response**: Monitor retrieval and LLM call times

### Debug Mode

Enable detailed logging:

```bash
# .env
DEBUG=true
LOG_LEVEL=DEBUG
```

## Migration from Phase 1

The agentic pipeline is backward compatible with existing Phase 1 retrieval. To migrate:

1. Enable `USE_PLANNING=true` in config
2. Run smoke tests to verify functionality
3. Monitor performance metrics
4. Gradually roll out to production

## API Endpoints

```bash
# Health check
curl http://localhost:8000/health

# Process query with agentic pipeline
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "I want design suggestions for teenage boy room"}'

# Get orchestrator status
curl http://localhost:8000/orchestrator/status
```
