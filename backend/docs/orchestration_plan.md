# Phi-3.5 ONNX Orchestration Plan

## Current Status

- ✅ **Model Loading**: Phi-3.5 ONNX loads successfully (0.21 GB, Q4F16)
- ✅ **Basic Inference**: Model runs without errors (~7s per query)
- ✅ **Intent Classification**: Pattern fallback works (greeting, product_search, etc.)
- ❌ **Entity Extraction**: Model only generates "```" (incomplete text generation)
- ❌ **JSON Generation**: Text generation stops after first token

## Root Issues to Fix

### 1. Text Generation Problem

**Issue**: Model only generates 1 token ("```") instead of complete JSON
**Solution**: Implement proper text generation loop in ONNX inference
**Priority**: HIGH

### 2. Entity Extraction Enhancement

**Issue**: 0% entity extraction success rate
**Solution**: Fix text generation + improve prompts
**Priority**: HIGH

### 3. Full Orchestration Missing

**Issue**: Not using retriever, context management, logging properly
**Solution**: Implement complete pipeline
**Priority**: MEDIUM

## Orchestration Architecture Plan

```
┌─────────────────────────────────────────────────────────────┐
│                    USER QUERY                               │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│              PHI35 SERVICE MANAGER                          │
│  • Input validation                                         │
│  • Session management                                       │
│  • Error handling                                           │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│                CONTEXT MANAGER                              │
│  • Session-based context                                    │
│  • Entity propagation                                       │
│  • Conversation history                                     │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│            PHI-3.5 ONNX INFERENCE                          │
│  • Intent classification                                    │
│  • Entity extraction                                        │
│  • Confidence scoring                                       │
│  • JSON generation (FIXED)                                  │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│              RESPONSE VALIDATOR                             │
│  • JSON validation                                          │
│  • Entity validation                                        │
│  • Confidence thresholds                                    │
└─────────────────────┬───────────────────────────────────────┘
                      │
              ┌───────▼──────┐    ┌─────────────────────────────┐
              │   DECISION   │    │         RETRIEVER           │
              │   ROUTER     │────│  • Product search           │
              │              │    │  • Knowledge base           │
              └───────┬──────┘    │  • Enhanced retrieval       │
                      │           └─────────────────────────────┘
┌─────────────────────▼───────────────────────────────────────┐
│              RESPONSE GENERATOR                             │
│  • Template selection                                       │
│  • Response formatting                                      │
│  • Context integration                                      │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│            INTERACTION LOGGER                               │
│  • Query logging                                            │
│  • Performance metrics                                      │
│  • Entity tracking                                          │
│  • Error logging                                            │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│                 FINAL RESPONSE                              │
└─────────────────────────────────────────────────────────────┘
```

## Implementation Phases

### Phase 1: Fix Core Inference (CRITICAL)

1. **Fix text generation loop**

   - Implement proper autoregressive generation
   - Generate complete JSON responses
   - Handle stop tokens properly

2. **Enhance entity extraction**
   - Improve prompts with better examples
   - Add entity validation
   - Test with complex queries

### Phase 2: Full Orchestration

1. **Enhanced Context Management**

   - Session-based entity persistence
   - Multi-turn conversation handling
   - Context propagation

2. **Retriever Integration**

   - Product search based on entities
   - Knowledge base retrieval
   - Relevance scoring

3. **Response Generation**
   - Dynamic template selection
   - Context-aware responses
   - Multi-modal responses

### Phase 3: Production Features

1. **Performance Optimization**

   - Response caching
   - Batch processing
   - Async operations

2. **Advanced Analytics**
   - User intent tracking
   - Entity extraction metrics
   - Conversation flow analysis

## Entity Extraction Strategy

### Target Entities

```json
{
  "room": ["living room", "bedroom", "kitchen", "bathroom", "dining room"],
  "product_type": ["sofa", "chair", "table", "bed", "curtain", "lamp"],
  "color": ["red", "blue", "green", "white", "black", "brown"],
  "style": ["modern", "traditional", "minimalist", "vintage"],
  "material": ["wood", "metal", "fabric", "leather", "glass"],
  "size": ["small", "medium", "large", "queen", "king"],
  "budget": ["under X", "between X and Y", "maximum X"],
  "brand": ["Asian Paints", "Berger", "Godrej", "IKEA"],
  "warranty": ["warranty", "guarantee", "service"]
}
```

### Enhanced Prompts

- Add specific entity examples
- Use structured JSON templates
- Include validation rules
- Add confidence thresholds

## Success Metrics

- **Entity Extraction**: >70% coverage on test cases
- **Intent Accuracy**: >90% correct classification
- **Response Time**: <5s average
- **JSON Validity**: 100% valid JSON responses
- **Context Retention**: Multi-turn conversation handling

## Next Steps

1. Fix text generation loop (immediate)
2. Test entity extraction (immediate)
3. Implement full orchestration (this week)
4. Performance optimization (next week)
