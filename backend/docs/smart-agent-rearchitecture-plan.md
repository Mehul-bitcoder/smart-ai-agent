# Smart Agent Re-Architecture Implementation Plan

> **Goal:** Transform a brittle, template-bound RAG bot into a domain-aware, planner-driven, self-correcting agent that delivers reliable, conversational recommendations across multiple domains.

## Current State Analysis

### Architecture Issues Identified

- **Over-constrained scaffolding:** Fixed templates/validators suppress planning and exploration
- **Shallow retrieval:** Single-stage similarity → off-topic, mixed results (e.g., "boy room" → girl suggestions)
- **No explicit reasoning loop:** One-shot answers; no plan/check/revise
- **Weak multi-turn grounding:** Little state/memory of prior constraints
- **No outcome-based self-evaluation:** Doesn't verify it actually satisfied the instruction

### Current Codebase Structure

```
openai_orchestrator/
├── openai_service.py          # Main orchestrator (2559 lines)
├── response_validator.py      # Rigid JSON validation (368 lines)
├── prompt_templates.py        # Fixed templates (274 lines)
├── enhanced_retriever.py      # Basic retrieval wrapper (2469 lines)
└── context_manager.py         # Basic conversation state

rag/
└── retriever.py              # Single-stage FAISS retrieval (773 lines)
```

## Target Architecture

### Core Components

1. **Planner → Executor → Critic Loop**

   - Planner: emits structured plan + tool calls
   - Executor: runs tools, drafts answer
   - Critic: verifies goal/evidence; approves or requests revision

2. **Memory Stack**

   - Short-term state: entities, constraints, goals
   - Episodic task memory: what was tried, outcomes
   - User preference store: durable personalization signals

3. **Enhanced Retrieval Pipeline**

   - Hybrid retrieval (BM25 + dense) + cross-encoder re-ranking
   - Query understanding with attribute extraction
   - Contradiction penalties and diversity controls

4. **Outcome-based Validation**
   - Instruction coverage checklist
   - Evidence alignment scoring
   - Contradiction scanning

## Implementation Phases

### Phase 0: Baseline & KPIs (Week 1)

Status: In Progress

**Goal:** Establish baseline metrics and evaluation framework

**Tasks:**

- [ ] Create evaluation dataset (50-200 scenarios)
- [ ] Implement baseline metrics collection
- [ ] Set up A/B testing infrastructure
- [ ] Document current performance benchmarks

**Deliverables:**

- `tests/evaluation_scenarios.jsonl`
- `scripts/benchmark_baseline.py`
- `docs/baseline_metrics.md`

### Phase 1A: Hybrid Retrieval + Attribute Filtering (Week 2-3)

Status: Completed

**Goal:** Improve retrieval quality with minimal latency impact

**Tasks:**

- [x] Implement BM25 retrieval alongside existing FAISS
- [x] Add Reciprocal Rank Fusion (RRF) for score combination
- [x] Enhance attribute extraction (gender, age, room, style, budget)
- [x] Implement contradiction penalties
- [x] Add query rewriting for better understanding

**Technical Implementation:**

```python
# New files to create:
smart_agent/
├── retrieval/
│   ├── hybrid_retriever.py      # BM25 + FAISS + RRF
│   ├── attribute_extractor.py   # Query understanding
│   ├── contradiction_filter.py  # Remove conflicting results
│   └── query_rewriter.py        # Enhance queries
├── memory/
│   ├── short_term_memory.py     # Conversation state
│   └── preference_store.py      # User preferences
└── planning/
    ├── planner.py               # Generate execution plans
    ├── executor.py              # Execute tool calls
    └── critic.py                # Validate outcomes
```

**Configuration:**

```yaml
retrieval:
  bm25_k: 100
  dense_k: 100
  rrf_k: 60
  rerank_k: 8
  final_k: 3

# Dynamic Domain Discovery System
dynamic_attributes:
  # Auto-discovery configuration
  discovery:
    enabled: true
    min_occurrence_threshold: 5 # Minimum occurrences to consider as valid attribute
    confidence_threshold: 0.7 # Minimum confidence for attribute extraction
    update_frequency: "daily" # How often to update attribute schemas

  # Current active domain (home_decor) - will be auto-expanded
  active_domain: "home_decor"

  # Attribute learning configuration
  learning:
    use_llm_extraction: true # Use LLM for complex attribute discovery
    use_metadata_analysis: true # Analyze document metadata for attributes
    use_user_feedback: true # Learn from user corrections
    use_conversation_patterns: true # Learn from conversation patterns

  # Fallback for unknown domains
  fallback:
    use_generic_attributes: true
    generic_attributes: ["category", "price_range", "style", "target_audience"]

  # Home decor specific configuration (current domain)
  home_decor:
    # These will be discovered dynamically, but we can seed them
    seed_attributes:
      gender: [male, female, unisex]
      age: [child, teen, adult, senior]
      room: [bedroom, living, kitchen, bathroom, outdoor]
      style: [modern, traditional, scandinavian, industrial]
      budget: [low, medium, high, luxury]
      material: [wood, metal, fabric, glass, plastic]
      color: [red, blue, green, white, black, brown, gray]

    # Learning sources for this domain
    learning_sources:
      - document_metadata
      - user_queries
      - conversation_history
      - product_catalog
      - blog_content
```

**Success Criteria:**

- nDCG@10 improvement ≥20%
- Contradiction rate reduction ≥50%
- Latency increase ≤150ms

### Phase 1B: Cross-Encoder Re-ranking (Week 4)

Status: Completed

**Goal:** Add precision layer to retrieval pipeline

**Tasks:**

- [x] Integrate cross-encoder model (`ms-marco-MiniLM-L-6-v2`)
- [x] Implement re-ranking pipeline
- [x] Add caching for re-ranking results
- [x] Optimize for latency vs quality trade-off

**Technical Implementation:**

```python
# smart_agent/retrieval/reranker.py
class CrossEncoderReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)
        self.cache = {}  # Query -> reranked results

    def rerank(self, query: str, candidates: List[Document], top_k: int = 8):
        # Implementation with caching
```

**Success Criteria:**

- Top-1 relevance improvement ≥30%
- Re-ranking latency ≤100ms
- Cache hit rate ≥60%

### Phase 2: Planner → Executor → Critic Loop (Week 5-6)

Status: Not Started (Next priority)

**Goal:** Add reasoning and self-correction capabilities

**Tasks:**

- [ ] Implement structured planning system
- [ ] Create tool execution framework
- [ ] Build outcome validation (critic)
- [ ] Add auto-revision loop
- [ ] Integrate with existing orchestrator

**Technical Implementation:**

```python
# smart_agent/planning/planner.py
class SmartPlanner:
    def plan(self, query: str, context: Dict) -> ExecutionPlan:
        return ExecutionPlan(
            steps=[
                {"action": "clarify", "params": {...}},
                {"action": "retrieve", "params": {...}},
                {"action": "analyze", "params": {...}},
                {"action": "respond", "params": {...}}
            ]
        )

# smart_agent/planning/executor.py
class SmartExecutor:
    def execute(self, plan: ExecutionPlan) -> ExecutionResult:
        # Execute each step with tool calls

# smart_agent/planning/critic.py
class SmartCritic:
    def validate(self, result: ExecutionResult, original_query: str) -> ValidationResult:
        # Check instruction coverage, evidence alignment, contradictions
```

**Integration Points:**

- Wrap existing `OpenAIOrchestrator.process_query()`
- Replace rigid `ResponseValidator` with outcome-based validation
- Enhance `EnhancedRetriever` with planning capabilities

**Success Criteria:**

- Task completion rate ≥85%
- Self-correction success rate ≥70%
- User satisfaction improvement ≥25%

### Phase 3: Memory Stack (Week 7)

Status: Not Started (planned after Phase 2)

**Goal:** Enable true multi-turn intelligence

**Tasks:**

- [ ] Implement short-term conversation state
- [ ] Add episodic task memory
- [ ] Create user preference learning
- [ ] Build context-aware retrieval
- [ ] Add memory persistence

**Technical Implementation:**

```python
# smart_agent/memory/short_term_memory.py
class ShortTermMemory:
    def __init__(self):
        self.entities = {}      # Current conversation entities
        self.constraints = {}   # Active constraints
        self.goals = []         # User goals
        self.context = {}       # Conversation context

# smart_agent/memory/episodic_memory.py
class EpisodicMemory:
    def store_task(self, task_id: str, steps: List, outcome: str):
        # Store what was tried and what worked

# smart_agent/memory/preference_store.py
class PreferenceStore:
    def learn_preference(self, user_id: str, interaction: Dict):
        # Learn from user interactions
```

**Success Criteria:**

- Context retention across 5+ turns ≥90%
- Preference learning accuracy ≥75%
- Multi-turn task completion ≥80%

### Phase 4: Conversational Polish (Week 8)

Status: Not Started (planned after Memory)

**Goal:** Make interactions feel natural and AI-like

**Tasks:**

- [ ] Implement persona and style controls
- [ ] Add self-ask and tool choice capabilities
- [ ] Create chain-of-checks validation
- [ ] Enhance follow-up question generation
- [ ] Add conversational flow management

**Technical Implementation:**

```python
# smart_agent/conversation/persona_manager.py
class PersonaManager:
    def get_persona(self, user_context: Dict) -> Persona:
        # Return appropriate persona based on context

# smart_agent/conversation/flow_manager.py
class ConversationFlowManager:
    def manage_flow(self, current_state: Dict) -> FlowAction:
        # Determine next conversational action
```

**Success Criteria:**

- Conversational naturalness score ≥4.0/5.0
- Follow-up question relevance ≥80%
- User engagement increase ≥30%

### Phase 5: Evaluation & Optimization (Week 9-10)

Status: Not Started (finalize after Phase 4)

**Goal:** Measure impact and optimize performance

**Tasks:**

- [ ] Comprehensive evaluation across all scenarios
- [ ] Performance optimization (latency, cost)
- [ ] A/B testing with real users
- [ ] Continuous improvement pipeline
- [ ] Documentation and training

**Success Criteria:**

- Overall quality improvement ≥40%
- Latency within target budget
- Cost increase ≤20%
- User satisfaction ≥4.5/5.0

## Technical Specifications

### Dynamic Attribute Discovery System

```python
# smart_agent/attributes/dynamic_discovery.py
class DynamicAttributeDiscovery:
    """Automatically discovers and learns attributes from data"""

    def __init__(self, config: Dict):
        self.config = config
        self.attribute_store = AttributeStore()
        self.llm_extractor = LLMAttributeExtractor()
        self.metadata_analyzer = MetadataAnalyzer()
        self.pattern_learner = PatternLearner()

    def discover_attributes(self, domain: str, data_sources: List[DataSource]) -> Dict[str, List[str]]:
        """Discover attributes for a domain from multiple data sources"""
        discovered_attributes = {}

        for source in data_sources:
            if source.type == "document_metadata":
                attributes = self._discover_from_metadata(source.data, domain)
            elif source.type == "user_queries":
                attributes = self._discover_from_queries(source.data, domain)
            elif source.type == "conversation_history":
                attributes = self._discover_from_conversations(source.data, domain)
            elif source.type == "product_catalog":
                attributes = self._discover_from_catalog(source.data, domain)
            elif source.type == "blog_content":
                attributes = self._discover_from_content(source.data, domain)

            # Merge discovered attributes
            discovered_attributes = self._merge_attributes(discovered_attributes, attributes)

        # Filter by confidence and occurrence thresholds
        return self._filter_attributes(discovered_attributes, domain)

    def _discover_from_metadata(self, metadata_list: List[Dict], domain: str) -> Dict[str, List[str]]:
        """Discover attributes from document metadata"""
        attribute_values = defaultdict(set)

        for metadata in metadata_list:
            for key, value in metadata.items():
                if self._is_potential_attribute(key, value, domain):
                    # Normalize and categorize values
                    normalized_values = self._normalize_attribute_values(value)
                    attribute_values[key].update(normalized_values)

        return {k: list(v) for k, v in attribute_values.items()}

    def _discover_from_queries(self, queries: List[str], domain: str) -> Dict[str, List[str]]:
        """Discover attributes from user queries using LLM"""
        attribute_values = defaultdict(set)

        # Batch process queries for efficiency
        batch_size = 10
        for i in range(0, len(queries), batch_size):
            batch = queries[i:i+batch_size]
            batch_attributes = self.llm_extractor.extract_batch(batch, domain)

            for query_attrs in batch_attributes:
                for attr_name, attr_value in query_attrs.items():
                    if attr_value:
                        attribute_values[attr_name].add(attr_value)

        return {k: list(v) for k, v in attribute_values.items()}

    def _discover_from_conversations(self, conversations: List[Dict], domain: str) -> Dict[str, List[str]]:
        """Discover attributes from conversation patterns"""
        attribute_values = defaultdict(set)

        for conversation in conversations:
            # Extract entities and patterns from conversation flow
            entities = self._extract_conversation_entities(conversation)
            patterns = self._extract_conversation_patterns(conversation)

            for entity_type, values in entities.items():
                if self._is_relevant_attribute(entity_type, domain):
                    attribute_values[entity_type].update(values)

            for pattern_type, values in patterns.items():
                if self._is_relevant_attribute(pattern_type, domain):
                    attribute_values[pattern_type].update(values)

        return {k: list(v) for k, v in attribute_values.items()}

# smart_agent/attributes/llm_extractor.py
class LLMAttributeExtractor:
    """Uses LLM to extract attributes dynamically"""

    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model = self._load_model(model_name)

    def extract_batch(self, queries: List[str], domain: str) -> List[Dict[str, str]]:
        """Extract attributes from a batch of queries"""
        prompt = self._build_extraction_prompt(queries, domain)

        response = self.model.generate(
            prompt=prompt,
            max_tokens=1000,
            temperature=0.1
        )

        return self._parse_extraction_response(response)

    def _build_extraction_prompt(self, queries: List[str], domain: str) -> str:
        """Build prompt for attribute extraction"""
        return f"""
        Analyze these {domain} queries and extract relevant attributes.

        For each query, identify:
        1. What type of product/service is being discussed?
        2. What specific characteristics or requirements are mentioned?
        3. What demographic or target audience is specified?
        4. What constraints or preferences are expressed?

        Queries:
        {chr(10).join(f"{i+1}. {query}" for i, query in enumerate(queries))}

        Return as JSON array where each object contains the extracted attributes for each query.
        Use consistent attribute names and values across queries.
        """

# smart_agent/attributes/pattern_learner.py
class PatternLearner:
    """Learns attribute patterns from data"""

    def __init__(self):
        self.patterns = {}
        self.confidence_scores = {}

    def learn_patterns(self, data: List[Dict], domain: str) -> Dict[str, List[str]]:
        """Learn attribute patterns from historical data"""
        # Extract patterns using multiple techniques
        keyword_patterns = self._extract_keyword_patterns(data, domain)
        nlp_patterns = self._extract_nlp_patterns(data, domain)
        statistical_patterns = self._extract_statistical_patterns(data, domain)

        # Combine and rank patterns
        combined_patterns = self._combine_patterns([
            keyword_patterns, nlp_patterns, statistical_patterns
        ])

        # Update confidence scores
        self._update_confidence_scores(combined_patterns, domain)

        return combined_patterns

    def _extract_keyword_patterns(self, data: List[Dict], domain: str) -> Dict[str, List[str]]:
        """Extract patterns using keyword frequency analysis"""
        patterns = defaultdict(lambda: defaultdict(int))

        for item in data:
            text = item.get('text', '').lower()
            metadata = item.get('metadata', {})

            # Analyze text for attribute indicators
            for word in text.split():
                if len(word) > 3:  # Skip short words
                    # Check if word indicates specific attributes
                    for attr_type in self._get_potential_attribute_types(domain):
                        if self._is_attribute_indicator(word, attr_type):
                            patterns[attr_type][word] += 1

        # Return top patterns for each attribute type
        return {
            attr_type: [word for word, count in sorted(patterns[attr_type].items(),
                                                     key=lambda x: x[1], reverse=True)[:10]]
            for attr_type in patterns
        }

# smart_agent/attributes/attribute_store.py
class AttributeStore:
    """Stores and manages discovered attributes"""

    def __init__(self, storage_path: str = "data/attributes"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(exist_ok=True)
        self.attributes = self._load_existing_attributes()

    def update_attributes(self, domain: str, new_attributes: Dict[str, List[str]]):
        """Update attributes for a domain"""
        if domain not in self.attributes:
            self.attributes[domain] = {}

        for attr_name, attr_values in new_attributes.items():
            if attr_name in self.attributes[domain]:
                # Merge with existing values
                existing_values = set(self.attributes[domain][attr_name])
                new_values = set(attr_values)
                self.attributes[domain][attr_name] = list(existing_values.union(new_values))
            else:
                self.attributes[domain][attr_name] = attr_values

        self._save_attributes()

    def get_attributes(self, domain: str) -> Dict[str, List[str]]:
        """Get current attributes for a domain"""
        return self.attributes.get(domain, {})

    def get_attribute_confidence(self, domain: str, attr_name: str) -> float:
        """Get confidence score for a specific attribute"""
        # This would be calculated based on usage frequency, user feedback, etc.
        return self.confidence_scores.get(f"{domain}.{attr_name}", 0.5)

# smart_agent/attributes/domain_detector.py
class DynamicDomainDetector:
    """Automatically detects domain from queries and context"""

    def __init__(self, discovery_system: DynamicAttributeDiscovery):
        self.discovery_system = discovery_system
        self.domain_indicators = self._load_domain_indicators()

    def detect_domain(self, query: str, context: Dict) -> str:
        """Detect domain from query and context"""
        # Extract domain signals
        signals = self._extract_domain_signals(query, context)

        # Use multiple detection methods
        keyword_domain = self._detect_by_keywords(query)
        context_domain = self._detect_by_context(context)
        llm_domain = self._detect_by_llm(query, context)

        # Combine signals with weights
        domain_scores = self._combine_domain_signals([
            (keyword_domain, 0.3),
            (context_domain, 0.4),
            (llm_domain, 0.3)
        ])

        # Return highest scoring domain or fallback
        best_domain = max(domain_scores.items(), key=lambda x: x[1])
        return best_domain[0] if best_domain[1] > 0.5 else "general"

    def _detect_by_keywords(self, query: str) -> Dict[str, float]:
        """Detect domain using keyword matching"""
        query_lower = query.lower()
        domain_scores = {}

        for domain, indicators in self.domain_indicators.items():
            score = 0
            for indicator in indicators:
                if indicator in query_lower:
                    score += 1
            domain_scores[domain] = score / len(indicators) if indicators else 0

        return domain_scores

# smart_agent/attributes/extractors/base_extractor.py
class BaseAttributeExtractor:
    """Base class for domain-specific attribute extraction"""

    def extract(self, query: str, schema: Dict, context: Dict) -> Dict[str, Any]:
        """Extract attributes using LLM + rule-based fallbacks"""
        # 1. LLM-based extraction for complex cases
        llm_attributes = self._llm_extract(query, schema, context)

        # 2. Rule-based extraction for common patterns
        rule_attributes = self._rule_extract(query, schema)

        # 3. Context-based extraction from conversation history
        context_attributes = self._context_extract(context, schema)

        # 4. Merge and validate
        return self._merge_attributes(llm_attributes, rule_attributes, context_attributes)

# smart_agent/attributes/extractors/home_decor_extractor.py
class HomeDecorExtractor(BaseAttributeExtractor):
    """Specialized extractor for home decor domain"""

    def _rule_extract(self, query: str, schema: Dict) -> Dict[str, Any]:
        """Rule-based extraction for home decor patterns"""
        attributes = {}

        # Gender patterns
        if any(word in query.lower() for word in ["boy", "male", "men", "guy"]):
            attributes["gender"] = "male"
        elif any(word in query.lower() for word in ["girl", "female", "women", "lady"]):
            attributes["gender"] = "female"

        # Age patterns
        if any(word in query.lower() for word in ["teen", "teenage", "adolescent"]):
            attributes["age"] = "teen"
        elif any(word in query.lower() for word in ["child", "kid", "children"]):
            attributes["age"] = "child"
        elif any(word in query.lower() for word in ["adult", "grown", "mature"]):
            attributes["age"] = "adult"

        # Room patterns
        room_keywords = {
            "bedroom": ["bedroom", "bed room", "sleeping"],
            "living": ["living room", "lounge", "sitting room"],
            "kitchen": ["kitchen", "cooking", "dining"],
            "bathroom": ["bathroom", "bath", "toilet", "washroom"],
            "outdoor": ["outdoor", "garden", "patio", "balcony"]
        }

        for room, keywords in room_keywords.items():
            if any(keyword in query.lower() for keyword in keywords):
                attributes["room"] = room
                break

        # Budget patterns
        budget_patterns = {
            "low": ["cheap", "affordable", "budget", "low cost"],
            "medium": ["moderate", "mid range", "reasonable"],
            "high": ["premium", "expensive", "luxury", "high end"],
            "luxury": ["luxury", "premium", "high end", "designer"]
        }

        for budget, keywords in budget_patterns.items():
            if any(keyword in query.lower() for keyword in keywords):
                attributes["budget"] = budget
                break

        return attributes

# smart_agent/attributes/extractors/electronics_extractor.py
class ElectronicsExtractor(BaseAttributeExtractor):
    """Specialized extractor for electronics domain"""

    def _rule_extract(self, query: str, schema: Dict) -> Dict[str, Any]:
        """Rule-based extraction for electronics patterns"""
        attributes = {}

        # Category patterns
        category_keywords = {
            "phone": ["phone", "smartphone", "mobile", "cell"],
            "laptop": ["laptop", "notebook", "computer"],
            "tablet": ["tablet", "ipad", "android tablet"],
            "headphones": ["headphones", "earphones", "earbuds", "headset"],
            "camera": ["camera", "dslr", "mirrorless", "photography"]
        }

        for category, keywords in category_keywords.items():
            if any(keyword in query.lower() for keyword in keywords):
                attributes["category"] = category
                break

        # Brand patterns
        brand_keywords = {
            "apple": ["apple", "iphone", "ipad", "macbook", "airpods"],
            "samsung": ["samsung", "galaxy", "note"],
            "sony": ["sony", "playstation", "wh-1000xm"],
            "dell": ["dell", "xps", "inspiron"],
            "hp": ["hp", "pavilion", "elitebook"]
        }

        for brand, keywords in brand_keywords.items():
            if any(keyword in query.lower() for keyword in keywords):
                attributes["brand"] = brand
                break

        return attributes

# smart_agent/attributes/contradiction_detector.py
class ContradictionDetector:
    """Detects contradictions between query attributes and retrieved content"""

    def __init__(self, domain_manager: DomainAttributeManager):
        self.domain_manager = domain_manager

    def detect_contradictions(self, query_attributes: Dict, document: Document, domain: str) -> float:
        """Return contradiction score (0.0 = no contradiction, 1.0 = major contradiction)"""
        schema = self.domain_manager.get_attributes_for_domain(domain)
        contradiction_score = 0.0

        for attr_name, attr_value in query_attributes.items():
            if attr_value and attr_name in schema:
                # Check document content for contradictory values
                content = document.page_content.lower()
                metadata = document.metadata

                # Define contradiction rules per attribute
                contradictions = self._get_contradiction_rules(attr_name, attr_value, schema)

                for contradiction_pattern in contradictions:
                    if contradiction_pattern in content or self._check_metadata_contradiction(metadata, contradiction_pattern):
                        contradiction_score += 0.3  # Each contradiction adds 0.3

        return min(contradiction_score, 1.0)  # Cap at 1.0

    def _get_contradiction_rules(self, attr_name: str, attr_value: str, schema: Dict) -> List[str]:
        """Get contradiction patterns for specific attribute values"""
        rules = {
            "gender": {
                "male": ["girl", "female", "feminine", "women", "lady"],
                "female": ["boy", "male", "masculine", "men", "guy"]
            },
            "age": {
                "child": ["adult", "teen", "senior", "mature"],
                "teen": ["child", "adult", "senior", "mature"],
                "adult": ["child", "teen", "kids", "senior"]
            },
            "room": {
                "bedroom": ["kitchen", "bathroom", "outdoor", "garden"],
                "kitchen": ["bedroom", "bathroom", "sleeping"],
                "bathroom": ["bedroom", "kitchen", "cooking"]
            }
        }

        return rules.get(attr_name, {}).get(attr_value, [])
```

### Dynamic Retrieval Pipeline

```python
# smart_agent/retrieval/dynamic_retriever.py
class DynamicRetriever:
    """Dynamic retrieval system that adapts to any domain"""

    def __init__(self, config: Dict):
        self.config = config
        self.discovery_system = DynamicAttributeDiscovery(config)
        self.domain_detector = DynamicDomainDetector(self.discovery_system)
        self.attribute_store = AttributeStore()
        self.hybrid_retriever = HybridRetriever()
        self.contradiction_detector = ContradictionDetector()

    def retrieve(self, query: str, context: Dict) -> RetrievalResult:
        """Dynamic retrieval that adapts to domain and attributes"""

        # 1. Detect domain dynamically
        domain = self.domain_detector.detect_domain(query, context)

        # 2. Get or discover attributes for this domain
        attributes = self._get_domain_attributes(domain, query, context)

        # 3. Extract query-specific attributes
        query_attributes = self._extract_query_attributes(query, domain, context)

        # 4. Rewrite query based on discovered attributes
        rewritten_query = self._rewrite_query_with_attributes(query, query_attributes)

        # 5. Hybrid retrieval with domain-specific tuning
        retrieval_results = self._hybrid_retrieve(rewritten_query, domain, context)

        # 6. Apply dynamic contradiction filtering
        filtered_results = self._apply_dynamic_filtering(
            retrieval_results, query_attributes, domain
        )

        # 7. Re-rank with domain-specific scoring
        reranked_results = self._dynamic_rerank(
            filtered_results, query, query_attributes, domain
        )

        return RetrievalResult(
            documents=reranked_results,
            attributes=query_attributes,
            domain=domain,
            confidence=self._calculate_confidence(query_attributes, reranked_results)
        )

    def _get_domain_attributes(self, domain: str, query: str, context: Dict) -> Dict[str, List[str]]:
        """Get attributes for domain, discovering if needed"""
        # Check if we have cached attributes for this domain
        cached_attributes = self.attribute_store.get_attributes(domain)

        if cached_attributes and self._is_attributes_fresh(domain):
            return cached_attributes

        # Discover new attributes if needed
        data_sources = self._get_available_data_sources(domain)
        discovered_attributes = self.discovery_system.discover_attributes(domain, data_sources)

        # Update attribute store
        self.attribute_store.update_attributes(domain, discovered_attributes)

        return discovered_attributes

    def _extract_query_attributes(self, query: str, domain: str, context: Dict) -> Dict[str, str]:
        """Extract attributes specific to this query"""
        domain_attributes = self.attribute_store.get_attributes(domain)

        # Use LLM to extract attributes based on domain schema
        llm_extractor = LLMAttributeExtractor()
        extracted = llm_extractor.extract_single(query, domain, domain_attributes)

        # Validate extracted attributes against domain schema
        validated = self._validate_attributes(extracted, domain_attributes)

        return validated

    def _apply_dynamic_filtering(self, results: List[Document],
                                query_attributes: Dict[str, str],
                                domain: str) -> List[Document]:
        """Apply dynamic contradiction filtering based on discovered attributes"""
        filtered_results = []

        for doc in results:
            # Calculate contradiction score
            contradiction_score = self.contradiction_detector.detect_contradictions(
                query_attributes, doc, domain
            )

            # Apply domain-specific filtering rules
            domain_rules = self._get_domain_filtering_rules(domain)
            passes_rules = self._apply_domain_rules(doc, domain_rules, query_attributes)

            # Only include if low contradiction and passes rules
            if contradiction_score < 0.3 and passes_rules:
                filtered_results.append(doc)

        return filtered_results

    def _dynamic_rerank(self, results: List[Document], query: str,
                       attributes: Dict[str, str], domain: str) -> List[Document]:
        """Dynamic re-ranking based on domain and attributes"""
        # Get domain-specific scoring weights
        scoring_weights = self._get_domain_scoring_weights(domain)

        # Calculate scores for each document
        scored_results = []
        for doc in results:
            score = self._calculate_document_score(
                doc, query, attributes, domain, scoring_weights
            )
            scored_results.append((doc, score))

        # Sort by score and return top results
        scored_results.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored_results[:self.config.get('final_k', 3)]]

    def _calculate_document_score(self, doc: Document, query: str,
                                 attributes: Dict[str, str], domain: str,
                                 weights: Dict[str, float]) -> float:
        """Calculate relevance score for a document"""
        score = 0.0

        # Semantic similarity score
        semantic_score = self._calculate_semantic_similarity(doc, query)
        score += semantic_score * weights.get('semantic', 0.4)

        # Attribute match score
        attribute_score = self._calculate_attribute_match(doc, attributes, domain)
        score += attribute_score * weights.get('attributes', 0.3)

        # Domain relevance score
        domain_score = self._calculate_domain_relevance(doc, domain)
        score += domain_score * weights.get('domain', 0.2)

        # Quality score
        quality_score = self._calculate_quality_score(doc)
        score += quality_score * weights.get('quality', 0.1)

        return score

# smart_agent/retrieval/domain_adapters.py
class DomainAdapter:
    """Adapts retrieval behavior for specific domains"""

    def __init__(self, domain: str, config: Dict):
        self.domain = domain
        self.config = config
        self.adapters = {
            'home_decor': HomeDecorAdapter(),
            'electronics': ElectronicsAdapter(),
            'fashion': FashionAdapter(),
            'automotive': AutomotiveAdapter(),
            'general': GeneralAdapter()
        }

    def adapt_retrieval(self, query: str, context: Dict) -> Dict[str, Any]:
        """Adapt retrieval parameters for domain"""
        adapter = self.adapters.get(self.domain, self.adapters['general'])
        return adapter.adapt(query, context)

    def get_scoring_weights(self) -> Dict[str, float]:
        """Get domain-specific scoring weights"""
        adapter = self.adapters.get(self.domain, self.adapters['general'])
        return adapter.get_scoring_weights()

    def get_filtering_rules(self) -> List[Callable]:
        """Get domain-specific filtering rules"""
        adapter = self.adapters.get(self.domain, self.adapters['general'])
        return adapter.get_filtering_rules()

# smart_agent/retrieval/adapters/home_decor_adapter.py
class HomeDecorAdapter:
    """Specialized adapter for home decor domain"""

    def adapt(self, query: str, context: Dict) -> Dict[str, Any]:
        """Adapt retrieval for home decor queries"""
        return {
            'boost_room_attributes': True,
            'boost_style_attributes': True,
            'boost_budget_attributes': True,
            'penalize_gender_mismatch': True,
            'prefer_visual_content': True
        }

    def get_scoring_weights(self) -> Dict[str, float]:
        """Home decor specific scoring weights"""
        return {
            'semantic': 0.3,
            'attributes': 0.4,
            'domain': 0.2,
            'quality': 0.1
        }

    def get_filtering_rules(self) -> List[Callable]:
        """Home decor specific filtering rules"""
        return [
            self._filter_by_room_type,
            self._filter_by_style_consistency,
            self._filter_by_budget_range,
            self._filter_by_gender_appropriateness
        ]

    def _filter_by_room_type(self, doc: Document, attributes: Dict) -> bool:
        """Filter documents by room type consistency"""
        if 'room' not in attributes:
            return True

        room = attributes['room']
        content = doc.page_content.lower()
        metadata = doc.metadata

        # Check if document is relevant to the specified room
        room_keywords = {
            'bedroom': ['bedroom', 'bed', 'sleeping', 'dresser', 'nightstand'],
            'living': ['living room', 'lounge', 'sofa', 'coffee table', 'tv'],
            'kitchen': ['kitchen', 'cooking', 'dining', 'cabinet', 'counter'],
            'bathroom': ['bathroom', 'bath', 'toilet', 'vanity', 'shower']
        }

        if room in room_keywords:
            return any(keyword in content for keyword in room_keywords[room])

        return True
```

### Planning Loop

```python
# Smart planning and execution
def smart_process_query(query: str, context: Dict) -> Response:
    # 1. Plan
    plan = planner.create_plan(query, context)

    # 2. Execute
    result = executor.execute(plan)

    # 3. Critic
    validation = critic.validate(result, query)

    # 4. Revise if needed
    if not validation.is_valid:
        plan = planner.revise_plan(plan, validation.feedback)
        result = executor.execute(plan)

    return result.response
```

### Memory Integration

```python
# Memory-aware processing
def memory_aware_process(query: str, session_id: str) -> Response:
    # 1. Load context
    memory = memory_manager.get_session_memory(session_id)
    context = memory.get_context()

    # 2. Process with context
    response = smart_process_query(query, context)

    # 3. Update memory
    memory.update_from_interaction(query, response)
    memory_manager.save_session_memory(session_id, memory)

    return response
```

## Evaluation Framework

### Metrics

1. **Retrieval Quality**

   - nDCG@k (k=5,10,20)
   - Top-1 relevance accuracy
   - Contradiction rate
   - Attribute match rate

2. **Task Success**

   - Instruction completion rate
   - Constraint satisfaction rate
   - User satisfaction score
   - Follow-up question relevance

3. **Conversation Quality**
   - Multi-turn coherence
   - Context retention
   - Naturalness score
   - Engagement metrics

### Test Scenarios

```json
{
  "scenarios": [
    {
      "id": "teen_boy_room",
      "query": "I want design suggestions for teenage boy room",
      "expected_attributes": {
        "gender": "male",
        "age": "teen",
        "room": "bedroom"
      },
      "should_exclude": ["girl", "female", "feminine"],
      "success_criteria": "All suggestions must be male/teen appropriate"
    },
    {
      "id": "budget_constrained_search",
      "query": "Show me sofas under 50000",
      "expected_attributes": { "product_type": "sofa", "budget": "<=50000" },
      "success_criteria": "All suggestions must be under budget"
    }
  ]
}
```

## Risk Mitigation

### Technical Risks

| Risk                   | Probability | Impact | Mitigation                                          |
| ---------------------- | ----------- | ------ | --------------------------------------------------- |
| Latency increase       | Medium      | High   | Caching, async processing, model optimization       |
| Cost increase          | High        | Medium | Batch processing, model selection, usage caps       |
| Quality regression     | Low         | High   | A/B testing, gradual rollout, rollback plan         |
| Integration complexity | Medium      | Medium | Modular design, clear interfaces, extensive testing |

### Business Risks

| Risk                | Probability | Impact | Mitigation                             |
| ------------------- | ----------- | ------ | -------------------------------------- |
| User confusion      | Low         | Medium | Clear communication, gradual rollout   |
| Performance issues  | Medium      | High   | Load testing, monitoring, auto-scaling |
| Data quality issues | Medium      | Medium | Validation pipelines, quality checks   |

## Success Criteria

### Phase 1 Success

- Retrieval quality improvement ≥20%
- Contradiction rate reduction ≥50%
- Latency increase ≤150ms
- Zero breaking changes to existing API

### Phase 2 Success

- Task completion rate ≥85%
- Self-correction success rate ≥70%
- User satisfaction improvement ≥25%
- Maintains backward compatibility

### Overall Success

- Overall quality improvement ≥40%
- User satisfaction ≥4.5/5.0
- Latency within budget
- Cost increase ≤20%
- Zero critical bugs in production

## How It Works: Dynamic vs Hardcoded

### Current Hardcoded Approach (What We're Replacing)

```python
# OLD: Hardcoded attributes
if "boy" in query:
    attributes["gender"] = "male"
if "teen" in query:
    attributes["age"] = "teen"
# ... more hardcoded rules
```

### New Dynamic Approach (What We're Building)

```python
# NEW: Dynamic discovery
def discover_attributes_for_domain(domain: str, data_sources: List) -> Dict:
    """Automatically discover attributes from data"""

    # 1. Analyze document metadata
    metadata_attributes = analyze_metadata(data_sources.metadata)

    # 2. Extract from user queries using LLM
    query_attributes = llm_extract_attributes(data_sources.queries, domain)

    # 3. Learn patterns from conversations
    conversation_attributes = learn_from_conversations(data_sources.conversations)

    # 4. Combine and validate
    return merge_and_validate_attributes([
        metadata_attributes, query_attributes, conversation_attributes
    ])
```

### Home Decor Configuration (Current Domain)

```yaml
# config/domains/home_decor.yaml
home_decor:
  # Seed attributes (will be expanded dynamically)
  seed_attributes:
    gender: [male, female, unisex]
    age: [child, teen, adult, senior]
    room: [bedroom, living, kitchen, bathroom, outdoor]
    style: [modern, traditional, scandinavian, industrial]
    budget: [low, medium, high, luxury]
    material: [wood, metal, fabric, glass, plastic]
    color: [red, blue, green, white, black, brown, gray]

  # Learning configuration
  learning:
    sources:
      [document_metadata, user_queries, conversation_history, product_catalog]
    update_frequency: "daily"
    confidence_threshold: 0.7
    min_occurrence_threshold: 5

  # Domain-specific rules
  rules:
    contradiction_penalties:
      gender:
        male: [girl, female, feminine, women, lady]
        female: [boy, male, masculine, men, guy]
      age:
        teen: [child, adult, senior, mature]
        child: [adult, teen, senior, mature]
      room:
        bedroom: [kitchen, bathroom, outdoor, garden]
        kitchen: [bedroom, bathroom, sleeping]

  # Scoring weights
  scoring_weights:
    semantic: 0.3
    attributes: 0.4
    domain: 0.2
    quality: 0.1
```

### Scaling to New Domains (Future)

```yaml
# config/domains/electronics.yaml (Auto-generated)
electronics:
  # Discovered attributes
  discovered_attributes:
    category: [phone, laptop, tablet, headphones, camera, smartwatch]
    brand: [apple, samsung, sony, dell, hp, lenovo, asus]
    price_range: [budget, mid_range, premium, luxury]
    features: [gaming, professional, casual, portable, wireless]
    os: [ios, android, windows, macos, linux]
    connectivity: [wifi, bluetooth, usb_c, wireless, 5g]
    screen_size: [small, medium, large, extra_large]
    storage: [low, medium, high, expandable]

  # Auto-learned rules
  learned_rules:
    contradiction_penalties:
      category:
        phone: [laptop, tablet, desktop]
        laptop: [phone, tablet, desktop]
      os:
        ios: [android, windows, linux]
        android: [ios, windows, macos]

  # Auto-tuned scoring
  scoring_weights:
    semantic: 0.25
    attributes: 0.45
    domain: 0.25
    quality: 0.05
```

### Key Benefits of Dynamic Approach

1. **Zero Code Changes for New Domains**

   - Just add data sources
   - System auto-discovers attributes
   - No hardcoded rules needed

2. **Continuous Learning**

   - Learns from user interactions
   - Updates attribute schemas automatically
   - Improves over time

3. **Domain-Specific Optimization**

   - Each domain gets optimized scoring
   - Custom filtering rules per domain
   - Adaptive to domain characteristics

4. **Fallback Handling**
   - Graceful degradation for unknown domains
   - Generic attributes as fallback
   - Confidence-based decision making

## Implementation Strategy

### Phase 1: Dynamic Foundation (Weeks 1-2)

- [ ] Build `DynamicAttributeDiscovery` system
- [ ] Implement `AttributeStore` for persistence
- [ ] Create `LLMAttributeExtractor` for query analysis
- [ ] Set up home decor configuration

### Phase 2: Dynamic Retrieval (Weeks 3-4)

- [ ] Build `DynamicRetriever` with domain detection
- [ ] Implement `ContradictionDetector` with learned rules
- [ ] Create `DomainAdapter` system
- [ ] Add home decor specific adapter

### Phase 3: Learning & Adaptation (Weeks 5-6)

- [ ] Implement `PatternLearner` for continuous learning
- [ ] Add user feedback integration
- [ ] Set up automatic attribute updates
- [ ] Create monitoring and analytics

### Phase 4: Multi-Domain Support (Weeks 7-8)

- [ ] Test with electronics domain
- [ ] Add fashion domain support
- [ ] Implement domain switching
- [ ] Performance optimization

## Next Steps

1. **Immediate (This Week)**

   - [x] Set up evaluation framework
   - [x] Create baseline metrics
   - [x] Complete Phase 1 (Hybrid + Reranker)
   - [ ] Kick off Phase 2 (Planner → Executor → Critic)

2. **Short-term (Next 2 Weeks)**

   - [ ] Implement minimal Planner that emits {clarify → retrieve → compare → answer}
   - [ ] Wrap current retriever in an Executor with trace logging
   - [ ] Add Critic rubric: must-have coverage, evidence grounding, contradiction-free gate
   - [ ] One auto-revise cycle (adjust backoff or rerun route)
   - [ ] Measure Phase 2 impact on task completion and latency

3. **Medium-term (Next Month)**

   - [ ] Implement planning loop
   - [ ] Add memory stack
   - [ ] Begin user testing

4. **Long-term (Next Quarter)**
   - [ ] Full conversational polish
   - [ ] Production deployment
   - [ ] Continuous improvement

## Resources Required

### Development

- 1 Senior AI Engineer (full-time)
- 1 ML Engineer (part-time)
- 1 QA Engineer (part-time)

### Infrastructure

- GPU instances for model training/testing
- Additional storage for enhanced indexes
- Monitoring and logging infrastructure

### Timeline

- **Total Duration:** 10 weeks
- **Critical Path:** Retrieval → Planning → Memory → Polish
- **Dependencies:** Evaluation framework, baseline metrics

---

_This plan serves as the single source of truth for the smart agent re-architecture project. All implementation decisions should reference this document and updates should be tracked here._
