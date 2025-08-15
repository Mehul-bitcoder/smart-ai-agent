# 🚀 COMPREHENSIVE MIGRATION PLAN: DeBERTa → Rasa DIET

## 📋 **EXECUTIVE SUMMARY**

**Current State**: DeBERTa-v3-small model with 1,000 high-quality BLOG_QUERY examples  
**Target State**: Rasa DIET model with 5,348+ examples for 70%-30% blog-product split  
**Timeline**: 4 weeks  
**Resource Requirements**: 4-core CPU, 16GB RAM

---

## 🎯 **MIGRATION OBJECTIVES**

### **Primary Goals**

1. **Replace DeBERTa** with Rasa DIET for intent classification
2. **Achieve 70%-30%** blog vs product intent distribution
3. **Improve conversational** intent understanding
4. **Maintain system** stability during transition

### **Success Metrics**

- Intent classification accuracy: >90%
- Response time: <500ms
- Memory usage: <8GB
- Zero downtime during migration

---

## 📅 **PHASE-BY-PHASE MIGRATION ROADMAP**

### **🔄 PHASE 1: PREPARATION & DATA EXPANSION (Week 1-2)**

#### **1.1 Data Quality Assessment**

- [x] ✅ **COMPLETED**: 1,000 high-quality BLOG_QUERY examples from 250 blogs
- [ ] **PENDING**: Analyze current data distribution and patterns
- [ ] **PENDING**: Identify gaps in intent coverage

#### **1.2 Data Expansion Strategy**

- [ ] **Create additional 4,348 examples** to reach 5,348 total
- [ ] **Focus areas**:
  - Design & Knowledge queries (40%)
  - Style & Preference queries (25%)
  - Room-specific queries (20%)
  - Budget & Implementation queries (15%)

#### **1.3 Data Validation**

- [ ] **Cross-validate** with existing product intent data
- [ ] **Ensure 70%-30%** blog-product split
- [ ] **Test intent classification** quality

---

### **🔧 PHASE 2: RASA DIET SETUP & CONFIGURATION (Week 3)**

#### **2.1 Environment Setup**

```bash
# Install Rasa
pip install rasa

# Create Rasa project
rasa init --no-prompt

# Install additional dependencies
pip install rasa[spacy]
python -m spacy download en_core_web_sm
```

#### **2.2 Project Structure**

```
backend/rasa/
├── data/
│   ├── nlu.yml          # Training data
│   ├── domain.yml       # Intents, entities, actions
│   └── stories.yml      # Conversation flows
├── config.yml           # Model configuration
├── endpoints.yml        # API endpoints
└── actions.py          # Custom actions
```

#### **2.3 Configuration Files**

**`config.yml`**

```yaml
language: en
pipeline:
  - name: WhitespaceTokenizer
  - name: RegexFeaturizer
  - name: LexicalSyntacticFeaturizer
  - name: CountVectorsFeaturizer
  - name: CountVectorsFeaturizer
    analyzer: char_wb
    min_ngram: 1
    max_ngram: 4
  - name: DIETClassifier
    epochs: 100
    learning_rate: 0.001
    bert_model_name: "bert-base-uncased"
    number_of_transformer_layers: 2
    weight_sparsity: 0.7
    embedding_dimension: 20
    hidden_layers_sizes:
      text: [256, 128]
    number_of_attention_heads: 4
    use_masked_language_model: true
    additional_vocabulary_size: 1000
    evaluate_every_number_of_epochs: 20
    evaluate_on_number_of_examples: 0
  - name: EntitySynonymMapper
  - name: ResponseSelector
    epochs: 100
    constrain_similarities: true
```

**`domain.yml`**

```yaml
version: "3.1"

intents:
  - BLOG_QUERY
  - PRODUCT_SEARCH
  - BUDGET_QUERY
  - PRODUCT_DETAIL
  - WARRANTY_QUERY
  - HELP
  - GREETING
  - CLARIFY
  - CATEGORY_LIST
  - INVALID

entities:
  - SIZE
  - ROOM
  - STYLE
  - BUDGET
  - MATERIAL
  - COLOR

slots:
  size:
    type: text
    mappings:
      - type: from_entity
        entity: SIZE
  room:
    type: text
    mappings:
      - type: from_entity
        entity: ROOM
  style:
    type: text
    mappings:
      - type: from_entity
        entity: STYLE

responses:
  utter_BLOG_QUERY:
    - text: "I'd love to help you with design ideas and tips! What specific aspect are you looking for?"
  utter_PRODUCT_SEARCH:
    - text: "I can help you find the perfect products! What are you looking for today?"

actions:
  - action_classify_intent
  - action_extract_entities
  - action_generate_response
```

---

### **🧪 PHASE 3: TRAINING & INTEGRATION (Week 4)**

#### **3.1 Data Conversion**

- [ ] **Convert JSONL to Rasa format**
- [ ] **Create training data** in `nlu.yml`
- [ ] **Validate data quality**

#### **3.2 Model Training**

```bash
# Train the model
rasa train

# Test the model
rasa test

# Evaluate performance
rasa test --fail-on-prediction-errors
```

#### **3.3 Integration Points**

- [ ] **Update `IntentClassifierFactory`**
- [ ] **Create `RasaDIETClassifier`** class
- [ ] **Modify `langgraph_agent.py`**
- [ ] **Update configuration files**

---

## 🔌 **TECHNICAL INTEGRATION DETAILS**

### **1. New Rasa DIET Classifier Class**

**File**: `backend/rag/intent_modules/rasa_diet_classifier.py`

**Key Features**:

- HTTP client to Rasa server
- Fallback to rule-based classifier
- Conversation context support
- Entity extraction
- Health monitoring

**Integration Points**:

- Extends `BaseIntentClassifier`
- Implements `classify_intent()` method
- Provides fallback mechanism
- Supports conversation context

### **2. Updated Factory Registration**

**File**: `backend/rag/intent_modules/factory.py`

**Changes**:

- Add `RasaDIETIntentClassifier` to `_implementations`
- Update factory methods
- Maintain backward compatibility

### **3. Configuration Updates**

**File**: `backend/rag/intent_modules/config.py`

**New Settings**:

- `rasa_server_url`: Rasa server endpoint
- `rasa_model_name`: Model to use
- `rasa_timeout`: Request timeout
- `rasa_fallback_enabled`: Enable/disable fallback

---

## 🚀 **DEPLOYMENT STRATEGY**

### **1. Blue-Green Deployment**

- **Blue Environment**: Current DeBERTa system
- **Green Environment**: New Rasa DIET system
- **Switch**: Gradual traffic migration

### **2. Rollback Plan**

- **Immediate rollback** to DeBERTa if issues arise
- **Performance monitoring** during transition
- **A/B testing** for intent classification accuracy

### **3. Monitoring & Alerts**

- **Intent classification accuracy** < 85%
- **Response time** > 1 second
- **Memory usage** > 12GB
- **Error rate** > 5%

---

## 📊 **RESOURCE REQUIREMENTS**

### **Development Phase**

- **CPU**: 4 cores (adequate)
- **RAM**: 16GB (sufficient)
- **Storage**: +2GB for Rasa models
- **Network**: Local development

### **Production Phase**

- **CPU**: 4 cores (minimum)
- **RAM**: 16GB (recommended)
- **Storage**: +5GB for models and data
- **Network**: Stable internet for model updates

---

## ⚠️ **RISKS & MITIGATION**

### **High Risk**

1. **Data quality issues** → Extensive validation and testing
2. **Performance degradation** → Fallback to DeBERTa
3. **Integration complexity** → Phased rollout

### **Medium Risk**

1. **Training time** → Optimize model parameters
2. **Memory usage** → Model optimization
3. **API compatibility** → Thorough testing

### **Low Risk**

1. **Dependency conflicts** → Virtual environment isolation
2. **Configuration errors** → Automated validation

---

## 🎯 **SUCCESS CRITERIA**

### **Week 1-2: Data Preparation**

- [ ] 5,348+ high-quality BLOG_QUERY examples
- [ ] 70%-30% blog-product intent distribution
- [ ] Data validation completed

### **Week 3: Rasa Setup**

- [ ] Rasa environment configured
- [ ] Project structure created
- [ ] Configuration files ready

### **Week 4: Integration**

- [ ] Rasa DIET model trained
- [ ] System integration completed
- [ ] Performance testing passed
- [ ] Rollout to production

---

## 🔄 **NEXT STEPS**

### **Immediate Actions (This Week)**

1. **Analyze current 1,000 examples** for quality and patterns
2. **Create data expansion plan** for remaining 4,348 examples
3. **Set up Rasa development environment**

### **Week 2 Actions**

1. **Generate additional training data**
2. **Validate data quality and distribution**
3. **Prepare Rasa project structure**

### **Week 3 Actions**

1. **Configure Rasa DIET pipeline**
2. **Train initial model**
3. **Begin integration planning**

---

## 📞 **SUPPORT & RESOURCES**

### **Documentation**

- [Rasa DIET Documentation](https://rasa.com/docs/rasa/components#dietclassifier)
- [Intent Classification Best Practices](https://rasa.com/docs/rasa/training-data-format)
- [Model Configuration Guide](https://rasa.com/docs/rasa/model-configuration)

### **Community Support**

- [Rasa Community Forum](https://forum.rasa.com/)
- [GitHub Issues](https://github.com/RasaHQ/rasa/issues)
- [Stack Overflow](https://stackoverflow.com/questions/tagged/rasa)

---

## 📋 **IMPLEMENTATION CHECKLIST**

### **Phase 1: Data Preparation**

- [ ] Analyze existing 1,000 BLOG_QUERY examples
- [ ] Identify data quality patterns and gaps
- [ ] Create data expansion strategy
- [ ] Generate additional 4,348 examples
- [ ] Validate 70%-30% blog-product split
- [ ] Test data quality with current system

### **Phase 2: Rasa Setup**

- [ ] Install Rasa and dependencies
- [ ] Create Rasa project structure
- [ ] Configure DIET pipeline
- [ ] Set up domain configuration
- [ ] Prepare training data format
- [ ] Test Rasa installation

### **Phase 3: Integration**

- [ ] Create RasaDIETClassifier class
- [ ] Update IntentClassifierFactory
- [ ] Modify configuration files
- [ ] Integrate with LangGraph agent
- [ ] Test end-to-end flow
- [ ] Performance optimization

### **Phase 4: Deployment**

- [ ] Train final Rasa model
- [ ] A/B testing setup
- [ ] Gradual rollout
- [ ] Performance monitoring
- [ ] Rollback procedures
- [ ] Production deployment

---

## 🔍 **DATA ANALYSIS PLAN**

### **Current Data Assessment**

- **File**: `backend/data/training/intent/blog-query-correct.jsonl`
- **Lines**: 1,000
- **Quality**: High (from 250 blogs)
- **Coverage**: Need analysis

### **Data Expansion Strategy**

1. **Analyze existing patterns** in current data
2. **Identify missing intent variations**
3. **Create diverse examples** for each sub-category
4. **Ensure conversational flow** patterns
5. **Validate against product intent data**

### **Target Distribution**

- **BLOG_QUERY**: 70% (5,348 examples)
- **PRODUCT_SEARCH**: 15% (1,146 examples)
- **BUDGET_QUERY**: 8% (611 examples)
- **PRODUCT_DETAIL**: 5% (382 examples)
- **Other intents**: 2% (153 examples)

---

## 🎯 **READY TO START THE MIGRATION?**

**This comprehensive plan provides everything you need to migrate from DeBERTa to Rasa DIET:**

✅ **Clear phases** with specific timelines  
✅ **Technical details** for each step  
✅ **Risk assessment** and mitigation strategies  
✅ **Resource requirements** and constraints  
✅ **Success criteria** and monitoring  
✅ **Implementation checklist** for tracking progress

**Next step**: Begin with **Phase 1: Data Analysis and Expansion** to understand your current data quality and plan the expansion to 5,348 examples!
