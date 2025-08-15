# Phase 3: Enhanced Intent Classification with Domain Detection

## Overview

Phase 3 implements an enhanced intent classification system that integrates domain detection with intent classification, providing confidence scoring with domain awareness and metadata enrichment for routing decisions. This system maintains the 87-13 knowledge vs. product split while dynamically detecting domains using spaCy for automatic pattern recognition.

## Key Features

### 3.1 Intent Configuration Update

- **New Intent Types**: Added `BLOG_QUERY` intent to support knowledge-focused queries
- **Intent Distribution**: Configured distribution matching Phase 3 requirements:
  - BLOG_QUERY: 87%
  - PRODUCT_SEARCH: 5%
  - BUDGET_QUERY: 4%
  - PRODUCT_DETAIL: 3%
  - WARRANTY_QUERY: 1%
- **Knowledge vs. Product Split**: Maintains 87% knowledge focus vs. 13% product focus
- **Domain-Aware Settings**: Configurable domain detection and confidence boosting

### 3.2 Enhanced Intent Classifier

- **Domain Detection Integration**: Uses existing `DynamicDomainClassifier` for automatic domain classification
- **Confidence Scoring**: Domain-aware confidence scoring with configurable boosting
- **Metadata Enrichment**: Rich metadata for routing decisions and analytics
- **Performance Tracking**: Comprehensive performance statistics and monitoring

### 3.3 Domain-Aware Classification

- **Dynamic Detection**: Uses spaCy for automatic domain classification without hardcoded patterns
- **Confidence Boosting**: Higher confidence for clear domain matches (configurable boost up to 15%)
- **Intent Distribution**: Maintains specified knowledge vs. product split
- **Fallback Strategy**: Robust fallback mechanisms for edge cases

## Implementation Details

### File Structure

```
backend/rag/intent_modules/
├── config.py                           # Updated configuration with Phase 3 settings
├── enhanced_intent_classifier.py       # New enhanced intent classifier
├── base.py                            # Updated with BLOG_QUERY intent type
├── factory.py                         # Updated factory with enhanced classifier
└── domain_classifier.py               # Existing domain classifier (integrated)
```

### Configuration

The enhanced intent classifier supports the following configuration options:

```python
config = {
    "intent_distribution": {
        "BLOG_QUERY": 0.87,
        "PRODUCT_SEARCH": 0.05,
        "BUDGET_QUERY": 0.04,
        "PRODUCT_DETAIL": 0.03,
        "WARRANTY_QUERY": 0.01
    },
    "knowledge_vs_product_split": 0.87,
    "domain_aware_classification": True,
    "domain_confidence_boost": 0.15,
    "domain_classification_enabled": True,
    "domain_classifier_model": "en_core_web_sm"
}
```

### Environment Variables

The system supports configuration through environment variables:

```bash
# Intent Classification
INTENT_IMPLEMENTATION=enhanced_hybrid
INTENT_CONFIDENCE_THRESHOLD=0.7
INTENT_FALLBACK_STRATEGY=best_confidence

# Intent Distribution
KNOWLEDGE_VS_PRODUCT_SPLIT=0.87
DOMAIN_AWARE_CLASSIFICATION=true
DOMAIN_CONFIDENCE_BOOST=0.15

# Domain Classification
DOMAIN_CLASSIFICATION_ENABLED=true
DOMAIN_CLASSIFIER_MODEL=en_core_web_sm
```

## Usage

### Basic Usage

```python
from rag.intent_modules.enhanced_intent_classifier import EnhancedIntentClassifier

# Initialize with configuration
classifier = EnhancedIntentClassifier(config)

# Classify user message
result = classifier.classify_intent("How do I choose furniture for my living room?")

# Access results
print(f"Intent: {result.intent.value}")
print(f"Confidence: {result.confidence:.1%}")
print(f"Domain: {result.metadata.get('domain')}")
print(f"Domain Confidence: {result.metadata.get('domain_confidence'):.1%}")
```

### Factory Integration

```python
from rag.intent_modules.factory import IntentClassifierFactory

# Create enhanced classifier through factory
classifier = IntentClassifierFactory.create("enhanced_hybrid", config)

# Use the classifier
result = classifier.classify_intent(user_message)
```

### Configuration Validation

```python
from rag.intent_modules.config import IntentClassifierConfig

# Create configuration
config = IntentClassifierConfig.from_environment()

# Validate configuration
if config.is_valid():
    print("Configuration is valid")
else:
    issues = config.validate()
    for issue in issues:
        print(f"Configuration issue: {issue}")
```

## Classification Process

### 1. Domain Classification

- Uses spaCy-based `DynamicDomainClassifier`
- Automatically detects domains: VASTU, DESIGN, TIPS, TRENDS, MATERIALS, ROOM_SPECIFIC, GENERAL
- Provides confidence scores and reasoning

### 2. Intent Classification

- Applies base intent distribution probabilities
- Uses domain-aware scoring to adjust probabilities
- Applies keyword and pattern-based scoring
- Selects best intent based on highest confidence

### 3. Confidence Boosting

- Applies domain confidence boost for high-confidence domain matches
- Configurable boost amount (default: 15%)
- Ensures confidence doesn't exceed 100%

### 4. Metadata Enrichment

- Domain information and confidence
- Intent classification metadata
- Performance metrics
- Timestamp and processing information

## Domain Detection

The system automatically detects domains using the existing `DynamicDomainClassifier`:

- **VASTU**: Vastu Shastra principles and directional guidance
- **DESIGN**: Design principles and aesthetic choices
- **TIPS**: Practical advice and actionable tips
- **TRENDS**: Current trends and modern styles
- **MATERIALS**: Materials and construction aspects
- **ROOM_SPECIFIC**: Room-specific content
- **GENERAL**: General home decor content

## Performance Monitoring

The enhanced classifier provides comprehensive performance statistics:

```python
stats = classifier.get_performance_stats()

# Available metrics:
# - avg_processing_time: Average classification time
# - total_queries: Total number of queries processed
# - success_rate: Classification success rate
# - domain_classifications: Number of successful domain classifications
# - domain_classification_rate: Rate of successful domain detection
```

## Testing

Run the comprehensive test suite:

```bash
cd backend
python test_enhanced_intent_classification.py
```

The test suite covers:

- Configuration validation
- Intent classification accuracy
- Domain detection performance
- Confidence scoring
- Metadata enrichment
- Performance metrics

## Integration Points

### Existing Systems

- **Intent Classifier Factory**: Seamlessly integrated as "enhanced_hybrid" implementation
- **Base Intent Types**: Extended with BLOG_QUERY intent
- **Domain Classifier**: Leverages existing spaCy-based domain detection
- **Configuration System**: Enhanced with Phase 3 specific settings

### Future Extensions

- **Machine Learning Models**: Can integrate with trained models for improved accuracy
- **Analytics Dashboard**: Rich metadata supports comprehensive analytics
- **A/B Testing**: Configurable parameters support experimentation
- **Multi-language Support**: Domain classifier can be extended for other languages

## Error Handling

The system includes robust error handling:

- **Graceful Degradation**: Falls back to basic classification if domain detection fails
- **Configuration Validation**: Comprehensive validation of all configuration parameters
- **Performance Monitoring**: Tracks and reports on system performance
- **Logging**: Detailed logging for debugging and monitoring

## Best Practices

### Configuration

- Set appropriate confidence thresholds based on your use case
- Monitor domain classification performance and adjust boost values
- Validate configuration before deployment

### Performance

- Monitor processing times and adjust as needed
- Use appropriate spaCy model size for your performance requirements
- Consider caching domain classification results for repeated queries

### Monitoring

- Track intent classification accuracy
- Monitor domain detection performance
- Analyze confidence score distributions
- Use metadata for routing optimization

## Troubleshooting

### Common Issues

1. **Domain Classifier Not Available**

   - Ensure spaCy is installed: `pip install spacy`
   - Download required model: `python -m spacy download en_core_web_sm`

2. **Low Classification Confidence**

   - Check intent distribution configuration
   - Verify domain classification is working
   - Review keyword patterns and scoring

3. **Configuration Validation Errors**
   - Ensure intent distribution probabilities sum to 1.0
   - Check domain confidence boost is within valid range (0.0-0.5)
   - Verify all required environment variables are set

### Debug Mode

Enable debug logging for detailed analysis:

```python
import logging
logging.getLogger('rag.intent_modules').setLevel(logging.DEBUG)
```

## Conclusion

Phase 3 successfully implements enhanced intent classification with domain detection, providing:

- **Improved Accuracy**: Domain-aware classification with confidence boosting
- **Rich Metadata**: Comprehensive information for routing and analytics
- **Flexible Configuration**: Configurable parameters for different use cases
- **Robust Integration**: Seamless integration with existing systems
- **Performance Monitoring**: Comprehensive tracking and reporting

The system maintains the required 87-13 knowledge vs. product split while providing dynamic domain detection and enhanced confidence scoring for improved user experience and system performance.
