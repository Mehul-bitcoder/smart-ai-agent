# Cursor Guardrails for Smart AI Agent

## Overview

This document outlines the core guardrails and development principles that must be followed when working on the Smart AI Agent project using Cursor AI. These guardrails ensure we build scalable, intelligent, and adaptable systems that leverage the full power of modern LLMs.

## Core Guardrails

### 1. Self-Learning and Self-Correcting Agent

**Principle**: The agent should continuously learn from interactions, identify its own mistakes, and automatically improve its performance without external intervention.

#### ✅ DO:

- Implement feedback loops that capture interaction outcomes
- Build self-evaluation mechanisms that assess response quality
- Create automatic error detection and correction systems
- Design agents that learn from both successful and failed interactions
- Implement memory systems that retain learnings across sessions
- Build confidence scoring to identify uncertain responses
- Create self-improvement cycles that refine prompts and strategies

#### ❌ DON'T:

- Build static systems that never improve
- Ignore interaction feedback and outcomes
- Create agents that repeat the same mistakes
- Implement systems without self-awareness capabilities
- Build agents that can't recognize their own limitations
- Create systems that require manual intervention for improvements

#### Examples:

```python
# ❌ Bad: Static agent with no learning
def generate_response(query):
    return llm.complete(FIXED_PROMPT + query)

# ✅ Good: Self-learning agent with feedback integration
class SelfLearningAgent:
    def generate_response(self, query, session_context):
        # Learn from previous interactions
        learned_patterns = self.extract_learnings(session_context)

        # Self-evaluate confidence
        confidence = self.assess_confidence(query, learned_patterns)

        # Adapt prompt based on learnings
        adaptive_prompt = self.build_adaptive_prompt(
            query, learned_patterns, confidence
        )

        response = llm.complete(adaptive_prompt)

        # Self-correct if confidence is low
        if confidence < self.confidence_threshold:
            response = self.self_correct(response, query)

        # Learn from this interaction
        self.update_learnings(query, response, feedback=None)

        return response

    def self_correct(self, response, query):
        """Self-correction mechanism"""
        critique = self.critique_response(response, query)
        if critique.needs_improvement:
            return self.improve_response(response, critique.suggestions)
        return response
```

### 2. Scalable Solutions Over Fixed Code Changes

**Principle**: Focus on building scalable solutions that can handle any dataset, rather than implementing one-off fixes for isolated issues.

#### ✅ DO:

- Design systems that automatically adapt to new scenarios
- Build flexible architectures that handle diverse user queries
- Create configuration-driven solutions that can be tuned without code changes
- Implement generic, reusable components that work across different datasets
- Use feature flags and configuration files for behavioral changes

#### ❌ DON'T:

- Hardcode specific logic for individual use cases
- Create fixed solutions that only work for current data
- Implement one-off patches for specific edge cases
- Build rigid systems that require code changes for new requirements
- Use hardcoded business rules in retrieval or processing logic

#### Examples:

```python
# ❌ Bad: Hardcoded fix for specific case
if query.contains("teenage boy"):
    filter_results_for_boys()

# ✅ Good: Generic, configurable solution
def apply_audience_filter(query, results, config):
    audience_attributes = llm_extract_audience(query, config.audience_prompts)
    return semantic_filter(results, audience_attributes, config.filter_weights)
```

### 3. Create a Smart, Reactive Agent

**Principle**: The agent should be intelligent, agentic, and capable of reacting dynamically to any dataset with automatic context-based adjustments.

#### ✅ DO:

- Implement self-adjusting systems that operate on real-time data
- Build reactive components that respond to context changes
- Create agents that learn and adapt from interactions
- Design systems that continuously improve without manual intervention
- Use LLM-driven intelligence for decision making

#### ❌ DON'T:

- Create static, rule-based systems
- Build agents that require manual tuning for each scenario
- Implement fixed decision trees
- Create systems that can't adapt to new data patterns
- Use hardcoded thresholds or cutoffs

#### Examples:

```python
# ❌ Bad: Static rule-based approach
def categorize_query(query):
    if "bedroom" in query:
        return "bedroom"
    elif "living room" in query:
        return "living_room"
    # ... more hardcoded rules

# ✅ Good: LLM-driven reactive categorization
def categorize_query(query, context, llm_service):
    return llm_service.extract_intent(
        query=query,
        context=context,
        prompt_template=DYNAMIC_CATEGORIZATION_PROMPT
    )
```

### 4. Utilizing the Full Power of GPT Models

**Principle**: Leverage the complete potential of GPT models without restricting them with rigid rules or constraints.

#### ✅ DO:

- Trust LLM capabilities for complex reasoning tasks
- Use rich, contextual prompts that guide model behavior
- Leverage function calling and structured outputs
- Allow models to make nuanced decisions
- Design prompts that encourage creative and adaptive responses

#### ❌ DON'T:

- Over-constrain models with rigid rules
- Use models only for simple classification tasks
- Implement extensive post-processing to "fix" model outputs
- Create systems that don't trust model judgment
- Limit model capabilities with excessive guardrails

#### Examples:

```python
# ❌ Bad: Over-constraining the model
def generate_response(query, context):
    response = llm.complete(f"Answer this query: {query}")
    # Extensive post-processing and filtering
    if not meets_rigid_criteria(response):
        return fallback_response()
    return sanitized_response(response)

# ✅ Good: Trusting model with good prompts
def generate_response(query, context, user_preferences):
    prompt = build_rich_prompt(
        query=query,
        context=context,
        preferences=user_preferences,
        examples=few_shot_examples,
        guidelines=soft_guidelines
    )
    return llm.complete(prompt, structured_output=True)
```

### 5. Reliance on Prompt Engineering, Not Code Fixes

**Principle**: Rely heavily on prompt engineering to guide models effectively, instead of resorting to code fixes for specific issues.

#### ✅ DO:

- Invest in sophisticated prompt templates and engineering
- Use few-shot examples and contextual guidance
- Implement prompt versioning and A/B testing
- Create dynamic prompts that adapt to context
- Use prompt engineering to handle edge cases

#### ❌ DON'T:

- Write code to fix issues that could be solved with better prompts
- Implement complex parsing logic for model outputs
- Use extensive post-processing instead of better prompting
- Create code-based workarounds for prompt limitations
- Ignore the power of well-crafted prompts

#### Examples:

```python
# ❌ Bad: Code fix for model behavior
def process_recommendation(raw_output):
    # Complex parsing and fixing logic
    if not is_valid_format(raw_output):
        return reformat_output(raw_output)
    if missing_required_fields(raw_output):
        return add_default_fields(raw_output)
    return raw_output

# ✅ Good: Prompt engineering solution
RECOMMENDATION_PROMPT = """
You are an expert home decor advisor. Generate recommendations in this exact JSON format:
{
    "items": [{"name": str, "reason": str, "price_range": str}],
    "style_notes": str,
    "compatibility": str
}

Context: {context}
User Query: {query}
User Preferences: {preferences}

Examples:
{few_shot_examples}

Ensure all fields are present and properly formatted.
"""
```

## Automatic Guardrail Integration

### Prompt Templates and Guardrail Enforcement

**These guardrails are automatically integrated into all system prompts through:**

1. **Base Prompt Templates**: All prompts inherit core guardrail principles
2. **Dynamic Context Injection**: Guardrails are contextually applied based on interaction type
3. **Self-Monitoring Instructions**: Prompts include self-evaluation and correction directives
4. **Learning Integration**: Every prompt includes instructions for capturing and applying learnings

### Example Base Prompt Structure:

```python
BASE_GUARDRAIL_PROMPT = """
You are an intelligent, self-learning AI agent. Follow these core principles:

1. SELF-LEARNING: Continuously learn from this interaction. Identify patterns, mistakes, and improvements.
2. ADAPTABILITY: Adapt your approach based on context and previous learnings.
3. INTELLIGENCE: Use your full reasoning capabilities without rigid constraints.
4. PROMPT-DRIVEN: Solve problems through reasoning, not through requesting code fixes.
5. SCALABILITY: Provide solutions that work across different scenarios and datasets.

Self-Monitoring Instructions:
- Assess your confidence in your response
- Identify potential improvements or corrections needed
- Note any learnings from this interaction
- Adapt your strategy based on context

Previous Learnings: {learned_patterns}
Current Context: {context}
Confidence Threshold: {confidence_threshold}

Your task: {specific_task}
"""
```

### Automatic Integration Mechanisms:

1. **Template Inheritance**: All specific prompts extend the base guardrail template
2. **Context-Aware Injection**: Guardrails are dynamically emphasized based on interaction complexity
3. **Learning Loop Integration**: Each response includes self-assessment and learning capture
4. **Confidence-Based Adaptation**: Prompts automatically adjust based on the agent's confidence level

## Development Guidelines

### Architecture Principles

1. **LLM-First Design**: Use LLMs for reasoning, decision-making, and content generation
2. **Configuration-Driven**: Make behavior configurable through prompts and feature flags
3. **Modular Components**: Build reusable, composable components
4. **Observability**: Implement comprehensive logging and monitoring
5. **Graceful Degradation**: Handle failures elegantly without breaking user experience

### Code Organization

```
smart_agent/
├── llm_router/          # LLM-driven routing and decision making
├── planning/            # Agentic planning and execution
├── prompts/             # Centralized prompt templates
├── config/              # Feature flags and configuration
└── observability/       # Logging, metrics, and monitoring
```

### Prompt Management

1. **Centralized Templates**: Store all prompts in dedicated template files
2. **Version Control**: Track prompt changes and performance impact
3. **Dynamic Context**: Inject relevant context into prompts
4. **Few-Shot Examples**: Use examples to guide model behavior
5. **Structured Outputs**: Use function calling for consistent formats

### Testing and Evaluation

1. **Prompt Testing**: Test prompt variations systematically
2. **End-to-End Evaluation**: Test complete user journeys
3. **Performance Monitoring**: Track model performance over time
4. **A/B Testing**: Compare different approaches empirically
5. **User Feedback**: Incorporate real user feedback into improvements

## Implementation Checklist

When implementing new features or fixing issues, ensure:

- [ ] Solution is generic and scalable, not specific to current data
- [ ] LLM capabilities are fully utilized for reasoning tasks
- [ ] Prompts are well-engineered and contextually rich
- [ ] Configuration allows behavior tuning without code changes
- [ ] System can adapt to new scenarios automatically
- [ ] Observability is built-in for monitoring and debugging
- [ ] No hardcoded business rules or rigid constraints
- [ ] Code is modular and reusable across different contexts

## Anti-Patterns to Avoid

1. **Hardcoded Solutions**: Avoid fixing specific cases with hardcoded logic
2. **Model Micromanagement**: Don't over-constrain or second-guess model outputs
3. **Code-Heavy Fixes**: Don't use complex code when better prompts would suffice
4. **Static Systems**: Avoid building systems that can't adapt to new data
5. **Rule-Based Logic**: Don't replace LLM intelligence with rigid rules

## Success Metrics

- **Adaptability**: System handles new queries without code changes
- **Scalability**: Performance remains consistent across different datasets
- **Intelligence**: LLM-driven decisions improve over time
- **Maintainability**: Changes are made through configuration, not code
- **User Satisfaction**: Users receive relevant, helpful responses consistently

## Conclusion

These guardrails ensure we build intelligent, scalable, and maintainable AI systems that leverage the full power of modern LLMs. By following these principles, we create solutions that adapt and improve over time rather than requiring constant manual intervention.

Remember: **Trust the LLM, engineer the prompts, configure the behavior, and let the system adapt.**
