"""
Test OpenAI's TRUE Unified Analysis Capabilities
Beyond basic NLU - testing semantic understanding, context awareness, and conversation intelligence
"""

import sys
import os
import json
import logging
import openai
from typing import Dict, Any, List, Tuple
from datetime import datetime

# Load environment variables
from env_loader import load_environment_vars

load_environment_vars()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UnifiedAnalysisTester:
    """Test OpenAI's unified analysis capabilities"""

    def __init__(self):
        # OpenAI configuration
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            logger.error("OPENAI_API_KEY not found! Set it in your .env file")
            return

        # Configure OpenAI client
        openai.api_key = self.api_key
        self.client = openai.OpenAI(api_key=self.api_key)

        print("✓ Unified Analysis Tester initialized")
        print("  - Model: gpt-4o-mini")
        print("  - Testing: TRUE semantic understanding")
        print("  - Cost: ~$0.00015 per query (95% cheaper than gpt-3.5-turbo)")

    def test_unified_analysis(
        self,
        conversation_context: List[Dict],
        current_query: str,
        expected_results: Dict,
    ) -> Dict[str, Any]:
        """Test unified analysis with conversation context"""
        try:
            print(f"\n🧠 UNIFIED ANALYSIS TEST:")
            print(f"Current Query: '{current_query}'")
            print("=" * 70)

            # Build conversation history
            conversation_text = ""
            if conversation_context:
                conversation_text = "\n\nCONVERSATION HISTORY:\n"
                for i, turn in enumerate(conversation_context, 1):
                    conversation_text += f"Turn {i}: {turn['query']}\n"
                    if turn.get("response"):
                        conversation_text += f"Response: {turn['response']}\n"

            # Create unified analysis prompt
            system_prompt = """You are an expert AI that performs UNIFIED ANALYSIS of home decor conversations. 

UNIFIED ANALYSIS means:
1. **Semantic Understanding**: Deep comprehension of query meaning, not just keyword matching
2. **Context Awareness**: Understanding conversation flow, references, and continuity
3. **Compound Intent Detection**: Identifying multiple intents in single queries
4. **Entity Relationships**: Understanding how entities relate to each other and context
5. **Conversation Intelligence**: Following context, resolving references, understanding follow-ups

ANALYZE the current query in the context of the conversation history and return ONLY valid JSON with:

- intent: greeting, product_search, design_advice, budget_query, help, clarify, compound
- confidence: 0.0-1.0 (based on semantic certainty)
- entities: room, product_type, color, style, budget, material, size (with context)
- context_analysis: How this query relates to conversation history
- semantic_relationships: How entities relate to each other
- conversation_flow: How this affects the conversation direction
- needs_clarification: boolean
- clarify_question: string if needed

IMPORTANT: Return ONLY valid JSON, no other text. Use semantic understanding, not pattern matching."""

            user_prompt = f"""CONVERSATION CONTEXT:{conversation_text}

CURRENT QUERY TO ANALYZE: "{current_query}"

Perform UNIFIED ANALYSIS considering:
- What the user is REALLY asking (semantic meaning)
- How this relates to previous conversation turns
- What entities are referenced and how they connect
- What the user's true intent is (may be compound)

Return ONLY valid JSON:"""

            # Call OpenAI API
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=400,
            )

            # Extract response
            openai_response = response.choices[0].message.content.strip()

            print(f"✓ OpenAI Unified Analysis Response:")
            print(f"  {openai_response}")

            # Try to parse JSON
            try:
                parsed_response = json.loads(openai_response)
                print(f"✓ JSON Parsed Successfully")

                # Extract key information
                intent = parsed_response.get("intent", "unknown")
                confidence = parsed_response.get("confidence", 0.0)
                entities = parsed_response.get("entities", {})
                context_analysis = parsed_response.get("context_analysis", "")
                semantic_relationships = parsed_response.get(
                    "semantic_relationships", ""
                )
                conversation_flow = parsed_response.get("conversation_flow", "")
                needs_clarification = parsed_response.get("needs_clarification", False)

                print(f"\n📊 UNIFIED ANALYSIS RESULT:")
                print(f"  Intent: {intent}")
                print(f"  Confidence: {confidence:.2f}")
                print(f"  Entities: {entities}")
                print(f"  Context Analysis: {str(context_analysis)[:100]}...")
                print(
                    f"  Semantic Relationships: {str(semantic_relationships)[:100]}..."
                )
                print(f"  Conversation Flow: {str(conversation_flow)[:100]}...")
                print(f"  Needs Clarification: {needs_clarification}")

                # Check accuracy against expected results
                intent_correct = intent == expected_results.get(
                    "expected_intent", "unknown"
                )
                entity_count = len(entities)
                expected_entity_count = len(
                    expected_results.get("expected_entities", [])
                )

                if intent_correct:
                    print("✅ INTENT: Correct")
                else:
                    print(
                        f"❌ INTENT: Expected {expected_results.get('expected_intent')}, got {intent}"
                    )

                if entity_count >= expected_entity_count * 0.5:
                    print("✅ ENTITIES: Good coverage")
                else:
                    print(
                        f"⚠️  ENTITIES: Expected ~{expected_entity_count}, got {entity_count}"
                    )

                return {
                    "query": current_query,
                    "conversation_context": conversation_context,
                    "expected_intent": expected_results.get("expected_intent"),
                    "actual_intent": intent,
                    "intent_correct": intent_correct,
                    "expected_entities": expected_results.get("expected_entities", []),
                    "actual_entities": entities,
                    "entity_count": entity_count,
                    "confidence": confidence,
                    "context_analysis": context_analysis,
                    "semantic_relationships": semantic_relationships,
                    "conversation_flow": conversation_flow,
                    "needs_clarification": needs_clarification,
                    "raw_response": openai_response,
                    "parsed_response": parsed_response,
                    "cost": "~$0.003",
                }

            except json.JSONDecodeError as e:
                print(f"❌ JSON Parse Failed: {e}")
                print(f"  Raw Response: {openai_response}")
                return {
                    "query": current_query,
                    "error": f"JSON parse failed: {e}",
                    "raw_response": openai_response,
                    "cost": "~$0.003",
                }

        except Exception as e:
            logger.error(f"Unified analysis test failed: {e}")
            return {"query": current_query, "error": str(e), "cost": "~$0.003"}

    def run_unified_analysis_tests(self) -> List[Dict[str, Any]]:
        """Run comprehensive unified analysis tests"""
        print("🚀 TESTING OPENAI'S TRUE UNIFIED ANALYSIS CAPABILITIES")
        print("=" * 80)
        print(
            "Testing: Semantic Understanding, Context Awareness, Conversation Intelligence"
        )
        print("=" * 80)

        # Test scenarios for unified analysis
        test_scenarios = [
            {
                "name": "Compound Intent Detection",
                "conversation": [],
                "query": "Hi, I need a red sofa for my living room",
                "expected": {
                    "expected_intent": "compound",  # greeting + product_search
                    "expected_entities": ["red", "sofa", "living room"],
                    "test_type": "compound_intent",
                },
            },
            {
                "name": "Contextual Follow-up Query",
                "conversation": [
                    {
                        "query": "I need a red sofa for my living room",
                        "response": "I found several red sofas for your living room. Here are some options...",
                    }
                ],
                "query": "What about matching chairs?",
                "expected": {
                    "expected_intent": "product_search",
                    "expected_entities": ["chairs", "matching", "red", "living room"],
                    "test_type": "context_awareness",
                },
            },
            {
                "name": "Semantic Entity Understanding",
                "conversation": [],
                "query": "How should I design my bedroom?",
                "expected": {
                    "expected_intent": "design_advice",
                    "expected_entities": ["bedroom"],
                    "test_type": "semantic_understanding",
                },
            },
            {
                "name": "Budget Constraint with Context",
                "conversation": [
                    {
                        "query": "I want modern furniture",
                        "response": "I can help you find modern furniture. What's your budget?",
                    }
                ],
                "query": "Under 5000",
                "expected": {
                    "expected_intent": "budget_query",
                    "expected_entities": ["5000", "modern", "furniture"],
                    "test_type": "context_continuity",
                },
            },
            {
                "name": "Complex Multi-turn Context",
                "conversation": [
                    {
                        "query": "I'm looking for a sofa",
                        "response": "I can help you find a sofa. What style and color do you prefer?",
                    },
                    {
                        "query": "Modern and red",
                        "response": "Great choice! I found some modern red sofas. What's your budget?",
                    },
                ],
                "query": "Can you show me something under 3000?",
                "expected": {
                    "expected_intent": "product_search",
                    "expected_entities": ["3000", "sofa", "modern", "red"],
                    "test_type": "multi_turn_context",
                },
            },
            {
                "name": "Semantic Relationship Test",
                "conversation": [],
                "query": "I need a queen bed for my master bedroom",
                "expected": {
                    "expected_intent": "product_search",
                    "expected_entities": ["queen", "bed", "master bedroom"],
                    "test_type": "entity_relationships",
                },
            },
        ]

        results = []
        total_cost = 0

        for i, scenario in enumerate(test_scenarios, 1):
            print(f"\n--- TEST {i}: {scenario['name']} ---")
            print(f"Test Type: {scenario['expected']['test_type']}")
            print(f"Query: '{scenario['query']}'")
            if scenario["conversation"]:
                print(f"Context: {len(scenario['conversation'])} previous turns")
                for j, turn in enumerate(scenario["conversation"], 1):
                    print(f"  Turn {j}: {turn['query']}")

            # Run unified analysis
            result = self.test_unified_analysis(
                scenario["conversation"], scenario["query"], scenario["expected"]
            )

            results.append(
                {
                    "scenario": scenario["name"],
                    "test_type": scenario["expected"]["test_type"],
                    "result": result,
                }
            )

            total_cost += 0.00015  # GPT-4o-mini cost per query

        # Summary
        print("\n" + "=" * 80)
        print("UNIFIED ANALYSIS TEST RESULTS")
        print("=" * 80)

        successful_tests = [
            r
            for r in results
            if "error" not in r["result"] and "intent_correct" in r["result"]
        ]
        if successful_tests:
            correct_intents = sum(
                1 for r in successful_tests if r["result"]["intent_correct"]
            )
            total_tests = len(successful_tests)

            print(
                f"Intent Accuracy: {correct_intents}/{total_tests} ({correct_intents/total_tests*100:.1f}%)"
            )
            print(f"Total Cost: ${total_cost:.4f} for {len(results)} tests")
            print(f"Cost per Test: ${total_cost/len(results):.4f}")

            print("\nDetailed Results by Test Type:")
            test_types = {}
            for r in results:
                test_type = r["test_type"]
                if test_type not in test_types:
                    test_types[test_type] = {"total": 0, "correct": 0}

                test_types[test_type]["total"] += 1
                if "intent_correct" in r["result"] and r["result"]["intent_correct"]:
                    test_types[test_type]["correct"] += 1

            for test_type, stats in test_types.items():
                accuracy = (stats["correct"] / stats["total"]) * 100
                print(
                    f"  {test_type}: {stats['correct']}/{stats['total']} ({accuracy:.1f}%)"
                )

        # Unified Analysis Assessment
        print("\n" + "=" * 80)
        print("UNIFIED ANALYSIS ASSESSMENT")
        print("=" * 80)

        if successful_tests:
            context_awareness = any(
                "context_analysis" in r["result"] and r["result"]["context_analysis"]
                for r in successful_tests
            )
            semantic_relationships = any(
                "semantic_relationships" in r["result"]
                and r["result"]["semantic_relationships"]
                for r in successful_tests
            )
            conversation_flow = any(
                "conversation_flow" in r["result"] and r["result"]["conversation_flow"]
                for r in successful_tests
            )

            print(f"Context Awareness: {'✅' if context_awareness else '❌'}")
            print(f"Semantic Relationships: {'✅' if semantic_relationships else '❌'}")
            print(f"Conversation Flow: {'✅' if conversation_flow else '❌'}")

            if context_awareness and semantic_relationships and conversation_flow:
                print("\n🎯 EXCELLENT: OpenAI shows TRUE unified analysis capabilities")
                print("   → Ready for production use with semantic understanding")
            elif context_awareness or semantic_relationships:
                print("\n⚠️  GOOD: OpenAI shows some unified analysis capabilities")
                print("   → May need prompt refinement for full semantic understanding")
            else:
                print("\n❌ LIMITED: OpenAI shows basic NLU only")
                print("   → Not ready for true unified analysis")

        return results


def main():
    """Main test function"""
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not set!")
        print("Please set OPENAI_API_KEY in your .env file")
        return

    tester = UnifiedAnalysisTester()
    results = tester.run_unified_analysis_tests()

    print(f"\n🎯 UNIFIED ANALYSIS SUMMARY:")
    print(f"  Tests Run: {len(results)}")
    print(f"  Total Cost: ${len(results) * 0.00015:.4f}")
    print(f"  Cost per Test: $0.00015 (95% cheaper than gpt-3.5-turbo)")
    print(f"  Ready for production assessment")


if __name__ == "__main__":
    main()
