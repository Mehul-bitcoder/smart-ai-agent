"""
Test OpenAI Direct: Test the 3 specific queries that had issues in hybrid approach
Direct comparison: OpenAI vs Hybrid (Phi-3.5 + OpenAI)
"""

import sys
import os
import json
import logging
import openai
from typing import Dict, Any, List

# Load environment variables
import sys
import os
# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env_loader import load_environment_vars

load_environment_vars()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OpenAIDirectTester:
    """Test OpenAI directly on the 3 problematic queries"""

    def __init__(self):
        # OpenAI configuration
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            logger.error("OPENAI_API_KEY not found! Set it in your .env file")
            return

        # Configure OpenAI client
        openai.api_key = self.api_key
        self.client = openai.OpenAI(api_key=self.api_key)

        print("✓ OpenAI Direct Tester initialized")
        print("  - Model: gpt-4o-mini")
        print("  - Cost: ~$0.00015 per query (95% cheaper than gpt-3.5-turbo)")

    def test_query_with_openai(
        self, query: str, expected_intent: str, expected_entities: List[str]
    ) -> Dict[str, Any]:
        """Test a single query with OpenAI"""
        try:
            print(f"\n🤖 OPENAI DIRECT TEST: '{query}'")
            print("=" * 60)

            # Create the prompt for OpenAI
            system_prompt = """You are an expert NLU system for home decor queries. Analyze the query and return ONLY valid JSON with:
- intent: greeting, product_search, design_advice, budget_query, help, clarify, compound
- confidence: 0.0-1.0
- entities: room, product_type, color, style, budget, material, size, needs
- semantic_meaning: What the user REALLY wants (not just keywords)
- needs_clarification: boolean
- clarify_question: string if needed

CRITICAL RULES:
1. Extract ALL mentioned entities - never leave them empty
2. Use "compound" intent if query has multiple purposes (greeting+search, advice+product, etc.)
3. "Hello, I'm looking for X" = compound (greeting + product search)
4. SEPARATE compound entities: "queen bed" → size: "queen", product_type: "bed"
5. "matching" means "same color as previous item" - preserve the color, don't add style field
6. COMPLETE ALL entity fields: room, product_type, color, style, budget, material, size, needs

Return ONLY valid JSON, no other text."""

            user_prompt = f"""Analyze this home decor query: "{query}"

IMPORTANT: "matching" means "same color as the previous item" - preserve the color, don't add a style field!

Examples:
- "queen bed" → size: "queen", product_type: "bed" (SEPARATE compound entities!)
- "matching chairs" → product_type: "chairs" (preserve color from context, don't add style field)

Return ONLY valid JSON:"""

            # Call OpenAI API
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=200,
            )

            # Extract response
            openai_response = response.choices[0].message.content.strip()

            print(f"✓ OpenAI Raw Response:")
            print(f"  {openai_response}")

            # Try to parse JSON
            try:
                parsed_response = json.loads(openai_response)
                print(f"✓ JSON Parsed Successfully")

                # Extract key information
                intent = parsed_response.get("intent", "unknown")
                confidence = parsed_response.get("confidence", 0.0)
                entities = parsed_response.get("entities", {})
                needs_clarification = parsed_response.get("needs_clarification", False)

                print(f"\n📊 OPENAI RESULT:")
                print(f"  Intent: {intent}")
                print(f"  Confidence: {confidence:.2f}")
                print(f"  Entities: {entities}")
                print(f"  Needs Clarification: {needs_clarification}")

                # Check accuracy
                intent_correct = intent == expected_intent
                entity_count = len(entities)
                expected_count = len(expected_entities)

                if intent_correct:
                    print("✅ INTENT: Correct")
                else:
                    print(f"❌ INTENT: Expected {expected_intent}, got {intent}")

                if entity_count >= expected_count * 0.5:
                    print("✅ ENTITIES: Good coverage")
                else:
                    print(
                        f"⚠️  ENTITIES: Expected ~{expected_count}, got {entity_count}"
                    )

                return {
                    "query": query,
                    "expected_intent": expected_intent,
                    "actual_intent": intent,
                    "intent_correct": intent_correct,
                    "expected_entities": expected_entities,
                    "actual_entities": entities,
                    "entity_count": entity_count,
                    "confidence": confidence,
                    "needs_clarification": needs_clarification,
                    "raw_response": openai_response,
                    "parsed_response": parsed_response,
                    "cost": "~$0.003",
                }

            except json.JSONDecodeError as e:
                print(f"❌ JSON Parse Failed: {e}")
                print(f"  Raw Response: {openai_response}")
                return {
                    "query": query,
                    "error": f"JSON parse failed: {e}",
                    "raw_response": openai_response,
                    "cost": "~$0.003",
                }

        except Exception as e:
            logger.error(f"OpenAI test failed: {e}")
            return {"query": query, "error": str(e), "cost": "~$0.003"}

    def test_all_queries(self) -> List[Dict[str, Any]]:
        """Test all 3 problematic queries"""
        print("🚀 TESTING OPENAI DIRECT ON PROBLEMATIC QUERIES")
        print("=" * 70)
        print("Direct comparison: OpenAI vs Hybrid approach")
        print("=" * 70)

        # Comprehensive test cases matching test_unified_analysis.py
        test_cases = [
            {
                "name": "Compound Intent Detection",
                "query": "Hi, I need a red sofa for my living room",
                "expected_intent": "compound",
                "expected_entities": ["red", "sofa", "living room"],
            },
            {
                "name": "Contextual Follow-up Query",
                "query": "What about matching chairs?",
                "expected_intent": "product_search",
                "expected_entities": ["chairs"],
            },
            {
                "name": "Semantic Entity Understanding",
                "query": "How should I design my bedroom?",
                "expected_intent": "design_advice",
                "expected_entities": ["bedroom"],
            },
            {
                "name": "Budget Constraint with Context",
                "query": "Under 5000",
                "expected_intent": "budget_query",
                "expected_entities": ["5000"],
            },
            {
                "name": "Complex Multi-turn Context",
                "query": "Can you show me something under 3000?",
                "expected_intent": "product_search",
                "expected_entities": ["3000"],
            },
            {
                "name": "Semantic Relationship Test",
                "query": "I need a queen bed for my master bedroom",
                "expected_intent": "product_search",
                "expected_entities": ["queen", "bed", "master bedroom"],
            },
        ]

        results = []
        total_cost = 0

        for i, test_case in enumerate(test_cases, 1):
            print(f"\n--- TEST {i}: {test_case['name']} ---")
            print(f"Query: '{test_case['query']}'")
            print(f"Expected Intent: {test_case['expected_intent']}")
            print(f"Expected Entities: {test_case['expected_entities']}")

            # Test with OpenAI
            result = self.test_query_with_openai(
                test_case["query"],
                test_case["expected_intent"],
                test_case["expected_entities"],
            )

            results.append(result)
            total_cost += 0.003  # OpenAI cost per query

        # Summary
        print("\n" + "=" * 70)
        print("OPENAI DIRECT TEST RESULTS")
        print("=" * 70)

        successful_tests = [
            r for r in results if "error" not in r and "intent_correct" in r
        ]
        if successful_tests:
            correct_intents = sum(1 for r in successful_tests if r["intent_correct"])
            total_tests = len(successful_tests)

            print(
                f"Intent Accuracy: {correct_intents}/{total_tests} ({correct_intents/total_tests*100:.1f}%)"
            )
            print(f"Total Cost: ${total_cost:.4f} for {len(results)} queries")
            print(f"Cost per Query: ${total_cost/len(results):.4f}")

            print("\nDetailed Results:")
            for r in results:
                if "error" in r:
                    print(f"❌ {r['query']}: Error - {r['error']}")
                elif "intent_correct" in r:
                    status = "✅" if r["intent_correct"] else "❌"
                    print(
                        f"{status} {r['query']}: {r['actual_intent']} (entities: {r['entity_count']})"
                    )

        # Cost Comparison
        print("\n" + "=" * 70)
        print("COST COMPARISON: OpenAI vs Hybrid")
        print("=" * 70)
        print(f"OpenAI Direct: ${total_cost:.4f} for {len(results)} queries")
        print(
            f"Hybrid Approach: ${len(results) * 0.0005:.4f} for {len(results)} queries"
        )
        print(f"Cost Difference: ${total_cost - (len(results) * 0.0005):.4f}")
        print(
            f"Hybrid Savings: {((total_cost - (len(results) * 0.0005)) / total_cost * 100):.1f}%"
        )

        return results


def main():
    """Main test function"""
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not set!")
        print("Please set OPENAI_API_KEY in your .env file")
        return

    tester = OpenAIDirectTester()
    results = tester.test_all_queries()

    print(f"\n🎯 SUMMARY:")
    print(f"  OpenAI Direct: Tested {len(results)} queries")
    print(f"  Cost: ${len(results) * 0.003:.4f}")
    print(f"  Ready for comparison with hybrid results")


if __name__ == "__main__":
    main()
