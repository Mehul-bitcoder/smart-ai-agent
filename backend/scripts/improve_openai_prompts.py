#!/usr/bin/env python3
"""
Improved OpenAI Prompts for Better Intent Classification
Fixes compound intent detection and context understanding issues
"""

import os
import json
import logging
import openai
from typing import Dict, Any, List

# Load environment variables
from env_loader import load_environment_vars

load_environment_vars()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImprovedOpenAITester:
    """Test improved OpenAI prompts for better intent classification"""

    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            logger.error("OPENAI_API_KEY not found! Set it in your .env file")
            return

        openai.api_key = self.api_key
        self.client = openai.OpenAI(api_key=self.api_key)

        print("✓ Improved OpenAI Tester initialized")
        print("  - Model: gpt-3.5-turbo")
        print("  - Focus: Compound intent detection & context understanding")

    def test_improved_prompt(
        self, query: str, conversation_context: List[Dict] = None
    ) -> Dict[str, Any]:
        """Test with improved prompt for better intent classification"""
        try:
            print(f"\n🧠 IMPROVED PROMPT TEST: '{query}'")
            print("=" * 70)

            # Build context string
            context_str = ""
            if conversation_context:
                context_str = "\n\nCONVERSATION CONTEXT:\n"
                for i, turn in enumerate(conversation_context, 1):
                    context_str += f"Turn {i}: {turn['query']}\n"
                    if turn.get("response"):
                        context_str += f"Response: {turn['response']}\n"

            # IMPROVED SYSTEM PROMPT
            system_prompt = """You are an expert NLU system for home decor queries. Your task is to perform UNIFIED ANALYSIS that goes beyond simple keyword matching.

UNIFIED ANALYSIS means:
1. **Semantic Understanding**: Understand what the user REALLY means, not just surface words
2. **Compound Intent Detection**: Identify when a single query has multiple purposes
3. **Context Awareness**: Consider conversation history and references
4. **Entity Relationships**: Understand how entities connect and relate

COMPOUND INTENT RULES:
- "Hi, I need X" = compound (greeting + product search)
- "I want X and also Y" = compound (multiple needs)
- "Hello, looking for X" = compound (greeting + search)
- "I need X for Y" = compound (product + room/context)

Return ONLY valid JSON with:
- intent: greeting, product_search, design_advice, budget_query, help, clarify, compound
- confidence: 0.0-1.0
- entities: room, product_type, color, style, budget, material, size (extract ALL mentioned)
- semantic_meaning: What the user REALLY wants (not just keywords)
- needs_clarification: true/false
- clarify_question: string if clarification needed

IMPORTANT: Return ONLY valid JSON, no other text."""

            # IMPROVED USER PROMPT
            user_prompt = f"""Analyze this home decor query with UNIFIED ANALYSIS:

QUERY: "{query}"
{context_str}

EXAMPLES of compound intents:
- "Hi, I need a red sofa" → intent: "compound", entities: {{"color": "red", "product_type": "sofa"}}
- "I want storage and lighting" → intent: "compound", entities: {{"needs": ["storage", "lighting"]}}
- "Hello, looking for furniture" → intent: "compound", entities: {{"product_type": "furniture"}}

Perform UNIFIED ANALYSIS and return JSON:"""

            # Call OpenAI with improved prompt
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=300,
            )

            openai_response = response.choices[0].message.content.strip()

            print(f"✓ OpenAI Raw Response:")
            print(f"  {openai_response}")

            # Parse JSON
            try:
                parsed_response = json.loads(openai_response)
                print(f"✅ JSON Parsed Successfully")

                # Extract key information
                intent = parsed_response.get("intent", "unknown")
                confidence = parsed_response.get("confidence", 0.0)
                entities = parsed_response.get("entities", {})
                semantic_meaning = parsed_response.get("semantic_meaning", "")
                needs_clarification = parsed_response.get("needs_clarification", False)

                print(f"\n📊 IMPROVED ANALYSIS RESULT:")
                print(f"  Intent: {intent}")
                print(f"  Confidence: {confidence:.2f}")
                print(f"  Entities: {entities}")
                print(f"  Semantic Meaning: {semantic_meaning[:100]}...")
                print(f"  Needs Clarification: {needs_clarification}")

                return {
                    "query": query,
                    "intent": intent,
                    "confidence": confidence,
                    "entities": entities,
                    "semantic_meaning": semantic_meaning,
                    "needs_clarification": needs_clarification,
                    "raw_response": openai_response,
                    "parsed_response": parsed_response,
                }

            except json.JSONDecodeError as e:
                print(f"❌ JSON Parse Failed: {e}")
                return {
                    "query": query,
                    "error": f"JSON parse failed: {e}",
                    "raw_response": openai_response,
                }

        except Exception as e:
            logger.error(f"Improved prompt test failed: {e}")
            return {"query": query, "error": str(e)}

    def test_problematic_cases(self):
        """Test the problematic cases with improved prompts"""
        print("🚀 TESTING IMPROVED PROMPTS ON PROBLEMATIC CASES")
        print("=" * 80)

        # Test cases that failed before
        test_cases = [
            {
                "name": "Compound Intent (Failed Before)",
                "query": "Hi, I need a red sofa for my living room",
                "expected_intent": "compound",
                "conversation": [],
            },
            {
                "name": "Contextual Query (Failed Before)",
                "query": "Can you show me something under 3000?",
                "expected_intent": "product_search",
                "conversation": [
                    {
                        "query": "I'm looking for a sofa",
                        "response": "What style and color?",
                    },
                    {
                        "query": "Modern and red",
                        "response": "Great! What's your budget?",
                    },
                ],
            },
            {
                "name": "Follow-up with Context",
                "query": "What about matching chairs?",
                "expected_intent": "product_search",
                "conversation": [
                    {
                        "query": "I need a red sofa for my living room",
                        "response": "I found several options...",
                    }
                ],
            },
        ]

        results = []

        for i, test_case in enumerate(test_cases, 1):
            print(f"\n--- TEST {i}: {test_case['name']} ---")
            print(f"Query: '{test_case['query']}'")
            print(f"Expected Intent: {test_case['expected_intent']}")
            if test_case["conversation"]:
                print(f"Context: {len(test_case['conversation'])} previous turns")

            result = self.test_improved_prompt(
                test_case["query"], test_case["conversation"]
            )

            results.append(result)

            # Check if intent is correct
            if "intent" in result:
                if result["intent"] == test_case["expected_intent"]:
                    print(f"✅ INTENT: Correct ({result['intent']})")
                else:
                    print(
                        f"❌ INTENT: Expected {test_case['expected_intent']}, got {result['intent']}"
                    )
            else:
                print(f"❌ INTENT: Failed to extract")

        # Summary
        print(f"\n📊 IMPROVED PROMPT RESULTS:")
        print(f"=" * 50)

        successful_tests = [r for r in results if "intent" in r]
        if successful_tests:
            correct_intents = sum(
                1
                for r in successful_tests
                if r["intent"]
                == test_cases[successful_tests.index(r)]["expected_intent"]
            )
            total_tests = len(successful_tests)

            print(
                f"Intent Accuracy: {correct_intents}/{total_tests} ({correct_intents/total_tests*100:.1f}%)"
            )

            if correct_intents == total_tests:
                print("🎯 PERFECT: All intents correctly classified!")
            elif correct_intents >= total_tests * 0.8:
                print("✅ EXCELLENT: Most intents correctly classified")
            else:
                print("⚠️ NEEDS WORK: Several intent classification issues")

        return results


def main():
    """Main test function"""
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not set!")
        print("Please set OPENAI_API_KEY in your .env file")
        return

    tester = ImprovedOpenAITester()
    results = tester.test_problematic_cases()

    print(f"\n🎯 IMPROVED PROMPT TESTING COMPLETED!")
    print(f"Results: {len(results)} tests")
    print(f"Ready for comparison with original results")


if __name__ == "__main__":
    main()
