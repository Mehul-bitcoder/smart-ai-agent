#!/usr/bin/env python3
"""
Test script for the conversational integration with LLM contextual search.
"""

import os
import sys
from pathlib import Path

# Add the backend directory (two levels up from this file) to the Python path
backend_dir = Path(__file__).resolve().parents[2]
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Load environment variables
try:
    from env_loader import load_environment_vars

    load_environment_vars()
except Exception as e:
    print(f"Warning: Could not load environment variables: {e}")


def test_conversational_integration():
    """Test the conversational integration with contextual search"""
    try:
        from smart_agent.conversational_integration import ConversationalIntegration

        # Create a mock existing tools dict
        existing_tools = {"retrieve": lambda search_terms, entities, query_type: []}

        # Initialize the integration
        integration = ConversationalIntegration(existing_tools)

        # Test queries
        test_queries = [
            "I want rugs for my bedroom",
            "Show me dining table sets",
            "I need furniture for my living room",
            "Looking for lights for my study",
        ]

        print("🧪 Testing Conversational Integration with LLM Contextual Search")
        print("=" * 70)

        for i, query in enumerate(test_queries, 1):
            print(f"\n🔍 Test {i}: '{query}'")
            print("-" * 50)

            try:
                # Process the message
                response = integration.process_message(query, f"test_session_{i}")

                print(f"✅ Response: {response.get('message', 'No message')}")
                print(f"📊 Products found: {len(response.get('products', []))}")
                print(f"🎯 Confidence: {response.get('confidence', 0)}")

                # Show products if any
                products = response.get("products", [])
                if products:
                    print("🛍️  Products:")
                    for j, product in enumerate(products[:3], 1):
                        print(
                            f"   {j}. {product.get('name', 'Unknown')} - ₹{product.get('price', 'N/A')}"
                        )

                print(
                    f"💭 Thinking: {response.get('thinking', 'No thinking')[:100]}..."
                )

            except Exception as e:
                print(f"❌ Error processing query: {e}")

        print("\n🎉 Test completed!")

    except Exception as e:
        print(f"❌ Failed to initialize integration: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    test_conversational_integration()
