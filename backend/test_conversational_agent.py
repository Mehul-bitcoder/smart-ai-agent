#!/usr/bin/env python3
"""
Test script to demonstrate the conversational agent with exact/alternative product tagging
"""

import os
import sys
import time

# Add backend to path
sys.path.insert(0, os.path.dirname(__file__))

# Load environment variables
from env_loader import load_environment_vars

load_environment_vars()

from smart_agent.conversational_agent import ConversationalAgent
from smart_agent.conversational_integration import ConversationalIntegration


def test_conversational_agent():
    """Test the conversational agent with exact/alternative product tagging"""
    print("🤖 Testing Conversational Agent with Product Tagging")
    print("=" * 60)

    # Initialize the conversational agent with proper data tools
    existing_tools = {"retrieve": lambda search_terms, entities, query_type: []}
    integration = ConversationalIntegration(existing_tools)
    agent = ConversationalAgent(integration)

    # Test queries
    test_queries = [
        "I want rugs for my bedroom",
        "Show me dining table sets",
        "I need furniture for my living room",
        "Looking for lights for my study",
        "bedside lamp for bedroom",
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n🔍 TEST {i}: '{query}'")
        print("-" * 40)

        start_time = time.time()

        # Process the message
        response = agent.process_message(query, f"test_session_{i}")

        end_time = time.time()

        # Display results
        print(f"⏱️  Response time: {int((end_time - start_time)*1000)} ms")
        print(f"📝 Message: {response.get('message', 'No message')[:150]}...")
        print(f"🎯 Confidence: {response.get('confidence', 'N/A')}")

        # Show products with exact/alternative tagging
        products = response.get("products", [])
        if products:
            print(f"🛍️  Products found: {len(products)}")

            # Check if we have structured product data
            if isinstance(products, dict) and "exact_products" in products:
                exact_count = len(products.get("exact_products", []))
                alt_count = len(products.get("alternative_products", []))
                print(f"   ✅ Exact matches: {exact_count}")
                print(f"   🔄 Alternatives: {alt_count}")

                # Show first few products
                all_products = products.get("exact_products", []) + products.get(
                    "alternative_products", []
                )
                for j, product in enumerate(all_products[:3], 1):
                    name = product.get("name", "Unknown")
                    price = product.get("price", "N/A")
                    category = product.get("category", "No category")
                    print(f"   {j}. {name} - ₹{price} - {category}")
            else:
                # Regular product list
                for j, product in enumerate(products[:3], 1):
                    name = product.get("name", "Unknown")
                    price = product.get("price", "N/A")
                    print(f"   {j}. {name} - ₹{price}")
        else:
            print("❌ No products found")

        print()


if __name__ == "__main__":
    test_conversational_agent()
