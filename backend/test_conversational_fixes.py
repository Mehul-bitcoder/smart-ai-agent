#!/usr/bin/env python3
"""
Test the conversational agent fixes for context bleeding and query processing
"""

import os
import sys

# Add backend to path
sys.path.insert(0, os.path.dirname(__file__))

# Load environment variables
from env_loader import load_environment_vars

load_environment_vars()

from smart_agent.conversational_integration import ConversationalIntegration


def test_fixes():
    """Test both fixes in the conversational agent"""
    print("🧪 Testing Conversational Agent Fixes")
    print("=" * 60)

    # Create a simple test to verify the fixes work
    existing_tools = {
        "retrieve": lambda search_terms, entities, query_type: [
            {
                "title": f"Mock blog for {search_terms[0]}",
                "content": f"Content about {search_terms[0]}",
                "url": "test.html",
            }
        ]
    }

    integration = ConversationalIntegration(existing_tools)

    print("1. Testing LLM-based query processing:")
    print("   (Should convert conversational sentences to proper search terms)")

    test_queries = [
        "Do you have teenage boy bedroom ideas?",
        "I want some design tips for my living room",
    ]

    for query in test_queries:
        search_terms = integration._extract_search_terms(query)
        print(f"   '{query}'")
        print(f"   → {search_terms}")
        print()

    print("2. Testing context isolation:")
    print("   (Second query should extract 'bedroom', not inherit 'living room')")

    # Test with a fresh session to avoid any existing context
    session_id = "test_context_fix"

    # Clear any existing context
    if session_id in integration.session_contexts:
        del integration.session_contexts[session_id]

    # Query 1: Living room
    print("   Query 1: Living room design tips")
    response1 = integration.process_message(
        "i want some design tips for my living room", session_id
    )

    # Query 2: Bedroom (should not inherit living room context)
    print("   Query 2: Teenage bedroom ideas")
    response2 = integration.process_message(
        "Do you have teenage boy bedroom ideas?", session_id
    )

    print("✅ Fixes tested")


if __name__ == "__main__":
    test_fixes()
