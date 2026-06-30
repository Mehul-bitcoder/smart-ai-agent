#!/usr/bin/env python3
"""
Test the fixes on live server using requests
"""

import requests
import json
import time


def test_conversational_agent_fixes():
    """Test both fixes on the live conversational agent"""
    base_url = "http://127.0.0.1:8000/api/v1/conversational-chat"

    # Wait for server to be ready
    print("🚀 Testing Conversational Agent Fixes on Live Server")
    print("=" * 60)

    test_queries = [
        {
            "message": "I want some design tips for my living room",
            "session_id": "context_test_1",
            "description": "Living room design tips (should get relevant blogs)",
        },
        {
            "message": "Do you have teenage boy bedroom ideas?",
            "session_id": "context_test_1",
            "description": "Teenage bedroom ideas (should get teenage blog content, not living room context)",
        },
    ]

    for i, test_case in enumerate(test_queries, 1):
        print(f"\n🧪 TEST {i}: {test_case['description']}")
        print(f"Query: '{test_case['message']}'")
        print("-" * 40)

        try:
            response = requests.post(
                base_url,
                json={
                    "message": test_case["message"],
                    "session_id": test_case["session_id"],
                },
                timeout=30,
            )

            if response.status_code == 200:
                data = response.json()
                print(f"✅ Status: {response.status_code}")
                print(f"📝 Message: {data.get('message', 'No message')[:200]}...")
                print(f"🎯 Confidence: {data.get('confidence', 'N/A')}")

                # Check sources
                sources = data.get("sources_used", [])
                if sources:
                    print(f"📚 Sources ({len(sources)}):")
                    for source in sources[:3]:
                        print(f"   - {source}")
                else:
                    print("❌ No sources found")

            else:
                print(f"❌ HTTP Error: {response.status_code}")
                print(f"Response: {response.text}")

        except requests.exceptions.RequestException as e:
            print(f"❌ Connection Error: {e}")

        time.sleep(1)  # Brief pause between requests


if __name__ == "__main__":
    test_conversational_agent_fixes()
