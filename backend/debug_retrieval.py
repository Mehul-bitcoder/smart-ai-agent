#!/usr/bin/env python3
"""
Debug script to test the retrieval flow and identify where it's failing.
"""

import sys
import os
from pathlib import Path

# Add backend to path
backend_root = Path(__file__).resolve().parent
sys.path.insert(0, str(backend_root))

from rag.retriever import ExcelRetriever
from openai_orchestrator.enhanced_retriever import EnhancedRetriever


def test_retrieval_flow():
    """Test the complete retrieval flow to identify the issue."""
    print("🔍 Testing Retrieval Flow")
    print("=" * 50)

    try:
        # Initialize base retriever
        print("1. Initializing base retriever...")
        base_retriever = ExcelRetriever(data_dir="data", openai_api_key=None)
        print("✅ Base retriever initialized")

        # Initialize enhanced retriever
        print("\n2. Initializing enhanced retriever...")
        enhanced_retriever = EnhancedRetriever(base_retriever)
        print("✅ Enhanced retriever initialized")

        # Test the specific query that's failing
        test_query = "can you suggest some design tips for living room"
        test_intent = "design_advice"
        test_entities = {
            "room": "living room",
            "product_type": "",
            "color": "",
            "style": "",
            "budget": "",
            "material": "",
            "size": "",
            "brand": "",
        }

        print(f"\n3. Testing retrieval for query: '{test_query}'")
        print(f"   Intent: {test_intent}")
        print(f"   Entities: {test_entities}")

        # Test the retrieval method directly
        print("\n4. Calling retrieve_for_openai...")
        retrieval_result = enhanced_retriever.retrieve_for_openai(
            query=test_query,
            intent=test_intent,
            entities=test_entities,
            conversation_history="",
            max_total_results=8,
        )

        print(f"\n5. Retrieval result:")
        print(f"   Blog content: {len(retrieval_result.blog_content)} items")
        print(
            f"   Product suggestions: {len(retrieval_result.product_suggestions)} items"
        )
        print(f"   Evidence summary: {retrieval_result.evidence_summary}")
        print(f"   Decision reasoning: {retrieval_result.decision_reasoning}")

        # Check the blog content details
        if retrieval_result.blog_content:
            print(f"\n6. Blog content details:")
            for i, blog in enumerate(retrieval_result.blog_content[:3]):
                print(f"   Blog {i+1}: {blog.get('title', 'No title')}")
                print(f"     Content preview: {str(blog.get('content', ''))[:100]}...")
        else:
            print("\n6. No blog content retrieved!")

        # Check the product suggestions
        if retrieval_result.product_suggestions:
            print(f"\n7. Product suggestions details:")
            for i, product in enumerate(retrieval_result.product_suggestions[:3]):
                print(f"   Product {i+1}: {product.get('title', 'No title')}")
        else:
            print("\n7. No product suggestions retrieved!")

        print("\n✅ Retrieval flow test completed!")

    except Exception as e:
        print(f"❌ Error during retrieval flow test: {e}")
        import traceback

        traceback.print_exc()


def test_base_retriever_methods():
    """Test the base retriever methods directly."""
    print("\n🧪 Testing Base Retriever Methods")
    print("=" * 50)

    try:
        # Initialize base retriever
        retriever = ExcelRetriever(data_dir="data", openai_api_key=None)
        print("✅ Base retriever initialized")

        # Test the specific query
        test_query = "can you suggest some design tips for living room"

        print(f"\n🔍 Testing query: '{test_query}'")

        # Test different search methods
        print("\n1. Testing search_knowledge...")
        blogs = retriever.search_knowledge(test_query, k=5)
        print(f"   Found {len(blogs)} blogs")

        print("\n2. Testing search_intent_aware with design_advice...")
        design_blogs = retriever.search_intent_aware(test_query, "design_advice", k=5)
        print(f"   Found {len(design_blogs)} design advice results")

        print("\n3. Testing search_with_context...")
        context_blogs = retriever.search_with_context(
            test_query, "", "design_advice", k=5
        )
        print(f"   Found {len(context_blogs)} context-aware results")

        # Show some content details
        if blogs:
            print(f"\n4. Sample blog content:")
            for i, blog in enumerate(blogs[:2]):
                print(f"   Blog {i+1}: {blog.metadata.get('title', 'No title')}")
                print(f"     Content preview: {blog.page_content[:100]}...")

        print("\n✅ Base retriever methods test completed!")

    except Exception as e:
        print(f"❌ Error during base retriever test: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    print("🚀 Debugging Retrieval Issues")
    print("=" * 60)

    # Test base retriever methods
    test_base_retriever_methods()

    # Test complete retrieval flow
    test_retrieval_flow()

    print("\n🎉 All debug tests completed!")
