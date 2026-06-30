#!/usr/bin/env python3

"""
Test exact embedding matches to diagnose semantic search failure
"""

import sys
import os

sys.path.append(os.path.dirname(__file__))

from rag.retriever import ExcelRetriever
from dotenv import load_dotenv


def test_exact_matches():
    """Test with exact phrases from the target content"""

    load_dotenv()
    data_dir = os.path.join(os.path.dirname(__file__), "data_source")
    api_key = os.getenv("OPENAI_API_KEY")

    print("🧪 TESTING: Exact Phrase Matching")
    print("=" * 60)

    retriever = ExcelRetriever(data_dir=data_dir, openai_api_key=api_key)

    # Test queries from exact content to exact content
    test_queries = [
        ("teenage bedroom ideas", "Should match teenage-bedroom-theme-ideas"),
        ("Teenage bedroom theme ideas", "Exact title match"),
        ("bedroom theme ideas for teenagers", "Phrase from content"),
        ("kids study table designs", "Should match kids-study-table-designs"),
        ("innovative designs for kids study tables", "Exact phrase from content"),
    ]

    for query, description in test_queries:
        print(f"\n🔍 Query: '{query}'")
        print(f"📝 {description}")
        print("-" * 30)

        # Get top 5 with scores
        results = retriever.blog_retriever.vectorstore.similarity_search_with_score(
            query, k=5
        )

        target_found = False
        for i, (doc, score) in enumerate(results):
            metadata = getattr(doc, "metadata", {}) or {}
            filename = metadata.get("filename", "Unknown")

            # Check if this is a target file
            is_teenage_target = "teenage-bedroom-theme-ideas" in filename
            is_kids_target = "kids-study-table-designs" in filename
            is_target = is_teenage_target or is_kids_target

            marker = "🎯 TARGET!" if is_target else "   "
            print(f"  #{i+1}: {score:.4f} {marker} {filename}")

            if is_target:
                target_found = True

        if not target_found:
            print(f"  ❌ TARGET NOT IN TOP 5 - semantic search completely fails!")

    print(f"\n💡 DIAGNOSIS:")
    print(f"   If exact title matches don't work, the problem is:")
    print(f"   1. Embedding model doesn't understand this domain")
    print(f"   2. Content chunking destroyed semantic meaning")
    print(f"   3. Index was built incorrectly")


if __name__ == "__main__":
    test_exact_matches()
