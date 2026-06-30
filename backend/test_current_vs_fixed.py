#!/usr/bin/env python3
"""
Test current index vs our proposed fix without rebuilding.

This shows the conceptual difference and validates our approach.
"""

import os
import sys
from pathlib import Path

# Add backend to path
backend_root = Path(__file__).resolve().parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

# Load environment
from env_loader import load_environment_vars

load_environment_vars()


def test_without_rebuilding():
    """Test our approach logic without rebuilding index."""

    print("🧪 Testing Zero-LLM Approach Logic")
    print("=" * 50)

    try:
        from rag.retriever import ExcelRetriever
        from config import get_openai_key

        # Initialize retriever with existing index
        api_key = get_openai_key()
        retriever = ExcelRetriever(
            data_dir=str(backend_root / "data_source"), openai_api_key=api_key
        )

        print("✅ Current retriever loaded")

        # Test current results
        test_queries = [
            "teenage bedroom ideas",
            "kids study room tips",
            "living room decor tips",
        ]

        for query in test_queries:
            print(f"\n🔍 Current results for: '{query}'")
            print("-" * 40)

            try:
                # Get current results
                results = retriever.search_knowledge(query, k=10)

                print(f"Found {len(results)} results:")
                for i, doc in enumerate(results, 1):
                    title = doc.metadata.get("title", "No title")
                    filename = doc.metadata.get("filename", "No filename")

                    print(f"  #{i}: {title}")
                    print(f"       File: {filename}")

                    # Simulate our scoring improvement
                    content = doc.page_content
                    query_words = set(query.lower().split())
                    content_words = set(content.lower().split())

                    current_overlap = len(query_words.intersection(content_words))
                    current_score = current_overlap / len(query_words)

                    # Simulate title inclusion (our fix)
                    title_words = set(title.lower().split())
                    enhanced_words = content_words.union(title_words)
                    enhanced_overlap = len(query_words.intersection(enhanced_words))
                    enhanced_score = enhanced_overlap / len(query_words)

                    improvement = (
                        (enhanced_score - current_score) / max(current_score, 0.01)
                    ) * 100

                    print(
                        f"       Current score: {current_score:.2f} | Enhanced: {enhanced_score:.2f} | Improvement: {improvement:.1f}%"
                    )

                    # Check if this looks like the target blog
                    if any(word in title.lower() for word in query.split()):
                        print(f"       🎯 TARGET MATCH - should rank higher!")

            except Exception as e:
                print(f"❌ Error testing query '{query}': {e}")

    except Exception as e:
        print(f"❌ Error initializing retriever: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    test_without_rebuilding()
