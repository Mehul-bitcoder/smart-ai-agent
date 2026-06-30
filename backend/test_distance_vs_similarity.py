#!/usr/bin/env python3

"""
Test to confirm FAISS distance vs similarity scoring issue
"""

import sys
import os

sys.path.append(os.path.dirname(__file__))

from rag.retriever import ExcelRetriever
from dotenv import load_dotenv


def test_scoring_direction():
    """Test if FAISS scores are distances (lower=better) vs similarities (higher=better)"""

    load_dotenv()
    data_dir = os.path.join(os.path.dirname(__file__), "data_source")
    api_key = os.getenv("OPENAI_API_KEY")

    print("🧪 TESTING: FAISS Distance vs Similarity Scoring")
    print("=" * 60)

    retriever = ExcelRetriever(data_dir=data_dir, openai_api_key=api_key)

    # Test with a query that should clearly match our target
    query = "teenage bedroom ideas"

    print(f"🔍 Query: '{query}'")
    print(f"🎯 Expected: teenage-bedroom-theme-ideas.html.md should have BEST score")

    # Get similarity search with scores
    results = retriever.blog_retriever.vectorstore.similarity_search_with_score(
        query, k=10
    )

    print(f"\n📊 FAISS Scores (raw from similarity_search_with_score):")
    target_found = False

    for i, (doc, score) in enumerate(results):
        metadata = getattr(doc, "metadata", {}) or {}
        filename = metadata.get("filename", "Unknown")

        # Check if this is our target
        is_target = "teenage-bedroom-theme-ideas" in filename
        marker = "🎯 TARGET!" if is_target else "   "

        print(f"  #{i+1:2d}: {score:.4f} {marker} {filename}")

        if is_target:
            target_found = True
            target_rank = i + 1
            target_score = score

    if target_found:
        print(f"\n📈 TARGET ANALYSIS:")
        print(f"   Rank: #{target_rank}")
        print(f"   Score: {target_score:.4f}")

        # Get the best score for comparison
        best_score = results[0][1] if results else 0
        print(f"   Best score: {best_score:.4f}")
        print(f"   Difference: {target_score - best_score:.4f}")

        if target_score > best_score:
            print(f"   ❌ TARGET has WORSE score (higher distance)")
            print(f"   💡 FAISS uses DISTANCE: lower = better match")
        else:
            print(f"   ✅ TARGET has BETTER score")
            print(f"   💡 FAISS uses SIMILARITY: higher = better match")
    else:
        print(f"\n❌ TARGET NOT FOUND in top 10!")
        print(f"   This confirms the target is ranked very poorly")

    # Show what content is actually winning
    print(f"\n🥇 TOP RESULT ANALYSIS:")
    if results:
        top_doc, top_score = results[0]
        metadata = getattr(top_doc, "metadata", {}) or {}
        filename = metadata.get("filename", "Unknown")
        content_preview = (
            top_doc.page_content[:200] if top_doc.page_content else "No content"
        )

        print(f"   Filename: {filename}")
        print(f"   Score: {top_score:.4f}")
        print(f"   Content: '{content_preview}...'")


if __name__ == "__main__":
    test_scoring_direction()
