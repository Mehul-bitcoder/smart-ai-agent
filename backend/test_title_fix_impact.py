#!/usr/bin/env python3
"""
Test the impact of title inclusion fix on retrieval quality.

Compare before/after fixing title inclusion in embeddings.
"""

import os
import sys
from pathlib import Path

# Add backend to path
backend_root = Path(__file__).resolve().parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))


def test_title_inclusion_impact():
    """Test how title inclusion affects search results."""

    print("🔍 Testing Title Inclusion Impact")
    print("=" * 50)

    # Simulate the fix
    test_blogs = [
        {
            "filename": "Teenage-Bedroom-Theme-Ideas.Html.md",
            "title": "Teenage Bedroom Theme Ideas",
            "content": "Whether you're a teen excited to revamp your space or a parent looking for inspiration, you'll find themes that cater to all...",
            "old_embedding_text": "Whether you're a teen excited to revamp your space or a parent looking for inspiration, you'll find themes that cater to all...",  # NO title
            "new_embedding_text": "Teenage Bedroom Theme Ideas\n\nWhether you're a teen excited to revamp your space or a parent looking for inspiration, you'll find themes that cater to all...",  # WITH title
        },
        {
            "filename": "Feng-Shui-Bedroom.Html.md",
            "title": "Feng Shui Bedroom",
            "content": "Learn about feng shui principles for bedroom design and arrangement...",
            "old_embedding_text": "Learn about feng shui principles for bedroom design and arrangement...",
            "new_embedding_text": "Feng Shui Bedroom\n\nLearn about feng shui principles for bedroom design and arrangement...",
        },
    ]

    query = "teenage bedroom ideas"
    query_words = set(query.lower().split())

    print(f"Query: '{query}'")
    print(f"Query words: {query_words}")
    print()

    for blog in test_blogs:
        print(f"Blog: {blog['title']}")

        # Calculate word overlap for old approach (without title)
        old_words = set(blog["old_embedding_text"].lower().split())
        old_overlap = len(query_words.intersection(old_words))
        old_score = old_overlap / len(query_words)

        # Calculate word overlap for new approach (with title)
        new_words = set(blog["new_embedding_text"].lower().split())
        new_overlap = len(query_words.intersection(new_words))
        new_score = new_overlap / len(query_words)

        print(f"  OLD (no title): {old_overlap}/{len(query_words)} = {old_score:.2f}")
        print(f"  NEW (w/ title): {new_overlap}/{len(query_words)} = {new_score:.2f}")
        print(
            f"  🚀 Improvement: {((new_score - old_score) / max(old_score, 0.01)) * 100:.1f}%"
        )
        print()


def analyze_current_api_usage():
    """Analyze current API usage in existing components."""

    print("💰 Current API Usage Analysis")
    print("=" * 50)

    components = {
        "Base ExcelRetriever": {
            "file": "retriever.py",
            "calls_per_search": "0-3",
            "purpose": "Base similarity search + optional attribute extraction",
        },
        "LLM Router": {
            "file": "smart_agent/llm_router/llm_router.py",
            "calls_per_search": "1-2",
            "purpose": "Route query to appropriate handler",
        },
        "Attribute Extractor": {
            "file": "rag/llm_attribute_extractor.py",
            "calls_per_search": "1",
            "purpose": "Extract product attributes from query",
        },
        "Contradiction Checker": {
            "file": "rag/schema_contradiction_checker.py",
            "calls_per_search": "1",
            "purpose": "Check for contradictory requirements",
        },
        "Our New LLM Components": {
            "file": "llm_query_analyzer.py + llm_section_processor.py",
            "calls_per_search": "1 query + 2 embeddings = 3",
            "calls_per_index": "500+ for section summaries",
            "purpose": "Advanced facet extraction and alignment",
        },
    }

    total_current = 3 + 1 + 1 + 1  # = 6 calls per search (worst case)
    total_with_new = total_current + 3  # = 9 calls per search

    print("Current system API usage per search:")
    for component, info in components.items():
        if "calls_per_search" in info:
            print(
                f"  {component}: {info['calls_per_search']} calls - {info['purpose']}"
            )

    print(f"\n📊 Current total: ~{total_current} API calls per search")
    print(f"📊 With new LLM approach: ~{total_with_new} API calls per search")
    print(f"📊 With zero-LLM fix: ~{total_current} API calls per search (no increase!)")


if __name__ == "__main__":
    test_title_inclusion_impact()
    print("\n" + "=" * 50)
    analyze_current_api_usage()
