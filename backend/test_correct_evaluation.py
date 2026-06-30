#!/usr/bin/env python3

"""
Correct evaluation that checks for the ACTUAL target files
"""

import sys
import os

sys.path.append(os.path.dirname(__file__))

from rag.retriever import ExcelRetriever


def test_correct_targets():
    """Test with the ACTUAL target filenames found in the corpus"""

    # Target queries and their EXACT expected files
    test_cases = [
        {
            "query": "teenage bedroom ideas",
            "expected_files": ["teenage-bedroom-theme-ideas.html.md"],
            "description": "Should find teenage bedroom theme blog",
        },
        {
            "query": "kids study room tips",
            "expected_files": ["kids-study-table-designs.html.md"],
            "description": "Should find kids study table designs blog",
        },
        {
            "query": "living room decor tips",
            "expected_files": [
                "living-room-accent-wall-ideas.html.md",
                "living-room-lighting.html.md",
                "living-room-storage-ideas.html.md",
                "living-room-trends.html.md",
            ],
            "description": "Should find living room decor blogs",
        },
    ]

    print("🧪 CORRECT EVALUATION: Testing Actual Target Files")
    print("=" * 60)

    # Initialize retriever
    import os
    from dotenv import load_dotenv

    load_dotenv()

    data_dir = os.path.join(os.path.dirname(__file__), "data_source")
    api_key = os.getenv("OPENAI_API_KEY")
    print(f"🔧 Initializing retriever with data_dir: {data_dir}")
    retriever = ExcelRetriever(data_dir=data_dir, openai_api_key=api_key)
    print("✅ Retriever initialized")

    for i, test_case in enumerate(test_cases, 1):
        query = test_case["query"]
        expected_files = test_case["expected_files"]
        description = test_case["description"]

        print(f"\n🎯 Test {i}: {query}")
        print(f"📝 {description}")
        print(f"🔍 Looking for: {expected_files}")
        print("-" * 50)

        # Get search results
        results = retriever.search_knowledge(query, k=20)

        if not results:
            print("❌ NO RESULTS RETURNED")
            continue

        # Extract filenames from results
        result_files = []
        for j, doc in enumerate(results):
            metadata = getattr(doc, "metadata", {}) or {}
            filename = metadata.get("filename", "")
            if filename:
                result_files.append(filename)
                print(f"  #{j+1:2d}: {filename}")

        # Check if any expected files are found
        found_files = []
        for expected in expected_files:
            for j, filename in enumerate(result_files):
                if expected in filename:
                    found_files.append((expected, j + 1))
                    break

        print(f"\n📊 RESULTS:")
        if found_files:
            for found_file, rank in found_files:
                status = "🚀 TOP-3" if rank <= 3 else f"⚠️  RANK #{rank}"
                print(f"  {status}: {found_file}")
        else:
            print(f"  ❌ NONE of {expected_files} found in top 20")

        # Overall assessment
        if found_files:
            best_rank = min(rank for _, rank in found_files)
            if best_rank <= 3:
                print(f"  ✅ PASS: Best target at rank #{best_rank}")
            else:
                print(f"  ⚠️  NEEDS WORK: Best target at rank #{best_rank}")
        else:
            print(f"  ❌ FAIL: No targets found")


if __name__ == "__main__":
    test_correct_targets()
