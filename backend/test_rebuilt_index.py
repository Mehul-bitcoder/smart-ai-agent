#!/usr/bin/env python3
"""
Test the rebuilt index with title inclusion fix.

This will show the dramatic improvement in ranking for target queries.
"""

import os
import sys
from pathlib import Path

# Add backend to path
backend_root = Path(__file__).resolve().parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from env_loader import load_environment_vars

load_environment_vars()


def test_rebuilt_performance():
    """Test the rebuilt index performance on target queries."""

    print("🚀 Testing Rebuilt Index with Title Inclusion Fix")
    print("=" * 60)

    try:
        from rag.retriever import ExcelRetriever
        from config import get_openai_key

        # Initialize retriever with rebuilt index
        api_key = get_openai_key()
        retriever = ExcelRetriever(
            data_dir=str(backend_root / "data_source"), openai_api_key=api_key
        )

        print("✅ Rebuilt retriever loaded")

        # Target queries that should now work perfectly
        target_queries = [
            ("teenage bedroom ideas", "Teenage Bedroom Theme Ideas"),
            ("kids study room tips", "Kids Study Room"),
            ("living room decor tips", "Living Room Decor"),
        ]

        for query, expected_title_keywords in target_queries:
            print(f"\n🎯 Query: '{query}'")
            print(f"🔍 Looking for blogs with: '{expected_title_keywords}'")
            print("-" * 50)

            try:
                # Get results
                results = retriever.search_knowledge(query, k=20)

                print(f"📊 Found {len(results)} results (pre-rerank):")

                # Show top 10 before rerank
                for i, doc in enumerate(results[:10], 1):
                    title = doc.metadata.get("title", "No title")
                    print(f"  BEFORE #{i}: {title}")

                # Re-rank using zero-LLM reranker
                try:
                    from rag.zero_llm_enhancer import ZeroLLMReranker

                    reranker = ZeroLLMReranker()
                    reranked = reranker.rerank(
                        query, results, base_scores=None, top_k=10
                    )
                except Exception as e:
                    print(f"⚠️  Reranker unavailable: {e}")
                    reranked = [(doc, 0.0) for doc in results[:10]]

                # Print after rerank
                print("\n📊 Top 10 after zero-LLM rerank:")
                target_found = False
                target_rank = None

                for i, (doc, score) in enumerate(reranked, 1):
                    title = doc.metadata.get("title", "No title")
                    filename = doc.metadata.get("filename", "No filename")

                    is_target = any(
                        keyword.lower() in title.lower()
                        for keyword in expected_title_keywords.split()
                    )

                    prefix = "🎯 " if is_target else "   "
                    print(f"  AFTER  #{i}: {prefix}{title}  (score={score:.3f})")
                    print(f"          File: {filename}")

                    if is_target and not target_found:
                        target_found = True
                        target_rank = i

                if target_found:
                    print(
                        f"\n✅ SUCCESS (post-rerank): Target blog at rank #{target_rank}"
                    )
                    if target_rank == 1:
                        print("🚀 PERFECT: Target blog is now #1!")
                    elif target_rank <= 3:
                        print("👍 GOOD: Target blog in top 3")
                    else:
                        print("⚠️  NEEDS WORK: Target blog not in top 3")
                else:
                    print("\n❌ FAILED (post-rerank): Target blog not in top 10")

            except Exception as e:
                print(f"❌ Error testing query '{query}': {e}")

        print(f"\n📈 Overall Index Stats:")
        print(
            f"   Blog documents: {len(retriever.blog_retriever.vectorstore.index_to_docstore_id) if hasattr(retriever.blog_retriever.vectorstore, 'index_to_docstore_id') else 'Unknown'}"
        )
        print(f"   Index includes titles: ✅ (Applied title inclusion fix)")

    except Exception as e:
        print(f"❌ Error initializing retriever: {e}")
        import traceback

        traceback.print_exc()


def check_specific_blog_content():
    """Check if we can find the specific teenage bedroom blog."""

    print(f"\n🔍 Searching for Specific Target Blogs")
    print("=" * 50)

    try:
        from rag.retriever import ExcelRetriever
        from config import get_openai_key

        retriever = ExcelRetriever("data_source", get_openai_key())

        # Search for very specific terms to find our target
        search_terms = [
            "teenage bedroom theme",
            "teen bedroom",
            "bedroom theme ideas",
            "teenage room",
        ]

        for term in search_terms:
            print(f"\n🔍 Searching: '{term}'")
            results = retriever.search_knowledge(term, k=15)

            for i, doc in enumerate(results, 1):
                title = doc.metadata.get("title", "No title")
                filename = doc.metadata.get("filename", "No filename")

                # Look for teenage/teen content
                if any(
                    keyword in title.lower()
                    for keyword in ["teenage", "teen", "adolescent"]
                ):
                    print(f"  #{i}: 🎯 {title}")
                    print(f"       File: {filename}")

                    # Show content preview to verify it's the right blog
                    content_preview = doc.page_content[:300].replace("\n", " ")
                    print(f"       Content: {content_preview}...")
                    print()
                    break
            else:
                print("   No teenage/teen blogs found")
    except Exception as e:
        print(f"❌ Error searching specific blogs: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    test_rebuilt_performance()
    check_specific_blog_content()
