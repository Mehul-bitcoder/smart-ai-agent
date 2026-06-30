#!/usr/bin/env python3

"""
Debug: Check what was actually embedded for the target files
"""

import sys
import os

sys.path.append(os.path.dirname(__file__))

from rag.retriever import ExcelRetriever
from dotenv import load_dotenv


def debug_embedded_content():
    """Check the actual embedded content for target files"""

    load_dotenv()
    data_dir = os.path.join(os.path.dirname(__file__), "data_source")
    api_key = os.getenv("OPENAI_API_KEY")

    print("🔍 DEBUGGING: What content was actually embedded?")
    print("=" * 60)

    retriever = ExcelRetriever(data_dir=data_dir, openai_api_key=api_key)

    # Get ALL documents from the blog index
    all_docs = retriever.blog_retriever.vectorstore.similarity_search(
        "", k=retriever.blog_retriever.vectorstore.index.ntotal
    )

    target_files = [
        "teenage-bedroom-theme-ideas.html.md",
        "kids-study-table-designs.html.md",
    ]

    for target in target_files:
        print(f"\n🎯 ANALYZING: {target}")
        print("-" * 50)

        # Find the document
        found_doc = None
        for doc in all_docs:
            metadata = getattr(doc, "metadata", {}) or {}
            filename = metadata.get("filename", "")
            if target in filename:
                found_doc = doc
                break

        if found_doc:
            print(f"✅ Found document")
            print(f"📄 Full filename: {metadata.get('filename', 'Unknown')}")
            print(f"📊 Metadata keys: {list(metadata.keys())}")
            print(f"📝 Content length: {len(found_doc.page_content)} chars")
            print(f"📖 First 300 chars of embedded content:")
            print(f"   '{found_doc.page_content[:300]}...'")

            # Check if title is included
            content = found_doc.page_content
            if "teenage bedroom theme ideas" in content.lower():
                print("✅ Title is included in embedded content")
            else:
                print("❌ Title is NOT in embedded content")

            if "kids" in content.lower() and "study" in content.lower():
                print("✅ Key terms are in embedded content")
            elif target == "kids-study-table-designs.html.md":
                print("❌ Key terms missing from embedded content")
        else:
            print(f"❌ Document not found in index!")

    # Also test direct similarity search
    print(f"\n🧪 DIRECT SIMILARITY TEST:")
    print("-" * 50)

    test_queries = ["teenage bedroom ideas", "kids study table", "study room tips"]

    for query in test_queries:
        print(f"\n🔍 Query: '{query}'")
        results = retriever.blog_retriever.vectorstore.similarity_search_with_score(
            query, k=5
        )

        for i, (doc, score) in enumerate(results):
            metadata = getattr(doc, "metadata", {}) or {}
            filename = metadata.get("filename", "Unknown")
            print(f"  #{i+1}: {filename} (score: {score:.3f})")

            # Check if it's our target
            for target in target_files:
                if target in filename:
                    print(f"       🎯 TARGET FOUND AT #{i+1}!")


if __name__ == "__main__":
    debug_embedded_content()
