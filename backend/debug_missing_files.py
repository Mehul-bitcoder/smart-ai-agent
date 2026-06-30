#!/usr/bin/env python3

"""
Debug: Check if target files actually exist in the FAISS index
"""

import sys
import os

sys.path.append(os.path.dirname(__file__))

from rag.retriever import ExcelRetriever
from dotenv import load_dotenv


def debug_index_contents():
    """Check if target files are actually in the FAISS index"""

    load_dotenv()
    data_dir = os.path.join(os.path.dirname(__file__), "data_source")
    api_key = os.getenv("OPENAI_API_KEY")

    print("🔍 DEBUGGING: Are target files in the FAISS index?")
    print("=" * 60)

    retriever = ExcelRetriever(data_dir=data_dir, openai_api_key=api_key)

    # Target files we expect to find
    target_files = [
        "teenage-bedroom-theme-ideas.html.md",
        "kids-study-table-designs.html.md",
        "living-room-accent-wall-ideas.html.md",
        "living-room-storage-ideas.html.md",
    ]

    # Get ALL documents from the blog index
    print("📂 Checking all documents in blog index...")
    all_docs = retriever.blog_retriever.vectorstore.similarity_search(
        "", k=retriever.blog_retriever.vectorstore.index.ntotal
    )

    print(f"📊 Total documents in index: {len(all_docs)}")

    # Check for target files
    found_files = {}
    all_filenames = []

    for i, doc in enumerate(all_docs):
        metadata = getattr(doc, "metadata", {}) or {}
        filename = metadata.get("filename", "")
        if filename:
            all_filenames.append(filename)

            # Check if this is one of our targets
            for target in target_files:
                if target in filename:
                    found_files[target] = {
                        "index": i,
                        "filename": filename,
                        "content_preview": (
                            doc.page_content[:200] + "..."
                            if doc.page_content
                            else "No content"
                        ),
                    }

    print(f"\n🎯 TARGET FILE ANALYSIS:")
    for target in target_files:
        if target in found_files:
            info = found_files[target]
            print(f"  ✅ FOUND: {target}")
            print(f"     Index position: #{info['index']}")
            print(f"     Full filename: {info['filename']}")
            print(f"     Content preview: {info['content_preview']}")
        else:
            print(f"  ❌ MISSING: {target}")

    # Show some random filenames for context
    print(f"\n📋 Sample of indexed filenames (first 10):")
    for i, filename in enumerate(all_filenames[:10]):
        print(f"  #{i+1}: {filename}")

    # Search for teenage specifically
    print(f"\n🔍 Files containing 'teenage':")
    teenage_files = [f for f in all_filenames if "teenage" in f.lower()]
    for f in teenage_files[:5]:
        print(f"  - {f}")

    # Search for study specifically
    print(f"\n🔍 Files containing 'study':")
    study_files = [f for f in all_filenames if "study" in f.lower()]
    for f in study_files[:5]:
        print(f"  - {f}")


if __name__ == "__main__":
    debug_index_contents()
