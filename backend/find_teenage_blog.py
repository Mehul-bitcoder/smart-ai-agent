#!/usr/bin/env python3
"""
Find the teenage bedroom blog in the current index.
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

print("🔍 Searching for teenage bedroom blog...")
print("Loading retriever...")

from rag.retriever import ExcelRetriever
from config import get_openai_key

print("✅ Imports successful")

try:
    retriever = ExcelRetriever("data_source", get_openai_key())

    # Search with different variations
    queries = ["teenage", "teenage bedroom", "bedroom theme", "theme ideas"]

    for query in queries:
        print(f"\n📍 Query: '{query}'")
        results = retriever.search_knowledge(query, k=20)

        for i, doc in enumerate(results, 1):
            title = doc.metadata.get("title", "No title")
            filename = doc.metadata.get("filename", "No filename")

            # Check if this looks like our target
            if any(keyword in title.lower() for keyword in ["teenage", "teen"]) or any(
                keyword in filename.lower() for keyword in ["teenage", "teen"]
            ):
                print(f"  #{i}: 🎯 {title}")
                print(f"       File: {filename}")

                # Show content preview
                content_preview = doc.page_content[:200] + "..."
                print(f"       Content: {content_preview}")
                print()

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
