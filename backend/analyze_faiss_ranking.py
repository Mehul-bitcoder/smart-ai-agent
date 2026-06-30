#!/usr/bin/env python3

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from env_loader import load_environment_vars

load_environment_vars()
from rag.retriever import ExcelRetriever


def analyze_faiss_ranking():
    print("🔍 FAISS Ranking Analysis")
    print("=" * 60)

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    retriever = ExcelRetriever(data_dir=data_dir, openai_api_key=None)

    # Test search with ranking
    results = retriever.search_knowledge("teenage bedroom ideas", k=10)

    print("SEARCH RESULTS for 'teenage bedroom ideas':")
    target_found = False

    for i, doc in enumerate(results, 1):
        metadata = getattr(doc, "metadata", {})
        title = metadata.get("title", "No title")
        content = getattr(doc, "page_content", "")

        is_target = "Teenage-Bedroom-Theme-Ideas" in title
        if is_target:
            target_found = True
            marker = "🎯 TARGET BLOG!"
        else:
            marker = "❌ Irrelevant"

        print(f"\n{i}. {marker}")
        print(f"   Title: {title}")
        print(f"   Content: {content[:150]}...")

        # Analyze why this ranks high/low
        content_lower = content.lower()
        query_terms = ["teenage", "teen", "bedroom", "ideas", "design", "boy"]
        matches = sum(1 for term in query_terms if term in content_lower)
        print(f"   Query term matches: {matches}/{len(query_terms)}")

    if not target_found:
        print(f"\n❌ TARGET BLOG NOT IN TOP 10!")
        print("Checking if it exists at all...")

        # Search all docs
        vectorstore = retriever.blog_retriever.vectorstore
        all_docs = vectorstore.docstore._dict

        for doc_id, doc in all_docs.items():
            metadata = getattr(doc, "metadata", {})
            title = metadata.get("title", "")
            if "Teenage-Bedroom-Theme-Ideas" in title:
                content = getattr(doc, "page_content", "")
                print(f"Found it in index but ranked below top 10:")
                print(f"Title: {title}")
                print(f"Content: {content[:200]}...")
                break


if __name__ == "__main__":
    analyze_faiss_ranking()
