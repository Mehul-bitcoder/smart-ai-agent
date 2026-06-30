import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from smart_agent.planning.llm_tools import llm_analyze
from rag.retriever import ExcelRetriever
from env_loader import load_environment_vars


def main():
    # Ensure .env is loaded for API keys and config
    try:
        load_environment_vars()
    except Exception:
        pass
    queries = [
        "ideas for living room with blue theme",
        "modern bedroom decor under 50k",
        "small kitchen storage ideas",
        "scandinavian dining room inspiration",
        "kids room playful decor",
    ]

    # Warm analysis cache
    for q in queries:
        _ = llm_analyze(q, "", session_id="warmup")

    # Warm embeddings by retrieving once
    retriever = ExcelRetriever(
        data_dir=str(ROOT / "data_source"), openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    # Eagerly load reranker to prevent first-request latency during live queries
    try:
        retriever.preload_cross_encoder()
    except Exception:
        pass
    for q in queries:
        try:
            _ = retriever.routed_search(q, k=8)
        except Exception:
            # Fallback: try blog-first search paths to still warm embeddings
            try:
                _ = retriever.hybrid_blog_search(q, k=8)
            except Exception:
                pass

    print("Warm-up complete.")


if __name__ == "__main__":
    main()
