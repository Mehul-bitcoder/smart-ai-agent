#!/usr/bin/env python3
import os
import sys
import math
from pathlib import Path

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env_loader import load_environment_vars
from rag.retriever import ExcelRetriever
from langchain_openai import OpenAIEmbeddings


def cosine(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def attributes_to_text(attributes: dict | None, terms: dict | None) -> str:
    if not attributes and not terms:
        return ""
    parts: list[str] = []
    if isinstance(attributes, dict):
        for k, v in attributes.items():
            if v is None:
                continue
            if isinstance(v, (list, tuple)):
                if v:
                    parts.append(f"{k}: {', '.join(map(str, v))}")
            else:
                parts.append(f"{k}: {v}")
    if isinstance(terms, dict):
        for bucket in ("must_have", "nice_to_have", "avoid"):
            vals = terms.get(bucket)
            if vals:
                if isinstance(vals, (list, tuple)):
                    parts.append(f"{bucket}: {', '.join(map(str, vals))}")
                else:
                    parts.append(f"{bucket}: {vals}")
    return "; ".join(parts)


def main():
    load_environment_vars()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY not set")
        return

    query = os.getenv("DIAG_QUERY", "teenage boy bedroom design ideas")
    target_substr = os.getenv(
        "DIAG_TARGET_SUBSTR",
        "beautifulhomes_asianpaints_com_blogs_teenage-bedroom-theme-ideas",
    ).lower()

    # Simulate Router attributes minimally (replace with Router output when wired)
    is_boy = "boy" in query.lower()
    attributes = {"audience": ["teen boy"] if is_boy else ["teen"], "room": ["bedroom"]}
    paraphrases = [
        "teenage boys bedroom ideas" if is_boy else "teen bedroom ideas",
        "boys bedroom design ideas" if is_boy else "teen bedroom design",
        "ideas for teen boy bedroom" if is_boy else "ideas for teen bedroom",
    ]
    terms = {
        "must_have": ["teen", "bedroom"] + (["boy", "guys"] if is_boy else []),
        "avoid": ["girls", "daughter", "female"] if is_boy else [],
        "nice_to_have": [],
    }

    retriever = ExcelRetriever(data_dir="data_source", openai_api_key=api_key)
    vectorstore = getattr(retriever.blog_retriever, "vectorstore", None)
    if vectorstore is None:
        print("❌ No vectorstore available")
        return

    # Build query views
    views = [query]
    attr_text = attributes_to_text(attributes, terms)
    if attr_text:
        views.append(attr_text)
    views.extend(paraphrases[:4])

    # Collect per-view candidates
    per_view_k = int(os.getenv("DIAG_PER_VIEW_K", "30"))
    c = 60.0
    scores: dict[str, float] = {}
    docs_by_key: dict[str, object] = {}

    def key_for(d) -> str:
        meta = getattr(d, "metadata", {}) or {}
        fn = str(meta.get("filename") or meta.get("id") or meta.get("title") or "")
        src = str(meta.get("source") or "")
        return f"{fn}::{src}"

    for v in views:
        try:
            docs = vectorstore.similarity_search(v, k=per_view_k)
        except Exception:
            docs = []
        for rank, d in enumerate(docs, start=1):
            kf = key_for(d)
            rrf = 1.0 / (rank + c)
            scores[kf] = scores.get(kf, 0.0) + rrf
            if kf not in docs_by_key:
                docs_by_key[kf] = d

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    candidates = [docs_by_key[k] for k, _ in fused[:100]]
    candidate_keys = [k for k, _ in fused[:100]]

    # Alignment
    emb = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    attr_emb = emb.embed_query(attr_text)

    descs = []
    for d in candidates:
        title = str(getattr(d, "metadata", {}).get("title", ""))
        snippet = (d.page_content or "")[:1000]
        descs.append(f"{title}. {snippet}")
    doc_embs = emb.embed_documents(descs)

    gamma = float(os.getenv("ALIGNMENT_WEIGHT", "0.9"))
    must_bonus = float(os.getenv("MUST_HAVE_BONUS", "0.25"))
    avoid_pen = float(os.getenv("AVOID_PENALTY", "0.3"))

    final: list[tuple[float, float, float, str, object]] = []
    for i, d in enumerate(candidates):
        kf = candidate_keys[i]
        rrf = scores.get(kf, 0.0)
        align = cosine(attr_emb, doc_embs[i])
        title = str(getattr(d, "metadata", {}).get("title", "")).lower()
        content = (d.page_content or "").lower()
        text = title + "\n" + content
        bonus = 0.0
        if any(t in text for t in [x.lower() for x in terms.get("must_have", [])]):
            bonus += must_bonus
        if any(t in text for t in [x.lower() for x in terms.get("avoid", [])]):
            bonus -= avoid_pen
        total = rrf + gamma * align + bonus
        final.append((total, rrf, align, kf, d))

    final.sort(key=lambda x: x[0], reverse=True)

    # Print top 10
    print("\nTop 10 after fusion+alignment:")
    for rank, (total, rrf, align, kf, d) in enumerate(final[:10], start=1):
        print(
            f"{rank}. total={total:.4f} rrf={rrf:.4f} align={align:.4f} -> {getattr(d,'metadata',{}).get('title','No title')}"
        )

    # Find target
    target_idx = -1
    for idx, (_, __, ___, kf, d) in enumerate(final):
        if target_substr in kf.lower():
            target_idx = idx
            target_doc = d
            break

    if target_idx == -1:
        print(
            f"\n❌ Target not found in top {len(final)} candidates. It may be ranked low in base dense views or filtered out early."
        )
    else:
        total, rrf, align, kf, d = final[target_idx]
        print(f"\n✅ Target found at rank {target_idx+1}:")
        print(f"  total={total:.4f} rrf={rrf:.4f} align={align:.4f}")
        print(f"  key={kf}")
        print(f"  title={getattr(d,'metadata',{}).get('title','No title')}")


if __name__ == "__main__":
    main()
