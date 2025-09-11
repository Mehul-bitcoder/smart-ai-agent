from __future__ import annotations

"""
Offline synonym miner (embedding-driven):
- Scans cleaned blogs (and can be extended to products)
- Extracts candidate n-grams without hardcoded keywords
- Embeds candidates and matches to existing facet labels/synonyms using cosine similarity
- Proposes top candidates per label above a similarity threshold into AttributeStore

Usage:
  python scripts/synonym_miner.py
"""

import os
import re
from glob import glob
from pathlib import Path
from collections import Counter

from rag.attribute_store import AttributeStore
from sentence_transformers import SentenceTransformer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
BLOGS_DIR = DATA_DIR / "cleaned_blogs"


def tokenize(text: str) -> list[str]:
    text = re.sub(r"[^a-zA-Z0-9\s-]", " ", text.lower())
    return [t for t in text.split() if len(t) > 2]


def mine_candidates(texts: list[str], top_n: int = 500) -> list[str]:
    grams = Counter()
    for t in texts:
        toks = tokenize(t)
        # unigrams + bigrams
        for i in range(len(toks)):
            grams[toks[i]] += 1
            if i + 1 < len(toks):
                grams[f"{toks[i]} {toks[i+1]}"] += 1
    # Filter overly generic tokens
    stop = {"the", "and", "for", "with", "you", "your", "this", "that"}
    ranked = [
        w
        for w, c in grams.most_common(top_n * 5)
        if not any(s in w.split() for s in stop)
    ]
    # Deduplicate and cap
    seen = set()
    out = []
    for w in ranked:
        if w not in seen and len(out) < top_n:
            seen.add(w)
            out.append(w)
    return out


def main() -> None:
    store = AttributeStore()

    # Load texts from cleaned blogs (subset for speed)
    blog_files = glob(str(BLOGS_DIR / "*.md"))[:200]
    blog_texts: list[str] = []
    for fp in blog_files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                blog_texts.append(f.read())
        except Exception:
            continue

    if not blog_texts:
        print("No blogs found; miner exiting.")
        return

    candidates = mine_candidates(blog_texts, top_n=800)

    # Build label phrase inventory from store (labels + existing synonyms)
    facets = ["wash_care", "treatment", "audience", "orientation", "feature_flags"]
    label_phrases = []  # (facet, label, phrase)
    for facet in facets:
        syn = store.get_synonyms(facet)
        for label, synonyms in syn.items():
            label_phrases.append((facet, label, label.replace("_", " ")))
            for s in synonyms:
                if isinstance(s, str) and s.strip():
                    label_phrases.append((facet, label, s.strip()))

    if not label_phrases:
        print("No facet labels in store; nothing to match.")
        return

    # Embed with a small local model
    model = SentenceTransformer("all-MiniLM-L6-v2")
    phrase_texts = [p for (_, _, p) in label_phrases]
    phrase_emb = model.encode(
        phrase_texts, normalize_embeddings=True, convert_to_numpy=True
    )
    cand_emb = model.encode(
        candidates, normalize_embeddings=True, convert_to_numpy=True
    )

    # Cosine sim by dot product (normalized)
    sims = cand_emb @ phrase_emb.T  # shape: [num_cand, num_phrases]

    # For each candidate, pick best label if above threshold
    threshold = 0.62
    max_per_label = 25
    accepted: dict[tuple[str, str], list[str]] = {}
    for i, cand in enumerate(candidates):
        j = int(np.argmax(sims[i]))
        score = float(sims[i, j])
        if score >= threshold:
            facet, label, _ = label_phrases[j]
            key = (facet, label)
            accepted.setdefault(key, [])
            if len(accepted[key]) < max_per_label:
                accepted[key].append(cand)

    for (facet, label), syns in accepted.items():
        store.upsert_synonyms(facet, label, syns)

    print(
        f"Synonym proposals updated for {len(accepted)} labels above threshold {threshold}."
    )


if __name__ == "__main__":
    main()
