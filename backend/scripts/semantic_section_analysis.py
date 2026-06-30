#!/usr/bin/env python3

import os
import sys
import re
import glob
import json
import argparse
from typing import List, Dict, Any, Tuple

# Ensure backend root on path
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, BASE_DIR)

# Load environment variables
try:
    from env_loader import load_environment_vars

    load_environment_vars()
except Exception:
    pass

# Embeddings
try:
    from langchain_openai import OpenAIEmbeddings

    OPENAI_OK = bool(os.getenv("OPENAI_API_KEY"))
except Exception:
    OpenAIEmbeddings = None
    OPENAI_OK = False

CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned_blogs")

H1_RE = re.compile(r"^#\s+(.*)")
H2_RE = re.compile(r"^##\s+(.*)")
H3_RE = re.compile(r"^###\s+(.*)")
BYLINE_RE = re.compile(r"^by\s+.+", re.IGNORECASE)
DATE_RE = re.compile(
    r"\b(20\d{2}|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b", re.IGNORECASE
)
TOC_RE = re.compile(
    r"^(###\s*IN THIS ARTICLE|\*\*\*?\s*IN THIS ARTICLE)", re.IGNORECASE
)
CTA_RE = re.compile(
    r"(subscribe|contact us|book a|call us|download|shop now|get in touch)",
    re.IGNORECASE,
)

# Canonical intents to score against
INTENTS = [
    "teenage bedroom design ideas",
    "kids bedroom ideas",
    "bedroom decor tips",
    "living room design tips",
    "feng shui home decor",
]


def read_markdown(path: str) -> List[str]:
    try:
        text = open(path, "r", encoding="utf-8").read()
        return text.splitlines()
    except Exception:
        return []


def split_sections(lines: List[str]) -> Dict[str, Any]:
    """Split markdown into H1/H2/H3 sections with text blocks."""
    h1 = None
    sections: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {"level": 1, "title": "", "content": []}

    for line in lines:
        m1 = H1_RE.match(line)
        m2 = H2_RE.match(line)
        m3 = H3_RE.match(line)
        if m1:
            h1 = m1.group(1).strip()
            # Do not create a section for H1; it’s document title
            continue
        elif m2:
            if current["content"]:
                sections.append(current)
            current = {"level": 2, "title": m2.group(1).strip(), "content": []}
            continue
        elif m3:
            if current["content"]:
                sections.append(current)
            current = {"level": 3, "title": m3.group(1).strip(), "content": []}
            continue
        else:
            current["content"].append(line)

    if current["content"]:
        sections.append(current)

    return {"h1": h1, "sections": sections}


def is_boilerplate(text_block: str) -> bool:
    lines = text_block.splitlines()[:30]
    if any(BYLINE_RE.search(l) for l in lines):
        return True
    if any(DATE_RE.search(l) for l in lines):
        return True
    if any(TOC_RE.search(l) for l in lines[:50]):
        return True
    if CTA_RE.search(text_block):
        return True
    return False


def normalize(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return text


def build_section_payload(doc_title: str, section: Dict[str, Any]) -> str:
    """Return text we would embed for a section (title + content snippet)."""
    title = section.get("title") or ""
    content = normalize("\n".join(section.get("content", [])))
    payload = f"{doc_title} — {title}. {content}"
    return payload[:3000]


def cosine(a: List[float], b: List[float]) -> float:
    import math

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not OPENAI_OK or OpenAIEmbeddings is None:
        return [[] for _ in texts]
    emb = OpenAIEmbeddings(model="text-embedding-3-small")
    return emb.embed_documents(texts)


def analyze(limit: int | None, out_path: str | None, progress_every: int) -> None:
    paths = sorted(glob.glob(os.path.join(CLEANED_DIR, "*.md")))
    if limit is not None and limit > 0:
        paths = paths[:limit]
    total = len(paths)
    print(f"Analyzing {total} blogs from {CLEANED_DIR}")

    # Pre-embed intents
    intent_vecs = embed_texts(INTENTS)

    report: List[Dict[str, Any]] = []
    for idx, path in enumerate(paths, 1):
        # Periodic progress
        if progress_every and (idx == 1 or idx % progress_every == 0 or idx == total):
            print(f"[progress] {idx}/{total} - {os.path.basename(path)}", flush=True)

        lines = read_markdown(path)
        if not lines:
            continue
        struct = split_sections(lines)
        doc_title = struct.get("h1") or os.path.basename(path)
        sections = struct.get("sections", [])

        # Build payloads and mark boilerplate
        payloads: List[str] = []
        meta: List[Tuple[int, str, bool]] = []  # (idx, title, is_boilerplate)
        for sidx, sec in enumerate(sections):
            text_block = "\n".join(sec.get("content", []))
            boiler = is_boilerplate(text_block)
            payload = build_section_payload(doc_title, sec)
            payloads.append(payload)
            meta.append((sidx, sec.get("title") or "", boiler))

        # Embed sections
        sec_vecs = embed_texts(payloads)

        # Score sections against intents
        sec_scores: List[Tuple[int, float, float]] = []  # (idx, max_cos, avg_cos)
        for i, vec in enumerate(sec_vecs):
            if not vec:
                sec_scores.append((i, 0.0, 0.0))
                continue
            cosines = [cosine(vec, iv) for iv in intent_vecs]
            max_c = max(cosines) if cosines else 0.0
            avg_c = sum(cosines) / len(cosines) if cosines else 0.0
            sec_scores.append((i, max_c, avg_c))

        # Pick top-5 by max score
        ranked = sorted(
            [
                (i, mtitle, boil, smax, savg)
                for (i, mtitle, boil), (_, smax, savg) in zip(meta, sec_scores)
            ],
            key=lambda x: x[3],
            reverse=True,
        )[:5]

        report.append(
            {
                "file": os.path.basename(path),
                "doc_title": doc_title,
                "top_sections": [
                    {
                        "index": i,
                        "title": t,
                        "is_boilerplate": b,
                        "max_score": round(mx, 4),
                        "avg_score": round(av, 4),
                        "payload_preview": payloads[i][:240],
                    }
                    for (i, t, b, mx, av) in ranked
                    if not b
                ],
                "boilerplate_sections": [
                    {
                        "index": i,
                        "title": t,
                        "payload_preview": payloads[i][:160],
                    }
                    for (i, t, b, mx, av) in ranked
                    if b
                ],
            }
        )

    # Output summary JSONL
    if not out_path:
        out_path = os.path.join(BASE_DIR, "data", "analysis", "semantic_sections.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in report:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote semantic section report: {out_path}")
    print(f"Completed {total} blogs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semantic blog section analyzer")
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of blogs (default: all)"
    )
    parser.add_argument("--out", type=str, default=None, help="Output JSONL path")
    parser.add_argument(
        "--progress_every", type=int, default=50, help="Progress log interval"
    )
    args = parser.parse_args()

    analyze(args.limit, args.out, args.progress_every)
