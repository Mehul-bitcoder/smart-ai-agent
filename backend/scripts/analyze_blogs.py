#!/usr/bin/env python3

import os
import re
import glob
import json
from typing import Dict, Any

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned_blogs")

H1_RE = re.compile(r"^#\s+(.*)")
BYLINE_RE = re.compile(r"^by\s+.+", re.IGNORECASE)
DATE_RE = re.compile(
    r"\b(20\d{2}|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b", re.IGNORECASE
)
TOC_RE = re.compile(
    r"^(###\s*IN THIS ARTICLE|\*\*\*?\s*IN THIS ARTICLE)", re.IGNORECASE
)

AUDIENCE_TOKENS = ["teen", "teenage", "kids", "child", "boy", "girl"]
ROOM_TOKENS = ["bedroom", "living room", "kitchen", "bathroom", "study", "dining room"]


def analyze_file(path: str) -> Dict[str, Any]:
    try:
        text = open(path, "r", encoding="utf-8").read()
    except Exception as e:
        return {"file": os.path.basename(path), "error": str(e)}

    lines = text.splitlines()
    h1 = None
    has_byline = False
    has_date = False
    has_toc = False

    for idx, line in enumerate(lines[:80]):
        if h1 is None:
            m = H1_RE.match(line)
            if m:
                h1 = m.group(1).strip()
                continue
        if idx < 30 and BYLINE_RE.search(line):
            has_byline = True
        if idx < 30 and DATE_RE.search(line):
            has_date = True
        if idx < 60 and TOC_RE.search(line):
            has_toc = True

    low = text.lower()
    audience_hits = {tok: (tok in low) for tok in AUDIENCE_TOKENS}
    room_hits = {tok: (tok in low) for tok in ROOM_TOKENS}

    return {
        "file": os.path.basename(path),
        "h1": h1,
        "has_byline": has_byline,
        "has_date": has_date,
        "has_toc": has_toc,
        "audience_hits": audience_hits,
        "room_hits": room_hits,
        "first_lines": "\n".join(lines[:8]),
    }


def main():
    paths = sorted(glob.glob(os.path.join(CLEANED_DIR, "*.md")))[:100]
    results = [analyze_file(p) for p in paths]

    summary = {
        "total": len(results),
        "has_h1": sum(1 for r in results if r.get("h1")),
        "has_byline": sum(1 for r in results if r.get("has_byline")),
        "has_date": sum(1 for r in results if r.get("has_date")),
        "has_toc": sum(1 for r in results if r.get("has_toc")),
        "audience_counts": {},
        "room_counts": {},
        "examples": results[:5],
    }

    # Aggregate token counts
    audience_counts: Dict[str, int] = {tok: 0 for tok in AUDIENCE_TOKENS}
    room_counts: Dict[str, int] = {tok: 0 for tok in ROOM_TOKENS}

    for r in results:
        for tok, hit in (r.get("audience_hits") or {}).items():
            if hit:
                audience_counts[tok] += 1
        for tok, hit in (r.get("room_hits") or {}).items():
            if hit:
                room_counts[tok] += 1

    summary["audience_counts"] = audience_counts
    summary["room_counts"] = room_counts

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
