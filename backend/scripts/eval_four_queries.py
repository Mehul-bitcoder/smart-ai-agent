#!/usr/bin/env python3
import os
import sys
from pathlib import Path

# Ensure project root on path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env_loader import load_environment_vars
from openai import OpenAI
from smart_agent.llm_router.llm_router import LLMToolRouter
from rag.retriever import ExcelRetriever


QUERIES = [
    ("teen_boy_bedroom", "teenage boy bedroom design ideas"),
    ("teen_bedroom_generic", "teenage bedroom theme ideas"),
    ("teen_room_ideas", "teenage room ideas"),
    ("boy_bedroom_design", "boy bedroom design"),
]


def run():
    load_environment_vars()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY not set")
        return 1

    client = OpenAI(api_key=api_key, timeout=20.0, max_retries=1)
    router = LLMToolRouter(openai_client=client)
    base = ExcelRetriever(data_dir=str(ROOT / "data_source"), openai_api_key=api_key)

    class _Shim:
        def __init__(self, base):
            self.base_retriever = base

    router.set_enhanced_retriever(_Shim(base))

    results = []
    for qid, q in QUERIES:
        try:
            resp = router.route_and_execute(query=q, context={})
        except Exception as e:
            print(f"[{qid}] Router error: {e}")
            continue

        tel = resp.get("telemetry", {})
        rtr = tel.get("router")
        ev = tel.get("retrieval", {})
        ev_score = ev.get("evidence_score") or tel.get("evidence_score")
        attrs = ev.get("attributes")
        terms = ev.get("terms")
        sources = resp.get("sources", [])
        titles = []
        for s in sources[:5]:
            if isinstance(s, dict):
                titles.append(
                    s.get("title") or s.get("metadata", {}).get("title") or "Untitled"
                )
            else:
                titles.append(str(s))

        print(f"\n[{qid}] {q}")
        print(f"router={rtr} evidence={ev_score} sources_top={len(sources)}")
        if attrs:
            print(f"attrs={attrs}")
        if terms:
            print(f"terms={terms}")
        for t in titles:
            print(f"- {t}")
        results.append(
            {"id": qid, "router": rtr, "evidence": ev_score, "titles": titles}
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
