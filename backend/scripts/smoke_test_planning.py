"""
Quick smoke test for Planner → Executor → Critic loop in OpenAI orchestrator.

Usage:
  python scripts/smoke_test_planning.py
"""

from __future__ import annotations

import os
import json
from typing import Any, Dict

import sys
from pathlib import Path

# Ensure backend root is on sys.path
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from openai_orchestrator.openai_service import OpenAIOrchestrator
from openai_orchestrator.enhanced_retriever import EnhancedRetriever
from rag.retriever import ExcelRetriever

# Load environment variables (OPENAI_API_KEY, etc.)
try:
    from env_loader import load_environment_vars

    load_environment_vars()
except Exception:
    pass


def build_orchestrator() -> OpenAIOrchestrator:
    # Minimal config with planning enabled
    config: Dict[str, Any] = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "max_tokens": int(os.getenv("OPENAI_MAX_TOKENS", "300")),
        "temperature": float(os.getenv("OPENAI_TEMPERATURE", "0.1")),
        "timeout": int(os.getenv("OPENAI_TIMEOUT", "30")),
        "use_planning": True,
    }

    orchestrator = OpenAIOrchestrator(config)

    # Wire enhanced retriever using existing ExcelRetriever
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    base_retriever = ExcelRetriever(
        data_dir=data_dir, openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    enhanced = EnhancedRetriever(base_retriever)
    orchestrator.enhanced_retriever = enhanced

    return orchestrator


def run_case(orch: OpenAIOrchestrator, query: str, session_id: str = "smoke") -> None:
    print("\n=== QUERY ===\n", query)
    result = orch.process_query_with_planning(
        query=query, conversation_history="", session_id=session_id
    )
    # Pretty print response and any critic metrics captured in logs are already printed by orchestrator
    print("\n--- RESPONSE ---\n", result.get("response", "<no response>"))


def main() -> None:
    orch = build_orchestrator()
    # Sample scenarios
    tests = [
        "I want design suggestions for teenage boy room",
        "Show me sofas under 50000",
        "Tell me more about it",  # Follow-up/deictic
    ]

    session_id = "smoke"
    for i, q in enumerate(tests):
        run_case(orch, q, session_id=session_id)


if __name__ == "__main__":
    main()
