import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from openai import OpenAI
from env_loader import load_environment_vars


def main():
    # Ensure .env is loaded for API keys and config BEFORE importing llm_tools (it has a global client)
    try:
        load_environment_vars()
    except Exception:
        pass
    # Lazy import after env is loaded so the OpenAI client picks up the right key
    from smart_agent.planning.llm_tools import llm_generate_response_stream

    query = os.getenv("DEMO_QUERY", "ideas for living room with blue theme")
    intent = "design_advice"
    entities = {"room": "living room", "style": "blue theme"}
    retrieved = []
    session_id = "stream-demo"

    print(f"Streaming response for: '{query}'\n")
    start = time.time()
    for chunk in llm_generate_response_stream(
        query, intent, entities, retrieved, session_id
    ):
        print(chunk, end="", flush=True)
    dur = time.time() - start
    print(f"\n\n---\nDone in {dur:.2f}s")


if __name__ == "__main__":
    main()
