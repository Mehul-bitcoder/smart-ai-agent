import time
import json
import uuid
import sys
from typing import List, Dict, Any

try:
    import requests
except Exception as e:
    print("Please install requests: pip install requests")
    sys.exit(1)


def run_query(endpoint: str, message: str, session_id: str) -> Dict[str, Any]:
    payload = {"message": message, "session_id": session_id}
    start = time.time()
    resp = requests.post(endpoint, json=payload, timeout=60)
    elapsed = time.time() - start
    try:
        data = resp.json()
    except Exception:
        data = {"raw_text": resp.text}
    return {"status": resp.status_code, "elapsed": elapsed, "data": data}


def main():
    endpoint = "http://127.0.0.1:8000/api/v1/conversational-chat"
    session_id = f"session_{uuid.uuid4()}"

    tests: List[str] = [
        # Product-first
        "I want rugs",
        # Product-first with room+style+budget
        "I want rugs for my modern living room under 30000",
        # Advice-first
        "Tell me about rugs that go with a navy sofa in a small living room",
    ]

    print(f"Running {len(tests)} conversational smoke tests against {endpoint}\n")

    results = []
    for i, q in enumerate(tests, 1):
        r = run_query(endpoint, q, session_id)
        products_count = 0
        try:
            if isinstance(r["data"], dict):
                products = r["data"].get("products", [])
                if isinstance(products, list):
                    products_count = len(products)
        except Exception:
            pass
        # Debug: show first response structure
        if i == 1:
            print(
                f"DEBUG first response keys: {list(r['data'].keys()) if isinstance(r['data'], dict) else 'not dict'}"
            )
        print(
            f"{i}. '{q}' -> status={r['status']} time={r['elapsed']:.2f}s products={products_count}"
        )
        results.append(r)

    over_10s = [r for r in results if r["elapsed"] > 10.0]
    print("\n=== Summary ===")
    print(f"All OK under 10s: {len(over_10s) == 0}")
    for i, r in enumerate(results, 1):
        print(f"{i}. {r['elapsed']:.2f}s")

    # Optional verbose output for debugging
    if any(r["status"] != 200 for r in results):
        print("\nOne or more requests failed; showing first failure snippet:")
        for r in results:
            if r["status"] != 200:
                print(json.dumps(r["data"], indent=2)[:800])
                break


if __name__ == "__main__":
    main()
