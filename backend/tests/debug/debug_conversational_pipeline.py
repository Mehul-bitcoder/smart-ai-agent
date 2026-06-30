#!/usr/bin/env python3
"""
Debug script to trace the conversational pipeline step by step.
"""

import os
import sys
import time
from pathlib import Path

# Add the backend directory (two levels up from this file) to the Python path
backend_dir = Path(__file__).resolve().parents[2]
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Load environment variables
try:
    from env_loader import load_environment_vars

    load_environment_vars()
except Exception as e:
    print(f"Warning: Could not load environment variables: {e}")


def debug_conversational_pipeline():
    """Debug the conversational pipeline step by step"""
    try:
        from rag.llm_contextual_search import LLMContextualSearch
        from rag.retriever import ExcelRetriever
        from smart_agent.conversational_integration import ConversationalIntegration

        print("🔍 Debugging Conversational Pipeline")
        print("=" * 60)

        # Test query
        query = "I want rugs for my bedroom"
        print(f"Query: '{query}'")
        print()

        # Step 1: Initialize components
        print("Step 1: Initializing components...")
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
        base = ExcelRetriever(data_dir=data_dir, openai_api_key=None)
        llm_search = LLMContextualSearch(base.product_retriever, openai_api_key=None)
        print("✅ Components initialized")
        print()

        # Step 2: Test LLM Contextual Search directly
        print("Step 2: Testing LLM Contextual Search directly...")
        t0 = time.time()
        plan = llm_search.search(query, k=10)
        t1 = time.time()
        print(f"Plan: {plan}")
        print(f"Planning time: {int((t1 - t0)*1000)} ms")
        print()

        t2 = time.time()
        exec_result = llm_search.execute_plan(plan, k=10)
        t3 = time.time()
        print(f"Execution result keys: {list(exec_result.keys())}")
        print(f"Exact products: {len(exec_result.get('exact_products', []))}")
        print(
            f"Alternative products: {len(exec_result.get('alternative_products', []))}"
        )
        print(f"Has exact matches: {exec_result.get('has_exact_matches', False)}")
        print(f"Has alternatives: {exec_result.get('has_alternatives', False)}")
        print(
            f"Is showing alternatives: {exec_result.get('is_showing_alternatives', False)}"
        )
        print(f"Execution time: {int((t3 - t2)*1000)} ms")
        print()

        # Show some products if found
        exact_products = exec_result.get("exact_products", [])
        alt_products = exec_result.get("alternative_products", [])

        if exact_products:
            print("Exact products found:")
            for i, doc in enumerate(exact_products[:3], 1):
                m = getattr(doc, "metadata", {}) or {}
                print(
                    f"  {i}. {m.get('title', 'No title')} | {m.get('main_category', '?')} > {m.get('sub_category', '?')} | ₹{m.get('price', 'N/A')}"
                )

        if alt_products:
            print("Alternative products found:")
            for i, doc in enumerate(alt_products[:3], 1):
                m = getattr(doc, "metadata", {}) or {}
                print(
                    f"  {i}. {m.get('title', 'No title')} | {m.get('main_category', '?')} > {m.get('sub_category', '?')} | ₹{m.get('price', 'N/A')}"
                )
        print()

        # Step 3: Test conversational integration
        print("Step 3: Testing Conversational Integration...")
        existing_tools = {"retrieve": lambda search_terms, entities, query_type: []}
        integration = ConversationalIntegration(existing_tools)

        # Test the _search_products method directly
        t4 = time.time()
        product_response = integration._search_products(query, room="bedroom")
        t5 = time.time()
        print(f"Product response keys: {list(product_response.keys())}")
        print(
            f"Exact products in response: {len(product_response.get('exact_products', []))}"
        )
        print(
            f"Alternative products in response: {len(product_response.get('alternative_products', []))}"
        )
        print(f"Integration _search_products time: {int((t5 - t4)*1000)} ms")
        print()

        # Step 4: Test full conversational flow
        print("Step 4: Testing full conversational flow...")
        t6 = time.time()
        response = integration.process_message(query, "debug_session")
        t7 = time.time()
        print(f"Final response keys: {list(response.keys())}")
        print(f"Products in final response: {len(response.get('products', []))}")
        print(f"Message: {response.get('message', 'No message')[:200]}...")
        print(f"Full conversational flow time: {int((t7 - t6)*1000)} ms")
        print()

        # Show final products with correctness tags vs plan categories
        products = response.get("products", [])
        if products:
            print("Final products:")
            # Build exact/alt category sets from plan for correctness check
            exact_set = set()
            for c in plan.get("exact_categories") or []:
                exact_set.add(
                    (
                        str(c.get("main_category", "")).strip().lower(),
                        str(c.get("sub_category", "")).strip().lower(),
                    )
                )
            alt_set = set()
            for c in plan.get("alternative_categories") or []:
                alt_set.add(
                    (
                        str(c.get("main_category", "")).strip().lower(),
                        str(c.get("sub_category", "")).strip().lower(),
                    )
                )

            def parse_cat(cat_str: str):
                if not cat_str:
                    return ("", "")
                parts = [p.strip().lower() for p in str(cat_str).split(">")]
                if len(parts) == 1:
                    return (parts[0], "")
                return (parts[0], parts[1])

            counts = {"exact": 0, "alt": 0, "unknown": 0}
            for i, product in enumerate(products, 1):
                cat_str = product.get("category", "")
                main, sub = parse_cat(cat_str)
                tag = "unknown"
                if (main, sub) in exact_set:
                    tag = "exact"
                    counts["exact"] += 1
                elif (main, sub) in alt_set:
                    tag = "alt"
                    counts["alt"] += 1
                else:
                    counts["unknown"] += 1
                print(
                    f"  {i}. [{tag.upper()}] {product.get('name', 'Unknown')} - ₹{product.get('price', 'N/A')} - {cat_str or 'No category'}"
                )
            print(
                f"Category correctness: exact={counts['exact']} alt={counts['alt']} unknown={counts['unknown']}"
            )
        else:
            print("❌ No products in final response!")

        # Run additional queries in batch
        extra_queries = [
            "Show me dining table sets",
            "I need furniture for my living room",
            "Looking for lights for my study",
            "bedside lamp for bedroom",
        ]
        for qi, query in enumerate(extra_queries, 2):
            print(f"\n===== CASE {qi}: '{query}' =====")
            print()
            # Step 2: LLM Contextual Search plan + execute
            print("Step 2: Testing LLM Contextual Search directly...")
            t0 = time.time()
            plan = llm_search.search(query, k=10)
            t1 = time.time()
            print(f"Plan: {plan}")
            print(f"Planning time: {int((t1 - t0)*1000)} ms")
            print()

            t2 = time.time()
            exec_result = llm_search.execute_plan(plan, k=10)
            t3 = time.time()
            print(f"Execution result keys: {list(exec_result.keys())}")
            print(f"Exact products: {len(exec_result.get('exact_products', []))}")
            print(
                f"Alternative products: {len(exec_result.get('alternative_products', []))}"
            )
            print(f"Has exact matches: {exec_result.get('has_exact_matches', False)}")
            print(f"Has alternatives: {exec_result.get('has_alternatives', False)}")
            print(
                f"Is showing alternatives: {exec_result.get('is_showing_alternatives', False)}"
            )
            print(f"Execution time: {int((t3 - t2)*1000)} ms")
            print()

            # Step 3: integration search products
            print("Step 3: Testing Conversational Integration _search_products...")
            t4 = time.time()
            product_response = integration._search_products(query)
            t5 = time.time()
            print(
                f"Exact products in response: {len(product_response.get('exact_products', []))}"
            )
            print(
                f"Alternative products in response: {len(product_response.get('alternative_products', []))}"
            )
            print(f"Integration _search_products time: {int((t5 - t4)*1000)} ms")
            print()

            # Step 4: Full conversational flow
            print("Step 4: Testing full conversational flow...")
            t6 = time.time()
            response = integration.process_message(query, f"debug_session_{qi}")
            t7 = time.time()
            print(f"Products in final response: {len(response.get('products', []))}")
            print(f"Message: {response.get('message', 'No message')[:200]}...")
            print(f"Full conversational flow time: {int((t7 - t6)*1000)} ms")
            print()

            # Correctness tags for final products
            products = response.get("products", [])
            if products:
                print("Final products:")
                exact_set = set()
                for c in plan.get("exact_categories") or []:
                    exact_set.add(
                        (
                            str(c.get("main_category", "")).strip().lower(),
                            str(c.get("sub_category", "")).strip().lower(),
                        )
                    )
                alt_set = set()
                for c in plan.get("alternative_categories") or []:
                    alt_set.add(
                        (
                            str(c.get("main_category", "")).strip().lower(),
                            str(c.get("sub_category", "")).strip().lower(),
                        )
                    )

                def parse_cat(cat_str: str):
                    if not cat_str:
                        return ("", "")
                    parts = [p.strip().lower() for p in str(cat_str).split(">")]
                    if len(parts) == 1:
                        return (parts[0], "")
                    return (parts[0], parts[1])

                counts = {"exact": 0, "alt": 0, "unknown": 0}
                for i, product in enumerate(products, 1):
                    cat_str = product.get("category", "")
                    main, sub = parse_cat(cat_str)
                    tag = "unknown"
                    if (main, sub) in exact_set:
                        tag = "exact"
                        counts["exact"] += 1
                    elif (main, sub) in alt_set:
                        tag = "alt"
                        counts["alt"] += 1
                    else:
                        counts["unknown"] += 1
                    print(
                        f"  {i}. [{tag.upper()}] {product.get('name','Unknown')} - ₹{product.get('price','N/A')} - {cat_str or 'No category'}"
                    )
                print(
                    f"Category correctness: exact={counts['exact']} alt={counts['alt']} unknown={counts['unknown']}"
                )
            else:
                print("❌ No products in final response!")

    except Exception as e:
        print(f"❌ Error during debugging: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    debug_conversational_pipeline()
