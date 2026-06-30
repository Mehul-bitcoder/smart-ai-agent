#!/usr/bin/env python3
"""
LLM-Based Contextual Search System

This module provides intelligent search using LLM to understand user intent
and map to available products honestly, using only reliable data fields:
- main_category (100% complete)
- sub_category (100% complete)
- title (100% complete)
"""

import json
import os
from typing import List, Dict, Any, Optional
from langchain.docstore.document import Document
from langchain_openai import ChatOpenAI
import random
import re as _re
from difflib import SequenceMatcher


class LLMContextualSearch:
    """
    Intelligent search system that uses LLM to understand user intent
    and provide honest, context-aware responses about available products.
    """

    def __init__(self, product_retriever, openai_api_key: str = None):
        self.product_retriever = product_retriever
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")

        # Initialize LLM
        self.llm = ChatOpenAI(
            model="gpt-4o-mini", temperature=0.1, openai_api_key=self.openai_api_key
        )

        # Available product categories (from analysis)
        self.available_products = {
            "Furniture": {
                "accent-chair": 10,
                "bar-units": 1,
                "bed": 30,
                "bedside-table": 16,
                "bench": 2,
                "bookshelf": 1,
                "centre-table": 10,
                "console-table": 2,
                "dining-chair": 24,
                "dining-table": 17,
                "living-room-tables": 12,
                "recliner": 31,
                "sectional-sofa": 6,
                "side-table": 8,
                "sofas-and-seating": 52,
                "stool": 1,
                "storage-cabinet": 2,
                "study-table": 2,
            },
            "lights": {
                "ceiling-lights": 63,
                "chandelier": 144,
                "floor-lamps": 92,
                "garden-lights": 11,
                "gate-lights": 13,
                "pendant-light": 199,
                "table-lamps": 58,
                "wall-lights": 237,
            },
            "Lights": {"chandelier": 66},
            "Rugs": {"handmade-rugs": 96},
            "Bath": {
                "bathroom-essentials": 108,
                "essentials-and-allied": 1,
                "faucets-and-fittings": 553,
                "kitchen-sinks-and-faucets": 82,
                "sanware-and-flushing-systems": 171,
                "showering-systems": 120,
                "vanities": 24,
            },
            "Furnishing": {"fabrics": 2265},
            "furnishing": {"fabrics": 772},
        }

    # (Removed deterministic intent; pure LLM with guardrails)

    def understand_user_intent(self, query: str) -> Dict[str, Any]:
        """
        Use LLM to understand user intent and map to available products.
        """

        # Create prompt for intent understanding (STRICT)
        prompt = f"""
        Analyze this user query for product search: "{query}"
        
        Available product categories (STRICT LIST — you MUST choose ONLY from these):
        {json.dumps(self.available_products, indent=2)}
        
        STRICT output rules (follow exactly without adding prose):
        - Choose ONLY (main_category, sub_category) pairs that EXIST in the available list above.
        - Never invent new sub_category names; do not return a main_category without a sub_category.
        - If the user asks for a composite that doesn't exist as a single sub_category (e.g., "dining set"),
          decompose into the most relevant existing sub_categories that together satisfy it (e.g.,
          Furniture>dining-table and Furniture>dining-chair). These components should be placed under alternatives unless a true set sub_category exists.
        - For generic main-category queries (e.g., "furniture", "living room furniture"), return 4–6 diverse
          sub_categories under that main (varied and relevant), not just one, and list them in exact_matches (NOT in alternatives).
        - If the user explicitly mentions a main_category name and does NOT specify a sub_category, you MUST put
          only that main_category's sub_categories under exact_matches and keep alternatives empty (unless suggesting a secondary main is clearly helpful).
        - For multi-intent queries (e.g., "study table and office chair"), put the intents we actually have under exact_matches, and put only the missing intents (at most 1–2 closely related subcategories) under alternatives.
        - Use the provided counts in the available list to guide diversity. If an exact sub_category likely yields few products (very low count), include 3–4 alternative sub_categories from the same main_category under alternatives to maintain variety.
        - Provide alternatives ONLY from the available list; do not add reasons or extra fields.

        Examples (strictly follow structure, no prose):
        - Query: "furniture"
          Output:
          {{
            "exact_matches": [
              {{"main_category": "Furniture", "sub_category": "bed"}},
              {{"main_category": "Furniture", "sub_category": "sofas-and-seating"}},
              {{"main_category": "Furniture", "sub_category": "dining-table"}},
              {{"main_category": "Furniture", "sub_category": "accent-chair"}},
              {{"main_category": "Furniture", "sub_category": "recliner"}}
            ],
            "alternatives": []
          }}
        - Query: "dining table set"
          Output:
          {{
            "exact_matches": [],
            "alternatives": [
              {{"main_category": "Furniture", "sub_category": "dining-table"}},
              {{"main_category": "Furniture", "sub_category": "dining-chair"}}
            ]
          }}
        - Query: "console table"
          Output (thin inventory exact, add 3–4 same-main alternatives):
          {{
            "exact_matches": [ {{"main_category": "Furniture", "sub_category": "console-table"}} ],
            "alternatives": [
              {{"main_category": "Furniture", "sub_category": "side-table"}},
              {{"main_category": "Furniture", "sub_category": "living-room-tables"}},
              {{"main_category": "Furniture", "sub_category": "accent-chair"}}
            ]
          }}

        Respond as RAW JSON ONLY (no code fences, no prose). Do not include any fields other than the two arrays.
        Respond ONLY in this JSON format (no extra fields):
        {{
            "exact_matches": [ {{ "main_category": "category_name", "sub_category": "subcategory_name" }} ],
            "alternatives":  [ {{ "main_category": "category_name", "sub_category": "subcategory_name" }} ]
        }}
        """

        try:
            response = self.llm.invoke(prompt)
            raw = (
                response.content
                if isinstance(response.content, str)
                else str(response.content)
            )
            # Strip common code fences like ```json ... ``` or ``` ... ```
            if raw.strip().startswith("```"):
                raw = raw.strip().lstrip("`")
                # Remove optional language tag (e.g., json) up to first newline
                if "\n" in raw:
                    raw = raw.split("\n", 1)[1]
                # Remove trailing fences if present
                raw = raw.rstrip().rstrip("`")
            # Fallback: extract first JSON object if any surrounding text
            if not raw.strip().startswith("{"):
                import re as _re

                m = _re.search(r"\{[\s\S]*\}", raw)
                if m:
                    raw = m.group(0)
            intent_data = json.loads(raw)
            # Normalize to only the required fields
            intent_data = {
                "exact_matches": intent_data.get("exact_matches", []) or [],
                "alternatives": intent_data.get("alternatives", []) or [],
            }
            # Observability: log LLM categories and validate against available list
            try:
                if os.getenv("SMART_SEARCH_OBSERVABILITY", "0") == "1":
                    print(
                        "[LLMContextualSearch] LLM exact_matches:",
                        intent_data["exact_matches"],
                    )
                    print(
                        "[LLMContextualSearch] LLM alternatives:",
                        intent_data["alternatives"],
                    )
                    invalid: list[dict] = []
                    for pair in (
                        intent_data["exact_matches"] + intent_data["alternatives"]
                    ):
                        mc = str(pair.get("main_category", ""))
                        sc = str(pair.get("sub_category", ""))
                        if mc not in self.available_products or sc not in (
                            self.available_products.get(mc) or {}
                        ):
                            invalid.append(pair)
                    if invalid:
                        print(
                            "[LLMContextualSearch] ⚠️ Invalid category pairs from LLM (not in available_products):",
                            invalid,
                        )
            except Exception:
                pass
            # No keyword-based post-processing or deterministic fallbacks; rely on prompt guidance only.
            return intent_data
        except Exception as e:
            print(f"Error understanding intent: {e}")
            return {
                "exact_matches": [],
                "alternatives": [],
            }

    def search_by_category(
        self, main_category: str, sub_category: str, k: int = 5
    ) -> List[Document]:
        """
        Search for products by exact category match using reliable fields only.
        """
        try:

            def _normalize_main(cat: str) -> str:
                if not cat:
                    return ""
                return str(cat).strip().lower()

            def _slugify(text: str) -> str:
                if not text:
                    return ""
                s = str(text).strip().lower()
                # unify common separators and words
                s = s.replace("&", " and ")
                s = s.replace("/", " ")
                s = s.replace("_", " ")
                # collapse whitespace to single hyphens
                s = "-".join([p for p in s.split() if p])
                # remove any character that's not alphanum or hyphen
                import re as _re

                s = _re.sub(r"[^a-z0-9-]", "", s)
                # collapse multiple hyphens
                s = _re.sub(r"-+", "-", s)
                return s

            def _singularize(token: str) -> str:
                # very light plural normalization: tables->table, chairs->chair, rugs->rug, lamps->lamp
                if not token:
                    return token
                if (
                    token.endswith("sses")
                    or token.endswith("shes")
                    or token.endswith("ches")
                ):
                    return token[:-2]
                if token.endswith("ses") and not token.endswith("sses"):
                    return token[:-2]
                if token.endswith("ies"):
                    return token[:-3] + "y"
                if token.endswith("s") and not token.endswith("ss"):
                    return token[:-1]
                return token

            norm_query_main = _normalize_main(main_category)
            norm_query_sub = _slugify(sub_category)

            # Pass 1: Drive retrieval by sub_category token; strict post-filtering by metadata
            search_query = f"{sub_category}"

            # Get a large candidate pool to survive strict filtering
            candidates = self.product_retriever.get_relevant_documents(
                search_query, k=max(2000, k * 200)
            )

            # Filter by exact category match using normalized metadata
            filtered_docs = []
            for doc in candidates:
                meta = getattr(doc, "metadata", {}) or {}
                doc_main = _normalize_main(meta.get("main_category", ""))
                doc_sub = _slugify(meta.get("sub_category", ""))

                # Exact match with plural-safe compare
                if doc_main == norm_query_main and (
                    doc_sub == norm_query_sub
                    or _singularize(doc_sub) == _singularize(norm_query_sub)
                ):
                    filtered_docs.append(doc)

            if filtered_docs:
                return filtered_docs[:k]

            # Pass 2: If no strict matches, expand query with main category hint
            expanded_query = f"{main_category} {sub_category}"
            candidates2 = self.product_retriever.get_relevant_documents(
                expanded_query, k=max(5000, k * 300)
            )
            filtered_docs2 = []
            for doc in candidates2:
                meta = getattr(doc, "metadata", {}) or {}
                doc_main = _normalize_main(meta.get("main_category", ""))
                doc_sub = _slugify(meta.get("sub_category", ""))
                if doc_main == norm_query_main and (
                    doc_sub == norm_query_sub
                    or _singularize(doc_sub) == _singularize(norm_query_sub)
                ):
                    filtered_docs2.append(doc)

            if filtered_docs2:
                return filtered_docs2[:k]

            # Pass 3: dash/space variant safety for subcategory tokenization
            spaced_variant = str(sub_category or "").replace("-", " ").strip()
            if spaced_variant and spaced_variant != sub_category:
                candidates3 = self.product_retriever.get_relevant_documents(
                    f"{main_category} {spaced_variant}", k=max(5000, k * 300)
                )
                filtered_docs3 = []
                for doc in candidates3:
                    meta = getattr(doc, "metadata", {}) or {}
                    doc_main = _normalize_main(meta.get("main_category", ""))
                    doc_sub = _slugify(meta.get("sub_category", ""))
                    if doc_main == norm_query_main and (
                        doc_sub == norm_query_sub
                        or _singularize(doc_sub) == _singularize(norm_query_sub)
                    ):
                        filtered_docs3.append(doc)

                if filtered_docs3:
                    return filtered_docs3[:k]

            # No strict matches even after expansion: return empty to allow caller to try alternatives
            return []

        except Exception as e:
            print(f"Error searching by category: {e}")
            return []

    def search(self, query: str, k: int = 5) -> Dict[str, Any]:
        """
        Category-planning only: DO NOT fetch products here.
        Returns a unified search plan. Product fetching will be done upstream.
        """
        print(f"[LLMContextualSearch] Processing query: '{query}'")

        # Step 0: Heuristic route selection for title vs category planning
        route_plan = self._decide_route(query)

        # Always compute LLM intent for observability and downstream use
        intent = self.understand_user_intent(query)

        exact_categories = [
            {
                "main_category": e.get("main_category"),
                "sub_category": e.get("sub_category"),
            }
            for e in intent.get("exact_matches", [])
            if e.get("main_category") and e.get("sub_category")
        ]

        alternative_categories = [
            {
                "main_category": a.get("main_category"),
                "sub_category": a.get("sub_category"),
            }
            for a in intent.get("alternatives", [])
            if a.get("main_category") and a.get("sub_category")
        ]

        has_exact = len(exact_categories) > 0
        has_alternatives = len(alternative_categories) > 0

        # If route is title_*, still include LLM categories in the plan for logging/backup
        if route_plan["route"].startswith("title_"):
            return {
                "route": route_plan["route"],
                "route_reason": route_plan["reason"],
                "title_query": route_plan["title_query"],
                "title_confidence_threshold": route_plan["confidence_threshold"],
                "title_max_results": route_plan["max_results"],
                "query": query,
                "exact_categories": exact_categories,
                "alternative_categories": alternative_categories,
                "has_exact_matches": has_exact,
                "has_alternatives": has_alternatives,
                "is_showing_alternatives": (not has_exact) and has_alternatives,
            }

        return {
            "route": "category_plan",
            "exact_categories": exact_categories,
            "alternative_categories": alternative_categories,
            "has_exact_matches": has_exact,
            "has_alternatives": has_alternatives,
            "is_showing_alternatives": (not has_exact) and has_alternatives,
            "query": query,
        }

    def _decide_route(self, query: str) -> Dict[str, Any]:
        """
        Decide whether to pursue title-based lookup or category planning.
        Returns a small plan dict with route and parameters for the next stage.
        """
        q = (query or "").strip()
        ql = q.lower()

        # Generic tokens → category planning directly
        generic_tokens = {
            "furniture",
            "lights",
            "light",
            "lamp",
            "rugs",
            "rug",
            "bath",
            "sofa",
            "chairs",
            "tables",
        }
        word_count = len([w for w in ql.split() if w])
        if word_count <= 2 and any(tok in ql for tok in generic_tokens):
            return {
                "route": "category_plan",
                "reason": "Generic short query; plan categories via LLM",
                "title_query": None,
                "confidence_threshold": None,
                "max_results": None,
            }

        # Quoted phrase or model-like tokens → try exact title first
        has_quotes = ('"' in q) or ("'" in q)
        has_numbers = any(ch.isdigit() for ch in q)
        has_dash = "-" in q

        if (
            has_quotes
            or (has_numbers and word_count >= 2)
            or (has_dash and word_count >= 2)
        ):
            return {
                "route": "title_exact",
                "reason": "Quoted/model-like query signals exact title",
                "title_query": q,
                "confidence_threshold": 1.0,
                "max_results": 3,
            }

        # Longer, specific phrasing → fuzzy title match
        if word_count >= 4:
            return {
                "route": "title_fuzzy",
                "reason": "Specific multi-word query; try high-threshold fuzzy title",
                "title_query": q,
                "confidence_threshold": 0.88,
                "max_results": 3,
            }

        # Default to vector-assisted title recall
        return {
            "route": "title_vector",
            "reason": "Fallback to vector-assisted title recall before category planning",
            "title_query": q,
            "confidence_threshold": 0.8,
            "max_results": 5,
        }

    # ---------------------- EXECUTOR (fetches products) ----------------------
    def execute_plan(self, plan: Dict[str, Any], k: int = 10) -> Dict[str, Any]:
        """
        Execute the unified plan to fetch products. Honors strict filters and thresholds.

        Returns a result dict with:
          - products: List[Document]
          - used_route: str
          - diagnostics: dict
          - has_exact_matches / is_showing_alternatives
          - categories_returned: { exact, alternatives }
        """
        used_route = plan.get("route") or "category_plan"
        diagnostics: Dict[str, Any] = {"route_reason": plan.get("route_reason")}

        if used_route.startswith("title_"):
            if not self.product_retriever:
                return {
                    "exact_products": [],
                    "alternative_products": [],
                    "used_route": used_route,
                    "diagnostics": {"error": "product_retriever not configured"},
                    "has_exact_matches": False,
                    "is_showing_alternatives": False,
                    "categories_returned": {"exact": [], "alternatives": []},
                }

            title_query = plan.get("title_query") or plan.get("query") or ""
            conf = float(plan.get("confidence_threshold") or 0.9)
            max_results = int(plan.get("title_max_results") or min(k, 5))

            candidates = self.product_retriever.get_relevant_documents(
                title_query, k=max(500, k * 50)
            )

            def _normalize_title(text: str) -> str:
                s = (text or "").strip().casefold()
                s = _re.sub(r"[^a-z0-9\s]", " ", s)
                s = " ".join(s.split())
                return s

            qn = _normalize_title(title_query)

            scored: List[tuple[Document, float]] = []
            for doc in candidates:
                meta = getattr(doc, "metadata", {}) or {}
                title = meta.get("title", "")
                tn = _normalize_title(title)
                # Title similarity via difflib
                sim = SequenceMatcher(None, qn, tn).ratio()
                scored.append((doc, sim))

            scored.sort(key=lambda x: x[1], reverse=True)

            accepted: List[Document] = [d for d, s in scored if s >= conf][:max_results]
            diagnostics["title_similarity_top"] = [
                {
                    "title": getattr(d, "metadata", {}).get("title", ""),
                    "score": round(s, 3),
                }
                for d, s in scored[:5]
            ]

            if accepted:
                return {
                    "exact_products": accepted,
                    "alternative_products": [],
                    "used_route": used_route,
                    "diagnostics": diagnostics,
                    "has_exact_matches": True,
                    "is_showing_alternatives": False,
                    "categories_returned": {"exact": [], "alternatives": []},
                }

            # Fallback: category plan if title route yields nothing
            intent = self.understand_user_intent(plan.get("query") or title_query)
            cat_plan = {
                "route": "category_plan",
                "exact_categories": [
                    {
                        "main_category": e.get("main_category"),
                        "sub_category": e.get("sub_category"),
                    }
                    for e in (intent.get("exact_matches") or [])
                    if e.get("main_category") and e.get("sub_category")
                ],
                "alternative_categories": [
                    {
                        "main_category": a.get("main_category"),
                        "sub_category": a.get("sub_category"),
                    }
                    for a in (intent.get("alternatives") or [])
                    if a.get("main_category") and a.get("sub_category")
                ],
            }
            return self.execute_plan(cat_plan, k=k)

        # Category plan route
        exact_cats = plan.get("exact_categories", []) or []
        alt_cats = plan.get("alternative_categories", []) or []
        ql = (plan.get("query") or "").strip().lower()

        # Heuristic augmentation: add subcategories explicitly mentioned in the query
        # e.g., "study table and office chair" -> add study-table if available; office-chair missing
        def _tokens(seq: str) -> List[str]:
            return [t for t in _re.sub(r"[^a-z0-9\s]", " ", seq).split() if t]

        words = _tokens(ql)
        bigrams = [" ".join(words[i : i + 2]) for i in range(max(0, len(words) - 1))]
        trigrams = [" ".join(words[i : i + 3]) for i in range(max(0, len(words) - 2))]
        phrases = set(bigrams + trigrams)

        mentioned_subs: List[Dict[str, str]] = []
        for main, subs_map in (self.available_products or {}).items():
            for sub in subs_map.keys():
                phrase = sub.replace("-", " ")
                if phrase in phrases or phrase in ql:
                    mentioned_subs.append({"main_category": main, "sub_category": sub})

        # Merge mentioned subs into exact categories (avoid duplicates)
        def _cat_key(c: Dict[str, str]) -> str:
            return f"{c.get('main_category','')}>{c.get('sub_category','')}"

        existing_keys = {_cat_key(c) for c in exact_cats}
        for c in mentioned_subs:
            if _cat_key(c) not in existing_keys:
                exact_cats.append(c)
                existing_keys.add(_cat_key(c))

        # No special-casing here; rely on LLM guidance for composites like "dining set".

        # If no exact categories but alternatives present
        if not exact_cats and alt_cats:
            mains = {c.get("main_category") for c in alt_cats if c.get("main_category")}
            target_fill = max(10, k)
            # Case A: All alternatives from a single main → promote to exact by expanding top subcategories
            if len(mains) == 1:
                main_only = next(iter(mains))
                # Promote ONLY if the query explicitly mentions the generic main token (e.g., "furniture", "lights")
                ql = (plan.get("query") or "").strip().lower()
                # Build generic main tokens dynamically from available_products
                generic_main_tokens = {
                    str(m).lower() for m in (self.available_products or {}).keys()
                }
                # Add simple singular variants (e.g., lights -> light, rugs -> rug)
                generic_main_tokens = generic_main_tokens.union(
                    {m[:-1] for m in list(generic_main_tokens) if m.endswith("s")}
                )
                should_promote = (main_only or "").lower() in ql and any(
                    tok in ql for tok in generic_main_tokens
                )
                if should_promote:
                    subs = list(
                        (self.available_products.get(main_only, {}) or {}).keys()
                    )
                    subs_sorted = sorted(
                        subs,
                        key=lambda s: (
                            self.available_products.get(main_only, {}) or {}
                        ).get(s, 0),
                        reverse=True,
                    )
                    expanded_exact = [
                        {"main_category": main_only, "sub_category": sub}
                        for sub in subs_sorted
                    ]
                    fetched_exact: List[Document] = []
                    used_categories: Dict[str, int] = {}
                    for cat in expanded_exact:
                        if len(fetched_exact) >= target_fill:
                            break
                        docs = self.search_by_category(
                            cat["main_category"], cat["sub_category"], k=target_fill * 3
                        )
                        added = 0
                        for d in docs:
                            if len(fetched_exact) >= target_fill:
                                break
                            m = getattr(d, "metadata", {}) or {}
                            uid = m.get("url") or m.get("title")
                            if not uid:
                                continue
                            if uid in {
                                (getattr(x, "metadata", {}) or {}).get("url")
                                or (getattr(x, "metadata", {}) or {}).get("title")
                                for x in fetched_exact
                            }:
                                continue
                            fetched_exact.append(d)
                            added += 1
                        key = f"{cat['main_category']}>{cat['sub_category']}"
                        used_categories[key] = used_categories.get(key, 0) + added
                    return {
                        "exact_products": fetched_exact,
                        "alternative_products": [],
                        "used_route": "category_plan",
                        "diagnostics": {
                            **diagnostics,
                            "allocation_exact": used_categories,
                            "expanded_from_main_only": main_only,
                        },
                        "has_exact_matches": len(fetched_exact) > 0,
                        "is_showing_alternatives": False,
                        "categories_returned": {
                            "exact": expanded_exact,
                            "alternatives": alt_cats,
                        },
                    }
            # Case B: Mixed mains → fetch from alternatives (still reported separately)
            alternative_products: List[Document] = []
            used_alts: Dict[str, int] = {}
            for cat in alt_cats:
                if len(alternative_products) >= target_fill:
                    break
                docs = self.search_by_category(
                    cat.get("main_category"), cat.get("sub_category"), k=target_fill * 3
                )
                added = 0
                for d in docs:
                    if len(alternative_products) >= target_fill:
                        break
                    m = getattr(d, "metadata", {}) or {}
                    uid = m.get("url") or m.get("title")
                    if not uid:
                        continue
                    if uid in {
                        (getattr(x, "metadata", {}) or {}).get("url")
                        or (getattr(x, "metadata", {}) or {}).get("title")
                        for x in alternative_products
                    }:
                        continue
                    alternative_products.append(d)
                    added += 1
                key = f"{cat.get('main_category')}>{cat.get('sub_category')}"
                used_alts[key] = used_alts.get(key, 0) + added
            return {
                "exact_products": [],
                "alternative_products": alternative_products,
                "used_route": "category_plan",
                "diagnostics": {**diagnostics, "allocation_alternatives": used_alts},
                "has_exact_matches": False,
                "is_showing_alternatives": True,
                "categories_returned": {"exact": [], "alternatives": alt_cats},
            }

        # If any category entry has only main_category and no sub_category, expand to random subcategories available
        expanded_exact: List[Dict[str, str]] = []
        for cat in exact_cats:
            main_cat = cat.get("main_category")
            sub_cat = cat.get("sub_category")
            if main_cat and sub_cat:
                expanded_exact.append(cat)
            elif main_cat and not sub_cat:
                subs = list((self.available_products.get(main_cat, {}) or {}).keys())
                random.shuffle(subs)
                for sub in subs[:5]:
                    expanded_exact.append(
                        {"main_category": main_cat, "sub_category": sub}
                    )

        exact_cats = expanded_exact if expanded_exact else exact_cats

        # Allocation strategy: aim for at least 10 exact products with per-category diversity
        target_exact = max(10, k)

        fetched_exact: List[Document] = []
        used_exact: Dict[str, int] = {}

        # Fetch pools per exact category
        cat_pools: List[Dict[str, Any]] = []
        for cat in exact_cats:
            main_cat = cat.get("main_category")
            sub_cat = cat.get("sub_category")
            if not (main_cat and sub_cat):
                continue
            pool = self.search_by_category(main_cat, sub_cat, k=target_exact * 3)
            cat_pools.append(
                {
                    "key": f"{main_cat}>{sub_cat}",
                    "main": main_cat,
                    "sub": sub_cat,
                    "pool": pool,
                    "idx": 0,
                }
            )

        # Round-robin merge to ensure diversity across categories
        while len(fetched_exact) < target_exact and any(
            p["idx"] < len(p["pool"]) for p in cat_pools
        ):
            for p in cat_pools:
                if len(fetched_exact) >= target_exact:
                    break
                while p["idx"] < len(p["pool"]):
                    d = p["pool"][p["idx"]]
                    p["idx"] += 1
                    m = getattr(d, "metadata", {}) or {}
                    uid = m.get("url") or m.get("title")
                    if not uid:
                        continue
                    if uid in {
                        (getattr(x, "metadata", {}) or {}).get("url")
                        or (getattr(x, "metadata", {}) or {}).get("title")
                        for x in fetched_exact
                    }:
                        continue
                    fetched_exact.append(d)
                    used_exact[p["key"]] = used_exact.get(p["key"], 0) + 1
                    break

        exact_products = fetched_exact[:target_exact]

        alternative_products: List[Document] = []
        used_alts: Dict[str, int] = {}
        if len(exact_products) < target_exact and alt_cats:
            # supplement from alternatives using round-robin across alt categories
            need = target_exact - len(exact_products)
            alt_pools: List[Dict[str, Any]] = []
            for cat in alt_cats:
                main_cat = cat.get("main_category")
                sub_cat = cat.get("sub_category")
                if not (main_cat and sub_cat):
                    continue
                pool = self.search_by_category(main_cat, sub_cat, k=max(need * 3, 30))
                alt_pools.append(
                    {
                        "key": f"{main_cat}>{sub_cat}",
                        "pool": pool,
                        "idx": 0,
                    }
                )
            while len(alternative_products) < need and any(
                p["idx"] < len(p["pool"]) for p in alt_pools
            ):
                for p in alt_pools:
                    if len(alternative_products) >= need:
                        break
                    while p["idx"] < len(p["pool"]):
                        d = p["pool"][p["idx"]]
                        p["idx"] += 1
                        m = getattr(d, "metadata", {}) or {}
                        uid = m.get("url") or m.get("title")
                        if not uid:
                            continue
                        # skip any duplicates with exact or already chosen alts
                        if uid in {
                            (getattr(x, "metadata", {}) or {}).get("url")
                            or (getattr(x, "metadata", {}) or {}).get("title")
                            for x in exact_products
                        } or uid in {
                            (getattr(x, "metadata", {}) or {}).get("url")
                            or (getattr(x, "metadata", {}) or {}).get("title")
                            for x in alternative_products
                        }:
                            continue
                        alternative_products.append(d)
                        used_alts[p["key"]] = used_alts.get(p["key"], 0) + 1
                        break

        # Identify requested-but-missing phrases (simple heuristic over bigrams containing product nouns)
        PRODUCT_HINTS = {"chair", "table", "bed", "lamp", "chandelier", "rug", "sofa"}
        requested_missing: List[str] = []
        for bg in bigrams:
            parts = bg.split()
            if len(parts) == 2 and (
                parts[1] in PRODUCT_HINTS or parts[0] in PRODUCT_HINTS
            ):
                hyph = bg.replace(" ", "-")
                present = any(
                    hyph == sub
                    for subs in self.available_products.values()
                    for sub in subs.keys()
                )
                if not present:
                    requested_missing.append(bg)

        return {
            "exact_products": exact_products,
            "alternative_products": alternative_products,
            "used_route": "category_plan",
            "diagnostics": {
                **diagnostics,
                "allocation_exact": used_exact,
                "allocation_alternatives": used_alts,
                "requested_missing": requested_missing,
            },
            "has_exact_matches": len(exact_products) > 0,
            "is_showing_alternatives": len(exact_products) == 0
            and len(alternative_products) > 0,
            "categories_returned": {"exact": exact_cats, "alternatives": alt_cats},
        }


def test_llm_search():
    """Test the LLM contextual search with sample queries"""
    # This would be called from the main search system
    pass


if __name__ == "__main__":
    test_llm_search()
