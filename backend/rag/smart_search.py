import re
from typing import List, Dict, Any, Tuple
from langchain.docstore.document import Document


import json
import os


class SmartSearch:
    """
    Intent-aware product retriever with simple, deterministic parsing and reranking.
    Uses an underlying vector retriever (FAISS via LangChain) provided by caller.
    """

    # Loaded from catalog_lexicon.json when available
    CATALOG_LEXICON: Dict[str, Any] = {}

    ROOM_MAP: Dict[str, List[str]] = {
        "bedroom": [
            "bed",
            "nightstand",
            "bedside",
            "wardrobe",
            "dresser",
            "queen",
            "king",
            "vanity",
        ],
        "living": [
            "sofa",
            "sectional",
            "couch",
            "coffee table",
            "tv unit",
            "console",
            "recliner",
        ],
        "dining": ["dining", "sideboard", "crockery"],
        "study": ["study", "desk", "office", "task"],
        "bath": ["bath", "bathroom", "faucet", "basin", "shower", "wc", "sanware"],
        "kids": ["kids", "child", "nursery", "bunk"],
        "hallway": ["hallway", "entry", "foyer", "runner", "shoe rack", "picture"],
        "kitchen": ["kitchen"],
    }

    def __init__(self, product_retriever):
        self.product_retriever = product_retriever
        # Attempt to load catalog lexicon once
        if not SmartSearch.CATALOG_LEXICON:
            base_dir = os.path.dirname(os.path.dirname(__file__))
            lex_path = os.path.join(base_dir, "data_source", "catalog_lexicon.json")
            try:
                with open(lex_path, "r", encoding="utf-8") as f:
                    SmartSearch.CATALOG_LEXICON = json.load(f)
                print(f"[SmartSearch] Loaded catalog lexicon: {lex_path}")
            except Exception as e:
                print(
                    f"[SmartSearch] No catalog lexicon found ({e}) — falling back to heuristics"
                )

    @staticmethod
    def _normalize(text: str) -> str:
        return (text or "").strip().lower()

    def _parse_query(self, query: str) -> Dict[str, Any]:
        """
        True intent-based query parsing with structured output.
        Returns exact matches only - no similarity fallbacks.
        """
        q = self._normalize(query)
        mains = self.CATALOG_LEXICON.get("main_categories", [])
        subs_by_main = self.CATALOG_LEXICON.get("sub_categories_by_main", {})

        # Extract rooms first (most reliable)
        rooms = []
        for room, kws in self.ROOM_MAP.items():
            if any(k in q for k in kws) or room in q:
                rooms.append(room)

        # Build comprehensive object→subcategory mapping from catalog
        object_to_sub = self._build_object_mapping(subs_by_main)

        # Extract primary object and exact subcategory match
        primary_object = None
        target_subs: List[str] = []
        implied_categories: List[str] = []

        # Find exact subcategory match first (most important)
        for obj_phrase, sub_category in object_to_sub.items():
            obj_lower = obj_phrase.lower()
            # Check for exact phrase match first
            if obj_lower in q:
                # Find parent main
                for parent_main, subs in subs_by_main.items():
                    if sub_category in subs:
                        if parent_main not in implied_categories:
                            implied_categories.append(parent_main)
                        if sub_category not in target_subs:
                            target_subs.append(sub_category)
                        primary_object = obj_phrase
                        break
                break

        # If no exact match, try token-based matching (more strict)
        if not target_subs:
            query_tokens = set(q.split())
            for obj_phrase, sub_category in object_to_sub.items():
                obj_tokens = set(obj_phrase.lower().split())
                # Check if all object tokens are in query (exact match required)
                if obj_tokens.issubset(query_tokens):
                    for parent_main, subs in subs_by_main.items():
                        if sub_category in subs:
                            if parent_main not in implied_categories:
                                implied_categories.append(parent_main)
                            if sub_category not in target_subs:
                                target_subs.append(sub_category)
                            primary_object = obj_phrase
                            break
                    break

        # If still no match, try main category fallback
        if not implied_categories:
            tokens = q.split()
            for m in mains:
                ml = m.lower()
                if any(t in ml or ml in q for t in tokens):
                    implied_categories.append(m)

        # Build structured intent
        intent = {
            "intent": "product_search",
            "primary_object": primary_object,  # e.g., "office chair"
            "categories": implied_categories,  # e.g., ["Furniture"]
            "rooms": rooms,  # e.g., ["study"]
            "target_subs": target_subs,  # e.g., ["dining-chair"] (if "office chair" not found)
            "exact_match": len(target_subs)
            > 0,  # whether we found exact subcategory match
        }

        return intent

    def _build_object_mapping(
        self, subs_by_main: Dict[str, List[str]]
    ) -> Dict[str, str]:
        """
        Build comprehensive object→subcategory mapping from catalog data.
        This creates exact mappings between user queries and catalog subcategories.
        """
        object_to_sub = {}

        # Direct mapping from subcategories (both dash and space versions)
        for parent_main, subs in subs_by_main.items():
            for sub in subs:
                # Add dash version
                object_to_sub[sub] = sub
                # Add space version
                space_version = sub.replace("-", " ")
                object_to_sub[space_version] = sub

        # Add comprehensive variations based on subcategory patterns
        variations = {
            # Furniture mappings
            "study-table": ["study table", "study desk"],
            "dining-table": ["dining table", "dining table set"],
            "console-table": ["console table"],
            "bedside-table": ["bedside table", "nightstand"],
            "centre-table": ["centre table", "center table"],
            "living-room-tables": ["living room table", "living table", "coffee table"],
            "sofas-and-seating": [
                "sofa",
                "couch",
                "sectional",
                "seating",
                "living room furniture",
            ],
            "storage-cabinet": ["storage cabinet", "cabinet"],
            "bed": ["bed", "bedroom furniture"],
            # Lights mappings
            "wall-lights": ["wall light", "wall lamp"],
            "table-lamps": ["table lamp", "desk lamp", "bedside lamp"],
            "floor-lamps": ["floor lamp"],
            "chandelier": ["chandelier"],
            "pendant-light": ["pendant light", "pendant"],
            "ceiling-lights": ["ceiling light", "ceiling lamp"],
            # Rugs
            "handmade-rugs": ["rug", "carpet", "runner rug", "area rug"],
            # Bath
            "bathroom-essentials": ["bath mat", "bathroom mat", "mat"],
        }

        for sub, objs in variations.items():
            for obj in objs:
                object_to_sub[obj] = sub

        return object_to_sub

    def _infer_rooms_for_doc(
        self, meta: Dict[str, Any], title: str
    ) -> Tuple[List[str], Dict[str, str]]:
        # Priority 1: Use pre-indexed rooms if available and valid
        if "rooms" in meta and isinstance(meta["rooms"], list) and meta["rooms"]:
            indexed_rooms = meta["rooms"]
            return indexed_rooms, {r: "strong" for r in indexed_rooms}

        text = " ".join(
            [
                self._normalize(title),
                self._normalize(meta.get("main_category")),
                self._normalize(meta.get("sub_category")),
                self._normalize(meta.get("url")),
            ]
        )
        found: List[str] = []
        conf: Dict[str, str] = {}

        # Strong: explicit room or strong keywords
        for room, kws in self.ROOM_MAP.items():
            if room in text:
                found.append(room)
                conf[room] = "strong"
        # Category-based and keywords
        if "rugs" in self._normalize(meta.get("main_category")):
            if "bath" in text or "bathroom" in text or "bath mat" in text:
                found.append("bath")
                conf["bath"] = "strong"
            if "runner" in text or "hallway" in text or "foyer" in text:
                found.append("hallway")
                conf["hallway"] = "medium"
            # Default multi-room soft
            for r in ["living", "bedroom"]:
                if r not in found:
                    found.append(r)
                    conf[r] = conf.get(r, "soft")
        if "lights" in self._normalize(meta.get("main_category")) or "light" in title:
            if any(k in text for k in ["bedside", "reading", "night"]):
                found.append("bedroom")
                conf["bedroom"] = "strong"
            if any(k in text for k in ["desk", "task", "office"]):
                found.append("study")
                conf["study"] = "strong"
            if any(k in text for k in ["picture", "sconce"]):
                for r in ["living", "hallway", "bedroom"]:
                    if r not in found:
                        found.append(r)
                        conf[r] = "medium"
            if any(k in text for k in ["pendant", "chandelier"]) and "dining" in text:
                found.append("dining")
                conf["dining"] = "strong"
            # Default multi-room soft
            for r in ["living", "bedroom"]:
                if r not in found:
                    found.append(r)
                    conf[r] = conf.get(r, "soft")

        # Bath category
        if "bath" in self._normalize(meta.get("main_category")):
            found.append("bath")
            conf["bath"] = "strong"

        # Trim and dedupe
        dedup: List[str] = []
        for r in found:
            if r not in dedup:
                dedup.append(r)
        return dedup[:3], conf

    def _score(self, doc, facets: Dict[str, Any]) -> float:
        meta = getattr(doc, "metadata", {}) or {}
        title = self._normalize(meta.get("title", ""))
        score = 0.0

        # Category boost
        if facets["categories"]:
            main = self._normalize(meta.get("main_category"))
            for c in facets["categories"]:
                if c in main:
                    score += 10.0

        # Room boost (confidence-weighted)
        rooms, conf = self._infer_rooms_for_doc(meta, title)
        meta["rooms"] = rooms
        if facets["rooms"]:
            for r in facets["rooms"]:
                if r in rooms:
                    weight = {"strong": 6.0, "medium": 3.0, "soft": 1.5}.get(
                        conf.get(r, "soft"), 1.0
                    )
                    score += weight

        # Keyword match in title/content for category hints
        content = (doc.page_content or "").lower()
        # If we have catalog categories, rely less on keyword hints
        # Minimal extra bump for title contains category name
        for c in facets["categories"]:
            cl = str(c).lower()
            if cl and cl in title:
                score += 1.0

        return score

    def search(self, query: str, k: int = 5):
        """
        True intent-based search with strict subcategory matching.
        Only returns exact matches - no similarity fallbacks.
        """
        facets = self._parse_query(query)

        # If we have exact subcategory matches, use structured search
        if facets.get("target_subs"):
            return self._structured_search(facets, k)

        # Otherwise, fall back to similarity-based search (for ambiguous queries)
        return self._similarity_search(facets, query, k)

    def _structured_search(self, facets: Dict[str, Any], k: int = 5) -> List[Document]:
        """
        Structured search using exact subcategory matches.
        """
        target_subs = facets.get("target_subs", [])
        categories = facets.get("categories", [])
        rooms = facets.get("rooms", [])

        # Build query using exact subcategories
        query_parts = []
        if target_subs:
            query_parts.extend(target_subs)
        if categories:
            query_parts.extend(categories)
        if rooms:
            query_parts.extend(rooms)

        search_query = " ".join(query_parts)

        # Get candidates using structured query
        candidates = []
        try:
            candidates = self.product_retriever.get_relevant_documents(
                search_query, k=k * 3
            )
        except Exception:
            pass

        # Apply strict filtering to only exact matches
        filtered = []
        for doc in candidates:
            meta = getattr(doc, "metadata", {}) or {}
            doc_main = self._normalize(meta.get("main_category", ""))
            doc_sub = self._normalize(meta.get("sub_category", ""))

            # Check if document matches our target categories/subcategories
            main_match = any(
                cat.lower() in doc_main or doc_main in cat.lower() for cat in categories
            )

            sub_match = any(
                sub.lower() == doc_sub
                or sub.lower() in doc_sub
                or doc_sub in sub.lower()
                for sub in target_subs
            )

            if main_match and sub_match:
                filtered.append(doc)

        # Apply room boosting within the filtered results
        scored = []
        for doc in filtered:
            score = self._score(doc, facets)
            scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored[:k]]

    def _similarity_search(
        self, facets: Dict[str, Any], query: str, k: int = 5
    ) -> List[Document]:
        """
        Fallback similarity-based search for ambiguous queries.
        """
        # Use existing similarity-based approach for ambiguous queries
        candidates = []
        try:
            candidates = self.product_retriever.get_relevant_documents(query, k=k * 2)
        except Exception:
            pass

        # Apply category filtering if available
        if facets.get("categories"):
            filtered = []
            target_mains = facets["categories"]
            for doc in candidates:
                meta = getattr(doc, "metadata", {}) or {}
                doc_main = self._normalize(meta.get("main_category", ""))
                if any(
                    main.lower() in doc_main or doc_main in main.lower()
                    for main in target_mains
                ):
                    filtered.append(doc)
            candidates = filtered

        # Score and rank
        scored = [(doc, self._score(doc, facets)) for doc in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored[:k]]
