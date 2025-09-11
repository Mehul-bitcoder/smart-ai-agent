import pandas as pd

# from langchain.embeddings import OpenAIEmbeddings
from langchain_openai import OpenAIEmbeddings

# from langchain.vectorstores import FAISS
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.docstore.document import Document
import os
from glob import glob
from pydantic import SecretStr
import json
import sys
from pathlib import Path

# Ensure we can import env loader and other backend modules when executed in tests
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

try:
    from env_loader import load_environment_vars
except Exception:
    # Fallback no-op if not available
    def load_environment_vars():
        return []


class ExcelRetriever:
    def __init__(self, data_dir: str, openai_api_key: str | None):
        self.data_dir = data_dir

        # Force-load env so OPENAI_API_KEY is available when not explicitly passed
        if not openai_api_key:
            try:
                load_environment_vars()
            except Exception:
                pass
            openai_api_key = os.getenv("OPENAI_API_KEY")

        self.openai_api_key = openai_api_key
        self.index_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data_source", "faiss_index"
        )
        self.index_path = os.path.join(self.index_dir, "index.faiss")
        self.store_path = os.path.join(self.index_dir, "index.pkl")
        self.category_summary_path = os.path.join(
            self.index_dir, "category_summary.json"
        )
        # Separate products index
        self.products_index_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data_source", "faiss_products"
        )

        print("Looking for FAISS index at:", self.index_path)
        self.retriever = self._load_retriever()
        self.categories = self._load_categories()
        self.product_type_mappings = self._load_product_type_mappings()

        # Optional BM25 (in-memory) built from FAISS docs, used for hybrid RRF
        try:
            from .bm25_retriever import InMemoryBM25Retriever  # type: ignore
        except Exception:
            InMemoryBM25Retriever = None  # type: ignore

        self._bm25 = None
        if InMemoryBM25Retriever is not None:
            # Build a lightweight corpus from a sample of documents
            try:
                sample_docs = self.retriever.get_relevant_documents("*", k=1000)
            except Exception:
                sample_docs = []
            corpus_texts = []
            for d in sample_docs:
                text = getattr(d, "page_content", None)
                if isinstance(text, str) and len(text) > 0:
                    corpus_texts.append(text)

            try:
                self._bm25 = InMemoryBM25Retriever(corpus_texts)
                if not self._bm25.is_ready():
                    self._bm25 = None
            except Exception:
                self._bm25 = None

        # Config flags and optional advanced components
        try:
            from config import (
                HYBRID_RETRIEVAL_ENABLED,
                ATTRIBUTE_FILTER_ENABLED,
                CONTRADICTION_THRESHOLD,
                CONTRADICTION_STAGE,
                RRF_CONSTANT,
                BM25_TOP_K,
                DENSE_TOP_K,
                RRF_KEEP_K,
                FINAL_TOP_K,
                ROUTER_ENABLED,
                ROUTER_SPEC_HARD_PROPERTIES,
                ROUTER_NUMERIC_IS_SPEC,
                ROUTER_LLM_FALLBACK_ENABLED,
                MUST_HAVE_FILTER_ENABLED,
                MUST_HAVE_REGEX_JSON,
                WEIGHTED_FUSION_ENABLED,
                SPEC_BM25_WEIGHT,
                SPEC_DENSE_WEIGHT,
                STYLE_BM25_WEIGHT,
                STYLE_DENSE_WEIGHT,
                RERANKER_ENABLED,
                RERANKER_MODEL,
                RERANKER_INPUT_K,
                BACKOFF_ENABLED,
                BACKOFF_MIN_CANDIDATES,
                BACKOFF_EXPAND_KEEP_K,
                BACKOFF_EXPAND_BM25_K,
                BACKOFF_EXPAND_DENSE_K,
                BACKOFF_RELAX_REGEX_JSON,
            )
        except Exception:
            HYBRID_RETRIEVAL_ENABLED = True  # type: ignore
            ATTRIBUTE_FILTER_ENABLED = True  # type: ignore
            CONTRADICTION_THRESHOLD = 0.3  # type: ignore
            CONTRADICTION_STAGE = "post"  # type: ignore
            RRF_CONSTANT = 60.0  # type: ignore
            BM25_TOP_K = 100  # type: ignore
            DENSE_TOP_K = 100  # type: ignore
            RRF_KEEP_K = 60  # type: ignore
            FINAL_TOP_K = 8  # type: ignore
            ROUTER_ENABLED = True  # type: ignore
            ROUTER_SPEC_HARD_PROPERTIES = [
                "machine-washable",
                "machine washable",
                "blackout",
                "cable management",
                "rust-proof",
                "rust proof",
                "storage",
                "dimension",
                "size",
                "weather-resistant",
                "compact",
                "non-slip",
            ]  # type: ignore
            ROUTER_NUMERIC_IS_SPEC = True  # type: ignore
            ROUTER_LLM_FALLBACK_ENABLED = True  # type: ignore
            MUST_HAVE_FILTER_ENABLED = True  # type: ignore
            MUST_HAVE_REGEX_JSON = ""  # type: ignore
            WEIGHTED_FUSION_ENABLED = True  # type: ignore
            SPEC_BM25_WEIGHT = 0.6  # type: ignore
            SPEC_DENSE_WEIGHT = 0.4  # type: ignore
            STYLE_BM25_WEIGHT = 0.4  # type: ignore
            STYLE_DENSE_WEIGHT = 0.6  # type: ignore
            RERANKER_ENABLED = True  # type: ignore
            RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # type: ignore
            RERANKER_INPUT_K = 40  # type: ignore
            BACKOFF_ENABLED = True  # type: ignore
            BACKOFF_MIN_CANDIDATES = 10  # type: ignore
            BACKOFF_EXPAND_KEEP_K = 40  # type: ignore
            BACKOFF_EXPAND_BM25_K = 100  # type: ignore
            BACKOFF_EXPAND_DENSE_K = 100  # type: ignore
            BACKOFF_RELAX_REGEX_JSON = ""  # type: ignore

        self._cfg_hybrid_enabled = HYBRID_RETRIEVAL_ENABLED
        self._cfg_attr_filter_enabled = ATTRIBUTE_FILTER_ENABLED
        self._cfg_contradiction_thresh = CONTRADICTION_THRESHOLD
        self._cfg_contradiction_stage = CONTRADICTION_STAGE
        self._cfg_rrf_constant = RRF_CONSTANT
        self._cfg_bm25_top_k = BM25_TOP_K
        self._cfg_dense_top_k = DENSE_TOP_K
        self._cfg_rrf_keep_k = RRF_KEEP_K
        self._cfg_final_top_k = FINAL_TOP_K
        self._cfg_router_enabled = ROUTER_ENABLED
        self._cfg_router_hard_props = [
            p.strip().lower() for p in ROUTER_SPEC_HARD_PROPERTIES
        ]
        self._cfg_router_numeric_is_spec = ROUTER_NUMERIC_IS_SPEC
        self._cfg_router_llm_fallback = ROUTER_LLM_FALLBACK_ENABLED
        self._cfg_must_have_enabled = MUST_HAVE_FILTER_ENABLED
        self._cfg_must_have_regex_json = MUST_HAVE_REGEX_JSON
        self._compiled_must_haves = self._compile_must_have_patterns(
            MUST_HAVE_REGEX_JSON
        )
        self._cfg_weighted_fusion = WEIGHTED_FUSION_ENABLED
        self._cfg_spec_bm25_w = SPEC_BM25_WEIGHT
        self._cfg_spec_dense_w = SPEC_DENSE_WEIGHT
        self._cfg_style_bm25_w = STYLE_BM25_WEIGHT
        self._cfg_style_dense_w = STYLE_DENSE_WEIGHT
        self._cfg_reranker_enabled = RERANKER_ENABLED
        self._cfg_reranker_model = RERANKER_MODEL
        self._cfg_reranker_input_k = RERANKER_INPUT_K
        self._cfg_backoff_enabled = BACKOFF_ENABLED
        self._cfg_backoff_min_candidates = BACKOFF_MIN_CANDIDATES
        self._cfg_backoff_expand_keep_k = BACKOFF_EXPAND_KEEP_K
        self._cfg_backoff_expand_bm25_k = BACKOFF_EXPAND_BM25_K
        self._cfg_backoff_expand_dense_k = BACKOFF_EXPAND_DENSE_K
        self._compiled_backoff_facets = self._compile_must_have_patterns(
            BACKOFF_RELAX_REGEX_JSON
        )

        self._llm_attr_extractor = None
        self._schema_contradiction = None

    def _load_retriever(self):
        if not self.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY not set. Provide it or ensure .env is loaded via load_environment_vars()."
            )

        # Prefer enhanced embeddings with caching and retries
        try:
            from rag.enhanced_openai_embeddings import EnhancedOpenAIEmbeddings

            enhanced = EnhancedOpenAIEmbeddings(
                model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
                cache_dir=os.path.join(self.index_dir, "embedding_cache"),
            )
            # LangChain FAISS currently expects an Embeddings instance, not a custom wrapper
            embeddings = enhanced.embeddings
        except Exception as e:
            print(f"Enhanced embeddings failed: {e}, using standard embeddings")
            # Fallback to standard embeddings (env-based auth)
            embeddings = OpenAIEmbeddings(
                model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
            )

        if os.path.exists(self.index_path) and os.path.exists(self.store_path):
            print("Loading FAISS index (blogs) from disk...")
            blogs_vs = FAISS.load_local(
                self.index_dir, embeddings, allow_dangerous_deserialization=True
            )
            self.blog_retriever = blogs_vs.as_retriever()

            # Try to load products store if present
            try:
                products_faiss = os.path.join(self.products_index_dir, "index.faiss")
                products_pkl = os.path.join(self.products_index_dir, "index.pkl")
                if os.path.exists(products_faiss) and os.path.exists(products_pkl):
                    print("Loading FAISS index (products) from disk...")
                    products_vs = FAISS.load_local(
                        self.products_index_dir,
                        embeddings,
                        allow_dangerous_deserialization=True,
                    )
                    self.product_retriever = products_vs.as_retriever()
                else:
                    print(
                        "Products FAISS not found, product search will fallback to blogs index"
                    )
                    self.product_retriever = self.blog_retriever
            except Exception as e:
                print(
                    f"Products index load failed: {e}; falling back to blogs retriever"
                )
                self.product_retriever = self.blog_retriever

            # Backward-compat: keep single retriever for legacy calls
            return self.blog_retriever
        else:
            raise FileNotFoundError(
                f"FAISS index not found in {self.index_dir}. Please run 'python backend/build_index.py' to build the index before starting the server."
            )

    def _load_categories(self):
        """Load category information directly from the saved summary."""
        if os.path.exists(self.category_summary_path):
            try:
                with open(self.category_summary_path, "r") as f:
                    category_summary = json.load(f)
                categories = list(category_summary.keys())
                print(f"Loaded categories: {categories}")
                return categories
            except Exception as e:
                print(f"Error loading category summary: {e}")
                return []
        else:
            print("Category summary not found, will extract from documents")
            return []

    def get_categories(self):
        """Get all available categories directly."""
        if self.categories:
            return self.categories

        # Fallback: extract from documents if summary not available
        try:
            sample_docs = self.retriever.get_relevant_documents("product", k=500)
            categories = set()
            for doc in sample_docs:
                if hasattr(doc, "metadata") and doc.metadata:
                    if "category" in doc.metadata and doc.metadata["category"]:
                        category = str(doc.metadata["category"]).strip()
                        if category:
                            categories.add(category)
            return sorted(list(categories))
        except Exception as e:
            print(f"Error extracting categories: {e}")
            return []

    def _load_product_type_mappings(self):
        """Load dynamic product type mappings from JSON file."""
        mappings_file = os.path.join(self.index_dir, "product_type_mappings.json")
        if os.path.exists(mappings_file):
            try:
                with open(mappings_file, "r") as f:
                    mappings = json.load(f)
                print(f"Loaded {len(mappings)} dynamic product type mappings")
                return mappings
            except Exception as e:
                print(f"Error loading product type mappings: {e}")
                return {}
        else:
            print("Product type mappings not found, using empty mappings")
            return {}

    def get_product_type_mappings(self):
        """Get the loaded product type mappings."""
        return self.product_type_mappings

    def get_product_data(self, category: str, limit: int = 10):
        """
        Get sample product data for a specific category for slot relevance analysis.

        Args:
            category: The category to get products for
            limit: Maximum number of products to return

        Returns:
            List of product documents/metadata
        """
        try:
            # Search for products in the specified category
            query = f"category: {category}"
            docs = self.retriever.get_relevant_documents(query, k=limit)

            # Extract product information from documents
            products = []
            for doc in docs:
                if hasattr(doc, "metadata") and doc.metadata:
                    product_info = {
                        "title": doc.metadata.get("title", ""),
                        "description": doc.page_content,
                        "category": doc.metadata.get("category", ""),
                        "sub_category": doc.metadata.get("sub_category", ""),
                        "brand": doc.metadata.get("brand_name", ""),
                        "material": doc.metadata.get("primary_material", ""),
                        "color": doc.metadata.get("colour", ""),
                        "size": doc.metadata.get("size", ""),
                        "style": doc.metadata.get("style", ""),
                        "room_type": doc.metadata.get("end_use", ""),
                        "price": doc.metadata.get("price", ""),
                        "full_text": f"{doc.page_content} {doc.metadata.get('title', '')} {doc.metadata.get('brand_name', '')} {doc.metadata.get('primary_material', '')}",
                    }
                    products.append(product_info)

            return products

        except Exception as e:
            print(f"Error getting product data for category {category}: {e}")
            return []

    def retrieve(self, query: str, k: int = 3):
        return self.blog_retriever.get_relevant_documents(query, k=k)

    def hybrid_rrf(
        self,
        query: str,
        k_bm25: int | None = None,
        k_dense: int | None = None,
        keep_k: int | None = None,
        final_k: int | None = None,
    ):
        """Hybrid retrieval: Dense FAISS + optional BM25 with RRF fusion.

        Returns top final_k LangChain Document objects using fused ranking.
        """
        k_bm25 = k_bm25 or self._cfg_bm25_top_k
        k_dense = k_dense or self._cfg_dense_top_k
        keep_k = keep_k or self._cfg_rrf_keep_k
        final_k = final_k or self._cfg_final_top_k
        # Dense results
        dense_docs = []
        try:
            dense_docs = self.blog_retriever.get_relevant_documents(query, k=k_dense)
        except Exception:
            dense_docs = []

        # Prepare id mapping for dense
        def _doc_id(doc: Document, idx: int) -> str:
            meta = getattr(doc, "metadata", {}) or {}
            uid = meta.get("source") or meta.get("id") or meta.get("title")
            return f"dense::{uid or idx}"

        dense_ranked = [
            (_doc_id(d, i), 1.0 - (i / max(1, len(dense_docs))))
            for i, d in enumerate(dense_docs)
        ]

        # BM25 results (indices into our sampled corpus are not 1:1 with FAISS docs).
        # For pragmatic fusion, we reuse dense docs and score them with BM25 by content overlap.
        bm25_ranked = []
        if self._bm25 is not None:
            # Score each dense doc by BM25 against the query content tokens
            # We approximate by using bm25 over its own corpus and mapping by text match where possible.
            # If not available, we skip.
            try:
                # Use bm25 to rank its corpus and take top texts, then match to dense docs by substring overlap
                top_indices = self._bm25.top_n_indices(query, k=k_bm25)
                top_texts = set()
                # Access protected member only within our class scope is fine
                for idx in top_indices:
                    try:
                        top_texts.add(self._bm25._corpus_texts[idx])  # type: ignore[attr-defined]
                    except Exception:
                        continue

                for i, d in enumerate(dense_docs):
                    content = getattr(d, "page_content", "")
                    hit = any(t and t[:128] in content for t in top_texts)
                    if hit:
                        bm25_ranked.append((_doc_id(d, i), 1.0))
            except Exception:
                bm25_ranked = []

        # Weighted fusion (optional)
        weighted_ids = []
        if self._cfg_weighted_fusion and dense_docs:
            # Normalize scores for both lists to [0,1] and weight
            def _normalize(pairs):
                if not pairs:
                    return {}
                scores = [s for _, s in pairs]
                lo, hi = (min(scores), max(scores)) if scores else (0.0, 1.0)
                rng = (hi - lo) or 1.0
                return {i: (s - lo) / rng for i, s in pairs}

            dense_norm = _normalize(dense_ranked)
            bm25_norm = _normalize(bm25_ranked)
            # Default to STYLE weights; SPEC path can override by calling with a flag later if needed
            bm25_w = getattr(self, "_current_bm25_weight", self._cfg_style_bm25_w)
            dense_w = getattr(self, "_current_dense_weight", self._cfg_style_dense_w)
            fused_scores = {}
            for doc_id in set(list(dense_norm.keys()) + list(bm25_norm.keys())):
                fused_scores[doc_id] = bm25_w * bm25_norm.get(
                    doc_id, 0.0
                ) + dense_w * dense_norm.get(doc_id, 0.0)
            weighted_ids = [
                doc_id
                for doc_id, _ in sorted(
                    fused_scores.items(), key=lambda x: x[1], reverse=True
                )
            ][:keep_k]

        fused_ids = []
        try:
            from .rank_fusion import reciprocal_rank_fusion  # type: ignore

            if weighted_ids:
                fused_ids = weighted_ids
            else:
                fused = reciprocal_rank_fusion(
                    [dense_ranked, bm25_ranked],
                    k=keep_k,
                    constant=self._cfg_rrf_constant,
                )
                fused_ids = [fid for fid, _ in fused]
        except Exception:
            fused_ids = weighted_ids or [fid for fid, _ in dense_ranked[:keep_k]]

        # Map back to documents, preserving original dense order as tiebreaker
        id_to_doc = {_doc_id(d, i): d for i, d in enumerate(dense_docs)}
        fused_docs = [id_to_doc[fid] for fid in fused_ids if fid in id_to_doc]

        # Optional attribute-based contradiction filtering via LLM + schema checker (pre-stage only)
        if (
            self._cfg_attr_filter_enabled
            and getattr(self, "_cfg_contradiction_stage", "post") == "pre"
        ):
            try:
                if self._llm_attr_extractor is None:
                    from .llm_attribute_extractor import LLMAttributeExtractor  # type: ignore

                    self._llm_attr_extractor = LLMAttributeExtractor()
                if self._schema_contradiction is None:
                    from .schema_contradiction_checker import SchemaContradictionChecker  # type: ignore

                    self._schema_contradiction = SchemaContradictionChecker()

                attributes = self._llm_attr_extractor.extract(query)
                if attributes:
                    filtered = []
                    for d in fused_docs:
                        s = self._schema_contradiction.score(attributes, d)
                        if s < self._cfg_contradiction_thresh:
                            filtered.append(d)
                    if filtered:
                        fused_docs = filtered
            except Exception:
                # Fail-open: keep fused docs on any error
                pass

        return fused_docs[:final_k]

    def _detect_spec_style(self, query: str) -> str:
        """
        Classify query as 'SPEC' (constraint-heavy) or 'STYLE' (inspirational) using config-driven rules.
        """
        if not getattr(self, "_cfg_router_enabled", True):
            return "STYLE"
        q = (query or "").lower()
        if self._cfg_router_numeric_is_spec and any(ch.isdigit() for ch in q):
            return "SPEC"
        if any(prop in q for prop in self._cfg_router_hard_props):
            return "SPEC"
        # Optional LLM fallback when no digits and no hard-prop hit
        if getattr(self, "_cfg_router_llm_fallback", False):
            try:
                if self._llm_attr_extractor is None:
                    from .llm_attribute_extractor import LLMAttributeExtractor  # type: ignore

                    self._llm_attr_extractor = LLMAttributeExtractor()
                attrs = self._llm_attr_extractor.extract(query) or {}
                # Heuristic: presence of constraint-like attributes implies SPEC
                constraint_keys = {
                    "budget",
                    "price",
                    "dimensions",
                    "size",
                    "wash_care",
                    "material",
                    "feature",
                }
                if any(k in constraint_keys for k in attrs.keys()):
                    return "SPEC"
            except Exception:
                pass
        return "STYLE"

    def routed_search(self, query: str, k: int = 8):
        """
        Intent-aware routing based on SPEC/STYLE classification from config.
        SPEC path will prioritize precise constraints; STYLE uses hybrid fusion.
        """
        route = self._detect_spec_style(query)
        # Initialize trace for eval logging
        self._last_trace = {
            "query": query,
            "route": route,
            "must_haves": [],
            "backoff_relaxed_facets": [],
            "pre_count": 0,
            "post_rerank_count": 0,
            "post_contradiction_count": 0,
            "guardrail_note": "",
        }
        print(f"Router decision: {route} for query: {query}")
        try:
            if route == "SPEC":
                # Bias weights towards BM25 for SPEC
                self._current_bm25_weight = getattr(self, "_cfg_spec_bm25_w", 0.6)
                self._current_dense_weight = getattr(self, "_cfg_spec_dense_w", 0.4)
                # Capture must-haves
                self._last_trace["must_haves"] = self._extract_must_haves_from_query(
                    query
                )
                docs = self._spec_path_search(
                    query, final_k=max(k, getattr(self, "_cfg_reranker_input_k", 40))
                )
                # Capture relaxed facets if any
                if hasattr(self, "_last_relaxed_facets"):
                    self._last_trace["backoff_relaxed_facets"] = list(
                        getattr(self, "_last_relaxed_facets", [])
                    )
            else:
                # Bias weights towards Dense for STYLE
                self._current_bm25_weight = getattr(self, "_cfg_style_bm25_w", 0.4)
                self._current_dense_weight = getattr(self, "_cfg_style_dense_w", 0.6)
                docs = self.hybrid_rrf(
                    query, final_k=max(k, getattr(self, "_cfg_reranker_input_k", 40))
                )
            self._last_trace["pre_count"] = len(docs)
            # Cross-encoder rerank top-N to k
            if getattr(self, "_cfg_reranker_enabled", False) and docs:
                try:
                    rerank_n = min(
                        len(docs), getattr(self, "_cfg_reranker_input_k", 40)
                    )
                    top_candidates = docs[:rerank_n]
                    scores = self._rerank_scores(query, top_candidates)
                    # Sort by score desc and take k
                    ranked = [
                        doc
                        for doc, _ in sorted(
                            scores.items(), key=lambda x: x[1], reverse=True
                        )
                    ][:k]
                    docs = ranked
                except Exception:
                    pass
            self._last_trace["post_rerank_count"] = len(docs)
            # Post-stage contradiction filtering
            if (
                self._cfg_attr_filter_enabled
                and getattr(self, "_cfg_contradiction_stage", "post") == "post"
            ):
                try:
                    if self._llm_attr_extractor is None:
                        from .llm_attribute_extractor import LLMAttributeExtractor  # type: ignore

                        self._llm_attr_extractor = LLMAttributeExtractor()
                    if self._schema_contradiction is None:
                        from .schema_contradiction_checker import SchemaContradictionChecker  # type: ignore

                        self._schema_contradiction = SchemaContradictionChecker()
                    attributes = self._llm_attr_extractor.extract(query)
                    if attributes and docs:
                        filtered = [
                            d
                            for d in docs
                            if self._schema_contradiction.score(attributes, d)
                            < self._cfg_contradiction_thresh
                        ]
                        if filtered:
                            docs = filtered
                except Exception:
                    pass
            self._last_trace["post_contradiction_count"] = len(docs)
            # Guardrail note if must-haves unmet in SPEC path
            if route == "SPEC" and self._last_trace["must_haves"]:
                mh = [m.replace("_", " ") for m in self._last_trace["must_haves"]]
                texts = [getattr(d, "page_content", "").lower() for d in docs]
                if not all(any(m in t for t in texts) for m in mh):
                    self._last_trace["guardrail_note"] = (
                        "Relaxed non-critical facets to preserve must-haves; showing closest matches."
                    )
            return docs
        except Exception:
            return self.retrieve(query, k=min(k, self._cfg_final_top_k))

    def get_last_trace(self):
        """Return the last retrieval trace for eval logging."""
        return getattr(self, "_last_trace", {})

    def _compile_must_have_patterns(self, regex_json: str):
        try:
            if not regex_json:
                return {}
            import json as _json
            import re as _re

            raw = _json.loads(regex_json)
            compiled = {}
            if isinstance(raw, dict):
                for key, patterns in raw.items():
                    if isinstance(patterns, list):
                        compiled[key] = [
                            _re.compile(p, flags=_re.IGNORECASE)
                            for p in patterns
                            if isinstance(p, str)
                        ]
            return compiled
        except Exception:
            return {}

    def _extract_must_haves_from_query(self, query: str):
        q = query or ""
        found = set()
        for key, regs in self._compiled_must_haves.items():
            for rgx in regs:
                if rgx.search(q):
                    found.add(key)
                    break
        if not found and getattr(self, "_cfg_router_llm_fallback", False):
            try:
                if self._llm_attr_extractor is None:
                    from .llm_attribute_extractor import LLMAttributeExtractor  # type: ignore

                    self._llm_attr_extractor = LLMAttributeExtractor()
                attrs = self._llm_attr_extractor.extract(query) or {}
                text_blob = (q + " " + json.dumps(attrs)).lower()
                for hint in [
                    "blackout",
                    "machine wash",
                    "machine-wash",
                    "cable management",
                    "rust-proof",
                    "non-slip",
                ]:
                    if hint in text_blob:
                        found.add(hint.replace(" ", "_").replace("-", "_"))
            except Exception:
                pass
        return list(found)

    def _spec_path_search(self, query: str, final_k: int):
        # Start from expanded hybrid candidates; enforce must-haves if configured
        docs = self.hybrid_rrf(
            query,
            k_bm25=getattr(self, "_cfg_backoff_expand_bm25_k", self._cfg_bm25_top_k),
            k_dense=getattr(self, "_cfg_backoff_expand_dense_k", self._cfg_dense_top_k),
            keep_k=max(
                getattr(self, "_cfg_backoff_expand_keep_k", self._cfg_rrf_keep_k),
                self._cfg_rrf_keep_k,
            ),
            final_k=max(
                getattr(self, "_cfg_backoff_expand_keep_k", self._cfg_rrf_keep_k),
                final_k,
            ),
        )
        if getattr(self, "_cfg_must_have_enabled", False) and docs:
            must_haves = self._extract_must_haves_from_query(query)
            if must_haves:
                filtered = []
                mh_texts = [mh.replace("_", " ") for mh in must_haves]
                for d in docs:
                    content = getattr(d, "page_content", "").lower()
                    meta_str = str(getattr(d, "metadata", {})).lower()
                    if all((t in content or t in meta_str) for t in mh_texts):
                        filtered.append(d)
                if filtered:
                    docs = filtered
        # Facet backoff if too few candidates, never drop must-haves
        if getattr(self, "_cfg_backoff_enabled", False) and len(docs) < getattr(
            self, "_cfg_backoff_min_candidates", 10
        ):
            relaxed = self._facet_backoff(query, docs)
            if relaxed:
                docs = relaxed
        return docs[:final_k]

    def _facet_backoff(self, query: str, current_docs):
        # If no relax map, just try expanding candidates again
        compiled = getattr(self, "_compiled_backoff_facets", {}) or {}
        if not compiled:
            try:
                return self.hybrid_rrf(
                    query,
                    k_bm25=getattr(
                        self, "_cfg_backoff_expand_bm25_k", self._cfg_bm25_top_k
                    ),
                    k_dense=getattr(
                        self, "_cfg_backoff_expand_dense_k", self._cfg_dense_top_k
                    ),
                    keep_k=getattr(
                        self, "_cfg_backoff_expand_keep_k", self._cfg_rrf_keep_k
                    ),
                    final_k=getattr(
                        self, "_cfg_backoff_expand_keep_k", self._cfg_rrf_keep_k
                    ),
                )
            except Exception:
                return current_docs
        # Iteratively relax configured facets by stripping them from query
        q = query
        import re as _re

        for facet_key, regs in compiled.items():
            for rgx in regs:
                q = rgx.sub(" ", q)
            try:
                docs = self.hybrid_rrf(
                    q,
                    k_bm25=getattr(
                        self, "_cfg_backoff_expand_bm25_k", self._cfg_bm25_top_k
                    ),
                    k_dense=getattr(
                        self, "_cfg_backoff_expand_dense_k", self._cfg_dense_top_k
                    ),
                    keep_k=getattr(
                        self, "_cfg_backoff_expand_keep_k", self._cfg_rrf_keep_k
                    ),
                    final_k=getattr(
                        self, "_cfg_backoff_expand_keep_k", self._cfg_rrf_keep_k
                    ),
                )
                if len(docs) >= getattr(self, "_cfg_backoff_min_candidates", 10):
                    return docs
            except Exception:
                continue
        return current_docs

    def _rerank_scores(self, query: str, docs):
        """
        Compute cross-encoder scores for (query, doc) pairs. Falls back to simple heuristics if model unavailable.
        Returns a mapping {doc: score}.
        """
        try:
            from sentence_transformers.cross_encoder import CrossEncoder  # type: ignore

            if not hasattr(self, "_cross_encoder") or self._cross_encoder is None:
                self._cross_encoder = CrossEncoder(
                    getattr(
                        self,
                        "_cfg_reranker_model",
                        "cross-encoder/ms-marco-MiniLM-L-6-v2",
                    )
                )
            pairs = [(query, getattr(d, "page_content", "")) for d in docs]
            scores_list = self._cross_encoder.predict(pairs)
            return {doc: float(score) for doc, score in zip(docs, scores_list)}
        except Exception:
            # Heuristic fallback: length-normalized keyword overlap
            q = (query or "").lower().split()
            q_set = set(q)
            results = {}
            for d in docs:
                text = (getattr(d, "page_content", "") or "").lower().split()
                if not text:
                    results[d] = 0.0
                    continue
                overlap = len(q_set.intersection(set(text)))
                results[d] = overlap / max(1.0, len(text))
            return results

    def _is_product_document(self, doc) -> bool:
        """
        Robust product document detection using multiple reliable indicators.

        Args:
            doc: Document to analyze

        Returns:
            bool: True if document is a product, False otherwise
        """
        if not hasattr(doc, "metadata") or not doc.metadata:
            return False

        metadata = doc.metadata

        # Identifier-based detection (highly reliable)
        id_keys = ["product_id", "id", "productId", "sku", "code"]
        for key in id_keys:
            if key in metadata and str(metadata.get(key)).strip():
                return True

        # Primary indicators (most reliable)
        content_type = metadata.get("content_type", "").lower()
        if content_type in ["product", "products"]:
            return True

        # File source indicator (more reliable than generic text search)
        file_source = str(metadata.get("file", "")).lower()
        if "bh_pd.xlsx" in file_source or "product" in file_source:
            return True

        # Category-based detection (specific furniture categories)
        category = str(metadata.get("category", "")).lower()
        furniture_categories = {
            "furniture",
            "furnishing",
            "lights",
            "bath",
            "rugs",
            "sofa",
            "chair",
            "table",
            "bed",
            "wardrobe",
            "dining",
            "living",
            "bedroom",
            "kitchen",
            "bathroom",
            "outdoor",
        }
        if category in furniture_categories:
            return True

        # Metadata field indicators (specific product fields)
        product_fields = ["price", "brand_name", "primary_material", "size", "colour"]
        has_product_fields = any(
            metadata.get(field)
            for field in product_fields
            if metadata.get(field) and str(metadata.get(field)).strip()
        )
        if has_product_fields:
            return True

        # Content analysis (last resort - check for product-like patterns)
        content = doc.page_content.lower() if hasattr(doc, "page_content") else ""
        if content:
            # Look for specific product indicators in content
            product_indicators = [
                "rs.",
                "₹",
                "price",
                "dimensions",
                "material",
                "brand",
                "warranty",
                "delivery",
                "installation",
                "maintenance",
            ]
            if any(indicator in content for indicator in product_indicators):
                return True

        return False

    def _is_blog_document(self, doc) -> bool:
        """
        Robust blog document detection using multiple reliable indicators.

        Args:
            doc: Document to analyze

        Returns:
            bool: True if document is a blog, False otherwise
        """
        if not hasattr(doc, "metadata") or not doc.metadata:
            return False

        metadata = doc.metadata

        # Primary indicators
        content_type = metadata.get("content_type", "").lower()
        if content_type in ["blog", "blogs", "article", "knowledge"]:
            return True

        # File source indicator
        file_source = str(metadata.get("file", "")).lower()
        if (
            "blog" in file_source
            or "article" in file_source
            or "knowledge" in file_source
        ):
            return True

        # Content analysis
        content = doc.page_content.lower() if hasattr(doc, "page_content") else ""
        if content:
            # Look for blog-like patterns
            blog_indicators = [
                "design tips",
                "interior design",
                "vastu",
                "feng shui",
                "color scheme",
                "room layout",
                "decorating",
                "styling",
                "trends",
                "inspiration",
                "guide",
                "how to",
            ]
            if any(indicator in content for indicator in blog_indicators):
                return True

        return False

    def search_products(self, query: str, category: str = None, k: int = 5):
        """
        Search product content with improved content type detection.
        """
        try:
            # Build search query
            if category:
                search_query = f"{category} {query}"
            else:
                search_query = query

            print(f"Debug - About to search with query: '{search_query}'")

            # Get all relevant documents from products store
            try:
                all_docs = self.product_retriever.get_relevant_documents(
                    search_query, k=k * 2
                )
                print(f"Debug - get_relevant_documents returned {len(all_docs)} docs")
            except Exception as e:
                print(f"Debug - get_relevant_documents failed: {e}")
                return []

            # Debug: Check what content types we have
            content_types = [
                doc.metadata.get("content_type", "unknown") for doc in all_docs[:5]
            ]
            print(
                f"Debug - Search query: '{search_query}' found {len(all_docs)} docs with types: {set(content_types)}"
            )

            # Debug: Show key fields from first few docs
            print("Debug - First 3 docs (title, content_type, category):")
            for i, doc in enumerate(all_docs[:3]):
                metadata = doc.metadata
                title = metadata.get("title", "No Title")[:50]
                content_type = metadata.get("content_type", "unknown")
                category = metadata.get("category", "unknown")
                print(f"  Doc {i}: {title} | {content_type} | {category}")

            # Use improved content type detection
            product_docs = [doc for doc in all_docs if self._is_product_document(doc)]
            print(
                f"Debug - Filtered to {len(product_docs)} product docs using improved detection"
            )

            # Return top k product results
            return product_docs[:k]

        except Exception as e:
            print(f"Error searching products: {e}")
            return []

    def search_knowledge(self, query: str, k: int = 5):
        """
        Search blog content with improved content type filtering.
        """
        try:
            # Get all relevant documents
            all_docs = self.retriever.get_relevant_documents(query, k=k * 2)

            # Use improved blog detection
            blog_docs = [doc for doc in all_docs if self._is_blog_document(doc)]

            # Return top k blog results
            return blog_docs[:k]

        except Exception as e:
            print(f"Error searching knowledge: {e}")
            return []

    def search_intent_aware(self, query: str, intent: str = None, k: int = 5):
        """
        Intent-aware search that adjusts strategy based on user intent.

        Args:
            query: Search query string
            intent: User intent (e.g., "product_search", "design_advice", "blog_query")
            k: Maximum number of results to return

        Returns:
            List of relevant documents optimized for the intent
        """
        try:
            if not intent:
                # Fallback to hybrid search if no intent provided
                return self.search_hybrid(query, k)

            intent = intent.lower()

            # Intent-specific search strategies
            if intent in ["product_search", "product_detail", "product_recommendation"]:
                # Product-focused search
                print(f"Debug - Using product-focused search for intent: {intent}")
                return self.search_products(query, k=k)

            elif intent in [
                "design_advice",
                "blog_query",
                "knowledge_search",
                "vastu_advice",
            ]:
                # Knowledge-focused search
                print(f"Debug - Using knowledge-focused search for intent: {intent}")
                return self.search_knowledge(query, k=k)

            elif intent in ["mixed_query", "general_inquiry"]:
                # Balanced search
                print(f"Debug - Using balanced search for intent: {intent}")
                return self.search_hybrid(query, k=k)

            else:
                # Unknown intent - use hybrid search
                print(f"Debug - Unknown intent '{intent}', using hybrid search")
                return self.search_hybrid(query, k=k)

        except Exception as e:
            print(f"Error in intent-aware search: {e}")
            return self.search_hybrid(query, k)  # Fallback

    def search_with_context(
        self, query: str, conversation_history: str = "", intent: str = None, k: int = 5
    ):
        """
        Context-aware search that leverages conversation history and intent.

        Args:
            query: Current search query
            conversation_history: Previous conversation context
            intent: User intent
            k: Maximum number of results

        Returns:
            List of contextually relevant documents
        """
        try:
            # Enhance query with context if available
            enhanced_query = query

            if conversation_history:
                # Extract key terms from recent conversation
                recent_context = conversation_history[-500:]  # Last 500 chars
                # Add context terms to query (simple approach)
                context_terms = []
                for term in ["furniture", "room", "style", "color", "budget"]:
                    if term in recent_context.lower():
                        context_terms.append(term)

                if context_terms:
                    enhanced_query = f"{query} {' '.join(context_terms)}"
                    print(f"Debug - Enhanced query with context: '{enhanced_query}'")

            # Use intent-aware search with enhanced query
            results = self.search_intent_aware(enhanced_query, intent, k)

            # Apply context-based reordering if we have conversation history
            if conversation_history and results:
                results = self._reorder_by_context_relevance(
                    results, conversation_history, query
                )

            return results

        except Exception as e:
            print(f"Error in context-aware search: {e}")
            return self.search_intent_aware(query, intent, k)  # Fallback

    def _reorder_by_context_relevance(
        self, docs, conversation_history: str, current_query: str
    ):
        """
        Reorder documents based on relevance to conversation context.
        """
        try:
            if not docs or not conversation_history:
                return docs

            # Simple context scoring
            scored_docs = []
            for doc in docs:
                score = 0.0
                metadata = doc.metadata if hasattr(doc, "metadata") else {}
                content = (
                    doc.page_content.lower() if hasattr(doc, "page_content") else ""
                )

                # Check if document content matches conversation context
                context_lower = conversation_history.lower()
                if any(
                    term in content for term in context_lower.split()[:10]
                ):  # First 10 words
                    score += 0.3

                # Check if document metadata matches context
                if any(
                    term in str(metadata).lower() for term in context_lower.split()[:10]
                ):
                    score += 0.2

                scored_docs.append((doc, score))

            # Sort by context relevance score
            scored_docs.sort(key=lambda x: x[1], reverse=True)

            # Return reordered documents
            return [doc for doc, score in scored_docs]

        except Exception as e:
            print(f"Error in context reordering: {e}")
            return docs  # Return original order if reordering fails

    def search_hybrid(self, query: str, k: int = 5):
        """
        Search both content types and return balanced results.

        Args:
            query: Search query string
            k: Maximum number of results to return (total)

        Returns:
            List of documents with both blog and product content
        """
        try:
            # Calculate how many of each type to return
            blog_k = max(1, k // 2)
            product_k = k - blog_k

            # Search for blogs
            blog_docs = self.search_knowledge(query, k=blog_k)

            # Search for products
            product_docs = self.search_products(query, k=product_k)

            # Combine and return
            combined_docs = blog_docs + product_docs

            # Ensure we don't exceed k
            return combined_docs[:k]

        except Exception as e:
            print(f"Error in hybrid search: {e}")
            return []

    def search_by_domain(self, query: str, domain: str = None, k: int = 5):
        """
        Search content with optional domain filtering.
        This is a simplified version that focuses on content type rather than complex domain classification.

        Args:
            query: Search query string
            domain: Optional domain hint (e.g., "vastu", "design", "tips")
            k: Maximum number of results to return

        Returns:
            List of relevant documents
        """
        try:
            # If domain is specified, enhance the query
            if domain:
                enhanced_query = f"{domain} {query}"
            else:
                enhanced_query = query

            # Use hybrid search for domain-specific queries
            return self.search_hybrid(enhanced_query, k=k)

        except Exception as e:
            print(f"Error in domain search: {e}")
            return []

    def rank_by_quality(self, documents: list, query: str = None) -> list:
        """
        Rank documents by quality and relevance.

        Args:
            documents: List of documents to rank
            query: Optional query for relevance scoring

        Returns:
            List of documents ranked by quality
        """
        try:
            if not documents:
                return []

            # Simple quality scoring based on metadata and content
            scored_docs = []

            for doc in documents:
                score = 0.0

                # Base score from metadata quality
                metadata = doc.metadata if hasattr(doc, "metadata") else {}

                # Content type preference (blogs get slight preference for knowledge queries)
                if metadata.get("content_type") == "blog":
                    score += 0.1

                # Title quality
                if metadata.get("title"):
                    title = metadata["title"].strip()
                    if len(title) > 10:  # Longer titles often indicate better content
                        score += 0.1

                # Content length (reasonable length is better)
                content_length = (
                    len(doc.page_content) if hasattr(doc, "page_content") else 0
                )
                if 100 <= content_length <= 2000:  # Optimal content length
                    score += 0.2
                elif content_length > 2000:  # Very long content
                    score += 0.1

                # Category specificity
                if metadata.get("category") and metadata.get("sub_category"):
                    score += 0.1  # More specific categorization

                # Brand information (for products)
                if metadata.get("brand_name"):
                    score += 0.05

                # Price information (for products)
                if metadata.get("price"):
                    score += 0.05

                # Query relevance (if query provided)
                if query and hasattr(doc, "page_content"):
                    query_lower = query.lower()
                    content_lower = doc.page_content.lower()

                    # Exact phrase matches
                    if query_lower in content_lower:
                        score += 0.3

                    # Word matches
                    query_words = query_lower.split()
                    content_words = content_lower.split()
                    matches = sum(1 for word in query_words if word in content_words)
                    if matches > 0:
                        score += min(0.2, matches * 0.05)

                scored_docs.append((doc, score))

            # Sort by score (highest first)
            scored_docs.sort(key=lambda x: x[1], reverse=True)

            # Return just the documents (without scores)
            return [doc for doc, score in scored_docs]

        except Exception as e:
            print(f"Error ranking documents by quality: {e}")
            return documents  # Return original order if ranking fails

    def get_content_statistics(self) -> dict:
        """
        Get statistics about the indexed content for performance monitoring.

        Returns:
            Dictionary with content statistics
        """
        try:
            # Sample documents to get statistics
            sample_docs = self.retriever.get_relevant_documents("", k=1000)

            if not sample_docs:
                return {"error": "No documents found"}

            # Count content types
            blog_count = 0
            product_count = 0
            other_count = 0

            # Analyze content lengths
            blog_lengths = []
            product_lengths = []

            for doc in sample_docs:
                content_type = (
                    doc.metadata.get("content_type", "unknown")
                    if hasattr(doc, "metadata")
                    else "unknown"
                )
                content_length = (
                    len(doc.page_content) if hasattr(doc, "page_content") else 0
                )

                if content_type == "blog":
                    blog_count += 1
                    blog_lengths.append(content_length)
                elif content_type == "product":
                    product_count += 1
                    product_lengths.append(content_length)
                else:
                    other_count += 1

            # Calculate averages
            avg_blog_length = (
                sum(blog_lengths) / len(blog_lengths) if blog_lengths else 0
            )
            avg_product_length = (
                sum(product_lengths) / len(product_lengths) if product_lengths else 0
            )

            return {
                "total_documents_sampled": len(sample_docs),
                "blog_count": blog_count,
                "product_count": product_count,
                "other_count": other_count,
                "avg_blog_length": round(avg_blog_length, 2),
                "avg_product_length": round(avg_product_length, 2),
                "categories_available": len(self.categories),
                "product_type_mappings": len(self.product_type_mappings),
            }

        except Exception as e:
            print(f"Error getting content statistics: {e}")
            return {"error": str(e)}
