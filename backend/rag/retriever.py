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
from smart_agent.memory.store import SessionMemory

try:
    from config.feature_flags import SMART_SEARCH_ENABLED, SMART_SEARCH_OBSERVABILITY
except Exception:
    SMART_SEARCH_ENABLED = True
    SMART_SEARCH_OBSERVABILITY = True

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
        # Separate indices for blogs and products
        self.blogs_index_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data_source", "faiss_blogs"
        )
        self.blogs_index_path = os.path.join(self.blogs_index_dir, "index.faiss")
        self.blogs_store_path = os.path.join(self.blogs_index_dir, "index.pkl")

        self.products_index_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data_source", "faiss_products"
        )
        self.products_index_path = os.path.join(self.products_index_dir, "index.faiss")
        self.products_store_path = os.path.join(self.products_index_dir, "index.pkl")

        # Legacy unified index paths (for backward compatibility)
        self.index_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data_source", "faiss_index"
        )
        self.index_path = os.path.join(self.index_dir, "index.faiss")
        self.store_path = os.path.join(self.index_dir, "index.pkl")
        self.category_summary_path = os.path.join(
            self.index_dir, "category_summary.json"
        )

        # Prefer rebuilt split indices; fall back to legacy
        print("Looking for Blogs FAISS index at:", self.blogs_index_path)
        print("Looking for Products FAISS index at:", self.products_index_path)
        self.retriever = self._load_retriever()
        self.categories = self._load_categories()
        self.product_type_mappings = self._load_product_type_mappings()

        # Optional BM25 (in-memory) built from FAISS docs, used for hybrid RRF
        try:
            from .bm25_retriever import InMemoryBM25Retriever  # type: ignore
        except Exception:
            InMemoryBM25Retriever = None  # type: ignore

        # Optional BM25 corpus build (disabled by default; guarded to avoid syntax/indent issues)
        self._bm25 = None
        try:
            if InMemoryBM25Retriever is not None:
                sample_k = 0
                try:
                    sample_k = int(os.getenv("BM25_BUILD_SAMPLE_K", "0"))
                except Exception:
                    sample_k = 0
                corpus_texts: list[str] = []
                if sample_k > 0:
                    try:
                        sample_docs = self.retriever.get_relevant_documents(
                            "*", k=sample_k
                        )
                    except Exception:
                        sample_docs = []
                    for d in sample_docs:
                        text = getattr(d, "page_content", None)
                        if isinstance(text, str) and len(text) > 0:
                            corpus_texts.append(text)
                if corpus_texts:
                    try:
                        self._bm25 = InMemoryBM25Retriever(corpus_texts)
                        if not self._bm25.is_ready():
                            self._bm25 = None
                    except Exception:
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

        # Use enhanced embeddings with disk cache
        try:
            from .enhanced_openai_embeddings import EnhancedOpenAIEmbeddings

            enhanced = EnhancedOpenAIEmbeddings(
                cache_dir=os.getenv(
                    "EMBEDDING_CACHE_DIR",
                    str(
                        Path(__file__).parent.parent
                        / "data_source"
                        / "faiss_index"
                        / "embedding_cache"
                    ),
                ),
                model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            )
            # langchain FAISS expects an object with same interface; use underlying embeddings for index load
            embeddings = enhanced.embeddings
        except Exception:
            embeddings = OpenAIEmbeddings(
                model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
            )

        # Load separate blog index
        if os.path.exists(self.blogs_index_path) and os.path.exists(
            self.blogs_store_path
        ):
            print("Loading FAISS index (blogs) from disk...")
            blogs_vs = FAISS.load_local(
                self.blogs_index_dir, embeddings, allow_dangerous_deserialization=True
            )
            self.blog_retriever = blogs_vs.as_retriever()
            print(f"✅ Blog index loaded: {blogs_vs.index.ntotal} documents")

            # Build a BM25 corpus once from the full FAISS docstore (title + content)
            try:
                self._bm25 = None
                self._bm25_docs = []  # type: ignore[attr-defined]
                self._bm25_corpus = []  # type: ignore[attr-defined]

                docstore = getattr(blogs_vs, "docstore", None)
                index_to_ids = getattr(blogs_vs, "index_to_docstore_id", None)
                id_to_docs = {}
                if docstore is not None:
                    # Common LC InMemoryDocstore stores docs in _dict
                    store_dict = getattr(docstore, "_dict", None)
                    if isinstance(store_dict, dict) and store_dict:
                        id_to_docs = store_dict
                    else:
                        # Some variants expose .store
                        store = getattr(docstore, "store", None)
                        if isinstance(store, dict) and store:
                            id_to_docs = store

                ordered_docs = []
                if isinstance(index_to_ids, dict) and id_to_docs:
                    for _, doc_id in sorted(index_to_ids.items(), key=lambda x: x[0]):
                        d = id_to_docs.get(doc_id)
                        if d is not None:
                            ordered_docs.append(d)
                else:
                    # Fallback: pull many docs via blank similarity
                    try:
                        ordered_docs = blogs_vs.similarity_search(
                            "", k=blogs_vs.index.ntotal
                        )
                    except Exception:
                        ordered_docs = []

                self._bm25_docs = ordered_docs  # type: ignore[attr-defined]
                for d in self._bm25_docs:
                    title = str(getattr(d, "metadata", {}).get("title", ""))
                    content = d.page_content or ""
                    self._bm25_corpus.append(f"{title} \n {content}")  # type: ignore[attr-defined]

                try:
                    from .bm25_retriever import InMemoryBM25Retriever

                    bm25 = InMemoryBM25Retriever(self._bm25_corpus)  # type: ignore[arg-type]
                    if bm25.is_ready():
                        self._bm25 = bm25
                        print(f"✅ BM25 corpus built: {len(self._bm25_corpus)} chunks")
                    else:
                        print("⚠️  BM25 not available; continuing without lexical union")
                except Exception as e:
                    print(f"⚠️  BM25 build failed: {e}")
                    self._bm25 = None
            except Exception as e:
                print(f"⚠️  BM25 initialization error: {e}")
                self._bm25 = None
        else:
            print("❌ Blog index not found, falling back to unified index")
            if os.path.exists(self.index_path) and os.path.exists(self.store_path):
                print("Loading unified FAISS index as fallback...")
                unified_vs = FAISS.load_local(
                    self.index_dir, embeddings, allow_dangerous_deserialization=True
                )
                self.blog_retriever = unified_vs.as_retriever()
            else:
                raise RuntimeError("No blog index found")

        # Load separate product index
        if os.path.exists(self.products_index_path) and os.path.exists(
            self.products_store_path
        ):
            print("Loading FAISS index (products) from disk...")
            products_vs = FAISS.load_local(
                self.products_index_dir,
                embeddings,
                allow_dangerous_deserialization=True,
            )
            self.product_retriever = products_vs.as_retriever()
            print(f"✅ Product index loaded: {products_vs.index.ntotal} documents")
        else:
            print("❌ Product index not found, falling back to blog index")
            self.product_retriever = self.blog_retriever

        # Backward-compat: keep single retriever for legacy calls
        return self.blog_retriever

    def preload_cross_encoder(self) -> None:
        """Eagerly load the cross-encoder reranker to avoid first-request latency."""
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
        except Exception:
            # Best-effort; keep lazy load fallback
            pass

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
                # Adaptive weights with memory fallback to configured defaults
                try:
                    mem = SessionMemory.get()
                    w = mem.get_route_weights("SPEC")
                    self._current_bm25_weight = float(
                        w.get("bm25", getattr(self, "_cfg_spec_bm25_w", 0.6))
                    )
                    self._current_dense_weight = float(
                        w.get("dense", getattr(self, "_cfg_spec_dense_w", 0.4))
                    )
                except Exception:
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
                # Adaptive weights with memory fallback to configured defaults
                try:
                    mem = SessionMemory.get()
                    w = mem.get_route_weights("STYLE")
                    self._current_bm25_weight = float(
                        w.get("bm25", getattr(self, "_cfg_style_bm25_w", 0.4))
                    )
                    self._current_dense_weight = float(
                        w.get("dense", getattr(self, "_cfg_style_dense_w", 0.6))
                    )
                except Exception:
                    # Bias weights towards Dense for STYLE
                    self._current_bm25_weight = getattr(self, "_cfg_style_bm25_w", 0.4)
                    self._current_dense_weight = getattr(
                        self, "_cfg_style_dense_w", 0.6
                    )
                docs = self.hybrid_rrf(
                    query, final_k=max(k, getattr(self, "_cfg_reranker_input_k", 40))
                )
            self._last_trace["pre_count"] = len(docs)
            # Cross-encoder rerank top-N to k
            if getattr(self, "_cfg_reranker_enabled", False) and docs:
                try:
                    rerank_n = min(
                        len(docs),
                        getattr(
                            self, "_cfg_reranker_input_k", 15
                        ),  # Reduced from 40 to 15 for performance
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

    def _apply_semantic_category_boost(self, docs, query):
        """
        Apply semantic category boosting to prioritize relevant product categories.
        This fixes the issue where 'rug' queries return lights instead of rugs.
        """
        # Define category keywords mapping
        category_keywords = {
            "rugs": ["rug", "carpet", "floor covering", "dhurrie", "mat"],
            "furniture": [
                "furniture",
                "chair",
                "table",
                "sofa",
                "bed",
                "cabinet",
                "desk",
                "dresser",
            ],
            "lights": ["light", "lamp", "lighting", "fixture", "bulb", "led"],
            "bath": ["bath", "bathroom", "shower", "toilet", "basin", "faucet", "tap"],
            "furnishing": ["fabric", "textile", "upholstery", "curtain", "drape"],
        }

        # Extract query intent (what category is the user looking for)
        query_lower = query.lower()
        target_categories = []

        for category, keywords in category_keywords.items():
            for keyword in keywords:
                if keyword in query_lower:
                    target_categories.append(category)
                    break

        print(
            f"Debug - Detected target categories from query '{query}': {target_categories}"
        )

        # If no specific category detected, return as-is
        if not target_categories:
            return docs

        # Score and sort documents based on category relevance
        scored_docs = []
        for doc in docs:
            main_cat = doc.metadata.get("main_category", "").lower()
            sub_cat = doc.metadata.get("sub_category", "").lower()

            # Calculate category boost score
            boost_score = 0.0

            # High boost for exact main category match
            for target_cat in target_categories:
                if target_cat == main_cat or target_cat in main_cat:
                    boost_score += 10.0
                elif target_cat in sub_cat:
                    boost_score += 5.0

                # Additional boost for keyword matches in title/content
                title = doc.metadata.get("title", "").lower()
                content = doc.page_content.lower()

                for keyword in category_keywords.get(target_cat, []):
                    if keyword in title:
                        boost_score += 3.0
                    elif keyword in content:
                        boost_score += 1.0

            scored_docs.append((doc, boost_score))

        # Sort by boost score (descending) and take top results
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # Debug: Show top scored documents
        print("Debug - Top 5 category-boosted results:")
        for i, (doc, score) in enumerate(scored_docs[:5]):
            title = doc.metadata.get("title", "No title")[:50]
            main_cat = doc.metadata.get("main_category", "No category")
            print(f"  {i+1}. {title} (category: {main_cat}, boost: {score:.1f})")

        # Return just the documents in boosted order
        return [doc for doc, score in scored_docs]

    def search_products(self, query: str, category: str = None, k: int = 5):
        """
        Search product content with improved content type detection.
        """
        try:
            # Route via LLM Contextual Search when enabled
            if SMART_SEARCH_ENABLED:
                try:
                    from .llm_contextual_search import LLMContextualSearch

                    llm_search = LLMContextualSearch(
                        self.product_retriever, self.openai_api_key
                    )
                    # Plan first (LLM and/or heuristics), then execute
                    plan = llm_search.search(query, k=k)
                    exec_result = llm_search.execute_plan(plan, k=k)
                    results = exec_result.get("exact_products", [])

                    if SMART_SEARCH_OBSERVABILITY:
                        print(
                            f"[LLMContextualSearch] Route={exec_result.get('used_route','?')} Query='{query}' -> {len(results)} results"
                        )
                        if exec_result.get("is_showing_alternatives"):
                            print(
                                "[LLMContextualSearch] ⚠️  Showing alternatives (no exact matches)"
                            )
                            cats = plan.get("alternative_categories") or []
                            if cats:
                                print("  Alternatives:")
                                for c in cats[:5]:
                                    print(
                                        f"    - {c.get('main_category','?')} > {c.get('sub_category','?')}"
                                    )
                        for i, d in enumerate(results[:5]):
                            m = getattr(d, "metadata", {}) or {}
                            print(
                                f"  {i+1}. {m.get('title','No title')} | {m.get('main_category','?')} | {m.get('sub_category','?')}"
                            )

                    return results
                except Exception as e:
                    print(f"[LLMContextualSearch] Fallback to legacy due to error: {e}")
                    # Fallback to SmartSearch
                    try:
                        from .smart_search import SmartSearch

                        smart = SmartSearch(self.product_retriever)
                        results = smart.search(query, k=k)
                        return results
                    except Exception as e2:
                        print(f"[SmartSearch] Also failed: {e2}")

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

            # Expand candidates by running category-prefixed queries when intent implies a category
            try:
                query_lower_for_expand = (query or "").lower()
                category_keywords = {
                    "rugs": ["rug", "carpet", "floor covering", "dhurrie", "mat"],
                    "furniture": [
                        "furniture",
                        "chair",
                        "table",
                        "sofa",
                        "bed",
                        "cabinet",
                        "desk",
                        "dresser",
                    ],
                    "lights": ["light", "lamp", "lighting", "fixture", "bulb", "led"],
                    "bath": [
                        "bath",
                        "bathroom",
                        "shower",
                        "toilet",
                        "basin",
                        "faucet",
                        "tap",
                    ],
                    "furnishing": [
                        "fabric",
                        "textile",
                        "upholstery",
                        "curtain",
                        "drape",
                    ],
                }

                implied_categories = []
                for cat, keys in category_keywords.items():
                    if any(k in query_lower_for_expand for k in keys):
                        implied_categories.append(cat)

                if implied_categories:
                    prefixed_queries = [f"{cat} {query}" for cat in implied_categories]
                    extra_docs = []
                    for pq in prefixed_queries:
                        try:
                            ed = self.product_retriever.get_relevant_documents(
                                pq, k=k * 2
                            )
                            extra_docs.extend(ed)
                        except Exception:
                            pass

                    # Merge unique docs by product_id or title to avoid heavy duplicates
                    seen = set()
                    merged = []
                    for d in list(product_docs) + extra_docs:
                        meta = getattr(d, "metadata", {}) or {}
                        key = (
                            meta.get("product_id")
                            or meta.get("id")
                            or meta.get("title")
                        )
                        if key and key not in seen:
                            seen.add(key)
                            merged.append(d)
                    product_docs = merged

                    print(
                        f"Debug - After category-prefixed expansion, candidates: {len(product_docs)}"
                    )
            except Exception as _:
                # Non-fatal; continue with existing docs
                pass

            # Apply semantic category boosting for better relevance
            product_docs = self._apply_semantic_category_boost(product_docs, query)

            # Trend-aware rerank: boost by global signals on brand/style/category/color/price_bucket
            try:
                mem = SessionMemory.get()
                boosts = mem.get_global_trend_boosts()

                def score_with_trends(doc):
                    meta = getattr(doc, "metadata", {}) or {}
                    score = 0.0

                    # normalize helpers
                    def norm(x):
                        return (
                            str(x).strip().lower()
                            if isinstance(x, str)
                            else (str(x).lower() if x is not None else "")
                        )

                    # brand
                    b = norm(meta.get("brand_name"))
                    score += boosts.get("brand", {}).get(b, 0.0)
                    # style
                    s = norm(meta.get("style"))
                    score += boosts.get("style", {}).get(s, 0.0)
                    # category
                    c = norm(meta.get("category"))
                    score += boosts.get("category", {}).get(c, 0.0)
                    # room_type
                    r = norm(meta.get("end_use")) or norm(meta.get("room_type"))
                    score += boosts.get("room_type", {}).get(r, 0.0)
                    # color
                    col = norm(meta.get("colour")) or norm(meta.get("color"))
                    score += boosts.get("color", {}).get(col, 0.0)
                    # price bucket (derive simple buckets if raw price present)
                    pb = norm(meta.get("price_bucket"))
                    if not pb:
                        try:
                            p = float(
                                str(
                                    meta.get("price", "")
                                    .replace(",", "")
                                    .replace("₹", "")
                                    .replace("rs.", "")
                                    .strip()
                                )
                            )
                            if p > 0:
                                if p < 2000:
                                    pb = "low"
                                elif p < 5000:
                                    pb = "mid"
                                else:
                                    pb = "high"
                        except Exception:
                            pb = ""
                    if pb:
                        score += boosts.get("price_bucket", {}).get(pb, 0.0)
                    return score

                product_docs = sorted(product_docs, key=score_with_trends, reverse=True)
            except Exception:
                pass

            # Return top k product results
            return product_docs[:k]

        except Exception as e:
            print(f"Error searching products: {e}")
            return []

    def search_knowledge(
        self,
        query: str,
        k: int = 5,
        attributes: dict | None = None,
        paraphrases: list[str] | None = None,
        terms: dict | None = None,
    ):
        """
        Semantic, attribute-aware retrieval with simple multi-view fusion.

        - Accepts optional attributes/paraphrases/terms from the Router
        - Runs dense similarity for multiple query views and fuses via RRF
        - Backward compatible if extra params are None
        """
        try:
            vectorstore = getattr(self.blog_retriever, "vectorstore", None)
            if vectorstore is None:
                # Fallback to retriever if vectorstore is unavailable
                return self.blog_retriever.get_relevant_documents(query, k=k)

            def attributes_to_text(
                attrs: dict | None, term_buckets: dict | None
            ) -> str:
                if not attrs and not term_buckets:
                    return ""
                parts: list[str] = []
                if isinstance(attrs, dict):
                    for key, val in attrs.items():
                        if val is None:
                            continue
                        if isinstance(val, (list, tuple)):
                            if len(val) == 0:
                                continue
                            parts.append(f"{key}: {', '.join(map(str, val))}")
                        else:
                            parts.append(f"{key}: {val}")
                if isinstance(term_buckets, dict):
                    for bucket in ("must_have", "nice_to_have", "avoid"):
                        vals = term_buckets.get(bucket)
                        if vals:
                            if isinstance(vals, (list, tuple)):
                                parts.append(f"{bucket}: {', '.join(map(str, vals))}")
                            else:
                                parts.append(f"{bucket}: {vals}")
                return "; ".join(parts)

            # Build multi-view queries
            query_views: list[str] = []
            if query:
                query_views.append(query)
            attr_text = attributes_to_text(attributes, terms)
            if attr_text:
                query_views.append(attr_text)
            if paraphrases:
                for p in paraphrases[:4]:
                    if isinstance(p, str) and len(p) > 0:
                        query_views.append(p)
            if not query_views:
                query_views = [query]

            # Collect dense candidates per view
            per_view_results: list[list] = []
            dense_k = max(200, k * 40)
            for qv in query_views:
                try:
                    docs = vectorstore.similarity_search(qv, k=dense_k)
                except Exception:
                    docs = []
                per_view_results.append(docs)

            # RRF fusion
            c = 60.0
            scores: dict[str, float] = {}
            best_doc_by_key: dict[str, object] = {}

            def doc_key(d) -> str:
                meta = getattr(d, "metadata", {}) or {}
                fn = str(
                    meta.get("filename") or meta.get("id") or meta.get("title") or ""
                )
                src = str(meta.get("source") or "")
                return f"{fn}::{src}"

            for view_docs in per_view_results:
                for rank, d in enumerate(view_docs, start=1):
                    key = doc_key(d)
                    score = 1.0 / (rank + c)
                    scores[key] = scores.get(key, 0.0) + score
                    if key not in best_doc_by_key:
                        best_doc_by_key[key] = d

            fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            candidate_keys = []
            candidate_docs = []
            # Start with dense candidates (already fused across views)
            for k_, _ in fused[: max(k, 600)]:
                candidate_keys.append(k_)
                candidate_docs.append(best_doc_by_key[k_])

            # Union BM25 candidates from the full corpus built at init (if available)
            try:
                if (
                    getattr(self, "_bm25", None) is not None
                    and getattr(self, "_bm25_docs", None) is not None
                ):
                    bm25_k = max(300, k * 60)
                    top_indices = self._bm25.top_n_indices(query, k=bm25_k)  # type: ignore[attr-defined]
                    for i in top_indices:
                        if 0 <= i < len(self._bm25_docs):  # type: ignore[attr-defined]
                            d = self._bm25_docs[i]
                            meta = getattr(d, "metadata", {}) or {}
                            fn = str(
                                meta.get("filename")
                                or meta.get("id")
                                or meta.get("title")
                                or ""
                            )
                            src = str(meta.get("source") or "")
                            key = f"{fn}::{src}"
                            if key not in scores:
                                scores[key] = 0.0
                                best_doc_by_key[key] = d
                                candidate_keys.append(key)
                                candidate_docs.append(d)
            except Exception:
                pass

            # Backstop: always union in top results from the exact original query view
            if query_views:
                try:
                    oq_docs = vectorstore.similarity_search(
                        query_views[0], k=max(10, k)
                    )
                except Exception:
                    oq_docs = []
                for d in oq_docs:
                    meta = getattr(d, "metadata", {}) or {}
                    fn = str(
                        meta.get("filename")
                        or meta.get("id")
                        or meta.get("title")
                        or ""
                    )
                    src = str(meta.get("source") or "")
                    key = f"{fn}::{src}"
                    if key not in scores:
                        # give them a conservative base score so they can be considered in alignment
                        scores[key] = 0.0
                        best_doc_by_key[key] = d
                        candidate_keys.append(key)
                        candidate_docs.append(d)

            # Optional attribute-to-doc alignment using embeddings (generic, no hardcoding)
            attr_text_full = attributes_to_text(attributes, terms)
            if attr_text_full:
                try:
                    from langchain_openai import OpenAIEmbeddings
                    import math

                    emb = OpenAIEmbeddings(
                        model=os.getenv(
                            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
                        )
                    )

                    def cosine(a: list[float], b: list[float]) -> float:
                        if not a or not b or len(a) != len(b):
                            return 0.0
                        dot = sum(x * y for x, y in zip(a, b))
                        na = math.sqrt(sum(x * x for x in a))
                        nb = math.sqrt(sum(y * y for y in b))
                        if na == 0 or nb == 0:
                            return 0.0
                        return dot / (na * nb)

                    attr_emb = emb.embed_query(attr_text_full)

                    # Build longer descriptors so key phrases (e.g., Teenage Guys Room Ideas) are seen
                    doc_descs: list[str] = []
                    for d in candidate_docs:
                        title = str(getattr(d, "metadata", {}).get("title", ""))
                        snippet = (d.page_content or "")[:1200]
                        doc_descs.append(f"{title}. {snippet}")

                    doc_embs = emb.embed_documents(doc_descs)

                    # Term buckets for generic bonuses/penalties
                    must_terms = []
                    avoid_terms = []
                    explicit_audience = False
                    audience_targets: list[str] = []
                    if isinstance(terms, dict):
                        mt = terms.get("must_have")
                        at = terms.get("avoid")
                        if isinstance(mt, (list, tuple)):
                            must_terms = [str(x).lower() for x in mt]
                        if isinstance(at, (list, tuple)):
                            avoid_terms = [str(x).lower() for x in at]
                    # Determine if Router set a concrete audience (guards penalties/floors)
                    aud = None
                    if isinstance(attributes, dict):
                        aud = attributes.get("audience")
                        # treat any explicit audience value as signal
                        if isinstance(aud, (list, tuple)) and len(aud) > 0:
                            explicit_audience = True
                            audience_targets = [str(x).lower() for x in aud]
                        elif isinstance(aud, str) and aud.strip():
                            explicit_audience = True
                            audience_targets = [aud.lower()]

                    # Combine scores with alignment and generic adjustments
                    gamma = float(os.getenv("ALIGNMENT_WEIGHT", "0.6"))
                    # Tighten audience alignment gate when audience is present to reduce mismatches
                    # Default slightly positive threshold; can be tuned via env
                    align_min = float(os.getenv("ALIGNMENT_MIN", "0.12"))
                    must_bonus = float(os.getenv("MUST_HAVE_BONUS", "0.15"))
                    avoid_pen = float(os.getenv("AVOID_PENALTY", "0.2"))
                    combined: list[tuple[float, object]] = []
                    align_by_doc: dict[object, float] = {}
                    for i, d in enumerate(candidate_docs):
                        key = candidate_keys[i]
                        rrf_score = scores.get(key, 0.0)
                        align = cosine(attr_emb, doc_embs[i])
                        align_by_doc[d] = float(align)
                        # Text for term checks
                        title = str(getattr(d, "metadata", {}).get("title", "")).lower()
                        content = (d.page_content or "").lower()
                        text = title + "\n" + content
                        # Bonuses and penalties
                        bonus = 0.0
                        if must_terms and any(t in text for t in must_terms):
                            bonus += must_bonus
                        # Apply avoid penalties only when audience is explicitly set
                        if (
                            explicit_audience
                            and avoid_terms
                            and any(t in text for t in avoid_terms)
                        ):
                            bonus -= avoid_pen

                        # Note: no hardcoded audience/age boosts. Generic bonuses come only from Router-provided terms.

                        final = rrf_score + gamma * align + bonus
                        combined.append((final, d))

                    combined.sort(key=lambda x: x[0], reverse=True)
                    reranked = [d for _, d in combined]
                    # Attach alignment scores to document metadata for downstream evidence
                    for d in reranked:
                        try:
                            meta = getattr(d, "metadata", None)
                            if isinstance(meta, dict):
                                meta["alignment"] = float(align_by_doc.get(d, 0.0))
                        except Exception:
                            pass

                    # Optional: drop very low-alignment docs if requested
                    if explicit_audience and align_min > 0.0:
                        # Recompute alignments map for filtering
                        # Note: reuse doc_embs
                        keep: list[object] = []
                        for i, d in enumerate(candidate_docs):
                            a = cosine(attr_emb, doc_embs[i])
                            if a >= align_min:
                                keep.append(d)
                        # Preserve order from combined
                        ordered_keep = [d for d in reranked if d in keep]
                        final_docs = ordered_keep[:k] if ordered_keep else reranked[:k]
                    else:
                        final_docs = reranked[:k]

                    # Apply contradiction filtering (fast path only; LLM gated by env)
                    try:
                        if attributes and final_docs:
                            if self._schema_contradiction is None:
                                from .schema_contradiction_checker import (
                                    SchemaContradictionChecker,
                                )

                                self._schema_contradiction = (
                                    SchemaContradictionChecker()
                                )

                            filtered_docs = []
                            for doc in final_docs:
                                score = self._schema_contradiction.score(
                                    attributes, doc
                                )
                                if score < self._cfg_contradiction_thresh:
                                    filtered_docs.append(doc)

                            if filtered_docs:
                                final_docs = filtered_docs
                                print(
                                    f"[retrieval] contradiction filter: {len(reranked)} -> {len(final_docs)} docs"
                                )
                    except Exception as e:
                        print(f"[retrieval] contradiction filtering failed: {e}")
                        pass

                    return final_docs
                except Exception as _:
                    # If alignment fails, fall back to RRF-only
                    pass

            # Fallback: pure candidate slice
            final_docs = candidate_docs[: max(k, 10)]

            # Apply contradiction filtering as final step (fast path only; LLM gated by env)
            try:
                if attributes and final_docs:
                    if self._schema_contradiction is None:
                        from .schema_contradiction_checker import (
                            SchemaContradictionChecker,
                        )

                        self._schema_contradiction = SchemaContradictionChecker()

                    filtered_docs = []
                    for doc in final_docs:
                        score = self._schema_contradiction.score(attributes, doc)
                        if score < self._cfg_contradiction_thresh:
                            filtered_docs.append(doc)

                    # Only use filtered results if we still have enough documents
                    if filtered_docs:
                        final_docs = filtered_docs
                        print(
                            f"[retrieval] contradiction filter: {len(candidate_docs)} -> {len(final_docs)} docs"
                        )
            except Exception as e:
                print(f"[retrieval] contradiction filtering failed: {e}")
                # Fail gracefully - use unfiltered results
                pass

            return final_docs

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
