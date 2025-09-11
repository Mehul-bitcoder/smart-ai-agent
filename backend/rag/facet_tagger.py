from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Any, Optional

from .attribute_store import AttributeStore


class FacetTagger:
    """
    Pluggable facet tagger:
    - Tier 1: rules/synonyms from AttributeStore
    - Tier 2: embedding-similarity mapping to nearest facet label (optional future)
    - Tier 3: LLM verifier (optional) when confidence is low
    Results are cached via AttributeStore tag_instances.
    """

    def __init__(self, store: Optional[AttributeStore] = None):
        self.store = store or AttributeStore()
        # Lazy inits for embeddings/LLM
        self._embedder = None
        self._llm = None

    @staticmethod
    def _doc_id_from(title: str, content: str) -> str:
        h = hashlib.sha256((title + "::" + content[:512]).encode("utf-8")).hexdigest()
        return h

    def tag(self, title: str, content: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        text = (content or "") + " " + json.dumps(metadata)
        low = text.lower()
        doc_id = self._doc_id_from(title or "", low)

        tags: Dict[str, Any] = {"flags": []}

        # Tier 1: rules/synonyms. Each facet can have multiple labels with synonyms.
        # If none matched, Tier 2 similarity; then Tier 3 LLM verifier.
        def match_synonyms(facet: str, label: str, synonyms: List[str]) -> bool:
            return any(s.lower() in low for s in synonyms if isinstance(s, str))

        # wash_care
        wash_syn = self.store.get_synonyms("wash_care")
        for label, syns in wash_syn.items():
            if match_synonyms("wash_care", label, syns):
                tags["wash_care"] = label
                self.store.record_tag_instance(
                    doc_id, title, "wash_care", label, 0.8, "rules"
                )
                break

        # treatment
        treat_syn = self.store.get_synonyms("treatment")
        for label, syns in treat_syn.items():
            if match_synonyms("treatment", label, syns):
                tags["treatment"] = label
                self.store.record_tag_instance(
                    doc_id, title, "treatment", label, 0.8, "rules"
                )
                if label == "blackout":
                    tags.setdefault("flags", []).append("blackout")
                break

        # audience
        aud_syn = self.store.get_synonyms("audience")
        for label, syns in aud_syn.items():
            if match_synonyms("audience", label, syns):
                tags["audience"] = label
                self.store.record_tag_instance(
                    doc_id, title, "audience", label, 0.7, "rules"
                )
                break

        # orientation
        ori_syn = self.store.get_synonyms("orientation")
        for label, syns in ori_syn.items():
            if match_synonyms("orientation", label, syns):
                tags["orientation"] = label
                self.store.record_tag_instance(
                    doc_id, title, "orientation", label, 0.6, "rules"
                )
                break

        # feature flags
        feat_syn = self.store.get_synonyms("feature_flags")
        for label, syns in feat_syn.items():
            if match_synonyms("feature_flags", label, syns):
                tags.setdefault("flags", []).append(label)
                self.store.record_tag_instance(
                    doc_id, title, "feature_flags", label, 0.7, "rules"
                )

        # Tier 2: embedding similarity mapping for missing facets
        missing_facets = []
        for facet_name in ["wash_care", "treatment", "audience", "orientation"]:
            if facet_name not in tags:
                missing_facets.append(facet_name)
        if missing_facets:
            sim_preds = self._similarity_map(missing_facets, low)
            for facet_name, (label, conf) in sim_preds.items():
                if label and conf >= 0.6:  # threshold
                    tags[facet_name] = label
                    self.store.record_tag_instance(
                        doc_id, title, facet_name, label, conf, "embed"
                    )

        # Tier 3: LLM verifier for still-missing critical facets
        still_missing = [
            f for f in ["wash_care", "treatment"] if f not in tags
        ]  # verify critical ones only
        if still_missing:
            llm_preds = self._llm_verify(still_missing, text)
            for facet_name, (label, conf) in llm_preds.items():
                if label and conf >= 0.7:
                    tags[facet_name] = label
                    self.store.record_tag_instance(
                        doc_id, title, facet_name, label, conf, "llm"
                    )

        return tags

    def _similarity_map(self, facets: List[str], text_low: str):
        """Rudimentary similarity using bag-of-phrases and Jaccard; can be upgraded to embeddings."""
        preds = {}
        words = set(text_low.split())
        for facet in facets:
            best_label, best_score = None, 0.0
            for label, syns in self.store.get_synonyms(facet).items():
                for s in syns:
                    s_tokens = set(s.lower().split())
                    if not s_tokens:
                        continue
                    inter = len(words & s_tokens)
                    union = len(words | s_tokens)
                    score = inter / union if union else 0.0
                    if score > best_score:
                        best_score, best_label = score, label
            preds[facet] = (best_label, best_score)
        return preds

    def _llm_verify(self, facets: List[str], text: str):
        """Use LLM to extract facet values; return {facet: (label, confidence)}. Cached at higher layers."""
        try:
            from .llm_attribute_extractor import LLMAttributeExtractor  # reuse client
        except Exception:
            return {}
        try:
            if self._llm is None:
                self._llm = LLMAttributeExtractor()
            attrs = (
                self._llm.extract(f"Extract only these facets {facets}: {text}") or {}
            )
            out = {}
            for f in facets:
                val = attrs.get(f)
                if isinstance(val, str) and val.strip():
                    out[f] = (val.strip().lower().replace(" ", "_"), 0.8)
            return out
        except Exception:
            return {}
