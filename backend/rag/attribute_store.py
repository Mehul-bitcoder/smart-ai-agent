from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any, Optional


class AttributeStore:
    """
    Lightweight attribute registry with confidence and provenance.
    JSON-backed for simplicity; can be swapped to SQLite.
    """

    def __init__(self, storage_path: Optional[str] = None):
        root = Path(__file__).resolve().parents[1]
        default_path = root / "data" / "attribute_store.json"
        self._path = Path(storage_path) if storage_path else default_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, Any] = {
            "facet_labels": {},
            "synonyms": {},
            "tag_instances": [],
            "feedback_events": [],
        }
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if self._path.exists():
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
                    return
            except Exception:
                pass
        # Seed from bundled seed file if exists
        seed_path = (
            Path(__file__).resolve().parents[1] / "data" / "attribute_store_seed.json"
        )
        if seed_path.exists():
            try:
                with open(seed_path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
                    self._save()
                    return
            except Exception:
                pass

    def _save(self) -> None:
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    def get_synonyms(self, facet: str) -> Dict[str, List[str]]:
        return dict(self._data.get("synonyms", {}).get(facet, {}))

    def upsert_synonyms(self, facet: str, label: str, synonyms: List[str]) -> None:
        self._data.setdefault("synonyms", {}).setdefault(facet, {}).setdefault(
            label, []
        )
        existing = set(self._data["synonyms"][facet][label])
        for s in synonyms:
            if isinstance(s, str) and s.strip():
                existing.add(s.strip())
        self._data["synonyms"][facet][label] = sorted(existing)
        self._save()

    def register_facet_value(self, facet: str, value: str) -> None:
        self._data.setdefault("facet_labels", {}).setdefault(facet, [])
        labels = set(self._data["facet_labels"][facet])
        if value not in labels:
            labels.add(value)
            self._data["facet_labels"][facet] = sorted(labels)
            self._save()

    def list_facet_values(self, facet: str) -> List[str]:
        return list(self._data.get("facet_labels", {}).get(facet, []))

    def record_tag_instance(
        self,
        doc_id: str,
        title: str,
        facet: str,
        value: str,
        confidence: float,
        source: str,
        timestamp: Optional[str] = None,
    ) -> None:
        event = {
            "doc_id": doc_id,
            "title": title,
            "facet": facet,
            "value": value,
            "confidence": float(confidence),
            "source": source,
        }
        if timestamp:
            event["timestamp"] = timestamp
        self._data.setdefault("tag_instances", []).append(event)
        self.register_facet_value(facet, value)
        self._save()

    def add_feedback(self, doc_id: str, facet: str, value: str, action: str) -> None:
        self._data.setdefault("feedback_events", []).append(
            {"doc_id": doc_id, "facet": facet, "value": value, "action": action}
        )
        self._save()
