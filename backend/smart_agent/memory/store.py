from __future__ import annotations

from typing import Any, Dict
from threading import RLock
import json
import os


class SessionMemory:
    """Simple in-process session-scoped memory for entities and preferences.

    This is a minimal implementation suitable for smoke tests. Replace with a
    persistent backend (e.g., Redis/SQLite) when needed.
    """

    _instance: "SessionMemory | None" = None
    _lock = RLock()

    def __init__(self) -> None:
        self._by_session: Dict[str, Dict[str, Any]] = {}
        # Global, lightweight trend signals aggregated across sessions
        self._global_trends: Dict[str, Dict[str, float]] = {
            "brand": {},
            "style": {},
            "category": {},
            "room_type": {},
            "color": {},
            "price_bucket": {},
        }
        # Online-learned retrieval weights per route (SPEC/STYLE)
        # Weights are convex (sum to 1). Defaults mirror retriever config.
        self._route_weights: Dict[str, Dict[str, float]] = {
            "STYLE": {"bm25": 0.4, "dense": 0.6},
            "SPEC": {"bm25": 0.6, "dense": 0.4},
        }
        # Persistence
        self._persist_path: str = os.getenv(
            "SESSION_MEMORY_PATH", os.path.join("logs", "session_memory.json")
        )
        self._persistence_enabled: bool = True
        # Attempt to load persisted state
        try:
            self._load_from_disk()
        except Exception:
            # Fail-open; start fresh if load fails
            pass

    @classmethod
    def get(cls) -> "SessionMemory":
        with cls._lock:
            if cls._instance is None:
                cls._instance = SessionMemory()
            return cls._instance

    def _ensure(self, session_id: str) -> Dict[str, Any]:
        if session_id not in self._by_session:
            self._by_session[session_id] = {"entities": {}, "preferences": {}}
        return self._by_session[session_id]

    def get_entities(self, session_id: str) -> Dict[str, Any]:
        return dict(self._ensure(session_id).get("entities", {}))

    def merge_entities(
        self, session_id: str, new_entities: Dict[str, Any]
    ) -> Dict[str, Any]:
        record = self._ensure(session_id)
        cur = dict(record.get("entities", {}))
        for k, v in (new_entities or {}).items():
            if v is None:
                continue
            cur[k] = v
        record["entities"] = cur
        self._save_to_disk_safe()
        return dict(cur)

    def get_preferences(self, session_id: str) -> Dict[str, Any]:
        return dict(self._ensure(session_id).get("preferences", {}))

    def update_preferences(
        self, session_id: str, prefs: Dict[str, Any]
    ) -> Dict[str, Any]:
        record = self._ensure(session_id)
        cur = dict(record.get("preferences", {}))
        for k, v in (prefs or {}).items():
            cur[k] = v
        record["preferences"] = cur
        self._save_to_disk_safe()
        return dict(cur)

    # --- Trend Signals ---
    def record_trend_event(
        self, session_id: str, attributes: Dict[str, Any], weight: float = 1.0
    ) -> None:
        """Record a lightweight trend signal from user behavior (e.g., click/view/purchase).

        Expected keys in attributes: brand, style, category, room_type, color, price_bucket.
        Values should be hashable (str/number). Unknown keys are ignored.
        """
        _ = self._ensure(session_id)
        w = float(weight or 0.0)
        if w == 0.0:
            return
        for key in ("brand", "style", "category", "room_type", "color", "price_bucket"):
            val = attributes.get(key)
            if val is None:
                continue
            try:
                sval = str(val).strip().lower()
                if not sval:
                    continue
                bucket = self._global_trends.setdefault(key, {})
                bucket[sval] = bucket.get(sval, 0.0) + w
            except Exception:
                continue
        self._save_to_disk_safe()

    def get_global_trend_boosts(self) -> Dict[str, Dict[str, float]]:
        """Return a copy of the current global trend weights per attribute key."""
        return {k: dict(v) for k, v in self._global_trends.items()}

    def decay_global_trends(self, factor: float = 0.9, floor: float = 0.01) -> None:
        """Apply multiplicative decay to global trend weights to avoid drift."""
        f = max(0.0, min(1.0, float(factor)))
        fl = max(0.0, float(floor))
        for key, bucket in self._global_trends.items():
            for val, w in list(bucket.items()):
                new_w = w * f
                if new_w <= fl:
                    bucket.pop(val, None)
                else:
                    bucket[val] = new_w
        self._save_to_disk_safe()

    # --- Feedback Learning (adaptive fusion weights) ---
    def get_route_weights(self, route: str) -> Dict[str, float]:
        """Return bm25/dense weights for the given route (e.g., 'SPEC' or 'STYLE')."""
        key = (route or "").upper() or "STYLE"
        w = self._route_weights.get(key)
        if not w:
            w = {"bm25": 0.5, "dense": 0.5}
            self._route_weights[key] = dict(w)
        return dict(w)

    def record_weight_feedback(
        self,
        route: str,
        preferred: str,
        strength: float = 1.0,
        lr: float = 0.05,
    ) -> Dict[str, float]:
        """Update route weights given a feedback event.

        - route: 'SPEC' or 'STYLE'
        - preferred: 'bm25' or 'dense' that the user seemed to like
        - strength: positive scalar signal magnitude
        - lr: learning rate step size
        Returns the updated weights.
        """
        key = (route or "").upper() or "STYLE"
        if key not in self._route_weights:
            self._route_weights[key] = {"bm25": 0.5, "dense": 0.5}
        weights = self._route_weights[key]
        preferred = (preferred or "").lower()
        if preferred not in ("bm25", "dense"):
            return dict(weights)
        try:
            s = max(0.0, float(strength))
            step = s * float(lr)
            # Move weight mass toward the preferred component
            if preferred == "bm25":
                weights["bm25"] = min(0.99, weights.get("bm25", 0.5) + step)
                weights["dense"] = max(0.01, 1.0 - weights["bm25"])
            else:
                weights["dense"] = min(0.99, weights.get("dense", 0.5) + step)
                weights["bm25"] = max(0.01, 1.0 - weights["dense"])
        except Exception:
            pass
        self._save_to_disk_safe()
        return dict(weights)

    # --- Simple public hooks (for UI integration) ---
    def thumbs_feedback(
        self, route: str, positive: bool, strength: float = 1.0
    ) -> Dict[str, float]:
        """Convenience: map thumbs up/down to route weight updates.

        thumbs up → prefer dense for STYLE and bm25 for SPEC by default.
        thumbs down → invert the preferred signal.
        """
        preferred = None
        r = (route or "").upper()
        if r == "STYLE":
            preferred = "dense" if positive else "bm25"
        elif r == "SPEC":
            preferred = "bm25" if positive else "dense"
        else:
            preferred = "dense" if positive else "bm25"
        return self.record_weight_feedback(
            route=r, preferred=preferred, strength=strength
        )

    def product_interaction(
        self, session_id: str, meta: Dict[str, Any], kind: str = "click"
    ) -> None:
        """Record product interactions as trend events.

        kind weights: view=0.2, click=0.5, cart=2.0, purchase=4.0
        Expects product-like metadata with brand_name, style, category, end_use/room_type, colour/color, price or price_bucket.
        """
        weights = {"view": 0.2, "click": 0.5, "cart": 2.0, "purchase": 4.0}
        w = float(weights.get(kind, 0.5))
        attrs = {
            "brand": meta.get("brand_name"),
            "style": meta.get("style"),
            "category": meta.get("category"),
            "room_type": meta.get("end_use") or meta.get("room_type"),
            "color": meta.get("colour") or meta.get("color"),
            "price_bucket": meta.get("price_bucket"),
        }
        # derive price bucket if missing
        if not attrs.get("price_bucket") and meta.get("price") is not None:
            try:
                p = float(
                    str(meta.get("price"))
                    .replace(",", "")
                    .replace("₹", "")
                    .replace("rs.", "")
                    .strip()
                )
                if p > 0:
                    attrs["price_bucket"] = (
                        "low" if p < 2000 else ("mid" if p < 5000 else "high")
                    )
            except Exception:
                pass
        self.record_trend_event(session_id=session_id, attributes=attrs, weight=w)

    # --- Persistence IO ---
    def _save_to_disk_safe(self) -> None:
        if not self._persistence_enabled:
            return
        try:
            os.makedirs(os.path.dirname(self._persist_path), exist_ok=True)
            payload = {
                "by_session": self._by_session,
                "global_trends": self._global_trends,
                "route_weights": self._route_weights,
            }
            tmp_path = self._persist_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp_path, self._persist_path)
        except Exception:
            # Best-effort persistence; ignore errors
            pass

    def _load_from_disk(self) -> None:
        path = self._persist_path
        if not path or not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            self._by_session = dict(data.get("by_session", {}))
            self._global_trends = {
                k: {
                    kk: float(vv)
                    for kk, vv in (data.get("global_trends", {}).get(k, {}).items())
                }
                for k in (
                    "brand",
                    "style",
                    "category",
                    "room_type",
                    "color",
                    "price_bucket",
                )
            }
            self._route_weights = {}
            rw = data.get("route_weights", {}) or {}
            for route, w in rw.items():
                try:
                    b = float(w.get("bm25", 0.5))
                    d = float(w.get("dense", 0.5))
                    s = b + d
                    if s <= 0:
                        b, d = 0.5, 0.5
                    else:
                        b, d = b / s, d / s
                    self._route_weights[str(route).upper()] = {"bm25": b, "dense": d}
                except Exception:
                    self._route_weights[str(route).upper()] = {
                        "bm25": 0.5,
                        "dense": 0.5,
                    }
