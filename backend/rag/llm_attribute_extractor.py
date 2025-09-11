from __future__ import annotations

from typing import Dict, Any, List

import os


class LLMAttributeExtractor:
    """
    Domain-agnostic attribute extractor using an LLM.

    - No hardcoded attribute lists
    - Learns per-query attributes based on natural language cues
    - Returns a flat dict of attribute_name -> value strings
    """

    def __init__(self, model: str | None = None, max_attributes: int = 10):
        # Minimal dependency on OpenAI to stay consistent with the codebase
        try:
            from openai import OpenAI  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                f"OpenAI package not available for LLMAttributeExtractor: {exc}"
            )

        # Ensure env vars are loaded via env_loader before reading key
        try:
            from env_loader import load_environment_vars

            load_environment_vars()
        except Exception:
            pass

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set for LLM attribute extraction")

        self.client = OpenAI()
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.max_attributes = max_attributes

    def extract(
        self, query: str, conversation_context: str | None = None
    ) -> Dict[str, str]:
        # Simple per-process cache to avoid repeated LLM calls for identical inputs
        cache_key = (query or "").strip() + "\n" + (conversation_context or "")
        if not hasattr(self, "_cache"):
            self._cache: Dict[str, Dict[str, str]] = {}
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        prompt = self._build_prompt(query, conversation_context)
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You extract attributes from user queries. "
                            "Return ONLY valid, minified JSON (no markdown fences)."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=300,
            )
            text = completion.choices[0].message.content or "{}"
        except Exception:
            # Fail-closed to empty attributes
            return {}

        # Best-effort JSON parse without strict schema
        try:
            import json

            data = json.loads(text)
            if not isinstance(data, dict):
                return {}
            # Keep only string-ish small values
            cleaned: Dict[str, str] = {}
            for k, v in data.items():
                if len(cleaned) >= self.max_attributes:
                    break
                if isinstance(k, str) and isinstance(v, (str, int, float)):
                    cleaned[k.strip().lower()] = str(v).strip()
            self._cache[cache_key] = cleaned
            return cleaned
        except Exception:
            return {}

    def _build_prompt(self, query: str, conversation_context: str | None) -> str:
        ctx = f"\nContext: {conversation_context}" if conversation_context else ""
        return (
            "Extract any explicit or implicit attributes from this user request.\n"
            "- Be domain-agnostic (do not assume a domain).\n"
            "- Include constraints like budget/price, audience, category/type, features, style, size, brand, material, room, etc., only if present.\n"
            "- Use short snake_case keys.\n"
            "- If unsure, omit the field.\n"
            "- Output strictly a flat JSON object mapping attribute -> value.\n"
            f"Request: {query}{ctx}"
        )
