from __future__ import annotations

import os
from typing import Dict, List

# Ensure environment variables are loaded from project .env before reading OPENAI_API_KEY
try:
    from env_loader import load_environment_vars

    load_environment_vars()
except Exception:
    # If env loader is unavailable, continue with OS env
    pass

try:
    from langchain.docstore.document import Document
except Exception:  # pragma: no cover
    Document = object  # type: ignore


class SchemaContradictionChecker:
    """
    Domain-agnostic contradiction checker that relies on attribute schema
    principles rather than hardcoded value lists.

    Heuristics:
    - For each attribute in attributes, scan document text/metadata for conflicting phrases
      derived from the attribute value (negations/antonyms/simple patterns).
    - For numeric/range-like values, detect explicit violations (e.g., "under 30000" vs price 45000).
    """

    def __init__(self):
        pass

    def score(self, attributes: Dict[str, str], doc: Document) -> float:
        text = (getattr(doc, "page_content", "") or "").lower()
        meta = str(getattr(doc, "metadata", {}) or {}).lower()
        contradiction = 0.0

        # Numeric budget constraints (simple pattern detection)
        budget_keys = [k for k in attributes.keys() if "budget" in k or "price" in k]
        for key in budget_keys:
            raw_val = attributes.get(key)
            value = ""
            try:
                if isinstance(raw_val, dict):
                    # handle structured budgets like {amount: 50000, comparator: "<="}
                    amount = raw_val.get("amount")
                    comp = raw_val.get("comparator") or raw_val.get("op")
                    if amount is not None:
                        value = f"{comp or '<='}{amount}"
                else:
                    value = str(raw_val or "")
                value = value.lower()
            except Exception:
                value = ""
            max_amount = self._parse_under_amount(value)
            if max_amount is not None:
                # Look for numbers in doc that violate the budget
                if self._doc_mentions_price_above(
                    text, max_amount
                ) or self._doc_mentions_price_above(meta, max_amount):
                    contradiction += 0.5

        # Simple direct-value contradiction via negation patterns
        for name, val in attributes.items():
            sval = ""
            try:
                sval = str(val or "").lower()
            except Exception:
                sval = ""
            if not sval or len(sval) < 2:
                continue
            # If doc explicitly mentions the opposite (e.g., "not X")
            if f"not {sval}" in text or f"not {sval}" in meta:
                contradiction += 0.3

        # LLM-based semantic contradiction detection
        contradiction += self._check_llm_contradictions(attributes, text, meta)

        return min(1.0, contradiction)

    @staticmethod
    def _parse_under_amount(value: str) -> int | None:
        # Try to parse intents like "<=50000", "under 30k", "below 40,000", "<= ₹30,000"
        import re

        patterns = [r"<=\s*([0-9,]+)", r"under\s*([0-9,]+)", r"below\s*([0-9,]+)"]
        for p in patterns:
            m = re.search(p, value)
            if m:
                try:
                    amt = int(m.group(1).replace(",", ""))
                    return amt
                except Exception:
                    return None
        return None

    @staticmethod
    def _doc_mentions_price_above(text: str, max_amount: int) -> bool:
        import re

        for m in re.finditer(r"[₹$]?\s*([0-9]{2,7})", text):
            try:
                price = int(m.group(1))
                if price > max_amount:
                    return True
            except Exception:
                continue
        return False

    def _check_llm_contradictions(
        self, attributes: Dict[str, str], text: str, meta: str
    ) -> float:
        """
        Use LLM to detect semantic contradictions between user attributes and document content.
        Returns contradiction score (0.0 to 1.0).
        """
        try:
            # Gate LLM usage via env to avoid slowing hot paths (e.g., retrieval)
            # Set SCHEMA_CONTRA_USE_LLM=true to enable where appropriate (e.g., offline eval)
            if os.getenv("SCHEMA_CONTRA_USE_LLM", "false").lower() != "true":
                return 0.0
            # Skip LLM check if no meaningful attributes
            if not attributes or not any(attributes.values()):
                return 0.0

            # Get OpenAI client
            try:
                from openai import OpenAI

                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    return 0.0  # Fail gracefully without API key
                client = OpenAI(api_key=api_key)
            except ImportError:
                return 0.0  # Fail gracefully without OpenAI

            # Build attributes description
            attr_parts = []
            for name, value in attributes.items():
                if value:
                    if isinstance(value, list):
                        attr_parts.append(f"{name}: {', '.join(map(str, value))}")
                    else:
                        attr_parts.append(f"{name}: {value}")

            if not attr_parts:
                return 0.0

            attributes_text = "; ".join(attr_parts)

            # Extract document title and snippet
            doc_title = meta.split("::")[0] if "::" in meta else meta
            doc_snippet = text[:300] + "..." if len(text) > 300 else text

            # Prompt for contradiction detection
            prompt = f"""You are an expert at detecting semantic contradictions in content retrieval.

USER REQUEST ATTRIBUTES: {attributes_text}

DOCUMENT TITLE: {doc_title}
DOCUMENT CONTENT: {doc_snippet}

Does this document contradict the user's request attributes? Focus on:
- Gender/audience mismatches (e.g., "boy" content vs "girl" content)
- Age group mismatches (e.g., adult vs child content)  
- Style/preference conflicts

Respond with ONLY a number from 0.0 to 1.0:
- 0.0 = No contradiction, content matches attributes well
- 0.5 = Partial contradiction or unclear match
- 1.0 = Strong contradiction, content clearly contradicts attributes

Score:"""

            # Make LLM call with short timeout - using GPT-4 for better semantic understanding
            response = client.chat.completions.create(
                model="gpt-4o-mini",  # Using GPT-4o-mini for better performance/cost balance
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0.1,
                timeout=3.0,  # Slightly longer timeout for GPT-4
            )

            # Parse response
            content = response.choices[0].message.content.strip()
            try:
                score = float(content)
                return max(0.0, min(1.0, score))  # Clamp to valid range
            except ValueError:
                # If LLM didn't return a number, try to extract one
                import re

                numbers = re.findall(r"\d+\.?\d*", content)
                if numbers:
                    return max(0.0, min(1.0, float(numbers[0])))
                return 0.0

        except Exception:
            # Fail gracefully - don't block retrieval if LLM fails
            return 0.0
