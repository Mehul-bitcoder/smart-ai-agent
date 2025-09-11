from __future__ import annotations

from typing import Dict, List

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
