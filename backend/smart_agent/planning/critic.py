from __future__ import annotations

from typing import Any, Dict, List, Optional

from .types import ExecutionResult, ValidationResult

try:
    from rag.schema_contradiction_checker import SchemaContradictionChecker
except Exception:  # pragma: no cover
    SchemaContradictionChecker = None  # type: ignore


class SmartCritic:
    """Outcome-based validation for Phase 2.

    Rubric:
    - Coverage: Does the response satisfy intent-specific requirements?
    - Evidence alignment: Does it reference or rely on retrieved evidence when applicable?
    - Contradictions: Does content contradict user constraints (e.g., budget) or attributes?
    - Basic quality: Non-empty and sufficiently informative.
    """

    def validate(
        self, result: ExecutionResult, original_query: str
    ) -> ValidationResult:
        final_payload: Optional[Dict[str, Any]] = None
        if isinstance(result.response, dict):
            final_payload = result.response

        analysis: Dict[str, Any] = (
            result.artifacts.get("analysis", {}) if result.artifacts else {}
        )
        intent: str = str(analysis.get("intent", "")).lower()
        entities: Dict[str, Any] = analysis.get("entities", {}) or {}
        retrieved: List[Dict[str, Any]] = (
            result.artifacts.get("retrieved_content", []) if result.artifacts else []
        )

        errors: List[str] = []
        warnings: List[str] = []

        # Basic quality
        text = str((final_payload or {}).get("response", "")).strip()
        if not final_payload:
            errors.append("missing_final_response")
        elif len(text) < 20:
            errors.append("response_too_short")

        # Coverage checks by intent
        coverage_score = 1.0
        if intent == "product_detail":
            # Expect at least one product retrieved OR rich details present
            has_product = any(
                (isinstance(x, dict) and x.get("content_type") == "product")
                for x in retrieved
            )
            has_details_keywords = any(
                k in text.lower()
                for k in ["price", "brand", "material", "warranty", "category", "size"]
            )
            if not (has_product or has_details_keywords):
                errors.append("insufficient_product_evidence")
                coverage_score -= 0.5
            if len(text) < 80:
                warnings.append("thin_product_details")
                coverage_score -= 0.2
        elif intent in ("blog_query", "design_advice"):
            if len(text) < 80:
                warnings.append("thin_explanation")
                coverage_score -= 0.2
        elif intent == "clarify":
            if "?" not in text:
                warnings.append("clarify_without_question")
                coverage_score -= 0.2

        # Evidence alignment: reference retrieved items when applicable
        evidence_score = 1.0
        if retrieved:
            # Heuristic: response should mention at least one retrieved product/blog token
            refs_found = 0
            for item in retrieved[:3]:
                title = str(item.get("title", ""))
                if title and title.lower() in text.lower():
                    refs_found += 1
                    break
            if refs_found == 0 and intent in (
                "product_detail",
                "product_search",
                "warranty_query",
            ):
                warnings.append("no_reference_to_retrieved_items")
                evidence_score -= 0.3
        else:
            if intent in ("product_detail", "product_search") and (
                "show" in original_query.lower() or "product" in original_query.lower()
            ):
                errors.append("no_evidence_for_request")
                evidence_score -= 0.6

        # Contradiction checks (budget and simple schema contradictions)
        contradiction_score = 0.0

        # Budget constraint: if entities.budget.amount with comparator <=, ensure no product exceeds
        budget = entities.get("budget") if isinstance(entities, dict) else None
        try:
            amount = None
            comparator = None
            if isinstance(budget, dict):
                amount = budget.get("amount")
                comparator = budget.get("comparator") or budget.get("op")
            if amount and (
                comparator in ("<=", "lte", "under", "below")
                or str(comparator).lower() == "range"
            ):
                try:
                    max_amt = int(str(amount))
                except Exception:
                    max_amt = None
                if max_amt is not None:
                    for item in retrieved:
                        price_raw = item.get("price")
                        try:
                            price_val = int(str(price_raw).replace(",", ""))
                        except Exception:
                            price_val = None
                        if price_val and price_val > max_amt:
                            contradiction_score += 0.4
                            warnings.append("product_exceeds_budget")
                            break
        except Exception:
            pass

        # Use schema contradiction checker if available
        if SchemaContradictionChecker is not None and entities:
            checker = SchemaContradictionChecker()

            class _Doc:
                def __init__(self, content: str, metadata: Dict[str, Any]):
                    self.page_content = content
                    self.metadata = metadata

            for item in retrieved[:3]:
                content = str(item.get("description") or item.get("content") or "")
                meta = item.get("metadata") or {}
                doc = _Doc(content, meta)
                contradiction_score = max(
                    contradiction_score, checker.score(entities, doc)
                )

        # Aggregate decision
        is_valid = (
            len(errors) == 0
            and coverage_score >= 0.5
            and evidence_score >= 0.4
            and contradiction_score <= 0.7
        )

        feedback_parts: List[str] = []
        if errors:
            feedback_parts.extend(errors)
        if warnings and not errors:
            feedback_parts.append("; ".join(warnings))
        feedback = "; ".join(feedback_parts) if feedback_parts else "ok"

        metrics = {
            "length": len(text),
            "retrieved_items": len(retrieved),
            "coverage_score": round(max(0.0, coverage_score), 2),
            "evidence_score": round(max(0.0, evidence_score), 2),
            "contradiction_score": round(min(1.0, contradiction_score), 2),
            "intent": intent,
        }
        return ValidationResult(is_valid=is_valid, feedback=feedback, metrics=metrics)
