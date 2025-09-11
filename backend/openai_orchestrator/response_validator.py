"""
Response Validator for Qwen Orchestrator
Enforces schema compliance, fixes common JSON issues, and provides fallback parsing
"""

import json
import re
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ValidationResult:
    """Result of response validation"""

    is_valid: bool
    cleaned_data: Dict[str, Any]
    validation_errors: list
    confidence_score: float
    needs_fallback: bool


class ResponseValidator:
    """Validates and cleans Qwen model outputs"""

    def __init__(self):
        self.required_intent_fields = ["intent", "confidence", "entities"]
        self.required_entity_fields = [
            "room",
            "style",
            "product_type",
            "color",
            "size",
            "material",
            "brand",
            "competitor",
            "warranty",
        ]
        self.required_budget_fields = ["raw", "amount", "currency", "comparator"]

    def validate_unified_analysis(self, response_text: str) -> ValidationResult:
        """Validate unified analysis response"""
        errors = []
        cleaned_data = {}

        # Try to parse JSON
        try:
            parsed = self._parse_json(response_text)
            if not parsed:
                return ValidationResult(
                    is_valid=False,
                    cleaned_data={},
                    validation_errors=["Failed to parse JSON"],
                    confidence_score=0.0,
                    needs_fallback=True,
                )
            cleaned_data = parsed
        except Exception as e:
            errors.append(f"JSON parsing failed: {str(e)}")
            return ValidationResult(
                is_valid=False,
                cleaned_data={},
                validation_errors=errors,
                confidence_score=0.0,
                needs_fallback=True,
            )

        # Validate required fields
        for field in self.required_intent_fields:
            if field not in cleaned_data:
                errors.append(f"Missing required field: {field}")
                cleaned_data[field] = self._get_default_value(field)

        # Validate intent
        valid_intents = [
            "greeting",
            "help",
            "category_list",
            "blog_query",
            "product_search",
            "budget_query",
            "product_detail",
            "warranty_query",
            "competitor_redirect",
            "clarify",
            "design_advice",
            "invalid",
        ]

        if "intent" in cleaned_data:
            if cleaned_data["intent"] not in valid_intents:
                errors.append(f"Invalid intent: {cleaned_data['intent']}")
                cleaned_data["intent"] = "blog_query"  # Safe fallback

        # Validate confidence
        if "confidence" in cleaned_data:
            try:
                conf = float(cleaned_data["confidence"])
                if not 0.0 <= conf <= 1.0:
                    errors.append(f"Confidence out of range: {conf}")
                    cleaned_data["confidence"] = 0.8  # Safe default
                else:
                    cleaned_data["confidence"] = conf  # Store the converted float
            except (ValueError, TypeError):
                errors.append("Invalid confidence value")
                cleaned_data["confidence"] = 0.8

        # Validate entities
        if "entities" in cleaned_data:
            cleaned_data["entities"] = self._validate_entities(cleaned_data["entities"])

        # Validate decision fields
        intent = cleaned_data.get("intent", "")
        if "decision" not in cleaned_data:
            cleaned_data["decision"] = self._get_default_decision(intent)
        else:
            cleaned_data["decision"] = self._validate_decision(
                cleaned_data["decision"], intent
            )

        # Add missing optional fields with smart defaults
        if "needs_clarification" not in cleaned_data:
            # If intent is "clarify", then needs_clarification should be True
            cleaned_data["needs_clarification"] = (
                cleaned_data.get("intent") == "clarify"
            )
        if "clarify_question" not in cleaned_data:
            cleaned_data["clarify_question"] = ""

        # Calculate confidence score
        confidence_score = self._calculate_confidence(cleaned_data, errors)

        return ValidationResult(
            is_valid=len(errors) == 0,
            cleaned_data=cleaned_data,
            validation_errors=errors,
            confidence_score=confidence_score,
            needs_fallback=len(errors) > 2,  # Fallback if too many errors
        )

    def _parse_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Parse JSON with fallback cleaning"""
        # Try direct JSON parsing first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown or other formatting
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

        # Try to fix common issues
        cleaned_text = self._clean_json_text(text)
        try:
            return json.loads(cleaned_text)
        except json.JSONDecodeError:
            return None

    def _clean_json_text(self, text: str) -> str:
        """Clean common JSON formatting issues"""
        # Remove markdown code blocks
        text = re.sub(r"```json\s*", "", text)
        text = re.sub(r"```\s*", "", text)

        # Fix common string issues
        text = text.replace('"null"', "null")  # "null" → null
        text = text.replace("'", '"')  # Single quotes → double quotes

        # Fix missing quotes around keys
        text = re.sub(r"(\w+):", r'"\1":', text)

        return text.strip()

    def _validate_entities(self, entities: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and clean entity fields"""
        cleaned_entities = {}

        # Ensure all required entity fields exist
        for field in self.required_entity_fields:
            if field in entities and entities[field] not in [None, "null", ""]:
                cleaned_entities[field] = entities[field]
            else:
                cleaned_entities[field] = None

        # Special handling for budget
        if "budget" in entities and entities["budget"]:
            cleaned_entities["budget"] = self._validate_budget(entities["budget"])
        else:
            cleaned_entities["budget"] = self._get_default_budget()

        return cleaned_entities

    def _validate_budget(self, budget: Any) -> Dict[str, Any]:
        """Validate and clean budget structure"""
        if not isinstance(budget, dict):
            return self._get_default_budget()

        cleaned_budget = {}

        # Ensure all required budget fields
        for field in self.required_budget_fields:
            if field in budget and budget[field] not in [None, "null", ""]:
                cleaned_budget[field] = budget[field]
            else:
                cleaned_budget[field] = self._get_default_budget_value(field)

        # Handle optional min/max for range
        if cleaned_budget.get("comparator") == "range":
            if "min" not in budget or "max" not in budget:
                cleaned_budget["comparator"] = "eq"  # Fallback to exact
                cleaned_budget["min"] = None
                cleaned_budget["max"] = None
            else:
                cleaned_budget["min"] = budget.get("min")
                cleaned_budget["max"] = budget.get("max")
        else:
            cleaned_budget["min"] = None
            cleaned_budget["max"] = None

        return cleaned_budget

    def _validate_decision(self, decision: Any, intent: str = "") -> Dict[str, Any]:
        """Validate decision fields"""
        if not isinstance(decision, dict):
            return self._get_default_decision(intent)

        cleaned_decision = {}

        # Primary source should be intent-driven
        if intent == "product_search":
            cleaned_decision["primary_source"] = "products"
        else:
            cleaned_decision["primary_source"] = "blogs"

        # Product suggestion allowed
        if "product_suggestion_allowed" in decision:
            cleaned_decision["product_suggestion_allowed"] = bool(
                decision["product_suggestion_allowed"]
            )
        else:
            cleaned_decision["product_suggestion_allowed"] = False

        # Reason
        if "reason" in decision and decision["reason"]:
            cleaned_decision["reason"] = str(decision["reason"])
        else:
            cleaned_decision["reason"] = "default"

        return cleaned_decision

    def _get_default_value(self, field: str) -> Any:
        """Get default value for missing fields"""
        defaults = {
            "intent": "blog_query",
            "confidence": 0.8,
            "entities": {},
            "needs_clarification": False,
            "clarify_question": "",
        }
        return defaults.get(field, None)

    def _get_default_budget(self) -> Dict[str, Any]:
        """Get default budget structure"""
        return {
            "raw": None,
            "amount": None,
            "currency": None,
            "comparator": None,
            "min": None,
            "max": None,
        }

    def _get_default_budget_value(self, field: str) -> Any:
        """Get default value for budget fields"""
        defaults = {"raw": None, "amount": None, "currency": None, "comparator": None}
        return defaults.get(field, None)

    def _get_default_decision(self, intent: str = "") -> Dict[str, Any]:
        """Get default decision structure"""
        primary_source = "products" if intent == "product_search" else "blogs"
        return {
            "primary_source": primary_source,
            "product_suggestion_allowed": False,
            "reason": "default",
        }

    def _calculate_confidence(self, data: Dict[str, Any], errors: list) -> float:
        """Calculate confidence score based on data quality"""
        # Ensure confidence is always a float
        raw_confidence = data.get("confidence", 0.8)
        if isinstance(raw_confidence, str):
            try:
                base_confidence = float(raw_confidence)
            except (ValueError, TypeError):
                base_confidence = 0.8
        else:
            base_confidence = float(raw_confidence)

        # Reduce confidence for validation errors
        error_penalty = min(len(errors) * 0.1, 0.3)

        # Reduce confidence for missing critical fields
        missing_penalty = 0.0
        if not data.get("intent"):
            missing_penalty += 0.2
        if not data.get("entities"):
            missing_penalty += 0.1

        final_confidence = max(0.0, base_confidence - error_penalty - missing_penalty)
        return round(final_confidence, 2)

    def validate_response_generation(
        self, response_text: str, max_products: int = 3
    ) -> str:
        """Validate and clean response generation output"""
        # Remove excessive product mentions if present
        if max_products > 0:
            # Simple heuristic: if more than max_products product mentions, truncate
            product_indicators = ["- ", "• ", "1.", "2.", "3.", "4.", "5."]
            lines = response_text.split("\n")
            product_lines = []
            other_lines = []

            for line in lines:
                if any(indicator in line for indicator in product_indicators):
                    product_lines.append(line)
                else:
                    other_lines.append(line)

            # Keep only max_products product lines
            if len(product_lines) > max_products:
                product_lines = product_lines[:max_products]
                product_lines.append(f"\n[Additional products available on request]")

            response_text = "\n".join(other_lines + product_lines)

        # Ensure response is within reasonable length
        if len(response_text) > 500:  # ~120-180 words
            response_text = response_text[:500] + "..."

        return response_text.strip()


# Convenience function for quick validation
def validate_qwen_response(
    response_text: str, response_type: str = "unified_analysis"
) -> ValidationResult:
    """Quick validation function"""
    validator = ResponseValidator()

    if response_type == "unified_analysis":
        return validator.validate_unified_analysis(response_text)
    else:
        # For response generation, just clean the text
        cleaned_text = validator.validate_response_generation(response_text)
        return ValidationResult(
            is_valid=True,
            cleaned_data={"response": cleaned_text},
            validation_errors=[],
            confidence_score=1.0,
            needs_fallback=False,
        )
