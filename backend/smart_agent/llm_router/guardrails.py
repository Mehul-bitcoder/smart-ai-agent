"""
Minimal code-side validation - all logic moved to LLM router.
"""

from typing import Dict, List, Any, Tuple
from .schemas import ResponseSchema


class TierAGuardrails:
    """
    Minimal code-side validation - only schema and basic numeric checks.
    All business logic validation is handled by the LLM router.
    """

    def __init__(self):
        pass

    def validate_response_schema(
        self, response: Dict[str, Any]
    ) -> Tuple[bool, List[str]]:
        """Minimal schema validation - only basic structure checks"""
        errors = []

        try:
            # Basic structure validation
            if not isinstance(response, dict):
                errors.append("Response must be a dictionary")
                return False, errors

            # Check required fields exist
            required_fields = ["plan", "why", "sources"]
            for field in required_fields:
                if field not in response:
                    errors.append(f"Missing required field: {field}")

            # Check plan is a list
            if "plan" in response and not isinstance(response["plan"], list):
                errors.append("Plan must be a list")

            # Check why is a string
            if "why" in response and not isinstance(response["why"], str):
                errors.append("Why must be a string")

            return len(errors) == 0, errors

        except Exception as e:
            errors.append(f"Schema validation failed: {str(e)}")
            return False, errors

    def validate_basic_checks(self, response: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Minimal basic validation - only numeric and type checks"""
        errors = []

        # Check products have valid prices
        products = response.get("products", [])
        for i, product in enumerate(products):
            if not isinstance(product, dict):
                errors.append(f"Product {i+1} must be a dictionary")
                continue

            price = product.get("price", 0)
            if not isinstance(price, (int, float)) or price < 0:
                errors.append(f"Product {i+1} has invalid price: {price}")

        return len(errors) == 0, errors

    def run_all_checks(self, query: str, response: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run minimal code-side checks only.
        All business logic validation is handled by the LLM router.
        """
        flags = []

        # Schema validation
        schema_valid, schema_errors = self.validate_response_schema(response)
        if not schema_valid:
            flags.extend(schema_errors)

        # Basic checks
        basic_valid, basic_errors = self.validate_basic_checks(response)
        if not basic_valid:
            flags.extend(basic_errors)

        return {
            "passed": len(flags) == 0,
            "flags": flags,
            "schema_valid": schema_valid,
            "basic_valid": basic_valid,
        }
