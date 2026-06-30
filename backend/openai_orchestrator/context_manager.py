"""
Context Manager for Qwen Orchestrator
Intelligently manages conversation context and history summarization
"""

import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from .prompt_templates import HomeDecorPrompts


@dataclass
class ConversationTurn:
    """Represents a single conversation turn"""

    timestamp: float
    user_query: str
    intent: str
    entities: Dict
    response: str
    evidence_used: List[str]
    products_suggested: List[str]


@dataclass
class ContextSummary:
    """Summarized conversation context"""

    summary: str
    key_entities: Dict
    recent_intents: List[str]
    user_preferences: Dict
    conversation_length: int


class ContextManager:
    """Manages conversation context and history"""

    def __init__(self, max_history_turns: int = 10, max_summary_length: int = 300):
        self.max_history_turns = max_history_turns
        self.max_summary_length = max_summary_length
        self.conversation_history: List[ConversationTurn] = []
        self.prompt_templates = HomeDecorPrompts()
        # Store last offered product options for deterministic selection handling
        # Format: [{"id": str, "title": str}]
        self.last_product_options: List[Dict[str, str]] = []

        # NEW: Enhanced state tracking for Phase 1
        self.selected_product: Optional[Dict[str, Any]] = (
            None  # Currently selected product
        )
        self.conversation_flow: str = "search"  # search, selection, details
        self.last_displayed_products: List[Dict[str, Any]] = (
            []
        )  # Last shown product list

        # Setup logging
        import logging

        self.logger = logging.getLogger("ContextManager")

    def add_turn(
        self,
        user_query: str,
        intent: str,
        entities: Dict,
        response: str,
        evidence_used: List[str] = None,
        products_suggested: List[str] = None,
    ) -> None:
        """Add a new conversation turn"""
        # Extract product names from response if not provided
        if not products_suggested and intent in ["product_detail", "product_search"]:
            # Try to extract product names from the response
            import re

            # Look for product titles in quotes or after colons
            product_matches = re.findall(
                r'["\']([^"\']*?rug[^"\']*?)["\']|([A-Z][A-Z\s\-]+(?:rug|furniture|table|chair|sofa|bed))',
                response,
                re.IGNORECASE,
            )
            if product_matches:
                products_suggested = [
                    match[0] or match[1]
                    for match in product_matches
                    if match[0] or match[1]
                ]

        turn = ConversationTurn(
            timestamp=time.time(),
            user_query=user_query,
            intent=intent,
            entities=entities,
            response=response,
            evidence_used=evidence_used or [],
            products_suggested=products_suggested or [],
        )

        self.conversation_history.append(turn)

        # Keep only recent turns
        if len(self.conversation_history) > self.max_history_turns:
            self.conversation_history = self.conversation_history[
                -self.max_history_turns :
            ]

    def get_context_for_query(self, current_query: str, max_tokens: int = 400) -> str:
        """Get context for current query, using summarization if needed"""
        if not self.conversation_history:
            return ""

        # If history is short, return raw
        raw_history = self._format_raw_history()
        if len(raw_history) <= max_tokens:
            return raw_history

        # Otherwise, use smart summarization
        return self._get_smart_summary(max_tokens)

    def _format_raw_history(self) -> str:
        """Format raw conversation history with entities for context"""
        if not self.conversation_history:
            return ""

        formatted = []
        for turn in self.conversation_history[-5:]:  # Last 5 turns
            # Include user query
            formatted.append(f"User: {turn.user_query}")

            # Include extracted entities for context
            if turn.entities:
                entity_parts = []
                for key, value in turn.entities.items():
                    if value and value not in [None, "null", ""]:
                        if key == "budget" and isinstance(value, dict):
                            # Format budget entity clearly
                            budget_info = f"budget: {value.get('raw', 'N/A')}"
                            if value.get("amount"):
                                budget_info += f" (₹{value['amount']})"
                            entity_parts.append(budget_info)
                        else:
                            entity_parts.append(f"{key}: {value}")

                if entity_parts:
                    formatted.append(f"Extracted: {', '.join(entity_parts)}")

            # Include assistant response (truncated)
            formatted.append(
                f"Assistant: {turn.response[:100]}..."
            )  # Truncate response

            # Add separator for clarity
            formatted.append("---")

        return "\n".join(formatted)

    def _get_smart_summary(self, max_tokens: int) -> str:
        """Generate smart context summary"""
        if not self.conversation_history:
            return ""

        # Extract key information
        key_entities = self._extract_key_entities()
        recent_intents = [turn.intent for turn in self.conversation_history[-3:]]
        user_preferences = self._extract_user_preferences()

        # Create summary
        summary_parts = []

        # Room and style preferences
        if key_entities.get("room"):
            summary_parts.append(f"Focusing on: {key_entities['room']}")
        if key_entities.get("style"):
            summary_parts.append(f"Style preference: {key_entities['style']}")

        # Budget context
        if key_entities.get("budget"):
            budget = key_entities["budget"]
            if budget.get("amount"):
                summary_parts.append(f"Budget: {budget['raw']}")

        # Recent conversation flow
        if recent_intents:
            intent_summary = ", ".join(recent_intents[-2:])  # Last 2 intents
            summary_parts.append(f"Recent: {intent_summary}")

        # User preferences
        if user_preferences:
            pref_summary = ", ".join([f"{k}: {v}" for k, v in user_preferences.items()])
            summary_parts.append(f"Preferences: {pref_summary}")

        summary = ". ".join(summary_parts)

        # Ensure within token limit
        if len(summary) > max_tokens:
            summary = summary[: max_tokens - 3] + "..."

        return summary

    def _extract_key_entities(self) -> Dict:
        """Extract key entities from conversation history"""
        key_entities = {}

        for turn in self.conversation_history:
            if turn.entities:
                for key, value in turn.entities.items():
                    if value and value not in [None, "null", ""]:
                        if key == "budget" and isinstance(value, dict):
                            # Keep budget structure
                            key_entities[key] = value
                        elif key not in key_entities:
                            # Keep first occurrence of other entities
                            key_entities[key] = value

        return key_entities

    def _extract_user_preferences(self) -> Dict:
        """Extract user preferences from conversation"""
        preferences = {}

        # Analyze recent turns for preferences
        for turn in self.conversation_history[-3:]:
            if turn.intent in ["product_search", "design_advice"]:
                if turn.entities.get("style"):
                    preferences["style"] = turn.entities["style"]
                if turn.entities.get("room"):
                    preferences["room"] = turn.entities["room"]
                if turn.entities.get("budget"):
                    preferences["budget"] = turn.entities["budget"]

        return preferences

    # === Deterministic option selection helpers ===
    def save_product_options(self, products: List[Dict[str, str]]) -> None:
        """Save compact list of product options (id, title) for this session."""
        compact = []
        for p in products:
            pid = p.get("id") or p.get("product_id") or ""
            title = p.get("title") or p.get("name") or ""
            if title:
                compact.append({"id": str(pid), "title": str(title)})
        self.last_product_options = compact[:5]

    def get_product_options(self) -> List[Dict[str, str]]:
        """Return last saved product options (id, title)."""
        return list(self.last_product_options)

    def clear_product_options(self) -> None:
        """Clear saved product options after a selection is made."""
        self.last_product_options = []

    def get_last_discussed_product(self) -> Optional[Dict[str, str]]:
        """Get the last product discussed in conversation for contextual references."""
        if not self.conversation_history:
            return None

        # Look for the most recent product_detail or product_search turn
        for turn in reversed(self.conversation_history):
            if (
                turn.intent in ["product_detail", "product_search"]
                and turn.products_suggested
            ):
                # Return the first product mentioned
                if turn.products_suggested:
                    return {"title": turn.products_suggested[0], "intent": turn.intent}
        return None

    def get_context_summary_prompt(self, conversation_history: str) -> str:
        """Get context summary prompt for Qwen"""
        return self.prompt_templates.get_context_summary_prompt(conversation_history)

    def should_summarize(self, conversation_history: str) -> bool:
        """Determine if history should be summarized"""
        return len(conversation_history) > self.max_summary_length

    def get_optimized_context(
        self, query: str, max_tokens: int = 400
    ) -> Tuple[str, bool]:
        """Get optimized context, returning (context, was_summarized)"""
        raw_history = self._format_raw_history()

        if len(raw_history) <= max_tokens:
            return raw_history, False

        # Use smart summarization
        summary = self._get_smart_summary(max_tokens)
        return summary, True

    def clear_history(self) -> None:
        """Clear conversation history"""
        self.conversation_history.clear()

    def get_conversation_stats(self) -> Dict:
        """Get conversation statistics"""
        if not self.conversation_history:
            return {"total_turns": 0, "duration": 0, "intents": {}}

        total_turns = len(self.conversation_history)
        duration = (
            self.conversation_history[-1].timestamp
            - self.conversation_history[0].timestamp
        )

        # Count intents
        intents = {}
        for turn in self.conversation_history:
            intents[turn.intent] = intents.get(turn.intent, 0) + 1

        return {
            "total_turns": total_turns,
            "duration": round(duration, 2),
            "intents": intents,
        }

    def get_conversation_history(self) -> List[Dict[str, Any]]:
        """Get conversation history as list of dictionaries for router context"""
        history = []
        for turn in self.conversation_history[-5:]:  # Last 5 turns
            history.append(
                {
                    "timestamp": turn.timestamp,
                    "user_query": turn.user_query,
                    "intent": turn.intent,
                    "entities": turn.entities,
                    "response": turn.response,
                    "evidence_used": turn.evidence_used,
                    "products_suggested": turn.products_suggested,
                }
            )
        return history

    def extract_entities(self, query: str) -> Dict[str, Any]:
        """Extract entities from query for router context"""
        # Simple entity extraction - can be enhanced later
        entities = {}
        query_lower = query.lower()

        # Room types
        room_patterns = {
            "living_room": ["living room", "lounge", "sitting room"],
            "bedroom": [
                "bedroom",
                "master bedroom",
                "guest room",
                "teenage boy room",
                "boy room",
            ],
            "kitchen": ["kitchen", "cooking area"],
            "bathroom": ["bathroom", "washroom", "toilet"],
            "dining": ["dining room", "dining area"],
        }

        for room_type, patterns in room_patterns.items():
            if any(pattern in query_lower for pattern in patterns):
                entities["room_type"] = room_type
                break

        # Style preferences
        style_patterns = {
            "modern": ["modern", "contemporary", "minimalist"],
            "traditional": ["traditional", "classic", "vintage"],
            "scandinavian": ["scandinavian", "nordic", "hygge"],
            "bohemian": ["bohemian", "boho", "eclectic"],
        }

        for style, patterns in style_patterns.items():
            if any(pattern in query_lower for pattern in patterns):
                entities["style"] = style
                break

        # Budget constraints
        import re

        budget_patterns = [
            r"under\s+(\d+)",
            r"below\s+(\d+)",
            r"less\s+than\s+(\d+)",
            r"budget\s+(\d+)",
            r"(\d+)\s*[kK]",
        ]

        for pattern in budget_patterns:
            match = re.search(pattern, query_lower)
            if match:
                amount = int(match.group(1))
                if "k" in pattern or "K" in pattern:
                    amount *= 1000
                entities["budget"] = amount
                break

        return entities

    def add_interaction(self, query: str, response: Dict[str, Any]) -> None:
        """Add interaction for router context"""
        # Extract basic info from response
        intent = response.get("intent", "unknown")
        entities = response.get("entities", {})
        response_text = response.get("message", "")

        # Add turn using existing method
        self.add_turn(
            user_query=query,
            intent=intent,
            entities=entities,
            response=response_text,
            evidence_used=[],
            products_suggested=[],
        )

    def propagate_entities(self, current_entities: Dict[str, Any]) -> Dict[str, Any]:
        """
        Propagate entities from previous queries to the current query if the current query is incomplete.

        Args:
            current_entities: The entities extracted from the current query.

        Returns:
            A dictionary of entities with propagated values from previous queries.
        """
        if not self.conversation_history:
            return current_entities

        # Get the most recent turn with entities
        recent_turn = None
        for turn in reversed(self.conversation_history):
            if turn.entities:
                recent_turn = turn
                break

        if not recent_turn:
            return current_entities

        # Propagate entities
        for key, value in recent_turn.entities.items():
            # Only propagate if current entity is None, empty, or "null"
            # Don't overwrite valid values (including 0 for budget amounts)
            if key not in current_entities or current_entities[key] in [
                None,
                "null",
                "",
            ]:
                if value and value not in [None, "null", ""]:
                    current_entities[key] = value

        return current_entities

    # NEW: Phase 1 Handling Rules
    def set_selected_product(self, product: Dict[str, Any]) -> None:
        """Set the currently selected product"""
        self.selected_product = product
        self.conversation_flow = "details"
        self.logger.info(
            f"[CONTEXT] Selected product: {product.get('title', 'Unknown')}"
        )

    def clear_selected_product(self) -> None:
        """Clear the currently selected product"""
        self.selected_product = None
        self.conversation_flow = "search"
        self.logger.info("[CONTEXT] Cleared selected product")

    def set_displayed_products(self, products: List[Dict[str, Any]]) -> None:
        """Set the last displayed product list"""
        self.last_displayed_products = products[:5]  # Keep only first 5
        self.conversation_flow = "selection"
        self.logger.info(f"[CONTEXT] Set {len(products)} displayed products")

    def clear_displayed_products(self) -> None:
        """Clear the last displayed product list and reset flow to search."""
        self.last_displayed_products = []
        self.conversation_flow = "search"
        self.logger.info("[CONTEXT] Cleared displayed products")

    def get_product_by_reference(self, reference: str) -> Optional[Dict[str, Any]]:
        """Get product by reference (first, second, etc.)"""
        if not self.last_displayed_products:
            return None

        reference_lower = reference.lower()
        if "first" in reference_lower or "1" in reference_lower:
            return (
                self.last_displayed_products[0]
                if len(self.last_displayed_products) > 0
                else None
            )
        elif "second" in reference_lower or "2" in reference_lower:
            return (
                self.last_displayed_products[1]
                if len(self.last_displayed_products) > 1
                else None
            )
        elif "third" in reference_lower or "3" in reference_lower:
            return (
                self.last_displayed_products[2]
                if len(self.last_displayed_products) > 2
                else None
            )

        return None

    def should_reset_context(self, intent: str) -> bool:
        """Determine if context should be reset based on new intent"""
        # Reset context for new searches
        if intent == "product_search":
            return True
        # Keep context for follow-up queries
        return False

    # === Phase 2: Smart Product Selection Patterns ===
    def detect_product_selection_pattern(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Detect various product selection patterns in user queries.

        Patterns:
        - "this one", "this product", "it", "that one"
        - "the first option", "second option", "option 1"
        - "tell me about [product name]"
        - "more details about [product]"
        """
        query_lower = query.lower().strip()

        # Pattern 1: Deictic references (this, that, it)
        deictic_patterns = [
            "this one",
            "this product",
            "this rug",
            "this furniture",
            "that one",
            "that product",
            "that rug",
            "that furniture",
            "it",
            "about it",
            "does it",
            "tell me about it",
        ]

        if any(pattern in query_lower for pattern in deictic_patterns):
            if self.selected_product:
                return {
                    "type": "deictic_reference",
                    "product": self.selected_product,
                    "confidence": "high",
                }
            elif self.last_displayed_products:
                # If no selected product but we have displayed products, assume first one
                return {
                    "type": "deictic_reference",
                    "product": self.last_displayed_products[0],
                    "confidence": "medium",
                }

        # Pattern 2: Ordinal references (first, second, third)
        ordinal_patterns = [
            r"first\s+(?:option|one|product|rug|furniture)",
            r"second\s+(?:option|one|product|rug|furniture)",
            r"third\s+(?:option|one|product|rug|furniture)",
            r"1st\s+(?:option|one|product|rug|furniture)",
            r"2nd\s+(?:option|one|product|rug|furniture)",
            r"3rd\s+(?:option|one|product|rug|furniture)",
        ]

        import re

        for pattern in ordinal_patterns:
            match = re.search(pattern, query_lower)
            if match:
                if "first" in pattern or "1st" in pattern:
                    product = (
                        self.last_displayed_products[0]
                        if self.last_displayed_products
                        else None
                    )
                elif "second" in pattern or "2nd" in pattern:
                    product = (
                        self.last_displayed_products[1]
                        if len(self.last_displayed_products) > 1
                        else None
                    )
                elif "third" in pattern or "3rd" in pattern:
                    product = (
                        self.last_displayed_products[2]
                        if len(self.last_displayed_products) > 2
                        else None
                    )

                if product:
                    return {
                        "type": "ordinal_reference",
                        "product": product,
                        "confidence": "high",
                    }

        # Pattern 3: Explicit product name references
        if self.last_displayed_products:
            for product in self.last_displayed_products:
                title = product.get("title", "").lower()
                if title and title in query_lower:
                    return {
                        "type": "explicit_reference",
                        "product": product,
                        "confidence": "high",
                    }

        return None

    def handle_product_selection(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Handle product selection and update conversation state.
        Returns the selected product if successful.
        """
        selection = self.detect_product_selection_pattern(query)

        if selection:
            product = selection["product"]
            self.set_selected_product(product)
            self.logger.info(
                f"[PRODUCT_SELECTION] Selected: {product.get('title', 'Unknown')} via {selection['type']}"
            )
            return product

        return None

    # === Phase 3: Conversation Flow Management ===
    def get_conversation_state(self) -> Dict[str, Any]:
        """Get current conversation state for LLM context"""
        return {
            "flow": self.conversation_flow,
            "selected_product": (
                self.selected_product.get("title") if self.selected_product else None
            ),
            "displayed_products_count": len(self.last_displayed_products),
            "last_intent": (
                self.conversation_history[-1].intent
                if self.conversation_history
                else None
            ),
            "context_age": len(self.conversation_history),
        }

    def should_transition_flow(self, intent: str, query: str) -> Tuple[bool, str]:
        """
        Determine if conversation flow should transition.
        Returns (should_transition, new_flow)
        """
        current_flow = self.conversation_flow

        # Flow transitions based on intent and context
        if intent == "product_search":
            if current_flow != "search":
                return True, "search"

        elif intent == "product_detail":
            # If we're in search mode and have displayed products, transition to selection
            if current_flow == "search" and self.last_displayed_products:
                return True, "selection"
            # If we're in selection mode and have a selected product, transition to details
            elif current_flow == "selection" and self.selected_product:
                return True, "details"
            # If we're in search mode but no products displayed yet, stay in search
            elif current_flow == "search" and not self.last_displayed_products:
                return False, current_flow

        # Special case: user explicitly wants to see more products
        query_lower = query.lower()
        if any(
            phrase in query_lower
            for phrase in ["show more", "other options", "different", "another"]
        ):
            if current_flow in ["selection", "details"]:
                return True, "search"

        return False, current_flow

    def update_conversation_flow(self, intent: str, query: str) -> str:
        """
        Update conversation flow based on current state and user intent.
        Returns the new flow state.
        """
        should_transition, new_flow = self.should_transition_flow(intent, query)

        if should_transition:
            old_flow = self.conversation_flow
            self.conversation_flow = new_flow

            # Clear context when transitioning to search
            if new_flow == "search":
                self.clear_selected_product()

            self.logger.info(f"[FLOW_TRANSITION] {old_flow} → {new_flow}")

        return self.conversation_flow

    def get_flow_aware_context(self, query: str, max_tokens: int = 400) -> str:
        """
        Get context that's aware of current conversation flow.
        """
        base_context = self.get_context_for_query(query, max_tokens)

        # Add flow-specific context
        flow_context = []

        if self.conversation_flow == "selection" and self.last_displayed_products:
            product_list = ", ".join(
                [p.get("title", "") for p in self.last_displayed_products[:3]]
            )
            flow_context.append(f"User is choosing from: {product_list}")

        elif self.conversation_flow == "details" and self.selected_product:
            flow_context.append(
                f"Currently discussing: {self.selected_product.get('title', '')}"
            )

        if flow_context:
            base_context += "\n" + ". ".join(flow_context)

        return base_context

    def is_follow_up_query(self, query: str) -> bool:
        """
        Detect if this is a follow-up query about previously discussed content.
        This method can be enhanced to use LLM-based detection for better accuracy.
        """
        if not self.conversation_history:
            return False

        query_lower = query.lower()

        # Follow-up indicators
        follow_up_indicators = [
            "what about",
            "how about",
            "tell me more",
            "more details",
            "explain",
            "describe",
            "show me",
            "can you show",
            "this one",
            "that one",
            "it",
            "about it",
        ]

        # Check if query contains follow-up indicators
        has_follow_up_indicators = any(
            indicator in query_lower for indicator in follow_up_indicators
        )

        # Additional context: if we have a selected product or displayed products,
        # queries like "this one" are likely follow-ups
        has_context = bool(self.selected_product or self.last_displayed_products)

        # Query is very short (likely a follow-up)
        is_short_query = len(query.strip()) <= 15

        # If query has follow-up indicators, it's definitely a follow-up
        if has_follow_up_indicators:
            return True

        # If we have context and it's a short query, it's likely a follow-up
        if has_context and is_short_query:
            return True

        return False

    def detect_follow_up_with_llm(
        self, query: str, conversation_context: str = ""
    ) -> bool:
        """
        Use LLM to intelligently detect if this is a follow-up query.
        This provides much better accuracy than hardcoded patterns.

        Args:
            query: Current user query
            conversation_context: Recent conversation context

        Returns:
            True if this is a follow-up query, False otherwise
        """
        # If no conversation history, definitely not a follow-up
        if not self.conversation_history:
            return False

        # Prepare context for LLM analysis
        context_parts = []

        # Add conversation flow context
        if self.conversation_flow != "search":
            context_parts.append(f"Conversation state: {self.conversation_flow}")

        # Add selected product context
        if self.selected_product:
            context_parts.append(
                f"Currently discussing: {self.selected_product.get('title', '')}"
            )

        # Add displayed products context
        if self.last_displayed_products:
            product_list = ", ".join(
                [p.get("title", "") for p in self.last_displayed_products[:3]]
            )
            context_parts.append(f"Recently shown products: {product_list}")

        # Add conversation context if provided
        if conversation_context:
            context_parts.append(f"Recent conversation: {conversation_context}")

        # Combine context
        full_context = (
            ". ".join(context_parts) if context_parts else "No specific context"
        )

        # Create prompt for LLM analysis
        prompt = f"""
        Analyze if the following user query is a follow-up to the previous conversation.
        
        Context:
        {full_context}
        
        User Query: "{query}"
        
        A follow-up query is one that:
        1. References previously discussed content (products, topics, etc.)
        2. Asks for more details about something already mentioned
        3. Uses pronouns like "it", "this", "that" to refer to previous content
        4. Is a continuation of the current conversation topic
        5. Would be unclear without the conversation context
        
        Examples of follow-up queries:
        - "tell me more about it"
        - "what about the first option?"
        - "does it come in other colors?"
        - "show me something similar"
        
        Examples of new queries (not follow-ups):
        - "I need a new sofa"
        - "What's the best rug for a living room?"
        - "Show me dining tables"
        
        Determine if this is a follow-up query. Respond with only "YES" or "NO".
        """

        # Note: This method should be called from the orchestrator that has access to the LLM
        # For now, we'll use the basic detection as fallback
        # The orchestrator can override this with actual LLM calls

        return self.is_follow_up_query(query)  # Fallback to basic detection

    def get_conversation_summary_for_llm(self) -> str:
        """
        Generate a conversation summary optimized for LLM context.
        """
        if not self.conversation_history:
            return ""

        # Get recent context
        recent_turns = self.conversation_history[-3:]
        summary_parts = []

        # Add flow context
        if self.conversation_flow != "search":
            summary_parts.append(f"Conversation state: {self.conversation_flow}")

        # Add selected product context
        if self.selected_product:
            summary_parts.append(
                f"Selected product: {self.selected_product.get('title', '')}"
            )

        # Add recent conversation highlights
        for turn in recent_turns:
            if turn.intent in ["product_search", "product_detail"]:
                summary_parts.append(f"User asked about: {turn.user_query[:50]}...")

        return ". ".join(summary_parts)


# Convenience function for quick context management
def get_optimized_context(
    query: str, history: str, max_tokens: int = 400
) -> Tuple[str, bool]:
    """Quick function to get optimized context"""
    manager = ContextManager()
    return manager.get_optimized_context(query, max_tokens)
