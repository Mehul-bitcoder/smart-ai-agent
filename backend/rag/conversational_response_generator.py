"""
Conversational Response Generator

This module generates intelligent, contextual responses based on conversation history,
making the agent truly conversational instead of robotic.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from .conversation_context import ConversationContextManager, ConversationType
import re

logger = logging.getLogger(__name__)


class ConversationalResponseGenerator:
    """Generates intelligent, contextual responses based on conversation context"""

    def __init__(self, context_manager: ConversationContextManager):
        self.context_manager = context_manager
        self.response_templates = self._initialize_response_templates()
        self.contextual_patterns = self._initialize_contextual_patterns()

    def _initialize_response_templates(self) -> Dict[str, List[str]]:
        """Initialize response templates for different conversation types"""
        return {
            "follow_up_cost_budget": [
                "Great question! For the {topic} we discussed, here are the typical costs:\n\n{cost_details}\n\nWhat's your budget range? I can suggest specific options that fit your needs.",
                "Based on our conversation about {topic}, here's what you can expect to spend:\n\n{cost_details}\n\nWould you like me to recommend products within a specific budget range?",
                "For the {topic} ideas we talked about, here's a budget breakdown:\n\n{cost_details}\n\nI can help you find affordable alternatives if needed.",
            ],
            "follow_up_details": [
                "Let me elaborate on the {topic} we discussed:\n\n{detailed_info}\n\nIs there a specific aspect you'd like me to explain further?",
                "Great follow-up! Here are more details about {topic}:\n\n{detailed_info}\n\nWhat would you like to know more about?",
                "I'm happy to provide more details on {topic}:\n\n{detailed_info}\n\nDoes this help clarify things for you?",
            ],
            "follow_up_alternatives": [
                "Great question! Here are some alternatives to the {topic} we discussed:\n\n{alternatives}\n\nWhich of these appeals to you most?",
                "Let me suggest some different approaches for {topic}:\n\n{alternatives}\n\nWould you like me to elaborate on any of these options?",
                "Here are some other ways to approach {topic}:\n\n{alternatives}\n\nWhat aspects are most important to you?",
            ],
            "follow_up_implementation": [
                "Perfect! Let me break down the steps for implementing the {topic} we discussed:\n\n{implementation_steps}\n\nWould you like me to elaborate on any specific step?",
                "Great! Here's how to implement the {topic} ideas:\n\n{implementation_steps}\n\nWhich part would you like me to explain in more detail?",
                "Let me walk you through implementing the {topic}:\n\n{implementation_steps}\n\nDo you have any questions about the process?",
            ],
            "topic_switch": [
                "I'd be happy to help you with {new_topic}! Let me switch gears and focus on that.\n\n{new_topic_info}\n\nWhat specific aspects of {new_topic} would you like to explore?",
                "Great! Let's talk about {new_topic} instead.\n\n{new_topic_info}\n\nWhat would you like to know about {new_topic}?",
                "Absolutely! {new_topic} is a great topic. Let me share some insights:\n\n{new_topic_info}\n\nWhat interests you most about {new_topic}?",
            ],
            "continuation": [
                "Continuing with {topic}, here's what I'd like to add:\n\n{additional_info}\n\nWhat would you like to explore next?",
                "Great! Let me build on what we've discussed about {topic}:\n\n{additional_info}\n\nIs there anything specific you'd like to dive deeper into?",
                "Perfect! Here's more about {topic}:\n\n{additional_info}\n\nWhat aspects would you like to explore further?",
            ],
        }

    def _initialize_contextual_patterns(self) -> Dict[str, Dict[str, Any]]:
        """Initialize patterns for contextual response generation"""
        return {
            "1bhk_design": {
                "cost_details": {
                    "furniture": "₹15,000 - ₹45,000",
                    "storage": "₹5,000 - ₹20,000",
                    "lighting": "₹8,000 - ₹25,000",
                    "decor": "₹5,000 - ₹15,000",
                    "total": "₹30,000 - ₹90,000",
                },
                "implementation_steps": [
                    "1. Plan your space layout (1-2 days)",
                    "2. Choose multi-functional furniture (1 week)",
                    "3. Install storage solutions (2-3 days)",
                    "4. Add lighting and decor (1-2 days)",
                ],
                "alternatives": [
                    "DIY storage solutions using old boxes",
                    "Second-hand furniture for budget savings",
                    "Modular furniture that grows with your needs",
                    "Wall-mounted storage to save floor space",
                ],
            },
            "bathroom_design": {
                "cost_details": {
                    "fixtures": "₹20,000 - ₹60,000",
                    "tiles": "₹15,000 - ₹40,000",
                    "lighting": "₹5,000 - ₹20,000",
                    "accessories": "₹8,000 - ₹25,000",
                    "total": "₹50,000 - ₹150,000",
                },
                "implementation_steps": [
                    "1. Plan your layout and measurements (1 day)",
                    "2. Choose fixtures and materials (1 week)",
                    "3. Install fixtures (3-5 days)",
                    "4. Add lighting and accessories (1-2 days)",
                ],
                "alternatives": [
                    "Refinish existing fixtures instead of replacing",
                    "Use peel-and-stick tiles for quick updates",
                    "Install LED strips for modern lighting",
                    "Add plants for natural freshness",
                ],
            },
            "bedroom_design": {
                "cost_details": {
                    "bed": "₹25,000 - ₹80,000",
                    "wardrobe": "₹30,000 - ₹100,000",
                    "lighting": "₹8,000 - ₹25,000",
                    "decor": "₹10,000 - ₹30,000",
                    "total": "₹70,000 - ₹235,000",
                },
                "implementation_steps": [
                    "1. Measure your space and plan layout (1 day)",
                    "2. Choose bed and storage furniture (1 week)",
                    "3. Plan lighting scheme (2-3 days)",
                    "4. Add personal decor touches (1-2 days)",
                ],
                "alternatives": [
                    "Platform beds with built-in storage",
                    "Modular wardrobes for flexibility",
                    "Smart lighting with mood settings",
                    "Textile art for personal expression",
                ],
            },
        }

    def generate_response(
        self,
        user_query: str,
        session_id: str,
        base_response: str,
        intent: str,
        **kwargs,
    ) -> str:
        """Generate a contextual, conversational response"""
        try:
            # Get conversation context
            context = self.context_manager.get_context_for_query(session_id, user_query)

            # Determine response strategy
            if context.get("is_follow_up"):
                return self._generate_follow_up_response(
                    user_query, context, base_response, **kwargs
                )
            elif context.get("conversation_type") == "topic_switch":
                return self._generate_topic_switch_response(
                    user_query, context, base_response, **kwargs
                )
            elif context.get("conversation_type") == "continuation":
                return self._generate_continuation_response(
                    user_query, context, base_response, **kwargs
                )
            else:
                return self._generate_new_topic_response(
                    user_query, context, base_response, **kwargs
                )

        except Exception as e:
            logger.error(f"Error generating conversational response: {e}")
            return base_response

    def _generate_follow_up_response(
        self, user_query: str, context: Dict[str, Any], base_response: str, **kwargs
    ) -> str:
        """Generate response for follow-up questions"""
        follow_up_type = context.get("follow_up_type", "general_follow_up")
        current_topic = context.get("current_topic")

        if not current_topic:
            return base_response

        # Get contextual information for the topic
        topic_info = self.contextual_patterns.get(current_topic, {})

        if follow_up_type == "cost_budget":
            return self._generate_cost_budget_response(
                user_query, context, current_topic, topic_info, base_response
            )
        elif follow_up_type == "details":
            return self._generate_details_response(
                user_query, context, current_topic, topic_info, base_response
            )
        elif follow_up_type == "alternatives":
            return self._generate_alternatives_response(
                user_query, context, current_topic, topic_info, base_response
            )
        elif follow_up_type == "implementation":
            return self._generate_implementation_response(
                user_query, context, current_topic, topic_info, base_response
            )
        else:
            return self._generate_general_follow_up_response(
                user_query, context, current_topic, base_response
            )

    def _generate_cost_budget_response(
        self,
        user_query: str,
        context: Dict[str, Any],
        topic: str,
        topic_info: Dict[str, Any],
        base_response: str,
    ) -> str:
        """Generate response for cost/budget follow-up questions"""
        cost_details = topic_info.get("cost_details", {})

        if not cost_details:
            return base_response

        # Format cost details
        cost_text = ""
        for item, cost in cost_details.items():
            if item != "total":
                cost_text += f"• {item.title()}: {cost}\n"

        if "total" in cost_details:
            cost_text += f"\n• Total budget range: {cost_details['total']}\n"

        # Choose appropriate template
        template = self.response_templates["follow_up_cost_budget"][0]

        response = template.format(
            topic=topic.replace("_", " ").title(), cost_details=cost_text
        )

        # Add personalization based on user preferences
        user_prefs = context.get("user_preferences", {})
        if user_prefs.get("budget_range"):
            budget_info = user_prefs["budget_range"]
            if isinstance(budget_info, dict) and "level" in budget_info:
                if budget_info["level"] == "low":
                    response += "\n\nI notice you're looking for budget-friendly options. I can suggest some affordable alternatives that will still look great!"
                elif budget_info["level"] == "high":
                    response += "\n\nSince you're open to premium options, I can also suggest some luxury alternatives that would elevate your space!"

        return response

    def _generate_details_response(
        self,
        user_query: str,
        context: Dict[str, Any],
        topic: str,
        topic_info: Dict[str, Any],
        base_response: str,
    ) -> str:
        """Generate response for details follow-up questions"""
        # Extract key details from base response
        key_points = self._extract_key_points(base_response)

        if not key_points:
            return base_response

        # Choose appropriate template
        template = self.response_templates["follow_up_details"][0]

        detailed_info = "\n".join(
            [f"• {point}" for point in key_points[:5]]
        )  # Limit to 5 points

        response = template.format(
            topic=topic.replace("_", " ").title(), detailed_info=detailed_info
        )

        return response

    def _generate_alternatives_response(
        self,
        user_query: str,
        context: Dict[str, Any],
        topic: str,
        topic_info: Dict[str, Any],
        base_response: str,
    ) -> str:
        """Generate response for alternatives follow-up questions"""
        alternatives = topic_info.get("alternatives", [])

        if not alternatives:
            return base_response

        # Choose appropriate template
        template = self.response_templates["follow_up_alternatives"][0]

        alternatives_text = "\n".join([f"• {alt}" for alt in alternatives])

        response = template.format(
            topic=topic.replace("_", " ").title(), alternatives=alternatives_text
        )

        # Add personalization based on user preferences
        user_prefs = context.get("user_preferences", {})
        if user_prefs.get("budget_range"):
            budget_info = user_prefs["budget_range"]
            if isinstance(budget_info, dict) and "level" in budget_info:
                if budget_info["level"] == "low":
                    response += "\n\nThese alternatives are specifically chosen to be budget-friendly while maintaining quality and style!"

        return response

    def _generate_implementation_response(
        self,
        user_query: str,
        context: Dict[str, Any],
        topic: str,
        topic_info: Dict[str, Any],
        base_response: str,
    ) -> str:
        """Generate response for implementation follow-up questions"""
        implementation_steps = topic_info.get("implementation_steps", [])

        if not implementation_steps:
            return base_response

        # Choose appropriate template
        template = self.response_templates["follow_up_implementation"][0]

        steps_text = "\n".join(implementation_steps)

        response = template.format(
            topic=topic.replace("_", " ").title(), implementation_steps=steps_text
        )

        return response

    def _generate_general_follow_up_response(
        self, user_query: str, context: Dict[str, Any], topic: str, base_response: str
    ) -> str:
        """Generate response for general follow-up questions"""
        # Reference previous conversation
        previous_query = context.get("previous_query", "")
        previous_response = context.get("previous_response", "")

        if not previous_query or not previous_response:
            return base_response

        # Create contextual response
        response = f"Based on our discussion about {topic.replace('_', ' ').title()}, "

        # Add specific response based on the follow-up
        if "how" in user_query.lower():
            response += "here's how you can approach this:\n\n"
        elif "what" in user_query.lower():
            response += "here's what you need to know:\n\n"
        elif "when" in user_query.lower():
            response += "here's the timeline:\n\n"
        else:
            response += "here's more information:\n\n"

        # Extract key information from base response
        key_info = self._extract_key_information(base_response)
        response += key_info

        # Add conversation continuity
        response += f"\n\nIs there a specific aspect of {topic.replace('_', ' ').title()} you'd like me to elaborate on?"

        return response

    def _generate_topic_switch_response(
        self, user_query: str, context: Dict[str, Any], base_response: str, **kwargs
    ) -> str:
        """Generate response for topic switches"""
        new_topic = context.get("new_topic", "this new topic")
        previous_topic = context.get("previous_topic", "the previous topic")

        # Choose appropriate template
        template = self.response_templates["topic_switch"][0]

        # Get topic information
        topic_info = self.contextual_patterns.get(new_topic, {})
        new_topic_info = self._get_topic_introduction(new_topic, topic_info)

        response = template.format(
            new_topic=new_topic.replace("_", " ").title(), new_topic_info=new_topic_info
        )

        return response

    def _generate_continuation_response(
        self, user_query: str, context: Dict[str, Any], base_response: str, **kwargs
    ) -> str:
        """Generate response for conversation continuations"""
        current_topic = context.get("current_topic", "this topic")

        # Choose appropriate template
        template = self.response_templates["continuation"][0]

        # Extract additional information from base response
        additional_info = self._extract_additional_information(base_response)

        response = template.format(
            topic=current_topic.replace("_", " ").title(),
            additional_info=additional_info,
        )

        return response

    def _generate_new_topic_response(
        self, user_query: str, context: Dict[str, Any], base_response: str, **kwargs
    ) -> str:
        """Generate response for new topics"""
        # For new topics, enhance the base response with conversation starters
        enhanced_response = base_response

        # Add conversation continuity
        if not enhanced_response.endswith((".", "!", "?")):
            enhanced_response += "."

        # Add follow-up questions to keep conversation flowing
        follow_up_questions = [
            "What specific aspects would you like to explore?",
            "Is there anything particular about this that interests you?",
            "What would you like to know more about?",
            "How can I help you with this?",
        ]

        enhanced_response += f"\n\n{follow_up_questions[0]}"

        return enhanced_response

    def _extract_key_points(self, text: str) -> List[str]:
        """Extract key points from response text"""
        # Split by common separators
        separators = ["\n\n", ". ", "! ", "? "]
        points = []

        for separator in separators:
            if separator in text:
                parts = text.split(separator)
                for part in parts:
                    part = part.strip()
                    if len(part) > 20 and not part.startswith("•"):
                        points.append(part)
                break

        return points[:5]  # Limit to 5 points

    def _extract_key_information(self, text: str) -> str:
        """Extract key information from response text"""
        # Get the first few sentences
        sentences = text.split(". ")
        if len(sentences) > 1:
            return ". ".join(sentences[:2]) + "."
        return text

    def _extract_additional_information(self, text: str) -> str:
        """Extract additional information from response text"""
        # Get the middle section of the response
        sentences = text.split(". ")
        if len(sentences) > 2:
            return ". ".join(sentences[1:3]) + "."
        return text

    def _get_topic_introduction(self, topic: str, topic_info: Dict[str, Any]) -> str:
        """Get introduction text for a topic"""
        topic_intros = {
            "1bhk_design": "1BHK apartments require smart space planning and multi-functional furniture to maximize every square foot.",
            "bathroom_design": "Bathroom design focuses on functionality, aesthetics, and creating a spa-like experience in limited space.",
            "bedroom_design": "Bedroom design creates a personal sanctuary that promotes rest, relaxation, and reflects your style.",
            "kitchen_design": "Kitchen design balances functionality, storage, and style to create an efficient cooking and gathering space.",
            "living_room_design": "Living room design creates a welcoming space for family gatherings, entertainment, and relaxation.",
            "color_schemes": "Color schemes set the mood and atmosphere of your space, influencing emotions and visual appeal.",
            "furniture": "Furniture selection combines comfort, style, and functionality to create beautiful, livable spaces.",
            "lighting": "Lighting design creates ambiance, highlights features, and ensures functionality throughout your space.",
            "storage": "Storage solutions help organize your space, reduce clutter, and maintain a clean, functional environment.",
            "budget_design": "Budget design focuses on creating beautiful spaces using cost-effective materials and smart design choices.",
        }

        return topic_intros.get(
            topic,
            f"{topic.replace('_', ' ').title()} involves creating functional and beautiful spaces.",
        )

    def add_conversation_continuity(
        self, response: str, context: Dict[str, Any]
    ) -> str:
        """Add conversation continuity elements to response"""
        if not context.get("is_new_conversation"):
            # Add context reference
            current_topic = context.get("current_topic")
            if current_topic:
                response = f"Great question! {response}"

            # Add follow-up suggestions
            if not response.endswith((".", "!", "?")):
                response += "."

            response += "\n\nWhat would you like to explore next?"

        return response

    def personalize_response(self, response: str, context: Dict[str, Any]) -> str:
        """Personalize response based on user preferences and context"""
        user_prefs = context.get("user_preferences", {})

        # Add personalization based on room type
        if user_prefs.get("room_type"):
            room_type = user_prefs["room_type"]
            response = response.replace("your space", f"your {room_type}")
            response = response.replace("the space", f"your {room_type}")

        # Add personalization based on style preference
        if user_prefs.get("style_preference"):
            style = user_prefs["style_preference"]
            response += f"\n\nI notice you prefer {style} style - I can suggest some {style} alternatives if you'd like!"

        # Add personalization based on budget
        if user_prefs.get("budget_range"):
            budget_info = user_prefs["budget_range"]
            if isinstance(budget_info, dict) and "level" in budget_info:
                budget_level = budget_info["level"]
                if budget_level == "low":
                    response += "\n\nI'll focus on budget-friendly options that still look great!"
                elif budget_level == "high":
                    response += "\n\nI can suggest some premium options that would really elevate your space!"

        return response
