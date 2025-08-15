"""
Conversation Context Management System

This module provides intelligent conversation context tracking, follow-up question detection,
and contextual response generation to make the agent truly conversational.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import re
from enum import Enum

logger = logging.getLogger(__name__)


class ConversationType(Enum):
    NEW_TOPIC = "new_topic"
    FOLLOW_UP = "follow_up"
    CLARIFICATION = "clarification"
    CONTINUATION = "continuation"
    TOPIC_SWITCH = "topic_switch"


@dataclass
class ConversationTurn:
    """Represents a single turn in the conversation"""

    timestamp: datetime
    user_query: str
    bot_response: str
    intent: str
    confidence: float
    extracted_entities: Dict[str, Any] = field(default_factory=dict)
    response_type: str = ""
    context_used: List[str] = field(default_factory=list)


@dataclass
class ConversationContext:
    """Maintains conversation state and context"""

    session_id: str
    current_topic: Optional[str] = None
    previous_topics: List[str] = field(default_factory=list)
    conversation_turns: List[ConversationTurn] = field(default_factory=list)
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    conversation_flow: List[ConversationType] = field(default_factory=list)
    context_window: int = 10  # Number of turns to remember

    def __post_init__(self):
        self.start_time = datetime.now()
        self.last_activity = datetime.now()


class ConversationContextManager:
    """Manages conversation context and provides intelligent context analysis"""

    def __init__(self):
        self.conversations: Dict[str, ConversationContext] = {}
        self.follow_up_patterns = self._initialize_follow_up_patterns()
        self.context_extractors = self._initialize_context_extractors()

    def _initialize_follow_up_patterns(self) -> Dict[str, List[str]]:
        """Initialize patterns that indicate follow-up questions"""
        return {
            "alternatives": [
                r"what else",
                r"other options",
                r"alternatives",
                r"different",
                r"instead",
                r"similar",
                r"like that",
                r"same style",
                r"other choices",
                r"budget alternatives",
                r"cheaper options",
                r"affordable options",
                r"budget.*alternatives",
            ],
            "cost_budget": [
                r"how much",
                r"what.*cost",
                r"price",
                r"expensive",
                r"cheap",
                r"affordable",
                r"cost.*range",
                r"total cost",
                r"what.*price",
                # More specific budget patterns that don't conflict with alternatives
                r"^budget$",
                r"^what.*budget$",
                r"budget.*range",
                r"budget.*cost",
            ],
            "details": [
                r"tell me more",
                r"more details",
                r"explain",
                r"what about",
                r"can you explain",
                r"give me details",
                r"elaborate",
                r"break down",
                r"step by step",
            ],
            "implementation": [
                r"how to",
                r"steps",
                r"process",
                r"procedure",
                r"method",
                r"approach",
                r"technique",
                r"strategy",
                r"plan",
                r"timeline",
            ],
            "personalization": [
                r"for my",
                r"in my",
                r"with my",
                r"about my",
                r"regarding my",
                r"my room",
                r"my space",
                r"my style",
                r"my preference",
            ],
            "style_preference": [
                r"i prefer",
                r"i like",
                r"i want",
                r"i need",
                r"modern style",
                r"traditional style",
                r"contemporary style",
                r"minimalist style",
                r"bohemian style",
                r"scandinavian style",
                r"industrial style",
                r"vintage style",
                r"classic style",
                r"luxury style",
                r"budget style",
            ],
        }

    def _initialize_context_extractors(self) -> Dict[str, callable]:
        """Initialize context extraction functions"""
        return {
            "room_type": self._extract_room_type,
            "style_preference": self._extract_style_preference,
            "budget_range": self._extract_budget_range,
            "urgency": self._extract_urgency,
            "experience_level": self._extract_experience_level,
        }

    def get_or_create_conversation(self, session_id: str) -> ConversationContext:
        """Get existing conversation or create new one"""
        if session_id not in self.conversations:
            self.conversations[session_id] = ConversationContext(session_id=session_id)
            logger.info(f"Created new conversation context for session: {session_id}")

        return self.conversations[session_id]

    def update_conversation(
        self,
        session_id: str,
        user_query: str,
        bot_response: str,
        intent: str,
        confidence: float,
        **kwargs,
    ) -> ConversationContext:
        """Update conversation with new turn"""
        conversation = self.get_or_create_conversation(session_id)

        # Extract entities and context
        extracted_entities = self._extract_entities(user_query)

        # Create new turn
        turn = ConversationTurn(
            timestamp=datetime.now(),
            user_query=user_query,
            bot_response=bot_response,
            intent=intent,
            confidence=confidence,
            extracted_entities=extracted_entities,
            response_type=kwargs.get("response_type", ""),
            context_used=kwargs.get("context_used", []),
        )

        # Update conversation
        conversation.conversation_turns.append(turn)
        conversation.last_activity = datetime.now()

        # Maintain context window
        if len(conversation.conversation_turns) > conversation.context_window:
            conversation.conversation_turns.pop(0)

        # Update current topic
        new_topic = self._extract_topic(user_query, bot_response)
        if new_topic and new_topic != conversation.current_topic:
            if conversation.current_topic:
                conversation.previous_topics.append(conversation.current_topic)
            conversation.current_topic = new_topic

        # Determine conversation type
        conv_type = self._determine_conversation_type(user_query, conversation)
        conversation.conversation_flow.append(conv_type)

        # Update user preferences
        self._update_user_preferences(conversation, extracted_entities)

        logger.debug(
            f"Updated conversation for session {session_id}: {conv_type.value}"
        )
        return conversation

    def _extract_entities(self, text: str) -> Dict[str, Any]:
        """Extract relevant entities from text"""
        entities = {}

        for entity_type, extractor in self.context_extractors.items():
            try:
                result = extractor(text)
                if result:
                    entities[entity_type] = result
            except Exception as e:
                logger.warning(f"Error extracting {entity_type}: {e}")

        return entities

    def _extract_room_type(self, text: str) -> Optional[str]:
        """Extract room type from text"""
        room_patterns = {
            "bedroom": [r"bedroom", r"bed room", r"sleeping room"],
            "living_room": [r"living room", r"drawing room", r"sitting room"],
            "kitchen": [r"kitchen", r"cooking area"],
            "bathroom": [r"bathroom", r"washroom", r"toilet"],
            "balcony": [r"balcony", r"veranda", r"terrace"],
            "study": [r"study", r"home office", r"work area"],
            "dining": [r"dining room", r"dining area", r"eating area"],
        }

        text_lower = text.lower()
        for room_type, patterns in room_patterns.items():
            if any(re.search(pattern, text_lower) for pattern in patterns):
                return room_type

        return None

    def _extract_style_preference(self, text: str) -> Optional[str]:
        """Extract style preference from text"""
        style_patterns = {
            "modern": [r"modern", r"contemporary", r"minimalist", r"sleek"],
            "traditional": [r"traditional", r"classic", r"vintage", r"heritage"],
            "bohemian": [r"bohemian", r"boho", r"eclectic", r"artistic"],
            "industrial": [r"industrial", r"urban", r"loft", r"warehouse"],
            "scandinavian": [r"scandinavian", r"nordic", r"clean", r"simple"],
            "mediterranean": [r"mediterranean", r"tropical", r"warm", r"cozy"],
        }

        text_lower = text.lower()
        for style, patterns in style_patterns.items():
            if any(re.search(pattern, text_lower) for pattern in patterns):
                return style

        return None

    def _extract_budget_range(self, text: str) -> Optional[Dict[str, float]]:
        """Extract budget range from text"""
        # Look for currency amounts
        currency_patterns = [
            r"₹(\d+(?:,\d+)*(?:\.\d+)?)",  # Indian Rupees
            r"(\d+(?:,\d+)*(?:\.\d+)?)\s*rupees?",
            r"(\d+(?:,\d+)*(?:\.\d+)?)\s*rs",
            r"(\d+(?:,\d+)*(?:\.\d+)?)\s*inr",
        ]

        text_lower = text.lower()
        amounts = []

        for pattern in currency_patterns:
            matches = re.findall(pattern, text_lower)
            for match in matches:
                try:
                    # Remove commas and convert to float
                    amount = float(match.replace(",", ""))
                    amounts.append(amount)
                except ValueError:
                    continue

        if amounts:
            return {"min": min(amounts), "max": max(amounts), "mentioned": amounts}

        # Look for budget indicators
        budget_indicators = {
            "low": [r"cheap", r"budget", r"affordable", r"economical", r"low cost"],
            "medium": [r"moderate", r"reasonable", r"mid-range", r"standard"],
            "high": [r"luxury", r"premium", r"expensive", r"high-end", r"deluxe"],
        }

        for budget_level, patterns in budget_indicators.items():
            if any(re.search(pattern, text_lower) for pattern in patterns):
                return {"level": budget_level}

        return None

    def _extract_urgency(self, text: str) -> Optional[str]:
        """Extract urgency level from text"""
        urgency_patterns = {
            "high": [r"urgent", r"asap", r"quickly", r"fast", r"immediate", r"now"],
            "medium": [r"soon", r"this week", r"next week", r"planning"],
            "low": [
                r"eventually",
                r"later",
                r"future",
                r"planning ahead",
                r"thinking about",
            ],
        }

        text_lower = text.lower()
        for urgency, patterns in urgency_patterns.items():
            if any(re.search(pattern, text_lower) for pattern in patterns):
                return urgency

        return None

    def _extract_experience_level(self, text: str) -> Optional[str]:
        """Extract user experience level from text"""
        experience_patterns = {
            "beginner": [
                r"first time",
                r"new",
                r"beginner",
                r"don't know",
                r"help me",
                r"guide me",
            ],
            "intermediate": [
                r"some experience",
                r"done before",
                r"familiar",
                r"know basics",
            ],
            "expert": [
                r"expert",
                r"professional",
                r"experienced",
                r"done many",
                r"advanced",
            ],
        }

        text_lower = text.lower()
        for level, patterns in experience_patterns.items():
            if any(re.search(pattern, text_lower) for pattern in patterns):
                return level

        return None

    def _extract_topic(self, user_query: str, bot_response: str) -> Optional[str]:
        """Extract main topic from user query and bot response"""
        # Combine user query and bot response for better topic extraction
        combined_text = f"{user_query} {bot_response}".lower()

        # Define topic keywords with priority (more specific first)
        topic_keywords = {
            "bathroom_design": ["bathroom", "washroom", "toilet", "shower", "bath"],
            "bedroom_design": ["bedroom", "bed room", "sleeping"],
            "kitchen_design": ["kitchen", "cooking", "kitchenette"],
            "living_room_design": ["living room", "drawing room", "sitting room"],
            "1bhk_design": ["1 bhk", "1bhk", "studio apartment", "small space"],
            "color_schemes": ["color", "colour", "paint", "hue", "palette"],
            "furniture": ["furniture", "sofa", "bed", "table", "chair"],
            "lighting": ["lighting", "lights", "lamp", "chandelier", "bulb"],
            "storage": ["storage", "organize", "clutter", "shelves", "wardrobe"],
            "budget_design": ["budget", "cost", "affordable", "cheap", "economical"],
            "style_preferences": [
                "modern",
                "traditional",
                "contemporary",
                "minimalist",
                "bohemian",
                "scandinavian",
                "industrial",
                "vintage",
                "classic",
                "luxury",
                "budget",
                "style",
                "preference",
                "taste",
            ],
        }

        # Check for exact matches first (higher priority)
        for topic, keywords in topic_keywords.items():
            if any(keyword in combined_text for keyword in keywords):
                # For bathroom, bedroom, kitchen - these are very specific and should override others
                if topic in ["bathroom_design", "bedroom_design", "kitchen_design"]:
                    return topic

        # Then check for other topics
        for topic, keywords in topic_keywords.items():
            if any(keyword in combined_text for keyword in keywords):
                return topic

        return None

    def _determine_conversation_type(
        self, user_query: str, conversation: ConversationContext
    ) -> ConversationType:
        """Determine the type of conversation turn"""
        if not conversation.conversation_turns:
            return ConversationType.NEW_TOPIC

        # Check if this is a follow-up question
        if self._is_follow_up_question(user_query, conversation):
            return ConversationType.FOLLOW_UP

        # Check if this is a topic switch
        if self._is_topic_switch(user_query, conversation):
            return ConversationType.TOPIC_SWITCH

        # Check if this is a clarification request
        if self._is_clarification_request(user_query):
            return ConversationType.CLARIFICATION

        # Default to continuation
        return ConversationType.CONTINUATION

    def _is_follow_up_question(
        self, user_query: str, conversation: ConversationContext
    ) -> bool:
        """Detect if the current query is a follow-up question"""
        if not conversation.conversation_turns:
            return False

        query_lower = user_query.lower().strip()

        # Check for follow-up indicators
        for category, patterns in self.follow_up_patterns.items():
            if any(re.search(pattern, query_lower) for pattern in patterns):
                return True

        # Check if query is too short to be standalone
        if len(query_lower.split()) <= 3:
            return True

        # Check for style preferences (these are almost always follow-ups in design context)
        style_indicators = [
            "i prefer",
            "i like",
            "i want",
            "i need",
            "modern",
            "traditional",
            "contemporary",
            "minimalist",
            "bohemian",
            "scandinavian",
            "industrial",
            "vintage",
            "classic",
            "luxury",
            "budget",
        ]
        if any(indicator in query_lower for indicator in style_indicators):
            return True

        # Check for pronouns that reference previous context
        reference_pronouns = ["they", "them", "it", "this", "that", "these", "those"]
        if any(pronoun in query_lower for pronoun in reference_pronouns):
            return True

        return False

    def _is_topic_switch(
        self, user_query: str, conversation: ConversationContext
    ) -> bool:
        """Detect if user is switching to a completely different topic"""
        if not conversation.current_topic:
            return False

        current_topic_keywords = self._get_topic_keywords(conversation.current_topic)
        query_keywords = set(query.lower().split())

        # If no overlap between current topic and new query, it's a topic switch
        overlap = query_keywords.intersection(current_topic_keywords)
        return len(overlap) == 0

    def _is_clarification_request(self, user_query: str) -> bool:
        """Detect if user is asking for clarification"""
        clarification_patterns = [
            r"what do you mean",
            r"clarify",
            r"explain",
            r"don't understand",
            r"confused",
            r"unclear",
            r"not sure",
            r"can you explain",
            r"what does that mean",
            r"elaborate",
            r"be more specific",
        ]

        query_lower = user_query.lower()
        return any(
            re.search(pattern, query_lower) for pattern in clarification_patterns
        )

    def _get_topic_keywords(self, topic: str) -> set:
        """Get keywords associated with a topic"""
        topic_keyword_map = {
            "1bhk_design": {"1bhk", "studio", "apartment", "small", "space", "design"},
            "bathroom_design": {"bathroom", "washroom", "toilet", "shower", "bath"},
            "bedroom_design": {"bedroom", "bed", "sleep", "sleeping"},
            "living_room_design": {"living", "room", "sitting", "drawing"},
            "kitchen_design": {"kitchen", "cooking", "kitchenette"},
            "color_schemes": {"color", "colour", "paint", "hue", "palette"},
            "furniture": {"furniture", "sofa", "bed", "table", "chair"},
            "lighting": {"lighting", "lights", "lamp", "chandelier", "bulb"},
            "storage": {"storage", "organize", "clutter", "shelves", "wardrobe"},
            "budget_design": {"budget", "cost", "affordable", "cheap", "economical"},
        }

        return topic_keyword_map.get(topic, set())

    def _update_user_preferences(
        self, conversation: ConversationContext, entities: Dict[str, Any]
    ):
        """Update user preferences based on extracted entities"""
        for entity_type, value in entities.items():
            if value:
                conversation.user_preferences[entity_type] = value

    def get_conversation_summary(self, session_id: str) -> Dict[str, Any]:
        """Get a summary of the conversation for context"""
        conversation = self.conversations.get(session_id)
        if not conversation:
            return {}

        return {
            "current_topic": conversation.current_topic,
            "previous_topics": conversation.previous_topics[-3:],  # Last 3 topics
            "user_preferences": conversation.user_preferences,
            "conversation_length": len(conversation.conversation_turns),
            "last_activity": conversation.last_activity.isoformat(),
            "conversation_flow": [
                flow.value for flow in conversation.conversation_flow[-5:]
            ],  # Last 5 flow types
        }

    def get_context_for_query(self, session_id: str, user_query: str) -> Dict[str, Any]:
        """Get relevant context for the current query"""
        conversation = self.conversations.get(session_id)
        if not conversation:
            return {"is_new_conversation": True}

        # Determine conversation type
        conv_type = self._determine_conversation_type(user_query, conversation)

        context = {
            "is_new_conversation": False,
            "conversation_type": conv_type.value,
            "current_topic": conversation.current_topic,
            "previous_topics": conversation.previous_topics[-2:],  # Last 2 topics
            "user_preferences": conversation.user_preferences,
            "is_follow_up": conv_type == ConversationType.FOLLOW_UP,
            "context_window": len(conversation.conversation_turns),
        }

        # Add specific context based on conversation type
        if conv_type == ConversationType.FOLLOW_UP:
            context.update(self._get_follow_up_context(conversation, user_query))
        elif conv_type == ConversationType.TOPIC_SWITCH:
            context.update(self._get_topic_switch_context(conversation, user_query))

        return context

    def _get_follow_up_context(
        self, conversation: ConversationContext, user_query: str
    ) -> Dict[str, Any]:
        """Get context for follow-up questions"""
        if not conversation.conversation_turns:
            return {}

        # Get the last turn for context
        last_turn = conversation.conversation_turns[-1]

        return {
            "previous_query": last_turn.user_query,
            "previous_response": last_turn.bot_response,
            "previous_intent": last_turn.intent,
            "previous_topic": conversation.current_topic,
            "follow_up_type": self._classify_follow_up_type(user_query),
        }

    def _get_topic_switch_context(
        self, conversation: ConversationContext, user_query: str
    ) -> Dict[str, Any]:
        """Get context for topic switches"""
        return {
            "previous_topic": conversation.current_topic,
            "new_topic": self._extract_topic(user_query, ""),
            "topic_switch_reason": "user_initiated",
        }

    def _classify_follow_up_type(self, user_query: str) -> str:
        """Classify the type of follow-up question"""
        query_lower = user_query.lower()

        for category, patterns in self.follow_up_patterns.items():
            if any(re.search(pattern, query_lower) for pattern in patterns):
                return category

        return "general_follow_up"

    def cleanup_old_conversations(self, max_age_hours: int = 24):
        """Clean up old conversations to prevent memory issues"""
        current_time = datetime.now()
        sessions_to_remove = []

        for session_id, conversation in self.conversations.items():
            age = current_time - conversation.last_activity
            if age.total_seconds() > max_age_hours * 3600:
                sessions_to_remove.append(session_id)

        for session_id in sessions_to_remove:
            del self.conversations[session_id]
            logger.info(f"Cleaned up old conversation: {session_id}")

    def get_conversation_stats(self) -> Dict[str, Any]:
        """Get statistics about all conversations"""
        total_conversations = len(self.conversations)
        total_turns = sum(
            len(conv.conversation_turns) for conv in self.conversations.values()
        )

        return {
            "total_conversations": total_conversations,
            "total_turns": total_turns,
            "avg_turns_per_conversation": (
                total_turns / total_conversations if total_conversations > 0 else 0
            ),
            "active_conversations": len(
                [
                    conv
                    for conv in self.conversations.values()
                    if (datetime.now() - conv.last_activity).total_seconds() < 3600
                ]
            ),
        }
