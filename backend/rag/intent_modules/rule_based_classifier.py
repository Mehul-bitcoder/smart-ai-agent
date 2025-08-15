"""
Rule-based Intent Classifier

This module provides intent classification using rule-based patterns and semantic similarity.
Enhanced with intent distribution, domain awareness, and metadata enrichment.
"""

import time
import logging
from typing import Dict, Any, Optional, List
from difflib import SequenceMatcher
from .base import BaseIntentClassifier, IntentType, ClassificationResult

# Import company context
try:
    from ...config import COMPANY_CONTEXT
except ImportError:
    COMPANY_CONTEXT = "Beautiful Homes is a home decor platform, not a paint store."

logger = logging.getLogger(__name__)


class RuleBasedIntentClassifier(BaseIntentClassifier):
    """Enhanced Rule-based Intent Classifier with Domain Awareness and Metadata Enrichment"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize enhanced rule-based classifier

        Args:
            config: Configuration dictionary with:
                - patterns: Custom intent patterns (optional)
                - similarity_threshold: Minimum similarity for matches (default: 0.5)
                - intent_distribution: Dict mapping intent types to probabilities
                - domain_aware_classification: Boolean to enable domain detection
                - domain_confidence_boost: Float for confidence boosting
                - min_confidence_threshold: Minimum confidence threshold (default: 0.7)
        """
        # Set configuration before calling super().__init__ to avoid initialization issues
        self._config = config or {}

        # Enhanced configuration
        self.intent_distribution = self._config.get(
            "intent_distribution",
            {
                "BLOG_QUERY": 0.40,
                "PRODUCT_SEARCH": 0.25,
                "BUDGET_QUERY": 0.15,
                "PRODUCT_DETAIL": 0.12,
                "WARRANTY_QUERY": 0.08,
            },
        )

        self.domain_aware_classification = self._config.get(
            "domain_aware_classification", False
        )
        self.domain_confidence_boost = self._config.get("domain_confidence_boost", 0.15)
        self.min_confidence_threshold = self._config.get(
            "min_confidence_threshold", 0.7
        )

        # Basic configuration
        self.similarity_threshold = self._config.get("similarity_threshold", 0.5)

        # Performance tracking
        self._total_queries = 0
        self._total_time = 0.0
        self._domain_classifications = 0

        # Define intent patterns
        self.intent_patterns = (
            self._config.get("patterns")
            if self._config and self._config.get("patterns") is not None
            else self._get_default_patterns()
        )

        # Now call super().__init__ after setting up our attributes
        super().__init__("rule_based", self._config)

        # Initialize the classifier
        self._initialize()

    def _validate_configuration(self) -> bool:
        """Validate classifier configuration"""
        # Validate intent distribution
        if not self.intent_distribution:
            logger.warning("No intent distribution provided, using defaults")
            return False

        total_prob = sum(self.intent_distribution.values())
        if abs(total_prob - 1.0) > 0.01:
            logger.warning(
                f"Intent distribution probabilities sum to {total_prob}, not 1.0"
            )

        # Validate domain settings
        if self.domain_aware_classification:
            logger.info("Domain-aware classification enabled")

        return True

    def _get_default_patterns(self) -> Dict[IntentType, Dict[str, list]]:
        """Get default intent patterns"""
        return {
            IntentType.GREETING: {
                "greetings": [
                    "hi",
                    "hello",
                    "hey",
                    "good morning",
                    "good evening",
                    "good afternoon",
                    "how are you",
                    "what's up",
                    "greetings",
                    "hi there",
                    "hello there",
                    "hey there",
                ],
            },
            IntentType.HELP: {
                "help_queries": [
                    "help",
                    "help me",
                    "how to use",
                    "how does this work",
                    "instructions",
                    "guide",
                    "tutorial",
                    "how to search",
                    "how to find",
                    "usage",
                    "manual",
                    "what can you do",
                    "capabilities",
                    "assist me",
                    "support",
                    "need help",
                    "can you help",
                    "help me choose",
                    "help me decide",
                ],
            },
            IntentType.CATEGORY_LIST: {
                "category_queries": [
                    "what categories",
                    "what products",
                    "what do you have",
                    "show me categories",
                    "list categories",
                    "available products",
                    "available categories",
                    "what can i buy",
                    "what's available",
                    "list the categories",
                    "categories you have",
                    "what categories do you have",
                    "show me what you have",
                    "show me the list of categories available",
                    "list of categories available",
                    "categories available",
                    "what categories are available",
                    "give all categories",
                    "show all categories",
                    "list all categories",
                    "what are the categories",
                    "tell me the categories",
                    "display categories",
                    "show categories",
                    "get categories",
                    "category list",
                    "product categories",
                    "all categories",
                    "available options",
                    "what types",
                    "what kinds",
                    "what options",
                    "list all",
                    "show all",
                    "give all",
                    "display all",
                    "show me all furniture categories",
                    "what furniture categories do you have",
                    "list furniture categories",
                ],
            },
            IntentType.BLOG_QUERY: {
                "knowledge_queries": [
                    "what are vastu principles",
                    "vastu principles",
                    "vastu shastra",
                    "design principles",
                    "interior design tips",
                    "home decoration advice",
                    "furniture arrangement",
                    "color schemes",
                    "lighting tips",
                    "space planning",
                    "feng shui",
                    "home improvement",
                    "decorating ideas",
                    "style guide",
                    "trends in home decor",
                    "how to decorate",
                    "design inspiration",
                    "home styling",
                    "room design",
                    "decorating tips",
                    "home organization",
                    "storage solutions",
                    "small space design",
                    "modern design",
                    "traditional design",
                    "contemporary style",
                    "minimalist design",
                    "luxury design",
                    "budget design",
                    "eco-friendly design",
                    "sustainable design",
                    # Additional knowledge-seeking patterns
                    "tips for",
                    "advice for",
                    "ideas for",
                    "suggestions for",
                    "how to organize",
                    "how to arrange",
                    "how to style",
                    "what colors",
                    "which colors",
                    "color combinations",
                    "room layout",
                    "space utilization",
                    "furniture placement",
                    "home makeover",
                    "room transformation",
                    "interior styling",
                    "decorating help",
                    "design guidance",
                    "styling advice",
                    "home decor tips",
                    "interior advice",
                    "design suggestions",
                ],
                "question_patterns": [
                    "what is",
                    "how to",
                    "why should",
                    "when to",
                    "where to",
                    "which is better",
                    "can you explain",
                    "tell me about",
                    "what do you think about",
                    "what's your opinion on",
                    "do you have advice on",
                    "what would you recommend",
                ],
            },
            IntentType.PRODUCT_SEARCH: {
                "product_queries": [
                    "i need",
                    "looking for",
                    "want to buy",
                    "search for",
                    "find me",
                    "show me",
                    "recommend",
                    "suggest",
                    "help me find",
                    "i want",
                    "need a",
                    "buy",
                    "purchase",
                    "get me",
                    "i'm looking for",
                    "searching for",
                    "trying to find",
                    "need help finding",
                    "can't find",
                    "where can i get",
                    "best place to buy",
                    "affordable",
                    "cheap",
                    "budget-friendly",
                    "luxury",
                    "premium",
                    "high-quality",
                    "durable",
                    "stylish",
                    "modern",
                    "traditional",
                    "classic",
                    "trendy",
                    "unique",
                    "custom",
                    "personalized",
                ],
            },
            IntentType.BUDGET_QUERY: {
                "budget_queries": [
                    "budget",
                    "price",
                    "cost",
                    "under",
                    "less than",
                    "rupees",
                    "rs",
                    "affordable",
                    "cheap",
                    "expensive",
                    "luxury",
                    "premium",
                    "economical",
                    "value for money",
                    "best deal",
                    "discount",
                    "sale",
                    "offer",
                    "promotion",
                    "budget-friendly",
                    "cost-effective",
                    "price range",
                    "how much",
                    "what's the price",
                    "total cost",
                    "shipping cost",
                    "installation cost",
                    "maintenance cost",
                    "running cost",
                    "operating cost",
                ],
                "regex_patterns": [
                    r"what'?s?\s+the\s+price",
                    r"how\s+much",
                    r"price\s+of",
                    r"cost\s+of",
                ],
            },
            IntentType.WARRANTY_QUERY: {
                "warranty_queries": [
                    "warranty",
                    "guarantee",
                    "return",
                    "refund",
                    "exchange",
                    "replacement",
                    "repair",
                    "maintenance",
                    "service",
                    "support",
                    "customer service",
                    "after-sales",
                    "durability",
                    "lifespan",
                    "quality assurance",
                    "product guarantee",
                    "satisfaction guarantee",
                    "money back",
                    "trial period",
                    "test drive",
                    "demo",
                    "sample",
                    "free trial",
                    "risk-free",
                    "no questions asked",
                ],
                "regex_patterns": [
                    r"what'?s?\s+the\s+warranty",
                    r"warranty\s+on",
                    r"guarantee\s+on",
                ],
            },
            IntentType.PRODUCT_DETAIL: {
                "detail_queries": [
                    "tell me more about",
                    "more details",
                    "specifications",
                    "features",
                    "dimensions",
                    "materials",
                    "colors",
                    "sizes",
                    "variants",
                    "options",
                    "customization",
                    "personalization",
                    "reviews",
                    "ratings",
                    "feedback",
                    "testimonials",
                    "user experience",
                    "pros and cons",
                    "advantages",
                    "disadvantages",
                    "comparison",
                    "vs",
                    "versus",
                    "difference between",
                    "which one",
                    "recommendation",
                    "best choice",
                    "top pick",
                    "editor's choice",
                    "customer favorite",
                ],
                "regex_patterns": [
                    r"tell\s+me\s+more\s+about",
                    r"more\s+details",
                    r"details\s+of",
                ],
            },
            IntentType.CLARIFY: {
                "clarification_queries": [
                    "what do you mean",
                    "clarify",
                    "explain",
                    "don't understand",
                    "confused",
                    "unclear",
                    "not sure",
                    "can you explain",
                    "i don't get it",
                    "what does that mean",
                    "elaborate",
                    "give me more details",
                    "be more specific",
                    "provide examples",
                    "show me what you mean",
                    "demonstrate",
                    "illustrate",
                    "break it down",
                    "simplify",
                    "in simple terms",
                    "plain english",
                    "layman's terms",
                ],
            },
            IntentType.META: {
                "meta_queries": [
                    "what can you do",
                    "capabilities",
                    "features",
                    "functionality",
                    "how does this work",
                    "what is this",
                    "about you",
                    "who are you",
                    "what are you",
                    "your purpose",
                    "your role",
                    "what's your job",
                    "how can you help",
                    "what services",
                    "what do you offer",
                    "your expertise",
                    "your knowledge",
                    "your skills",
                    "your abilities",
                    "your limitations",
                    "what you can't do",
                    "your restrictions",
                ],
                "regex_patterns": [
                    r"what\s+can\s+you\s+do",
                    r"what\s+are\s+you",
                    r"who\s+are\s+you",
                ],
            },
        }

    def _initialize(self) -> bool:
        """Initialize the enhanced rule-based classifier"""
        try:
            # Validate configuration
            if not self._validate_configuration():
                logger.warning("Configuration validation failed, using defaults")

            # Initialize domain awareness if enabled
            if self.domain_aware_classification:
                logger.info("Domain-aware classification enabled")
                # Note: Domain classifier would be initialized here if needed
                # For now, we'll use the enhanced rule-based approach

            self._is_initialized = True
            logger.info("Enhanced rule-based classifier initialized successfully")
            logger.info(f"Intent distribution: {self.intent_distribution}")
            logger.info(f"Confidence threshold: {self.min_confidence_threshold}")
            logger.info(f"Domain aware: {self.domain_aware_classification}")

            return True
        except Exception as e:
            logger.error(f"Failed to initialize enhanced rule-based classifier: {e}")
            self._is_initialized = False
            return False

    def calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts"""
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()

    def get_intent_confidence(
        self,
        user_message: str,
        intent: IntentType,
        conversation_context: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Calculate enhanced confidence score for intent classification with distribution awareness and conversation context"""
        user_lower = user_message.lower()
        patterns = self.intent_patterns.get(intent, {})

        max_confidence = 0.0
        for category, phrases in patterns.items():
            for phrase in phrases:
                confidence = 0.0

                # Handle regex patterns (highest priority)
                if category == "regex_patterns":
                    import re

                    try:
                        if re.search(phrase, user_lower, re.IGNORECASE):
                            confidence = (
                                1.0  # Perfect regex match gets highest confidence
                            )
                        else:
                            # For regex patterns, no partial matching - either matches or doesn't
                            confidence = 0.0
                    except re.error:
                        # If regex is invalid, fall back to string matching
                        if phrase in user_lower:
                            confidence = 0.8
                        else:
                            confidence = 0.0

                # Handle wildcard patterns
                elif "*" in phrase:
                    import re

                    # Convert wildcard pattern to regex
                    pattern_regex = phrase.replace("*", r"\w+")
                    if re.search(pattern_regex, user_lower):
                        confidence = 0.9  # High confidence for wildcard matches
                    else:
                        # Semantic similarity for partial matches
                        confidence = self.calculate_similarity(user_lower, phrase) * 0.7

                # Handle regular string patterns
                else:
                    # Check for word boundaries to avoid partial matches
                    import re

                    word_boundary_pattern = r"\b" + re.escape(phrase) + r"\b"
                    if re.search(word_boundary_pattern, user_lower, re.IGNORECASE):
                        confidence = 0.9  # Exact word match gets high confidence
                    elif phrase in user_lower:
                        confidence = 0.7  # Partial match gets lower confidence
                    else:
                        # Semantic similarity for partial matches
                        confidence = self.calculate_similarity(user_lower, phrase) * 0.5

                if confidence > max_confidence:
                    max_confidence = confidence

        # Apply semantic analysis for knowledge-seeking queries
        if intent == IntentType.PRODUCT_SEARCH:
            semantic_analysis = self._analyze_semantic_knowledge_patterns(user_message)
            if semantic_analysis["is_knowledge_seeking"]:
                # More aggressively reduce confidence for PRODUCT_SEARCH when semantic analysis suggests knowledge-seeking
                max_confidence = max_confidence * 0.3  # Reduce by 70% instead of 40%
                logger.debug(
                    f"Semantic analysis suggests knowledge-seeking, reducing PRODUCT_SEARCH confidence to {max_confidence:.3f}"
                )

                # Special case: If it's design + suggestions, be even more aggressive
                user_lower = user_message.lower()
                if any(
                    design_word in user_lower
                    for design_word in ["design", "decor", "styling"]
                ) and any(
                    suggestion_word in user_lower
                    for suggestion_word in ["suggestions", "ideas", "tips", "advice"]
                ):
                    max_confidence = (
                        max_confidence * 0.2
                    )  # Additional 80% reduction for design suggestions
                    logger.debug(
                        f"Design suggestions detected, further reducing PRODUCT_SEARCH confidence to {max_confidence:.3f}"
                    )

        # Boost BLOG_QUERY confidence for knowledge-seeking queries
        elif intent == IntentType.BLOG_QUERY:
            semantic_analysis = self._analyze_semantic_knowledge_patterns(user_message)
            if semantic_analysis["is_knowledge_seeking"]:
                # Boost confidence for BLOG_QUERY when semantic analysis confirms knowledge-seeking
                max_confidence = min(1.0, max_confidence + 0.2)
                logger.debug(
                    f"Semantic analysis confirms knowledge-seeking, boosting BLOG_QUERY confidence to {max_confidence:.3f}"
                )

                # Special case: If it's design + suggestions, be even more aggressive
                user_lower = user_message.lower()
                if any(
                    design_word in user_lower
                    for design_word in ["design", "decor", "styling"]
                ) and any(
                    suggestion_word in user_lower
                    for suggestion_word in ["suggestions", "ideas", "tips", "advice"]
                ):
                    max_confidence = min(
                        1.0, max_confidence + 0.3
                    )  # Additional boost for design suggestions
                    logger.debug(
                        f"Design suggestions detected, further boosting BLOG_QUERY confidence to {max_confidence:.3f}"
                    )

        # Apply conversation context analysis if available
        if conversation_context:
            max_confidence = self._apply_conversation_context_boost(
                max_confidence, intent, user_message, conversation_context
            )

        # Apply intent distribution boost if confidence is above threshold
        if max_confidence > 0.5:
            intent_key = intent.value
            distribution_boost = self.intent_distribution.get(intent_key, 0.0)
            # Apply distribution boost (0.1 to 0.2 additional confidence)
            max_confidence = min(1.0, max_confidence + (distribution_boost * 0.2))

        return max_confidence

    def _analyze_semantic_knowledge_patterns(self, user_message: str) -> Dict[str, Any]:
        """
        Analyze semantic patterns to detect knowledge-seeking queries
        Returns semantic analysis results for better intent classification
        """
        user_lower = user_message.lower().strip()

        # Semantic patterns that indicate knowledge/advice seeking (not product shopping)
        knowledge_patterns = [
            # Direct knowledge seeking
            "tips",
            "tricks",
            "advice",
            "suggestions",
            "ideas",
            "help",
            "guide",
            "how to",
            "what should",
            "recommendations",
            "best practices",
            "secrets",
            "insights",
            "knowledge",
            "information",
            "details",
            "explanation",
            "clarity",
            # Learning and understanding
            "learn",
            "understand",
            "explain",
            "tell me about",
            "what is",
            "how does",
            "why should",
            "when to",
            "where to",
            "which is better",
            "difference between",
            "pros and cons",
            "advantages",
            "disadvantages",
            "benefits",
            "drawbacks",
            # Planning and decision making
            "plan",
            "decide",
            "choose",
            "select",
            "pick",
            "figure out",
            "work out",
            "determine",
            "assess",
            "evaluate",
            "compare",
            "consider",
            "think about",
            "look into",
            "research",
            "investigate",
            "explore",
            "discover",
            # Space and room context
            "1 bhk",
            "2 bhk",
            "3 bhk",
            "studio",
            "apartment",
            "room",
            "space",
            "area",
            "bedroom",
            "living room",
            "kitchen",
            "bathroom",
            "balcony",
            "corridor",
            "home",
            "house",
            "flat",
            "condo",
            "townhouse",
            "penthouse",
            # Design and aesthetic concepts
            "style",
            "theme",
            "look",
            "appearance",
            "atmosphere",
            "mood",
            "vibe",
            "color scheme",
            "layout",
            "arrangement",
            "organization",
            "flow",
            "design",
            "decor",
            "furnishing",
            "styling",
            "aesthetic",
            "beautiful",
            # Problem-solving indicators
            "problem",
            "issue",
            "challenge",
            "difficulty",
            "struggle",
            "confused",
            "not sure",
            "don't know",
            "need help",
            "stuck",
            "overwhelmed",
            "trouble",
            "worried",
            "concerned",
            "anxious",
            "stressed",
            "frustrated",
        ]

        # Context words that make it more likely to be knowledge-seeking
        context_amplifiers = [
            "for my",
            "in my",
            "with my",
            "about my",
            "regarding my",
            "to make",
            "to create",
            "to achieve",
            "to get",
            "to have",
            "so that",
            "in order to",
            "because",
            "since",
            "as",
            "when i",
            "if i",
            "while i",
            "before i",
            "after i",
            "instead of",
            "rather than",
            "compared to",
            "similar to",
            "like my",
        ]

        # Check if this is likely a knowledge-seeking query
        has_knowledge_patterns = any(
            pattern in user_lower for pattern in knowledge_patterns
        )
        has_context_amplifiers = any(
            amplifier in user_lower for amplifier in context_amplifiers
        )

        # Calculate a semantic score based on patterns
        semantic_score = 0.0
        if has_knowledge_patterns:
            semantic_score += 0.6
        if has_context_amplifiers:
            semantic_score += 0.3

        # Additional scoring for specific combinations
        if any(
            space in user_lower
            for space in ["1 bhk", "2 bhk", "3 bhk", "studio", "apartment"]
        ):
            if any(
                knowledge in user_lower
                for knowledge in ["tips", "ideas", "advice", "help", "how"]
            ):
                semantic_score += 0.2

        # Bonus for design-related knowledge seeking
        if any(
            design_word in user_lower
            for design_word in ["design", "decor", "styling", "layout"]
        ):
            if any(
                knowledge_word in user_lower
                for knowledge_word in ["suggestions", "ideas", "tips", "advice", "help"]
            ):
                semantic_score += 0.3  # Higher bonus for design + knowledge combination

        # Bonus scoring for question words and uncertainty indicators
        question_words = ["what", "how", "why", "when", "where", "which", "who"]
        if any(word in user_lower for word in question_words):
            semantic_score += 0.1

        # Bonus for personal context (more likely to be advice-seeking)
        personal_indicators = ["my", "i", "me", "mine", "myself"]
        if any(indicator in user_lower for indicator in personal_indicators):
            semantic_score += 0.1

        return {
            "semantic_score": semantic_score,
            "has_knowledge_patterns": has_knowledge_patterns,
            "has_context_amplifiers": has_context_amplifiers,
            "is_knowledge_seeking": semantic_score >= 0.6,
        }

    def _apply_conversation_context_boost(
        self,
        confidence: float,
        intent: IntentType,
        user_message: str,
        conversation_context: Dict[str, Any],
    ) -> float:
        """Apply conversation context-based confidence adjustments"""

        # Check if this is a follow-up question
        if conversation_context.get("is_follow_up", False):
            # Boost BLOG_QUERY for follow-ups in design context
            if intent == IntentType.BLOG_QUERY:
                confidence = min(1.0, confidence + 0.3)
                logger.debug(
                    f"Follow-up detected, boosting BLOG_QUERY confidence to {confidence:.3f}"
                )

            # Reduce PRODUCT_SEARCH for follow-ups in design context
            elif intent == IntentType.PRODUCT_SEARCH:
                confidence = confidence * 0.4  # 60% reduction
                logger.debug(
                    f"Follow-up detected, reducing PRODUCT_SEARCH confidence to {confidence:.3f}"
                )

        # Check for style preferences in design context
        if conversation_context.get(
            "current_topic"
        ) and "design" in conversation_context.get("current_topic", ""):
            user_lower = user_message.lower()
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
            ]

            if any(indicator in user_lower for indicator in style_indicators):
                # This is a style preference in design context - should be BLOG_QUERY
                if intent == IntentType.BLOG_QUERY:
                    confidence = min(1.0, confidence + 0.4)
                    logger.debug(
                        f"Style preference in design context, boosting BLOG_QUERY confidence to {confidence:.3f}"
                    )

                elif intent == IntentType.PRODUCT_SEARCH:
                    confidence = confidence * 0.2  # 80% reduction
                    logger.debug(
                        f"Style preference in design context, reducing PRODUCT_SEARCH confidence to {confidence:.3f}"
                    )

        return confidence

    def classify_intent(
        self, user_message: str, conversation_context: Optional[Dict[str, Any]] = None
    ) -> ClassificationResult:
        """Enhanced intent classification with confidence thresholds, fallback logic, and conversation context"""
        start_time = time.time()

        # Safety nets for edge cases
        if not user_message or not user_message.strip():
            return ClassificationResult(
                intent=IntentType.CLARIFY,
                confidence=0.0,
                method=self.name,
                reasoning="Empty or whitespace-only input",
                scores={IntentType.CLARIFY: 0.0},
                processing_time=time.time() - start_time,
            )

        # Convert to lowercase for matching (declare outside condition blocks)
        user_lower = user_message.lower().strip()

        # Check for very short inputs
        if len(user_lower) < 2:
            return ClassificationResult(
                intent=IntentType.CLARIFY,
                confidence=0.1,
                method=self.name,
                reasoning="Input too short for meaningful classification",
                scores={IntentType.CLARIFY: 0.1},
                processing_time=time.time() - start_time,
            )

        # Check for only punctuation
        import re

        if re.match(r"^[^\w\s]*$", user_lower):
            return ClassificationResult(
                intent=IntentType.CLARIFY,
                confidence=0.1,
                method=self.name,
                reasoning="Input contains only punctuation",
                scores={IntentType.CLARIFY: 0.1},
                processing_time=time.time() - start_time,
            )

        # Special handling for "give me details of" pattern - should be PRODUCT_DETAIL
        if "give me details of" in user_lower or "details of" in user_lower:
            intent_scores = {intent: 0.0 for intent in IntentType}
            intent_scores[IntentType.PRODUCT_DETAIL] = 1.0
        else:
            # Calculate confidence for each intent
            intent_scores = {}
            for intent in IntentType:
                confidence = self.get_intent_confidence(
                    user_message, intent, conversation_context
                )
                intent_scores[intent] = confidence

        # Find the intent with highest confidence
        best_intent = max(intent_scores, key=intent_scores.get)
        best_confidence = intent_scores[best_intent]

        # Apply confidence threshold and fallback logic
        if best_confidence < self.min_confidence_threshold:
            # Confidence below threshold, apply fallback logic
            fallback_intent = self._get_fallback_intent(user_message)
            best_intent = fallback_intent
            # Fix: Use the string value as key for intent_distribution
            best_confidence = self.intent_distribution.get(fallback_intent.value, 0.4)
            logger.debug(
                f"Confidence below threshold, using fallback: {fallback_intent.value}"
            )

        # Priority handling for ties - INVALID should take precedence over META for invalid topics
        if best_confidence >= 0.8:
            user_lower = user_message.lower()
            invalid_topics = [
                "sports",
                "weather",
                "news",
                "politics",
                "music",
                "movie",
                "game",
                "cooking",
                "travel",
                "health",
                "fitness",
                "education",
                "work",
                "football",
                "basketball",
                "tennis",
                "baseball",
                "soccer",
                "hockey",
                "who is narendra",
                "who is modi",
                "who is president",
                "who is prime minister",
                "what is capital",
                "what is population",
                "what is weather",
                "what is stock price",
                "when was",
                "where is",
                "how old is",
                "birthday of",
                "capital of",
                "population of",
                "stock price of",
                "weather in",
                "current time",
                "what time",
                "what date",
                "today is",
                "narendra modi",
                "modi",
                "president",
                "prime minister",
                "minister",
                "celebrity",
                "actor",
                "actress",
                "singer",
                "artist",
                "writer",
                "author",
                "scientist",
                "doctor",
                "teacher",
                "student",
            ]
            has_invalid_topic = any(topic in user_lower for topic in invalid_topics)

            if has_invalid_topic and intent_scores.get(IntentType.INVALID, 0) >= 0.8:
                best_intent = IntentType.INVALID
                best_confidence = intent_scores[IntentType.INVALID]

        # Intelligent reasoning for ambiguous cases
        if best_confidence >= 0.8:
            # High confidence case - use the best match
            pass
        elif best_confidence >= 0.5:
            # Medium confidence - apply intelligent reasoning
            product_keywords = [
                "bedside",
                "table",
                "rug",
                "fabric",
                "sofa",
                "curtain",
                "furniture",
            ]
            category_keywords = ["category", "categories", "types", "kinds", "options"]

            user_lower = user_message.lower()
            has_product_keywords = any(
                keyword in user_lower for keyword in product_keywords
            )
            has_category_keywords = any(
                keyword in user_lower for keyword in category_keywords
            )

            # If user mentions specific products, prioritize product intent
            if has_product_keywords and not has_category_keywords:
                best_intent = IntentType.PRODUCT_SEARCH
                best_confidence = 0.9
            # If user asks about categories/types, prioritize meta intent
            elif has_category_keywords and not has_product_keywords:
                best_intent = IntentType.META
                best_confidence = 0.9
        else:
            # Low confidence - apply fallback logic
            # First check for invalid keywords to avoid misclassification
            invalid_keywords = [
                "weather",
                "news",
                "sports",
                "politics",
                "music",
                "movie",
                "game",
                "cooking",
                "travel",
                "health",
                "fitness",
                "education",
                "work",
                "football",
                "basketball",
                "tennis",
                "baseball",
                "soccer",
                "hockey",
                "who is narendra",
                "who is modi",
                "who is president",
                "who is prime minister",
                "what is capital",
                "what is population",
                "what is weather",
                "what is stock price",
                "when was",
                "where is",
                "how old is",
                "birthday of",
                "capital of",
                "population of",
                "stock price of",
                "weather in",
                "current time",
                "what time",
                "what date",
                "today is",
                "narendra modi",
                "modi",
                "president",
                "prime minister",
                "minister",
                "celebrity",
                "actor",
                "actress",
                "singer",
                "artist",
                "writer",
                "author",
                "scientist",
                "doctor",
                "teacher",
                "student",
            ]

            if any(keyword in user_lower for keyword in invalid_keywords):
                best_intent = IntentType.INVALID
                best_confidence = 0.8
            else:
                # Then check for category-related keywords
                category_keywords = [
                    "category",
                    "categories",
                    "list",
                    "show",
                    "all",
                    "available",
                    "what",
                    "display",
                    "get",
                    "types",
                    "kinds",
                ]
                if any(keyword in user_lower for keyword in category_keywords):
                    best_intent = IntentType.META
                    best_confidence = 0.8
                else:
                    # If still low confidence, ask for clarification
                    best_intent = IntentType.CLARIFY
                    best_confidence = 0.3

        processing_time = time.time() - start_time

        # Update statistics
        self._total_queries += 1
        self._total_time += processing_time

        # Enrich metadata with enhanced information
        metadata = self._enrich_metadata(
            best_intent, best_confidence, intent_scores, user_message
        )

        return ClassificationResult(
            intent=best_intent,
            confidence=best_confidence,
            method=self.name,
            reasoning=f"Enhanced rule-based classification: {best_intent} with confidence {best_confidence:.3f}",
            scores=intent_scores,
            processing_time=processing_time,
            metadata=metadata,
        )

    def is_available(self) -> bool:
        """Check if rule-based classifier is available"""
        return self._is_initialized

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get enhanced performance statistics"""
        avg_time = (
            self._total_time / self._total_queries if self._total_queries > 0 else 0.0
        )

        patterns_count = 0
        if self.intent_patterns:
            patterns_count = sum(
                len(patterns) for patterns in self.intent_patterns.values()
            )

        return {
            "name": self.name,
            "avg_processing_time": avg_time,
            "total_queries": self._total_queries,
            "success_rate": 1.0,  # Rule-based is always available
            "patterns_count": patterns_count,
            "domain_classifications": self._domain_classifications,
            "intent_distribution": self.intent_distribution,
            "confidence_threshold": self.min_confidence_threshold,
            "domain_aware": self.domain_aware_classification,
            "domain_confidence_boost": self.domain_confidence_boost,
            "similarity_threshold": self.similarity_threshold,
            "enhanced_features": [
                "intent_distribution_boost",
                "confidence_thresholds",
                "fallback_logic",
                "metadata_enrichment",
                "domain_awareness",
            ],
        }

    def add_pattern(self, intent: IntentType, category: str, pattern: str):
        """Add a new pattern to the classifier"""
        if intent not in self.intent_patterns:
            self.intent_patterns[intent] = {}

        if category not in self.intent_patterns[intent]:
            self.intent_patterns[intent][category] = []

        self.intent_patterns[intent][category].append(pattern)
        logger.info(f"Added pattern '{pattern}' to {intent}.{category}")

    def remove_pattern(self, intent: IntentType, category: str, pattern: str):
        """Remove a pattern from the classifier"""
        if (
            intent in self.intent_patterns
            and category in self.intent_patterns[intent]
            and pattern in self.intent_patterns[intent][category]
        ):

            self.intent_patterns[intent][category].remove(pattern)
            logger.info(f"Removed pattern '{pattern}' from {intent}.{category}")

    def _get_fallback_intent(self, user_message: str) -> IntentType:
        """Get fallback intent based on user message content and intent distribution"""
        user_lower = user_message.lower()

        # Check for specific fallback patterns
        if any(
            word in user_lower
            for word in ["product", "item", "furniture", "buy", "shop"]
        ):
            return IntentType.PRODUCT_SEARCH
        elif any(
            word in user_lower
            for word in ["price", "cost", "budget", "expensive", "cheap"]
        ):
            return IntentType.BUDGET_QUERY
        elif any(
            word in user_lower for word in ["warranty", "guarantee", "return", "refund"]
        ):
            return IntentType.WARRANTY_QUERY
        elif any(word in user_lower for word in ["category", "list", "show", "what"]):
            return IntentType.CATEGORY_LIST
        elif any(
            word in user_lower for word in ["how", "what", "why", "when", "where"]
        ):
            return IntentType.BLOG_QUERY
        else:
            # Default to most common intent based on distribution
            return IntentType.BLOG_QUERY

    def _enrich_metadata(
        self,
        intent: IntentType,
        confidence: float,
        scores: Dict[IntentType, float],
        user_message: str,
    ) -> Dict[str, Any]:
        """Enrich metadata with enhanced information for routing decisions"""
        metadata = {
            "patterns_used": len(self.intent_patterns),
            "similarity_threshold": self.similarity_threshold,
            "intent_distribution": self.intent_distribution,
            "confidence_threshold": self.min_confidence_threshold,
            "domain_aware": self.domain_aware_classification,
            "classification_method": "enhanced_rule_based",
            "user_message_length": len(user_message),
            "has_question_mark": "?" in user_message,
            "top_3_scores": dict(
                sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
            ),
            "confidence_level": self._get_confidence_level(confidence),
            "processing_efficiency": "high",  # Rule-based is always fast
            "fallback_used": confidence < self.min_confidence_threshold,
        }

        # Add domain-specific metadata if available
        if self.domain_aware_classification:
            metadata.update(
                {
                    "domain_classification": "enabled",
                    "domain_confidence_boost": self.domain_confidence_boost,
                }
            )

        return metadata

    def _get_confidence_level(self, confidence: float) -> str:
        """Get confidence level description"""
        if confidence >= 0.9:
            return "very_high"
        elif confidence >= 0.8:
            return "high"
        elif confidence >= 0.7:
            return "medium_high"
        elif confidence >= 0.6:
            return "medium"
        elif confidence >= 0.5:
            return "medium_low"
        else:
            return "low"
