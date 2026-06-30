"""
Feature flags for Beautiful Homes Assistant
Based on GPT-5 prompt pack specifications
"""

# Core feature flags
USE_LLM_ROUTER = True
ENFORCE_RESPONSE_SCHEMA = True
SMART_SEARCH_ENABLED = True  # Route product retrieval via SmartRetriever when True
SMART_SEARCH_OBSERVABILITY = True  # Include per-result component scores in debug/dev

# LLM-first switches (disable code-side heuristics/fallbacks)
USE_NON_LLM_FALLBACKS = (
    False  # If False, do not synthesize rule-based answers when LLM unavailable
)
ALLOW_MINIMAL_SYNTHESIS = (
    False  # If False, do not auto-synthesize short replies on empty LLM output
)

# Retrieval routing behavior
USE_CODE_INTENT_ROUTING = (
    True  # If False, avoid code-side knowledge intent routing; rely on retriever/LLM
)
FILTER_TO_BLOGS_ON_KNOWLEDGE = (
    True  # If False, do not hard-filter items to blogs for knowledge intents
)

# Style intelligence
LLM_STYLE_COMPAT_ENABLED = (
    True  # If True, compute style compatibility using LLM tool instead of hardcoded map
)

# Critic flags - which issues should trigger Tier-B critic
RUN_CRITIC_ON = ["no_citation", "budget_mismatch", "style_mismatch", "low_evidence"]

# Thresholds
TAU_BLOG = 0.60  # Blog evidence threshold
TAU_PROD_MATCH = 0.55  # Product match threshold

# Limits
MAX_PASSAGES = 6
MAX_PRODUCTS = 6

# Budget bands (in INR)
BUDGET_BANDS = {"low": (0, 15000), "mid": (15000, 45000), "high": (45000, float("inf"))}

# Domain boundaries
ALLOWED_DOMAINS = [
    "layouts",
    "styles",
    "colors",
    "lighting",
    "furniture selection",
    "storage",
    "Vastu basics",
    "materials care",
    "soft DIY",
]

DISALLOWED_DOMAINS = [
    "math",
    "finance",
    "news",
    "medical advice",
    "structural/permit work",
    "legal",
    "unrelated trivia",
]

# Refusal templates
REFUSAL_TEMPLATES = {
    "out_of_domain": "I'm focused on home décor. Tell me your room and style, and I'll plan it with you.",
    "unsafe_structural": "Structural changes require a licensed professional. I can suggest layout/furniture alternatives.",
    "insufficient_data": "I can assume a mid budget and a 12×14 ft room, or share your budget/size for a tighter plan.",
}
