import os
from typing import Dict, Any
from env_loader import load_environment_vars

# Ensure .env values override any inherited OS env values
load_environment_vars()

# Company Configuration
COMPANY_NAME = os.getenv("COMPANY_NAME", "Asian Paints Beautiful Homes")
COMPANY_BRAND = os.getenv("COMPANY_BRAND", "Asian Paints Beautiful Homes")
DEFAULT_WARRANTY_PERIOD = os.getenv("DEFAULT_WARRANTY_PERIOD", "1-year")

# Company Context and Brand Clarification
COMPANY_CONTEXT = """
IMPORTANT CONTEXT: Beautiful Homes with Asian Paints is a comprehensive home decor platform and e-commerce shop, NOT a paint store.

WHAT WE ARE:
- Beautiful Homes is a digital design content platform and comprehensive home decor e-commerce shop
- We offer a complete range of home decor products and furnishings
- We are a subsidiary of Asian Paints but operate independently
- We do NOT sell paint products (paints are sold by Asian Paints directly)

WHAT WE DON'T SELL:
- Paint products (wall paint, ceiling paint, etc.)
- Paint accessories (brushes, rollers, etc.)
- Paint-related services

WHAT WE DO SELL - COMPLETE HOME DECOR CATALOG:
- Furniture: sofas, chairs, tables, beds, wardrobes, cabinets, desks, etc.
- Lighting: chandeliers, lamps, wall lights, ceiling lights, table lamps, etc.
- Rugs & Carpets: area rugs, runners, doormats, wall-to-wall carpets
- Bath Accessories: towel racks, soap dispensers, shower curtains, bath mats, etc.
- Home Furnishings: curtains, drapes, blinds, cushions, throws, bed linens
- Kitchen & Dining: dinnerware, cutlery, kitchen accessories, dining sets
- Wall Decor: mirrors, wall art, photo frames, clocks
- Storage Solutions: baskets, organizers, storage boxes
- Outdoor & Garden: garden furniture, planters, outdoor lighting
- Design consultation and inspiration content

When users ask for "paints" or "paint products", they should be directed to Asian Paints, not our home decor catalog.
"""

# API Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gpt-4o-mini")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))

# Performance Configuration
MAX_RETRIEVAL_DOCS = int(os.getenv("MAX_RETRIEVAL_DOCS", "20"))
MAX_CONVERSATION_HISTORY = int(os.getenv("MAX_CONVERSATION_HISTORY", "10"))

# Response Configuration
DEFAULT_RESPONSE_TIMEOUT = int(os.getenv("DEFAULT_RESPONSE_TIMEOUT", "30"))

# Retrieval Enhancements (Phase 1)
HYBRID_RETRIEVAL_ENABLED = (
    os.getenv("HYBRID_RETRIEVAL_ENABLED", "true").lower() == "true"
)
RRF_CONSTANT = float(os.getenv("RRF_CONSTANT", "30"))
BM25_TOP_K = int(os.getenv("BM25_TOP_K", "100"))
DENSE_TOP_K = int(os.getenv("DENSE_TOP_K", "100"))
RRF_KEEP_K = int(os.getenv("RRF_KEEP_K", "40"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "8"))

# Attribute extraction and contradiction filtering (Phase 1)
ATTRIBUTE_FILTER_ENABLED = (
    os.getenv("ATTRIBUTE_FILTER_ENABLED", "true").lower() == "true"
)
CONTRADICTION_THRESHOLD = float(os.getenv("CONTRADICTION_THRESHOLD", "0.3"))
CONTRADICTION_STAGE = os.getenv("CONTRADICTION_STAGE", "post")  # pre | post

# Fusion tuning
WEIGHTED_FUSION_ENABLED = os.getenv("WEIGHTED_FUSION_ENABLED", "true").lower() == "true"
SPEC_BM25_WEIGHT = float(os.getenv("SPEC_BM25_WEIGHT", "0.6"))
SPEC_DENSE_WEIGHT = float(os.getenv("SPEC_DENSE_WEIGHT", "0.4"))
STYLE_BM25_WEIGHT = float(os.getenv("STYLE_BM25_WEIGHT", "0.4"))
STYLE_DENSE_WEIGHT = float(os.getenv("STYLE_DENSE_WEIGHT", "0.6"))

# Cross-encoder reranking
RERANKER_ENABLED = os.getenv("RERANKER_ENABLED", "true").lower() == "true"
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANKER_INPUT_K = int(os.getenv("RERANKER_INPUT_K", "40"))

# Router & Must-have filtering (config-driven, optional)
ROUTER_LLM_FALLBACK_ENABLED = (
    os.getenv("ROUTER_LLM_FALLBACK_ENABLED", "true").lower() == "true"
)
MUST_HAVE_FILTER_ENABLED = (
    os.getenv("MUST_HAVE_FILTER_ENABLED", "true").lower() == "true"
)
# Optional JSON string mapping must-have facet names to regex patterns
# Example:
#   {"blackout":["(^|[^a-z])blackout(s)?([^a-z]|$)"], "machine_washable":["machine[\\s-]?wash(able)?"]}
MUST_HAVE_REGEX_JSON = os.getenv("MUST_HAVE_REGEX_JSON", "")

# Facet backoff (SPEC path) configuration
BACKOFF_ENABLED = os.getenv("BACKOFF_ENABLED", "true").lower() == "true"
BACKOFF_MIN_CANDIDATES = int(os.getenv("BACKOFF_MIN_CANDIDATES", "10"))
BACKOFF_EXPAND_KEEP_K = int(os.getenv("BACKOFF_EXPAND_KEEP_K", "40"))
BACKOFF_EXPAND_BM25_K = int(os.getenv("BACKOFF_EXPAND_BM25_K", "100"))
BACKOFF_EXPAND_DENSE_K = int(os.getenv("BACKOFF_EXPAND_DENSE_K", "100"))
# Optional: regexes to identify secondary facets to relax in order
# Example: {"orientation":["east[- ]facing|west[- ]facing"], "color_soft":["pastel|earthy|muted"]}
BACKOFF_RELAX_REGEX_JSON = os.getenv(
    "BACKOFF_RELAX_REGEX_JSON",
    "{"
    "orientation"
    ": ["
    "(?:east|west|north|south)[- ]facing"
    "], "
    "color_soft"
    ": ["
    "pastel|muted|earthy"
    "]}",
)

# Brand Configuration
DEFAULT_BRANDS = [
    "Asian Paints Beautiful Homes",
    "Nilaya Floor Coverings by Asian Paints with Jaipur Rugs",
    "ROOHE",
    "FRIDA",
    "Remington",
    "Kausar",
    "Mosaique",
]

# Product Categories
PRODUCT_CATEGORIES = ["furnishing", "lights", "bath", "rugs", "furniture"]

# Product Type Mappings are now generated dynamically from the dataset
# No hardcoded mappings needed - they are loaded from product_type_mappings.json

# Warranty Information
WARRANTY_INFO = {
    "standard_period": DEFAULT_WARRANTY_PERIOD,
    "coverage": "defects in materials and workmanship",
    "contact": "customer service team",
    "company": COMPANY_NAME,
}

# Orchestrator Configuration
ORCHESTRATOR_TYPE = os.getenv("ORCHESTRATOR_TYPE", "openai")  # openai only for now

# Orchestrator-specific configurations
ORCHESTRATOR_CONFIGS = {
    "openai": {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "max_tokens": int(os.getenv("OPENAI_MAX_TOKENS", "300")),
        "temperature": float(os.getenv("OPENAI_TEMPERATURE", "0.1")),
        "timeout": int(os.getenv("OPENAI_TIMEOUT", "30")),
    }
}


def get_config() -> Dict[str, Any]:
    """Get all configuration as a dictionary"""
    return {
        "company_name": COMPANY_NAME,
        "company_brand": COMPANY_BRAND,
        "company_context": COMPANY_CONTEXT,
        "warranty_period": DEFAULT_WARRANTY_PERIOD,
        "max_retrieval_docs": MAX_RETRIEVAL_DOCS,
        "max_conversation_history": MAX_CONVERSATION_HISTORY,
        "default_brands": DEFAULT_BRANDS,
        "product_categories": PRODUCT_CATEGORIES,
        "product_type_mappings": "dynamic",  # Now loaded from dataset
        "warranty_info": WARRANTY_INFO,
    }


def validate_openai_key() -> bool:
    """Validate that OpenAI API key is properly set (prefers .env over system)."""
    # Reload .env to allow overriding system env
    load_environment_vars()
    current_key = os.getenv("OPENAI_API_KEY")
    if not current_key or current_key == "your_openai_api_key_here":
        print("❌ OPENAI_API_KEY is not properly configured!")
        print("Please set your OpenAI API key in one of the following ways:")
        print("1. Create a .env file in the backend directory with:")
        print("   OPENAI_API_KEY=your_actual_api_key_here")
        print("2. Set the environment variable:")
        print("   Windows: set OPENAI_API_KEY=your_actual_api_key_here")
        print("   Linux/Mac: export OPENAI_API_KEY=your_actual_api_key_here")
        return False
    return True


def get_openai_key() -> str:
    """Get OpenAI API key with validation, preferring .env over system env."""
    load_environment_vars()
    key = os.getenv("OPENAI_API_KEY")
    if not key or key == "your_openai_api_key_here":
        raise ValueError("OpenAI API key is not properly configured")
    return key
