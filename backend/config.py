import os
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv(".env", override=True)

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
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gpt-3.5-turbo")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))

# Performance Configuration
MAX_RETRIEVAL_DOCS = int(os.getenv("MAX_RETRIEVAL_DOCS", "20"))
MAX_CONVERSATION_HISTORY = int(os.getenv("MAX_CONVERSATION_HISTORY", "10"))

# Response Configuration
DEFAULT_RESPONSE_TIMEOUT = int(os.getenv("DEFAULT_RESPONSE_TIMEOUT", "30"))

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
    """Validate that OpenAI API key is properly set"""
    if not OPENAI_API_KEY or OPENAI_API_KEY == "your_openai_api_key_here":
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
    """Get OpenAI API key with validation"""
    if not validate_openai_key():
        raise ValueError("OpenAI API key is not properly configured")
    return OPENAI_API_KEY
