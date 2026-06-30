"""
Tool schemas and response contracts for LLM Tool Router.
"""

from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field


class BlogPassage(BaseModel):
    """Blog passage schema matching GPT-5 specification"""

    url: str
    title: str
    snippet: str
    text: str
    score: float = Field(ge=0.0, le=1.0)


class Product(BaseModel):
    """Product schema matching GPT-5 specification"""

    product_id: str
    name: str
    category: str
    price: int = Field(ge=0)
    availability: str = Field(description="in_stock or oos")
    image_url: str
    pdp_url: str
    style: List[str] = Field(default_factory=list)
    colors: List[str] = Field(default_factory=list)
    materials: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    match_score: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(description="One-line rationale for recommendation")


class Source(BaseModel):
    """Source citation schema matching GPT-5 specification"""

    title: str
    url: str


class ToolSchemas:
    """JSON schemas for LLM function calling tools matching GPT-5 specification"""

    @staticmethod
    def llm_router() -> Dict[str, Any]:
        """Schema for LLM router tool"""
        return {
            "name": "llm_router",
            "description": "Decide route and extract entities from user query",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "User query to analyze"}
                },
                "required": ["query"],
            },
        }

    @staticmethod
    def style_match() -> Dict[str, Any]:
        """Schema for style matching tool"""
        return {
            "name": "style_match",
            "description": "Translate user needs into product filters",
            "parameters": {
                "type": "object",
                "properties": {
                    "entities": {
                        "type": "object",
                        "description": "Extracted entities from router",
                        "properties": {
                            "room": {"type": "string"},
                            "style": {"type": "string"},
                            "budget_band": {
                                "type": "string",
                                "enum": ["low", "mid", "high"],
                            },
                            "categories": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "constraints": {"type": "string"},
                        },
                    }
                },
                "required": ["entities"],
            },
        }

    @staticmethod
    def hybrid_search_blogs() -> Dict[str, Any]:
        """Schema for hybrid blog search tool"""
        return {
            "name": "hybrid_search_blogs",
            "description": "Search blog content using hybrid retrieval (BM25 + dense + RRF + rerank)",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query for blog content",
                    },
                    "filters": {
                        "type": "object",
                        "description": "Optional filters for room type, style, size",
                        "properties": {
                            "room_type": {"type": "string"},
                            "style": {"type": "string"},
                            "size": {"type": "string"},
                        },
                    },
                    "attributes": {
                        "type": "object",
                        "description": "Router-provided attributes (audience, room, style, budget, theme, tone)",
                        "additionalProperties": True,
                    },
                    "paraphrases": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Router-provided paraphrases for multi-view retrieval",
                    },
                    "terms": {
                        "type": "object",
                        "description": "Router-provided term buckets",
                        "properties": {
                            "must_have": {"type": "array", "items": {"type": "string"}},
                            "nice_to_have": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "avoid": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of results to return",
                        "default": 6,
                        "minimum": 1,
                        "maximum": 10,
                    },
                },
                "required": ["query"],
            },
        }

    @staticmethod
    def style_match() -> Dict[str, Any]:
        """Schema for style matching tool"""
        return {
            "name": "style_match",
            "description": "Convert design advice to product filters and detect style preferences",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Design advice or query text to analyze",
                    },
                    "entities": {
                        "type": "object",
                        "description": "Extracted entities (room, style, budget, size)",
                        "properties": {
                            "room_type": {"type": "string"},
                            "style": {"type": "string"},
                            "budget": {"type": "integer"},
                            "size": {"type": "string"},
                        },
                    },
                },
                "required": ["text"],
            },
        }

    @staticmethod
    def hybrid_search_products() -> Dict[str, Any]:
        """Schema for hybrid product search tool"""
        return {
            "name": "hybrid_search_products",
            "description": "Search products using filters and semantic matching",
            "parameters": {
                "type": "object",
                "properties": {
                    "filters": {
                        "type": "object",
                        "description": "Product filters from style matching",
                        "properties": {
                            "category": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Product categories",
                            },
                            "style": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Style preferences",
                            },
                            "colors": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Color preferences",
                            },
                            "price_band": {
                                "type": "string",
                                "enum": ["low", "mid", "high"],
                                "description": "Price range",
                            },
                            "tags": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Product tags",
                            },
                        },
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of results to return",
                        "default": 6,
                        "minimum": 1,
                        "maximum": 10,
                    },
                },
                "required": ["filters"],
            },
        }

    @staticmethod
    def validate_contradictions() -> Dict[str, Any]:
        """Schema for ReAct-based contradiction validation tool"""
        return {
            "name": "validate_contradictions",
            "description": "ReAct-based critic for contradiction validation and quality improvement",
            "parameters": {
                "type": "object",
                "properties": {
                    "draft_response": {
                        "type": "object",
                        "description": "Draft response to validate and improve",
                    },
                    "blog_passages": {
                        "type": "array",
                        "description": "Retrieved blog passages for grounding validation",
                    },
                    "products": {
                        "type": "array",
                        "description": "Retrieved products for validation",
                    },
                    "tier_a_flags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Tier-A validation flags to address",
                    },
                },
                "required": ["draft_response"],
            },
        }

    @staticmethod
    def clarify() -> Dict[str, Any]:
        """Schema for clarification tool"""
        return {
            "name": "clarify",
            "description": "Ask clarifying questions when intent is ambiguous",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Clarifying question to ask user",
                    }
                },
                "required": ["question"],
            },
        }

    @staticmethod
    def get_all_schemas() -> List[Dict[str, Any]]:
        """Get all tool schemas for function calling matching GPT-5 specification"""
        return [
            ToolSchemas.llm_router(),
            ToolSchemas.style_match(),
            ToolSchemas.hybrid_search_blogs(),
            ToolSchemas.hybrid_search_products(),
            ToolSchemas.validate_contradictions(),
            ToolSchemas.clarify(),
        ]


class ResponseSchema(BaseModel):
    """Structured response schema matching GPT-5 specification"""

    plan: List[str] = Field(
        description="3-5 actionable steps", min_items=2, max_items=6
    )
    why: str = Field(description="Short grounded rationale", min_length=10)
    products: List[Product] = Field(
        default_factory=list, description="Product suggestions", max_items=6
    )
    sources: List[Source] = Field(
        default_factory=list, description="Blog citations", min_items=1
    )
    telemetry: Dict[str, Any] = Field(description="Router and retrieval metrics")

    class Config:
        extra = "forbid"  # Strict schema validation
