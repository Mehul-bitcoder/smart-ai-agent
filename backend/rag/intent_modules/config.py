"""
Intent Classifier Configuration Management

This module provides configuration management for different intent classification implementations.
Enhanced with Phase 4: Blog + Product Integration features.
"""

import os
from typing import Dict, Any, Optional
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(".env")


@dataclass
class IntentClassifierConfig:
    """Configuration for intent classifiers with Phase 4 enhancements"""

    # General settings
    implementation: str = (
        "hybrid"  # "openai", "huggingface", "rule_based", "hybrid" - hybrid uses 3-stack approach
    )
    min_confidence_threshold: float = 0.7
    fallback_strategy: str = "best_confidence"  # "best_confidence" or "first_available"

    # Intent distribution settings for Phase 3
    intent_distribution: Dict[str, float] = None
    knowledge_vs_product_split: float = (
        0.60  # 60% knowledge, 40% product focus (balanced for hybrid)
    )
    domain_aware_classification: bool = True
    domain_confidence_boost: float = 0.15  # Boost confidence for clear domain matches

    # Phase 4: Enhanced Blog + Product Integration
    enable_phase4_features: bool = True
    enable_domain_classification: bool = True
    enable_hybrid_responses: bool = True
    enable_smart_routing: bool = True

    # Phase 4: Domain classification settings
    supported_domains: list = (
        None  # VASTU, DESIGN, TIPS, TRENDS, MATERIALS, ROOM_SPECIFIC, GENERAL
    )
    domain_classifier_model: str = "en_core_web_sm"
    domain_confidence_threshold: float = 0.6

    # Phase 4: Content routing settings
    routing_strategy: str = "smart"  # smart, hybrid, knowledge_first, product_first
    knowledge_search_strategies: list = None
    product_enhancement_strategies: list = None

    # Phase 4: Response enhancement settings
    max_knowledge_docs: int = 5
    max_enhancement_products: int = 3
    knowledge_relevance_threshold: float = 0.6
    product_relevance_threshold: float = 0.5

    # OpenAI settings
    openai_model_name: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_temperature: float = 0.0
    openai_max_tokens: int = 10

    # HuggingFace settings
    huggingface_model_name: str = "distilbert-base-uncased"
    huggingface_num_labels: int = 5  # Updated for 5 intent types
    huggingface_max_length: int = 512
    huggingface_device: str = "cpu"

    # Rule-based settings
    rule_based_similarity_threshold: float = 0.5
    rule_based_patterns: Optional[Dict[str, Any]] = None

    # Hybrid settings
    hybrid_implementations: list = None  # List of implementation names to try

    # Domain classification settings
    domain_classifier_model: str = "en_core_web_sm"
    domain_classification_enabled: bool = True

    def __post_init__(self):
        """Set default values after initialization"""
        if self.hybrid_implementations is None:
            self.hybrid_implementations = [
                "huggingface",  # First priority - ML model for intelligent classification
                "rule_based",  # Second priority - fast, reliable fallback
                "openai",  # Last resort - complex cases and edge scenarios
            ]

        if self.intent_distribution is None:
            self.intent_distribution = {
                "BLOG_QUERY": 0.40,  # Knowledge queries (balanced for hybrid)
                "PRODUCT_SEARCH": 0.25,  # Product searches
                "BUDGET_QUERY": 0.15,  # Budget questions
                "PRODUCT_DETAIL": 0.12,  # Product details
                "WARRANTY_QUERY": 0.08,  # Warranty/support
            }

        # Phase 4: Set default domains
        if self.supported_domains is None:
            self.supported_domains = [
                "VASTU",
                "DESIGN",
                "TIPS",
                "TRENDS",
                "MATERIALS",
                "ROOM_SPECIFIC",
                "GENERAL",
            ]

        # Phase 4: Set default search strategies
        if self.knowledge_search_strategies is None:
            self.knowledge_search_strategies = [
                "blog_content_search",
                "domain_filtered_search",
                "contextual_knowledge_search",
                "semantic_search",
                "keyword_search",
            ]

        if self.product_enhancement_strategies is None:
            self.product_enhancement_strategies = [
                "product_recommendation_search",
                "category_based_search",
                "enhancement_search",
                "contextual_product_search",
            ]

    @classmethod
    def from_environment(cls) -> "IntentClassifierConfig":
        """Create configuration from environment variables"""
        config = cls()

        # General settings
        config.implementation = os.getenv("INTENT_IMPLEMENTATION", "hybrid")
        config.min_confidence_threshold = float(
            os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.7")
        )
        config.fallback_strategy = os.getenv(
            "INTENT_FALLBACK_STRATEGY", "best_confidence"
        )

        # Intent distribution settings
        config.knowledge_vs_product_split = float(
            os.getenv("KNOWLEDGE_VS_PRODUCT_SPLIT", "0.60")
        )
        config.domain_aware_classification = (
            os.getenv("DOMAIN_AWARE_CLASSIFICATION", "true").lower() == "true"
        )
        config.domain_confidence_boost = float(
            os.getenv("DOMAIN_CONFIDENCE_BOOST", "0.15")
        )

        # Phase 4: Enhanced features
        config.enable_phase4_features = (
            os.getenv("ENABLE_PHASE4_FEATURES", "true").lower() == "true"
        )
        config.enable_domain_classification = (
            os.getenv("ENABLE_DOMAIN_CLASSIFICATION", "true").lower() == "true"
        )
        config.enable_hybrid_responses = (
            os.getenv("ENABLE_HYBRID_RESPONSES", "true").lower() == "true"
        )
        config.enable_smart_routing = (
            os.getenv("ENABLE_SMART_ROUTING", "true").lower() == "true"
        )

        # Phase 4: Domain settings
        supported_domains = os.getenv("SUPPORTED_DOMAINS")
        if supported_domains:
            config.supported_domains = [d.strip() for d in supported_domains.split(",")]

        config.domain_classifier_model = os.getenv(
            "DOMAIN_CLASSIFIER_MODEL", config.domain_classifier_model
        )
        config.domain_confidence_threshold = float(
            os.getenv(
                "DOMAIN_CONFIDENCE_THRESHOLD", str(config.domain_confidence_threshold)
            )
        )

        # Phase 4: Routing settings
        config.routing_strategy = os.getenv("ROUTING_STRATEGY", config.routing_strategy)

        # Phase 4: Search strategies
        knowledge_strategies = os.getenv("KNOWLEDGE_SEARCH_STRATEGIES")
        if knowledge_strategies:
            config.knowledge_search_strategies = [
                s.strip() for s in knowledge_strategies.split(",")
            ]

        product_strategies = os.getenv("PRODUCT_ENHANCEMENT_STRATEGIES")
        if product_strategies:
            config.product_enhancement_strategies = [
                s.strip() for s in product_strategies.split(",")
            ]

        # Phase 4: Performance settings
        config.max_knowledge_docs = int(
            os.getenv("MAX_KNOWLEDGE_DOCS", str(config.max_knowledge_docs))
        )
        config.max_enhancement_products = int(
            os.getenv("MAX_ENHANCEMENT_PRODUCTS", str(config.max_enhancement_products))
        )
        config.knowledge_relevance_threshold = float(
            os.getenv(
                "KNOWLEDGE_RELEVANCE_THRESHOLD",
                str(config.knowledge_relevance_threshold),
            )
        )
        config.product_relevance_threshold = float(
            os.getenv(
                "PRODUCT_RELEVANCE_THRESHOLD", str(config.product_relevance_threshold)
            )
        )

        # OpenAI settings
        config.openai_model_name = os.getenv("FINE_TUNED_MODEL_NAME")
        config.openai_api_key = os.getenv("OPENAI_API_KEY")
        config.openai_temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.0"))
        config.openai_max_tokens = int(os.getenv("OPENAI_MAX_TOKENS", "10"))

        # HuggingFace settings
        config.huggingface_model_name = os.getenv(
            "HF_MODEL_NAME", "distilbert-base-uncased"
        )
        config.huggingface_num_labels = int(os.getenv("HF_NUM_LABELS", "5"))
        config.huggingface_max_length = int(os.getenv("HF_MAX_LENGTH", "512"))
        config.huggingface_device = os.getenv("HF_DEVICE", "cpu")

        # Rule-based settings
        config.rule_based_similarity_threshold = float(
            os.getenv("RULE_SIMILARITY_THRESHOLD", "0.5")
        )

        # Hybrid settings
        hybrid_impls = os.getenv("HYBRID_IMPLEMENTATIONS")
        if hybrid_impls:
            config.hybrid_implementations = [
                impl.strip() for impl in hybrid_impls.split(",")
            ]

        # Domain classification settings
        config.domain_classifier_model = os.getenv(
            "DOMAIN_CLASSIFIER_MODEL", "en_core_web_sm"
        )
        config.domain_classification_enabled = (
            os.getenv("DOMAIN_CLASSIFICATION_ENABLED", "true").lower() == "true"
        )

        return config

    def get_implementation_config(self, implementation: str) -> Dict[str, Any]:
        """Get configuration for a specific implementation"""
        if implementation == "openai":
            return {
                "model_name": self.openai_model_name,
                "api_key": self.openai_api_key,
                "temperature": self.openai_temperature,
                "max_tokens": self.openai_max_tokens,
            }
        elif implementation == "huggingface":
            return {
                "model_name": self.huggingface_model_name,
                "num_labels": self.huggingface_num_labels,
                "max_length": self.huggingface_max_length,
                "device": self.huggingface_device,
            }
        elif implementation == "rule_based":
            return {
                "similarity_threshold": self.rule_based_similarity_threshold,
                "patterns": self.rule_based_patterns,
            }
        elif implementation == "hybrid":  # Hybrid 3-stack approach
            return {
                "intent_distribution": self.intent_distribution,
                "knowledge_vs_product_split": self.knowledge_vs_product_split,
                "domain_aware_classification": self.domain_aware_classification,
                "domain_confidence_boost": self.domain_confidence_boost,
                "domain_classifier_model": self.domain_classifier_model,
                "domain_classification_enabled": self.domain_classification_enabled,
            }
        else:
            return {}

    def get_hybrid_config(self) -> Dict[str, Any]:
        """Get configuration for hybrid classifier"""
        return {
            "implementations": self.hybrid_implementations,
            "min_confidence_threshold": self.min_confidence_threshold,
            "fallback_strategy": self.fallback_strategy,
            "implementation_configs": {
                impl: self.get_implementation_config(impl)
                for impl in self.hybrid_implementations
            },
        }

    def get_phase4_config(self) -> Dict[str, Any]:
        """Get Phase 4 enhanced features configuration"""
        return {
            "enabled": self.enable_phase4_features,
            "domain_classification": {
                "enabled": self.enable_domain_classification,
                "supported_domains": self.supported_domains,
                "model": self.domain_classifier_model,
                "confidence_threshold": self.domain_confidence_threshold,
            },
            "hybrid_responses": {
                "enabled": self.enable_hybrid_responses,
                "routing_strategy": self.routing_strategy,
            },
            "smart_routing": {
                "enabled": self.enable_smart_routing,
                "knowledge_strategies": self.knowledge_search_strategies,
                "product_strategies": self.product_enhancement_strategies,
            },
            "performance": {
                "max_knowledge_docs": self.max_knowledge_docs,
                "max_enhancement_products": self.max_enhancement_products,
                "knowledge_relevance_threshold": self.knowledge_relevance_threshold,
                "product_relevance_threshold": self.product_relevance_threshold,
            },
        }

    def validate(self) -> list:
        """Validate configuration and return list of issues"""
        issues = []

        # Check implementation
        valid_implementations = [
            "openai",
            "huggingface",
            "rule_based",
            "hybrid",  # Primary approach - 3-stack intent classification
        ]
        if self.implementation not in valid_implementations:
            issues.append(
                f"Invalid implementation: {self.implementation}. Valid: {valid_implementations}"
            )

        # Check confidence threshold
        if not 0.0 <= self.min_confidence_threshold <= 1.0:
            issues.append(
                f"Invalid confidence threshold: {self.min_confidence_threshold}. Must be 0.0-1.0"
            )

        # Check fallback strategy
        valid_strategies = ["best_confidence", "first_available"]
        if self.fallback_strategy not in valid_strategies:
            issues.append(
                f"Invalid fallback strategy: {self.fallback_strategy}. Valid: {valid_strategies}"
            )

        # Check intent distribution
        if self.intent_distribution:
            total_prob = sum(self.intent_distribution.values())
            if abs(total_prob - 1.0) > 0.01:  # Allow small rounding errors
                issues.append(
                    f"Intent distribution probabilities must sum to 1.0, got {total_prob}"
                )

        # Check knowledge vs product split
        if not 0.0 <= self.knowledge_vs_product_split <= 1.0:
            issues.append(
                f"Invalid knowledge vs product split: {self.knowledge_vs_product_split}. Must be 0.0-1.0"
            )

        # Check domain confidence boost
        if not 0.0 <= self.domain_confidence_boost <= 0.5:
            issues.append(
                f"Invalid domain confidence boost: {self.domain_confidence_boost}. Must be 0.0-0.5"
            )

        # Phase 4: Validate enhanced settings
        if self.enable_phase4_features:
            if not 0.0 <= self.knowledge_relevance_threshold <= 1.0:
                issues.append(
                    f"Invalid knowledge relevance threshold: {self.knowledge_relevance_threshold}. Must be 0.0-1.0"
                )

            if not 0.0 <= self.product_relevance_threshold <= 1.0:
                issues.append(
                    f"Invalid product relevance threshold: {self.product_relevance_threshold}. Must be 0.0-1.0"
                )

            if self.max_knowledge_docs <= 0:
                issues.append(
                    f"Invalid max_knowledge_docs: {self.max_knowledge_docs}. Must be > 0"
                )

            if self.max_enhancement_products <= 0:
                issues.append(
                    f"Invalid max_enhancement_products: {self.max_enhancement_products}. Must be > 0"
                )

        # Check OpenAI configuration
        if self.implementation == "openai" or "openai" in self.hybrid_implementations:
            if not self.openai_model_name:
                issues.append("OpenAI model name not configured")
            if not self.openai_api_key:
                issues.append("OpenAI API key not configured")

        # Check HuggingFace configuration
        if (
            self.implementation == "huggingface"
            or "huggingface" in self.hybrid_implementations
        ):
            if self.huggingface_device not in ["cpu", "cuda"]:
                issues.append(
                    f"Invalid HuggingFace device: {self.huggingface_device}. Valid: cpu, cuda"
                )

        return issues

    def is_valid(self) -> bool:
        """Check if configuration is valid"""
        return len(self.validate()) == 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            "implementation": self.implementation,
            "min_confidence_threshold": self.min_confidence_threshold,
            "fallback_strategy": self.fallback_strategy,
            "intent_distribution": self.intent_distribution,
            "knowledge_vs_product_split": self.knowledge_vs_product_split,
            "domain_aware_classification": self.domain_aware_classification,
            "domain_confidence_boost": self.domain_confidence_boost,
            "phase4_features": self.get_phase4_config(),
            "openai": {
                "model_name": self.openai_model_name,
                "api_key": "***" if self.openai_api_key else None,
                "temperature": self.openai_temperature,
                "max_tokens": self.openai_max_tokens,
            },
            "huggingface": {
                "model_name": self.huggingface_model_name,
                "num_labels": self.huggingface_num_labels,
                "max_length": self.huggingface_max_length,
                "device": self.huggingface_device,
            },
            "rule_based": {
                "similarity_threshold": self.rule_based_similarity_threshold,
                "patterns": self.rule_based_patterns,
            },
            "hybrid": {
                "implementations": self.hybrid_implementations,
            },
            "domain_classification": {
                "enabled": self.domain_classification_enabled,
                "model": self.domain_classifier_model,
            },
        }
