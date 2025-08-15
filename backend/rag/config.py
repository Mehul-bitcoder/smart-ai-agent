"""
Enhanced Configuration Management for RAG Components

This module provides centralized configuration for:
- Intent classifier settings
- Domain classification settings
- Content indexing settings
- Model configurations
- Environment variables
- Default values
"""

import os
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(".env")


@dataclass
class DomainClassificationConfig:
    """Configuration for domain classification during indexing"""

    # spaCy model configuration
    model_name: str = os.getenv("DOMAIN_CLASSIFIER_MODEL", "en_core_web_sm")

    # Domain detection settings
    min_confidence_threshold: float = float(
        os.getenv("DOMAIN_CONFIDENCE_THRESHOLD", "0.6")
    )
    enable_score_breakdown: bool = True
    max_keywords_per_domain: int = int(os.getenv("MAX_KEYWORDS_PER_DOMAIN", "10"))
    max_entities_per_domain: int = int(os.getenv("MAX_ENTITIES_PER_DOMAIN", "5"))

    # Domain categories
    available_domains: List[str] = None

    def __post_init__(self):
        if self.available_domains is None:
            domains = os.getenv("SUPPORTED_DOMAINS")
            if domains:
                self.available_domains = [d.strip() for d in domains.split(",")]
            else:
                self.available_domains = [
                    "DESIGN",
                    "VASTU",
                    "TIPS",
                    "TRENDS",
                    "MATERIALS",
                    "ROOM_SPECIFIC",
                    "GENERAL",
                ]


@dataclass
class IntentClassificationConfig:
    """Configuration for intent classification"""

    # Intent distribution (Phase 3 requirements)
    intent_distribution: Dict[str, float] = None

    # Knowledge vs product split
    knowledge_vs_product_split: float = float(
        os.getenv("KNOWLEDGE_VS_PRODUCT_SPLIT", "0.87")
    )

    # Domain awareness settings
    domain_aware_classification: bool = (
        os.getenv("DOMAIN_AWARE_CLASSIFICATION", "true").lower() == "true"
    )
    domain_confidence_boost: float = float(os.getenv("DOMAIN_CONFIDENCE_BOOST", "0.15"))

    # Confidence thresholds
    min_confidence_threshold: float = float(
        os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.7")
    )
    fallback_strategy: str = os.getenv("INTENT_FALLBACK_STRATEGY", "best_confidence")

    def __post_init__(self):
        if self.intent_distribution is None:
            self.intent_distribution = {
                "BLOG_QUERY": 0.87,
                "PRODUCT_SEARCH": 0.05,
                "BUDGET_QUERY": 0.04,
                "PRODUCT_DETAIL": 0.03,
                "WARRANTY_QUERY": 0.01,
            }


@dataclass
class ContentIndexingConfig:
    """Configuration for content indexing"""

    # Performance settings
    batch_size: int = int(os.getenv("INDEXING_BATCH_SIZE", "100"))
    enable_parallel_processing: bool = (
        os.getenv("ENABLE_PARALLEL_INDEXING", "true").lower() == "true"
    )
    max_workers: int = int(os.getenv("INDEXING_MAX_WORKERS", "4"))

    # Metadata optimization
    max_keywords_per_content: int = int(os.getenv("MAX_KEYWORDS_PER_CONTENT", "10"))
    max_entities_per_content: int = int(os.getenv("MAX_ENTITIES_PER_CONTENT", "5"))
    max_summary_length: int = int(os.getenv("MAX_SUMMARY_LENGTH", "150"))
    max_reasoning_length: int = int(os.getenv("MAX_REASONING_LENGTH", "100"))

    # Content analysis
    enable_difficulty_analysis: bool = (
        os.getenv("ENABLE_DIFFICULTY_ANALYSIS", "true").lower() == "true"
    )
    enable_read_time_estimation: bool = (
        os.getenv("ENABLE_READ_TIME_ESTIMATION", "true").lower() == "true"
    )
    words_per_minute: int = int(os.getenv("WORDS_PER_MINUTE", "200"))

    # Storage optimization
    compress_text_fields: bool = (
        os.getenv("COMPRESS_TEXT_FIELDS", "true").lower() == "true"
    )
    compact_score_formats: bool = (
        os.getenv("COMPACT_SCORE_FORMATS", "true").lower() == "true"
    )


@dataclass
class FastClassificationConfig:
    """Configuration for fast intent classification"""

    # Performance settings
    enable_caching: bool = (
        os.getenv("ENABLE_CLASSIFICATION_CACHING", "true").lower() == "true"
    )
    cache_ttl: int = int(os.getenv("CLASSIFICATION_CACHE_TTL", "3600"))  # 1 hour
    max_cache_size: int = int(os.getenv("MAX_CLASSIFICATION_CACHE_SIZE", "1000"))

    # Fallback settings
    enable_fast_fallback: bool = (
        os.getenv("ENABLE_FAST_FALLBACK", "true").lower() == "true"
    )
    fallback_timeout: float = float(os.getenv("FALLBACK_TIMEOUT", "0.5"))  # 500ms


class IntentClassifierConfig:
    """Configuration for intent classification system"""

    # Fine-tuned model settings
    FINE_TUNED_MODEL_NAME: Optional[str] = os.getenv("FINE_TUNED_MODEL_NAME")
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")

    # Confidence thresholds
    MIN_CONFIDENCE_THRESHOLD: float = float(
        os.getenv("MIN_CONFIDENCE_THRESHOLD", "0.7")
    )

    # Logging settings
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # Performance settings
    ENABLE_PERFORMANCE_MONITORING: bool = (
        os.getenv("ENABLE_PERFORMANCE_MONITORING", "true").lower() == "true"
    )

    @classmethod
    def get_classifier_config(cls) -> dict:
        """Get configuration for intent classifier"""
        return {
            "fine_tuned_model_name": cls.FINE_TUNED_MODEL_NAME,
            "api_key": cls.OPENAI_API_KEY,
            "min_confidence_threshold": cls.MIN_CONFIDENCE_THRESHOLD,
        }

    @classmethod
    def should_use_fine_tuned_model(cls) -> bool:
        """Check if fine-tuned model should be used"""
        return bool(cls.FINE_TUNED_MODEL_NAME and cls.OPENAI_API_KEY)

    @classmethod
    def validate_config(cls) -> list[str]:
        """Validate configuration and return list of issues"""
        issues = []

        if cls.FINE_TUNED_MODEL_NAME and not cls.OPENAI_API_KEY:
            issues.append("FINE_TUNED_MODEL_NAME is set but OPENAI_API_KEY is missing")

        if cls.MIN_CONFIDENCE_THRESHOLD < 0.0 or cls.MIN_CONFIDENCE_THRESHOLD > 1.0:
            issues.append("MIN_CONFIDENCE_THRESHOLD must be between 0.0 and 1.0")

        return issues


class EnhancedSystemConfig:
    """Centralized configuration management for all RAG components"""

    def __init__(self):
        self.domain_config = DomainClassificationConfig()
        self.intent_config = IntentClassificationConfig()
        self.content_config = ContentIndexingConfig()
        self.fast_config = FastClassificationConfig()

    @classmethod
    def from_environment(cls) -> "EnhancedSystemConfig":
        """Create configuration from environment variables"""
        return cls()

    def get_domain_config(self) -> DomainClassificationConfig:
        """Get domain classification configuration"""
        return self.domain_config

    def get_intent_config(self) -> IntentClassificationConfig:
        """Get intent classification configuration"""
        return self.intent_config

    def get_content_config(self) -> ContentIndexingConfig:
        """Get content indexing configuration"""
        return self.content_config

    def get_fast_config(self) -> FastClassificationConfig:
        """Get fast classification configuration"""
        return self.fast_config

    def get_all_configs(self) -> Dict[str, Any]:
        """Get all configurations as a dictionary"""
        return {
            "domain": self.domain_config.__dict__,
            "intent": self.intent_config.__dict__,
            "content": self.content_config.__dict__,
            "fast": self.fast_config.__dict__,
        }

    def validate(self) -> List[str]:
        """Validate all configurations and return list of issues"""
        issues = []

        # Validate domain config
        if (
            self.domain_config.min_confidence_threshold < 0.0
            or self.domain_config.min_confidence_threshold > 1.0
        ):
            issues.append("Domain confidence threshold must be between 0.0 and 1.0")

        # Validate intent config
        total_prob = sum(self.intent_config.intent_distribution.values())
        if abs(total_prob - 1.0) > 0.01:
            issues.append(
                f"Intent distribution probabilities sum to {total_prob}, not 1.0"
            )

        if (
            self.intent_config.domain_confidence_boost < 0.0
            or self.intent_config.domain_confidence_boost > 0.5
        ):
            issues.append("Domain confidence boost must be between 0.0 and 0.5")

        # Validate content config
        if self.content_config.batch_size <= 0:
            issues.append("Indexing batch size must be > 0")

        if self.content_config.max_workers <= 0:
            issues.append("Indexing max workers must be > 0")

        return issues


# Global configuration instance
_enhanced_config = None


def get_enhanced_config() -> EnhancedSystemConfig:
    """Get global enhanced system configuration"""
    global _enhanced_config
    if _enhanced_config is None:
        _enhanced_config = EnhancedSystemConfig.from_environment()
    return _enhanced_config


def get_domain_config() -> DomainClassificationConfig:
    """Get domain classification configuration"""
    return get_enhanced_config().get_domain_config()


def get_intent_config() -> IntentClassificationConfig:
    """Get intent classification configuration"""
    return get_enhanced_config().get_intent_config()


def get_content_config() -> ContentIndexingConfig:
    """Get content indexing configuration"""
    return get_enhanced_config().get_content_config()


def get_fast_config() -> FastClassificationConfig:
    """Get fast classification configuration"""
    return get_enhanced_config().get_fast_config()


# Environment variable documentation
ENV_VARS_DOC = """
Environment Variables for Enhanced RAG System:

# Core Intent Classification
FINE_TUNED_MODEL_NAME: Name of the fine-tuned OpenAI model (optional)
    Example: "ft:gpt-3.5-turbo-0613:your-org:your-model-name:1234567890"

OPENAI_API_KEY: OpenAI API key for fine-tuned model access (optional)
    Example: "sk-..."

MIN_CONFIDENCE_THRESHOLD: Minimum confidence for fine-tuned model (default: 0.7)
    Range: 0.0 to 1.0

# Domain Classification
DOMAIN_CLASSIFIER_MODEL: spaCy model for domain classification (default: en_core_web_sm)
    Options: en_core_web_sm, en_core_web_md, en_core_web_lg

DOMAIN_CONFIDENCE_THRESHOLD: Minimum confidence for domain classification (default: 0.6)
    Range: 0.0 to 1.0

SUPPORTED_DOMAINS: Comma-separated list of supported domains
    Default: DESIGN,VASTU,TIPS,TRENDS,MATERIALS,ROOM_SPECIFIC,GENERAL

MAX_KEYWORDS_PER_DOMAIN: Maximum keywords to extract per domain (default: 10)
MAX_ENTITIES_PER_DOMAIN: Maximum entities to extract per domain (default: 5)

# Intent Classification
INTENT_CONFIDENCE_THRESHOLD: Minimum confidence for intent classification (default: 0.7)
INTENT_FALLBACK_STRATEGY: Fallback strategy for intent classification (default: best_confidence)
    Options: best_confidence, first_available

KNOWLEDGE_VS_PRODUCT_SPLIT: Balance between knowledge and product focus (default: 0.87)
    Range: 0.0 to 1.0

DOMAIN_AWARE_CLASSIFICATION: Enable domain-aware classification (default: true)
DOMAIN_CONFIDENCE_BOOST: Confidence boost for domain matches (default: 0.15)
    Range: 0.0 to 0.5

# Content Indexing
INDEXING_BATCH_SIZE: Batch size for content indexing (default: 100)
ENABLE_PARALLEL_INDEXING: Enable parallel processing (default: true)
INDEXING_MAX_WORKERS: Maximum workers for parallel indexing (default: 4)

MAX_KEYWORDS_PER_CONTENT: Maximum keywords per content item (default: 10)
MAX_ENTITIES_PER_CONTENT: Maximum entities per content item (default: 5)
MAX_SUMMARY_LENGTH: Maximum summary length (default: 150)
MAX_REASONING_LENGTH: Maximum reasoning length (default: 100)

ENABLE_DIFFICULTY_ANALYSIS: Enable content difficulty analysis (default: true)
ENABLE_READ_TIME_ESTIMATION: Enable read time estimation (default: true)
WORDS_PER_MINUTE: Reading speed for time estimation (default: 200)

COMPRESS_TEXT_FIELDS: Enable text field compression (default: true)
COMPACT_SCORE_FORMATS: Enable compact score formats (default: true)

# Fast Classification
ENABLE_CLASSIFICATION_CACHING: Enable classification result caching (default: true)
CLASSIFICATION_CACHE_TTL: Cache time-to-live in seconds (default: 3600)
MAX_CLASSIFICATION_CACHE_SIZE: Maximum cache size (default: 1000)

ENABLE_FAST_FALLBACK: Enable fast fallback classification (default: true)
FALLBACK_TIMEOUT: Fallback timeout in seconds (default: 0.5)

# General Settings
LOG_LEVEL: Logging level (default: INFO)
    Options: DEBUG, INFO, WARNING, ERROR

ENABLE_PERFORMANCE_MONITORING: Enable performance monitoring (default: true)
    Options: true, false
"""
