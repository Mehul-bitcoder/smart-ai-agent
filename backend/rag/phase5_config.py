"""
Phase 5: Response Generation Configuration

This module provides configuration for:
- Response generation parameters
- Content processing settings
- Product integration settings
- Quality thresholds
- Template configurations
"""

import os
from typing import Dict, List, Any
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class ResponseGenerationConfig:
    """Configuration for response generation"""

    # OpenAI settings
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    openai_temperature: float = float(os.getenv("OPENAI_TEMPERATURE", "0.3"))
    openai_max_tokens: int = int(os.getenv("OPENAI_MAX_TOKENS", "500"))

    # Response types
    enable_knowledge_responses: bool = True
    enable_product_integration: bool = True
    enable_quality_assessment: bool = True

    # Content processing
    max_content_length: int = int(os.getenv("MAX_CONTENT_LENGTH", "5000"))
    min_content_quality: float = float(os.getenv("MIN_CONTENT_QUALITY", "0.4"))
    min_practical_value: float = float(os.getenv("MIN_PRACTICAL_VALUE", "0.3"))

    # Product integration
    max_product_suggestions: int = int(os.getenv("MAX_PRODUCT_SUGGESTIONS", "3"))
    min_product_relevance: float = float(os.getenv("MIN_PRODUCT_RELEVANCE", "0.3"))
    enable_product_filtering: bool = True

    # Quality thresholds
    min_confidence_threshold: float = float(
        os.getenv("MIN_CONFIDENCE_THRESHOLD", "0.6")
    )
    min_content_quality_threshold: float = float(
        os.getenv("MIN_CONTENT_QUALITY_THRESHOLD", "0.5")
    )
    min_product_relevance_threshold: float = float(
        os.getenv("MIN_PRODUCT_RELEVANCE_THRESHOLD", "0.4")
    )


@dataclass
class ContentProcessingConfig:
    """Configuration for content processing"""

    # HTML cleaning
    enable_html_cleaning: bool = True
    remove_navigation: bool = True
    remove_ads: bool = True
    remove_scripts: bool = True
    remove_styles: bool = True

    # Content extraction
    chunk_size: int = int(os.getenv("CONTENT_CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CONTENT_CHUNK_OVERLAP", "200"))
    max_sections: int = int(os.getenv("MAX_CONTENT_SECTIONS", "5"))
    min_section_length: int = int(os.getenv("MIN_SECTION_LENGTH", "50"))

    # Quality assessment
    enable_quality_scoring: bool = True
    enable_practical_assessment: bool = True
    enable_readability_calculation: bool = True

    # Noise patterns
    noise_patterns: List[str] = None

    def __post_init__(self):
        if self.noise_patterns is None:
            self.noise_patterns = [
                r"<script[^>]*>.*?</script>",
                r"<style[^>]*>.*?</style>",
                r"<nav[^>]*>.*?</nav>",
                r"<header[^>]*>.*?</header>",
                r"<footer[^>]*>.*?</footer>",
                r"<aside[^>]*>.*?</aside>",
                r"<form[^>]*>.*?</form>",
                r'<div[^>]*class="[^"]*(?:sidebar|navigation|menu|advertisement|banner)[^"]*"[^>]*>.*?</div>',
                r"<!--.*?-->",
                r"&[a-zA-Z]+;",
                r"\s+",
            ]


@dataclass
class ProductIntegrationConfig:
    """Configuration for product integration"""

    # Product suggestion settings
    enable_product_suggestions: bool = True
    max_suggestions: int = int(os.getenv("MAX_PRODUCT_SUGGESTIONS", "3"))
    min_relevance_score: float = float(os.getenv("MIN_PRODUCT_RELEVANCE", "0.3"))

    # Keyword extraction
    enable_keyword_extraction: bool = True
    max_keywords: int = int(os.getenv("MAX_KEYWORDS", "10"))
    min_keyword_length: int = int(os.getenv("MIN_KEYWORD_LENGTH", "3"))

    # Product keywords
    product_keywords: List[str] = None

    def __post_init__(self):
        if self.product_keywords is None:
            self.product_keywords = [
                "paint",
                "color",
                "finish",
                "texture",
                "coating",
                "primer",
                "brush",
                "roller",
                "spray",
                "tool",
                "equipment",
                "material",
                "surface",
                "wall",
                "ceiling",
                "floor",
                "furniture",
                "cabinet",
                "door",
                "window",
                "trim",
                "molding",
                "tile",
                "stone",
                "wood",
                "varnish",
                "stain",
                "sealer",
                "adhesive",
                "caulk",
                "putty",
            ]

    # Relevance scoring
    keyword_weight: float = float(os.getenv("KEYWORD_WEIGHT", "0.4"))
    query_weight: float = float(os.getenv("QUERY_WEIGHT", "0.4"))
    category_weight: float = float(os.getenv("CATEGORY_WEIGHT", "0.2"))


@dataclass
class TemplateConfig:
    """Configuration for response templates"""

    # Template styles
    enable_emoji: bool = True
    enable_markdown: bool = True
    enable_structured_formatting: bool = True

    # Response sections
    include_content_quality: bool = True
    include_practical_tips: bool = True
    include_materials_needed: bool = True
    include_difficulty_level: bool = True
    include_time_estimate: bool = True

    # Product suggestion formatting
    include_product_features: bool = True
    include_product_reasoning: bool = True
    include_price_information: bool = True
    include_relevance_score: bool = True

    # Formatting options
    max_takeaway_length: int = int(os.getenv("MAX_TAKEAWAY_LENGTH", "100"))
    max_tip_length: int = int(os.getenv("MAX_TIP_LENGTH", "80"))
    max_section_preview: int = int(os.getenv("MAX_SECTION_PREVIEW", "200"))


@dataclass
class QualityControlConfig:
    """Configuration for quality control"""

    # Quality thresholds
    min_confidence: float = float(os.getenv("MIN_CONFIDENCE", "0.6"))
    min_content_quality: float = float(os.getenv("MIN_CONTENT_QUALITY", "0.5"))
    min_product_relevance: float = float(os.getenv("MIN_PRODUCT_RELEVANCE", "0.4"))

    # Assessment weights
    confidence_weight: float = float(os.getenv("CONFIDENCE_WEIGHT", "0.7"))
    content_quality_weight: float = float(os.getenv("CONTENT_QUALITY_WEIGHT", "0.2"))
    product_relevance_weight: float = float(
        os.getenv("PRODUCT_RELEVANCE_WEIGHT", "0.1")
    )

    # Regeneration triggers
    auto_regenerate_low_quality: bool = False
    max_regeneration_attempts: int = int(os.getenv("MAX_REGENERATION_ATTEMPTS", "3"))

    # Quality indicators
    enable_quality_indicators: bool = True
    enable_practical_indicators: bool = True
    enable_structure_indicators: bool = True


@dataclass
class Phase5Config:
    """Complete Phase 5 configuration"""

    response_generation: ResponseGenerationConfig = None
    content_processing: ContentProcessingConfig = None
    product_integration: ProductIntegrationConfig = None
    templates: TemplateConfig = None
    quality_control: QualityControlConfig = None

    def __post_init__(self):
        if self.response_generation is None:
            self.response_generation = ResponseGenerationConfig()
        if self.content_processing is None:
            self.content_processing = ContentProcessingConfig()
        if self.product_integration is None:
            self.product_integration = ProductIntegrationConfig()
        if self.templates is None:
            self.templates = TemplateConfig()
        if self.quality_control is None:
            self.quality_control = QualityControlConfig()

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            "response_generation": self.response_generation.__dict__,
            "content_processing": self.content_processing.__dict__,
            "product_integration": self.product_integration.__dict__,
            "templates": self.templates.__dict__,
            "quality_control": self.quality_control.__dict__,
        }

    def update_from_env(self):
        """Update configuration from environment variables"""
        # Response generation
        if os.getenv("OPENAI_MODEL"):
            self.response_generation.openai_model = os.getenv("OPENAI_MODEL")
        if os.getenv("OPENAI_TEMPERATURE"):
            self.response_generation.openai_temperature = float(
                os.getenv("OPENAI_TEMPERATURE")
            )

        # Content processing
        if os.getenv("CONTENT_CHUNK_SIZE"):
            self.content_processing.chunk_size = int(os.getenv("CONTENT_CHUNK_SIZE"))
        if os.getenv("MAX_CONTENT_SECTIONS"):
            self.content_processing.max_sections = int(
                os.getenv("MAX_CONTENT_SECTIONS")
            )

        # Product integration
        if os.getenv("MAX_PRODUCT_SUGGESTIONS"):
            self.product_integration.max_suggestions = int(
                os.getenv("MAX_PRODUCT_SUGGESTIONS")
            )
        if os.getenv("MIN_PRODUCT_RELEVANCE"):
            self.product_integration.min_relevance_score = float(
                os.getenv("MIN_PRODUCT_RELEVANCE")
            )

        # Quality control
        if os.getenv("MIN_CONFIDENCE"):
            self.quality_control.min_confidence = float(os.getenv("MIN_CONFIDENCE"))
        if os.getenv("MIN_CONTENT_QUALITY"):
            self.quality_control.min_content_quality = float(
                os.getenv("MIN_CONTENT_QUALITY")
            )


# Default configuration instance
default_config = Phase5Config()


def get_phase5_config() -> Phase5Config:
    """Get the default Phase 5 configuration"""
    return default_config


def create_custom_config(**kwargs) -> Phase5Config:
    """Create a custom configuration with overrides"""
    config = Phase5Config()

    # Apply overrides
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
        else:
            # Try nested configuration
            for config_section in [
                "response_generation",
                "content_processing",
                "product_integration",
                "templates",
                "quality_control",
            ]:
                if hasattr(getattr(config, config_section), key):
                    setattr(getattr(config, config_section), key, value)
                    break

    return config


def load_config_from_file(config_path: str) -> Phase5Config:
    """Load configuration from JSON file"""
    import json

    try:
        with open(config_path, "r") as f:
            config_data = json.load(f)

        config = Phase5Config()

        # Apply loaded configuration
        for section, section_data in config_data.items():
            if hasattr(config, section):
                section_obj = getattr(config, section)
                for key, value in section_data.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, value)

        return config

    except Exception as e:
        print(f"Warning: Could not load config from {config_path}: {e}")
        return default_config


def save_config_to_file(config: Phase5Config, config_path: str):
    """Save configuration to JSON file"""
    import json

    try:
        with open(config_path, "w") as f:
            json.dump(config.to_dict(), f, indent=2)
        print(f"Configuration saved to {config_path}")
    except Exception as e:
        print(f"Error saving configuration: {e}")


# Environment-specific configurations
def get_development_config() -> Phase5Config:
    """Get development configuration with relaxed thresholds"""
    config = Phase5Config()
    config.quality_control.min_confidence = 0.4
    config.quality_control.min_content_quality = 0.3
    config.quality_control.min_product_relevance = 0.2
    config.response_generation.openai_temperature = 0.5
    return config


def get_production_config() -> Phase5Config:
    """Get production configuration with strict thresholds"""
    config = Phase5Config()
    config.quality_control.min_confidence = 0.7
    config.quality_control.min_content_quality = 0.6
    config.quality_control.min_product_relevance = 0.5
    config.response_generation.openai_temperature = 0.2
    config.quality_control.auto_regenerate_low_quality = True
    return config


def get_testing_config() -> Phase5Config:
    """Get testing configuration"""
    config = Phase5Config()
    config.response_generation.enable_product_integration = False
    config.quality_control.enable_quality_assessment = False
    config.templates.enable_emoji = False
    return config
