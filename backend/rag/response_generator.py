"""
Phase 5: Response Generation & Templates

This module provides:
- Knowledge response generation from blog content
- Content processing and cleaning
- Product integration and suggestions
- Response formatting and templates
"""

import re
import json
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from bs4 import BeautifulSoup
import openai
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

logger = logging.getLogger(__name__)


@dataclass
class ContentInsight:
    """Structured insight extracted from content"""

    main_topic: str
    key_takeaways: List[str]
    practical_tips: List[str]
    difficulty_level: str  # BEGINNER, INTERMEDIATE, ADVANCED
    time_estimate: str
    materials_needed: List[str]
    confidence_score: float


@dataclass
class ProcessedContent:
    """Cleaned and processed content"""

    original_text: str
    cleaned_text: str
    main_sections: List[str]
    quality_score: float
    practical_value: float
    content_type: str  # BLOG, GUIDE, TUTORIAL, REVIEW
    word_count: int
    readability_score: float


@dataclass
class ProductSuggestion:
    """Product suggestion based on content analysis"""

    product_id: str
    product_name: str
    category: str
    relevance_score: float
    reasoning: str
    price_range: str
    features: List[str]


class ContentProcessor:
    """Handles content cleaning, extraction, and quality assessment"""

    def __init__(self):
        self.html_cleaner = HTMLCleaner()
        self.content_extractor = ContentExtractor()
        self.quality_assessor = QualityAssessor()

    def process_content(
        self, raw_content: str, content_type: str = "BLOG"
    ) -> ProcessedContent:
        """Main content processing pipeline"""
        try:
            # Clean HTML and artifacts
            cleaned_text = self.html_cleaner.clean(raw_content)

            # Extract main content sections
            main_sections = self.content_extractor.extract_sections(cleaned_text)

            # Assess quality and practical value
            quality_score = self.quality_assessor.assess_quality(cleaned_text)
            practical_value = self.quality_assessor.assess_practical_value(cleaned_text)

            # Calculate metrics
            word_count = len(cleaned_text.split())
            readability_score = self.quality_assessor.calculate_readability(
                cleaned_text
            )

            return ProcessedContent(
                original_text=raw_content,
                cleaned_text=cleaned_text,
                main_sections=main_sections,
                quality_score=quality_score,
                practical_value=practical_value,
                content_type=content_type,
                word_count=word_count,
                readability_score=readability_score,
            )

        except Exception as e:
            logger.error(f"Error processing content: {e}")
            # Return fallback processed content
            return ProcessedContent(
                original_text=raw_content,
                cleaned_text=(
                    raw_content[:500] + "..." if len(raw_content) > 500 else raw_content
                ),
                main_sections=[raw_content[:200]],
                quality_score=0.5,
                practical_value=0.5,
                content_type=content_type,
                word_count=len(raw_content.split()),
                readability_score=0.5,
            )


class HTMLCleaner:
    """Removes HTML artifacts, forms, navigation, and other noise"""

    def __init__(self):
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

    def clean(self, html_content: str) -> str:
        """Clean HTML content and extract readable text"""
        try:
            # Parse HTML
            soup = BeautifulSoup(html_content, "html.parser")

            # Remove script, style, and other noise elements
            for element in soup(
                ["script", "style", "nav", "header", "footer", "aside", "form"]
            ):
                element.decompose()

            # Remove elements with noise classes
            for element in soup.find_all(
                "div",
                class_=re.compile(r"sidebar|navigation|menu|advertisement|banner"),
            ):
                element.decompose()

            # Extract text
            text = soup.get_text()

            # Clean up whitespace and special characters
            text = re.sub(r"\s+", " ", text)
            text = re.sub(r"&[a-zA-Z]+;", " ", text)
            text = text.strip()

            return text

        except Exception as e:
            logger.warning(f"HTML cleaning failed, using fallback: {e}")
            # Fallback: basic HTML tag removal
            text = re.sub(r"<[^>]+>", "", html_content)
            text = re.sub(r"\s+", " ", text)
            return text.strip()


class ContentExtractor:
    """Extracts main content sections and identifies structure"""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", "],
        )

    def extract_sections(self, text: str) -> List[str]:
        """Extract main content sections"""
        try:
            # Split into manageable chunks
            chunks = self.text_splitter.split_text(text)

            # Filter out very short chunks (likely noise)
            meaningful_chunks = [chunk for chunk in chunks if len(chunk.strip()) > 50]

            # Limit to top sections
            return meaningful_chunks[:5]

        except Exception as e:
            logger.warning(f"Content extraction failed: {e}")
            # Fallback: simple paragraph splitting
            paragraphs = text.split("\n\n")
            return [p.strip() for p in paragraphs if len(p.strip()) > 50][:5]


class QualityAssessor:
    """Assesses content quality and practical value"""

    def __init__(self):
        self.quality_indicators = [
            "step",
            "guide",
            "tutorial",
            "how to",
            "tips",
            "advice",
            "recommendation",
            "best practice",
            "example",
            "solution",
            "checklist",
            "check list",
            "do's and don'ts",
            "pros and cons",
        ]

        self.practical_indicators = [
            "practical",
            "actionable",
            "implement",
            "apply",
            "use",
            "install",
            "configure",
            "setup",
            "maintain",
            "repair",
            "measure",
            "calculate",
            "estimate",
            "budget",
            "cost",
        ]

    def assess_quality(self, text: str) -> float:
        """Assess overall content quality (0.0 to 1.0)"""
        try:
            text_lower = text.lower()

            # Check for quality indicators
            quality_matches = sum(
                1 for indicator in self.quality_indicators if indicator in text_lower
            )

            # Check for structure (headings, lists, etc.)
            structure_score = 0.0
            if re.search(r"^\s*[#*\-]\s+", text, re.MULTILINE):  # Headers/lists
                structure_score += 0.3
            if re.search(r"\d+\.\s+", text):  # Numbered lists
                structure_score += 0.2
            if re.search(r"[A-Z][^.!?]*[.!?]", text):  # Proper sentences
                structure_score += 0.2

            # Calculate final score
            indicator_score = min(quality_matches / len(self.quality_indicators), 1.0)
            final_score = (indicator_score * 0.7) + (structure_score * 0.3)

            return min(final_score, 1.0)

        except Exception as e:
            logger.warning(f"Quality assessment failed: {e}")
            return 0.5

    def assess_practical_value(self, text: str) -> float:
        """Assess practical value of content (0.0 to 1.0)"""
        try:
            text_lower = text.lower()

            # Check for practical indicators
            practical_matches = sum(
                1 for indicator in self.practical_indicators if indicator in text_lower
            )

            # Check for actionable language
            action_verbs = [
                "install",
                "configure",
                "set up",
                "use",
                "apply",
                "implement",
            ]
            action_score = sum(1 for verb in action_verbs if verb in text_lower)

            # Calculate final score
            indicator_score = min(
                practical_matches / len(self.practical_indicators), 1.0
            )
            action_score = min(action_score / len(action_verbs), 1.0)

            final_score = (indicator_score * 0.6) + (action_score * 0.4)

            return min(final_score, 1.0)

        except Exception as e:
            logger.warning(f"Practical value assessment failed: {e}")
            return 0.5

    def calculate_readability(self, text: str) -> float:
        """Calculate readability score (0.0 to 1.0)"""
        try:
            sentences = re.split(r"[.!?]+", text)
            words = text.split()

            if not sentences or not words:
                return 0.5

            # Simple Flesch Reading Ease approximation
            avg_sentence_length = len(words) / len(sentences)
            avg_word_length = sum(len(word) for word in words) / len(words)

            # Normalize scores (lower is better for readability)
            sentence_score = max(0, 1 - (avg_sentence_length - 15) / 20)
            word_score = max(0, 1 - (avg_word_length - 4) / 3)

            final_score = (sentence_score * 0.6) + (word_score * 0.4)

            return max(0.0, min(1.0, final_score))

        except Exception as e:
            logger.warning(f"Readability calculation failed: {e}")
            return 0.5


class KnowledgeResponseGenerator:
    """Generates knowledge responses from processed content"""

    def __init__(self, openai_api_key: str):
        self.openai_api_key = openai_api_key
        self.openai_client = openai.OpenAI(api_key=openai_api_key)
        self.content_processor = ContentProcessor()

    def generate_response(
        self, raw_content: str, user_query: str, content_type: str = "BLOG"
    ) -> Dict[str, Any]:
        """Generate comprehensive knowledge response"""
        try:
            # Process content
            processed_content = self.content_processor.process_content(
                raw_content, content_type
            )

            # Extract insights using AI
            insights = self._extract_insights(processed_content, user_query)

            # Generate response
            response = self._format_response(processed_content, insights, user_query)

            return response

        except Exception as e:
            logger.error(f"Error generating knowledge response: {e}")
            return self._generate_fallback_response(user_query)

    def _extract_insights(
        self, processed_content: ProcessedContent, user_query: str
    ) -> ContentInsight:
        """Extract insights using OpenAI"""
        try:
            prompt = f"""
            You are a knowledgeable home decor expert analyzing content to help users with practical home decoration advice.
            
            Content: {processed_content.cleaned_text[:2000]}
            
            User Query: {user_query}
            
            IMPORTANT: Focus on being a helpful home decor knowledge assistant first. Extract insights that will help users make informed decisions about their home decoration.
            
            Extract and structure the following information:
            1. Main topic (1-2 sentences) - What home decor concept or technique is this about?
            2. 3-5 key takeaways - What are the most important things to remember?
            3. 3-5 practical tips - What actionable advice can users apply to their homes?
            4. Difficulty level (BEGINNER/INTERMEDIATE/ADVANCED) - How complex is this home decor project?
            5. Time estimate - How long might this take to implement?
            6. Materials needed (if applicable) - What would users need to achieve this look?
            
            Format as JSON:
            {{
                "main_topic": "string",
                "key_takeaways": ["string"],
                "practical_tips": ["string"],
                "difficulty_level": "string",
                "time_estimate": "string",
                "materials_needed": ["string"]
            }}
            """

            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=500,
            )

            content = response.choices[0].message.content
            insights_data = json.loads(content)

            return ContentInsight(
                main_topic=insights_data.get("main_topic", "Content analysis"),
                key_takeaways=insights_data.get("key_takeaways", []),
                practical_tips=insights_data.get("practical_tips", []),
                difficulty_level=insights_data.get("difficulty_level", "INTERMEDIATE"),
                time_estimate=insights_data.get("time_estimate", "Varies"),
                materials_needed=insights_data.get("materials_needed", []),
                confidence_score=processed_content.quality_score,
            )

        except Exception as e:
            logger.error(f"Error extracting insights: {e}")
            # Return fallback insights
            return ContentInsight(
                main_topic="Content analysis",
                key_takeaways=["Content provides useful information"],
                practical_tips=["Review the content carefully"],
                difficulty_level="INTERMEDIATE",
                time_estimate="Varies",
                materials_needed=[],
                confidence_score=0.5,
            )

    def _format_response(
        self,
        processed_content: ProcessedContent,
        insights: ContentInsight,
        user_query: str,
    ) -> Dict[str, Any]:
        """Format the final response"""
        return {
            "type": "KNOWLEDGE_RESPONSE",
            "user_query": user_query,
            "content_quality": {
                "overall_score": processed_content.quality_score,
                "practical_value": processed_content.practical_value,
                "readability": processed_content.readability_score,
                "word_count": processed_content.word_count,
            },
            "insights": {
                "main_topic": insights.main_topic,
                "key_takeaways": insights.key_takeaways,
                "practical_tips": insights.practical_tips,
                "difficulty_level": insights.difficulty_level,
                "time_estimate": insights.time_estimate,
                "materials_needed": insights.materials_needed,
            },
            "content_summary": {
                "sections": processed_content.main_sections[:3],
                "content_type": processed_content.content_type,
            },
            "confidence": insights.confidence_score,
        }

    def _generate_fallback_response(self, user_query: str) -> Dict[str, Any]:
        """Generate fallback response when processing fails"""
        return {
            "type": "KNOWLEDGE_RESPONSE",
            "user_query": user_query,
            "content_quality": {
                "overall_score": 0.5,
                "practical_value": 0.5,
                "readability": 0.5,
                "word_count": 0,
            },
            "insights": {
                "main_topic": "Unable to analyze content at this time",
                "key_takeaways": ["Please try again later"],
                "practical_tips": ["Contact support if the issue persists"],
                "difficulty_level": "INTERMEDIATE",
                "time_estimate": "Unknown",
                "materials_needed": [],
            },
            "content_summary": {
                "sections": ["Content analysis temporarily unavailable"],
                "content_type": "UNKNOWN",
            },
            "confidence": 0.0,
            "error": "Content processing failed",
        }


class ProductIntegrator:
    """Integrates contextual product suggestions with knowledge responses - products are secondary to knowledge"""

    def __init__(self, retriever):
        self.retriever = retriever
        self.keyword_extractor = KeywordExtractor()
        self.relevance_scorer = RelevanceScorer()

    def suggest_products(
        self, content_text: str, user_query: str, max_suggestions: int = 3
    ) -> List[ProductSuggestion]:
        """Suggest relevant products as contextual enhancements to knowledge responses - products are secondary to knowledge"""
        try:
            # Extract keywords
            keywords = self.keyword_extractor.extract_keywords(content_text, user_query)

            # Search for relevant products
            product_docs = self.retriever.get_relevant_documents(
                " ".join(keywords), k=max_suggestions * 2
            )

            # Score and rank products
            scored_products = []
            for doc in product_docs:
                relevance_score = self.relevance_scorer.calculate_relevance(
                    doc, keywords, user_query
                )

                if relevance_score > 0.3:  # Minimum relevance threshold
                    product_suggestion = self._create_product_suggestion(
                        doc, relevance_score, keywords
                    )
                    scored_products.append(product_suggestion)

            # Sort by relevance and return top suggestions
            scored_products.sort(key=lambda x: x.relevance_score, reverse=True)
            return scored_products[:max_suggestions]

        except Exception as e:
            logger.error(f"Error suggesting products: {e}")
            return []

    def _create_product_suggestion(
        self, doc: Document, relevance_score: float, keywords: List[str]
    ) -> ProductSuggestion:
        """Create product suggestion from document"""
        metadata = doc.metadata or {}

        return ProductSuggestion(
            product_id=metadata.get("product_id", "unknown"),
            product_name=metadata.get("product_name", doc.page_content[:50]),
            category=metadata.get("category", "General"),
            relevance_score=relevance_score,
            reasoning=f"Relevant to keywords: {', '.join(keywords[:3])}",
            price_range=metadata.get("price_range", "Contact for pricing"),
            features=metadata.get("features", []) or [],
        )


class KeywordExtractor:
    """Extracts product-relevant keywords from content"""

    def __init__(self):
        self.product_keywords = [
            # Home Decor & Furniture
            "furniture", "sofa", "chair", "table", "bed", "wardrobe", "cabinet", "shelf", "mirror",
            "lamp", "light", "chandelier", "curtain", "blind", "rug", "carpet", "cushion", "pillow",
            "throw", "blanket", "bedding", "sheet", "duvet", "comforter",
            
            # Decorative Items
            "vase", "plant", "flower", "art", "painting", "frame", "photo", "clock", "candle",
            "holder", "tray", "basket", "box", "storage", "organizer",
            
            # Materials & Textiles
            "fabric", "textile", "leather", "wood", "metal", "glass", "ceramic", "stone", "marble",
            "granite", "tile", "wallpaper", "paint", "color", "finish", "texture",
            
            # Room-Specific
            "bedroom", "living room", "kitchen", "bathroom", "dining room", "study", "office",
            "nursery", "kids room", "guest room", "home office", "entertainment room",
            
            # Styles & Themes
            "modern", "traditional", "contemporary", "vintage", "rustic", "industrial", "bohemian",
            "minimalist", "scandinavian", "mediterranean", "asian", "african", "tropical",
            
            # Functional Items
            "storage", "organization", "closet", "wardrobe", "dresser", "nightstand", "side table",
            "coffee table", "dining table", "desk", "bookshelf", "entertainment center"
        ]

    def extract_keywords(self, content_text: str, user_query: str) -> List[str]:
        """Extract relevant keywords from content and query"""
        try:
            # Combine content and query
            combined_text = f"{content_text} {user_query}".lower()

            # Find product-related keywords
            found_keywords = []
            for keyword in self.product_keywords:
                if keyword in combined_text:
                    found_keywords.append(keyword)

            # Add query-specific terms
            query_words = user_query.lower().split()
            for word in query_words:
                if len(word) > 3 and word not in found_keywords:
                    found_keywords.append(word)

            # Limit to top keywords
            return found_keywords[:10]

        except Exception as e:
            logger.warning(f"Keyword extraction failed: {e}")
            return user_query.lower().split()[:5]


class RelevanceScorer:
    """Calculates product-query relevance scores"""

    def calculate_relevance(
        self, doc: Document, keywords: List[str], user_query: str
    ) -> float:
        """Calculate relevance score (0.0 to 1.0)"""
        try:
            content = doc.page_content.lower()
            metadata = doc.metadata or {}

            # Keyword matching score
            keyword_matches = sum(1 for keyword in keywords if keyword in content)
            keyword_score = (
                min(keyword_matches / len(keywords), 1.0) if keywords else 0.0
            )

            # Query matching score
            query_words = user_query.lower().split()
            query_matches = sum(1 for word in query_words if word in content)
            query_score = (
                min(query_matches / len(query_words), 1.0) if query_words else 0.0
            )

            # Category relevance (if available)
            category_score = 0.0
            if "category" in metadata:
                category = metadata["category"].lower()
                if any(word in category for word in query_words):
                    category_score = 0.3

            # Calculate final score
            final_score = (
                (keyword_score * 0.4) + (query_score * 0.4) + (category_score * 0.2)
            )

            return min(final_score, 1.0)

        except Exception as e:
            logger.warning(f"Relevance scoring failed: {e}")
            return 0.5


class ResponseTemplateManager:
    """Manages response templates and formatting"""

    @staticmethod
    def format_knowledge_response(response_data: Dict[str, Any]) -> str:
        """Format knowledge response for user consumption"""
        try:
            insights = response_data.get("insights", {})
            content_quality = response_data.get("content_quality", {})

            template = f"""
🎯 **{insights.get('main_topic', 'Content Analysis')}**

📚 **Key Takeaways:**
{chr(10).join(f"- {takeaway}" for takeaway in insights.get('key_takeaways', []))}

💡 **Practical Tips:**
{chr(10).join(f"- {tip}" for tip in insights.get('practical_tips', []))}

📊 **Content Quality:**
- Overall Score: {content_quality.get('overall_score', 0):.1%}
- Practical Value: {content_quality.get('practical_value', 0):.1%}
- Readability: {content_quality.get('readability', 0):.1%}

⏱️ **Time Estimate:** {insights.get('time_estimate', 'Varies')}
🎯 **Difficulty Level:** {insights.get('difficulty_level', 'Intermediate')}

"""

            if insights.get("materials_needed"):
                template += f"🛠️ **Materials Needed:**\n{chr(10).join(f'- {material}' for material in insights.get('materials_needed', []))}\n"

            return template.strip()

        except Exception as e:
            logger.error(f"Error formatting knowledge response: {e}")
            return "Unable to format response at this time."

    @staticmethod
    def format_product_suggestions(products: List[ProductSuggestion]) -> str:
        """Format product suggestions for user consumption"""
        if not products:
            return "No relevant products found at this time."

        try:
            template = "🛍️ **Related Products You Might Like:**\n\n"

            for i, product in enumerate(products, 1):
                template += f"{i}. **{product.product_name}**\n"
                template += f"   📂 Category: {product.category}\n"
                template += f"   💰 Price: {product.price_range}\n"
                template += f"   ⭐ Relevance: {product.relevance_score:.1%}\n"

                if product.features:
                    template += f"   ✨ Features: {', '.join(product.features[:3])}\n"

                template += f"   💡 Why: {product.reasoning}\n\n"

            return template.strip()

        except Exception as e:
            logger.error(f"Error formatting product suggestions: {e}")
            return "Unable to format product suggestions at this time."

    @staticmethod
    def format_combined_response(
        knowledge_response: str, product_suggestions: str
    ) -> str:
        """Combine knowledge and product suggestions"""
        return f"{knowledge_response}\n\n{product_suggestions}"
