"""
Enhanced Retriever for Qwen Orchestrator Integration
Provides blogs-first grounding with intelligent product suggestions
"""

import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime

# Import existing retriever
import sys

sys.path.append(str(Path(__file__).parent.parent))  # Ensure backend root on path
from rag.retriever import ExcelRetriever

try:
    from env_loader import load_environment_vars
except Exception:  # Fallback no-op if env loader unavailable

    def load_environment_vars():
        return []


@dataclass
class RetrievalResult:
    """Structured result from enhanced retrieval"""

    blog_content: List[Dict[str, Any]]
    product_suggestions: List[Dict[str, Any]]
    evidence_summary: str
    retrieval_metadata: Dict[str, Any]
    decision_reasoning: str


@dataclass
class ProductMatch:
    """Structured product match with relevance scoring"""

    product_id: str
    title: str
    description: str
    category: str
    price: Optional[float]
    brand: str
    material: str
    color: str
    style: str
    room_type: str
    relevance_score: float
    why_relevant: str
    budget_match: bool


class EnhancedRetriever:
    """
    Enhanced retriever that integrates with Qwen Orchestrator
    Implements blogs-first grounding with intelligent product suggestions
    """

    def __init__(self, base_retriever: ExcelRetriever):
        # Force-load .env so OPENAI_API_KEY and others are available before any retriever calls
        try:
            load_environment_vars()
        except Exception:
            pass

        self.base_retriever = base_retriever
        self.logger = logging.getLogger("EnhancedRetriever")

        # Load configuration
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load retrieval configuration"""
        return {
            "max_blog_results": 5,
            "max_product_results": 3,
            "min_relevance_score": 0.3,  # Lowered from 0.6 to allow more products through
            "budget_tolerance": 0.2,  # 20% tolerance for budget matching
            "content_weights": {"blog": 0.7, "product": 0.3},
        }

    def retrieve_for_qwen(
        self,
        query: str,
        intent: str,
        entities: Dict[str, Any],
        conversation_history: str = "",
        max_total_results: int = 8,
    ) -> RetrievalResult:
        """
        Main retrieval method for Qwen orchestrator
        Intent-driven retrieval strategy that aligns with classification
        """

        self.logger.info(f"Intent-driven retrieval for: {intent}")

        # Skip retrieval for greetings - just return empty results
        if intent == "greeting":
            self.logger.info("Greeting retrieval: no retrieval needed")
            return RetrievalResult(
                blog_content=[],
                product_suggestions=[],
                evidence_summary="Greeting detected - no retrieval performed",
                retrieval_metadata={
                    "intent": intent,
                    "retrieval_strategy": "greeting_skip",
                    "total_results": 0,
                    "blog_count": 0,
                    "product_count": 0,
                    "entities_used": entities,
                },
                decision_reasoning="Greeting intent requires no content retrieval",
            )

        # Intent-driven retrieval strategy
        if intent == "product_search":
            # Products-first: Prioritize product retrieval with supporting blogs
            product_suggestions = self._retrieve_relevant_products(
                query, entities, [], max_total_results * 2 // 3  # 2/3 for products
            )
            blog_content = self._retrieve_blog_content(
                query, entities, max_total_results // 3  # 1/3 for blogs
            )
            self.logger.info(
                f"Product-first retrieval: {len(product_suggestions)} products, {len(blog_content)} blogs"
            )

        elif intent == "budget_query":
            # Budget-optimized: Find products across categories within budget
            self.logger.info("=== BUDGET QUERY DETECTED ===")
            self.logger.info(f"Query: '{query}'")
            self.logger.info(f"Entities: {entities}")
            self.logger.info(f"Max results: {max_total_results}")
            self.logger.info("Using specialized budget query handler")

            try:
                result = self._handle_budget_query(query, entities, max_total_results)
                self.logger.info(
                    f"Budget handler returned: {len(result.product_suggestions)} products, {len(result.blog_content)} blogs"
                )
                return result
            except Exception as e:
                self.logger.error(f"Error in budget handler: {e}")
                import traceback

                self.logger.error(f"Traceback: {traceback.format_exc()}")
                # Fallback to default strategy
                self.logger.info("Falling back to default budget retrieval")
                return self._default_budget_retrieval(
                    query, entities, max_total_results
                )

        elif intent == "product_detail":
            # Product detail: Focus on specific product information
            self.logger.info("=== PRODUCT DETAIL QUERY DETECTED ===")
            self.logger.info(f"Query: '{query}'")
            self.logger.info(f"Entities: {entities}")
            self.logger.info("Using specialized product detail handler")

            try:
                result = self._handle_product_detail_query(
                    query, entities, max_total_results
                )
                self.logger.info(
                    f"Product detail handler returned: {len(result.product_suggestions)} products, {len(result.blog_content)} blogs"
                )
                return result
            except Exception as e:
                self.logger.error(f"Error in product detail handler: {e}")
                import traceback

                self.logger.error(f"Traceback: {traceback.format_exc()}")
                # Fallback to default strategy
                self.logger.info("Falling back to default product retrieval")
                return self._default_product_detail_retrieval(
                    query, entities, max_total_results
                )

        elif intent == "warranty_query":
            # Warranty query: Product detail + warranty information
            self.logger.info("=== WARRANTY QUERY DETECTED ===")
            self.logger.info(f"Query: '{query}'")
            self.logger.info(f"Entities: {entities}")
            self.logger.info("Using specialized warranty handler")

            try:
                result = self._handle_warranty_query(query, entities, max_total_results)
                self.logger.info(
                    f"Warranty handler returned: {len(result.product_suggestions)} products, {len(result.blog_content)} blogs"
                )
                return result
            except Exception as e:
                self.logger.error(f"Error in warranty handler: {e}")
                # Fallback to product detail handler
                self.logger.info("Falling back to product detail handler")
                return self._handle_product_detail_query(
                    query, entities, max_total_results
                )

        elif intent == "help":
            # Help/Clarify: Ask follow-up questions to gather intent
            self.logger.info(f"=== {intent.upper()} QUERY DETECTED ===")
            self.logger.info(f"Query: '{query}'")
            self.logger.info(f"Entities: {entities}")
            self.logger.info("Using help/clarify handler")

            try:
                result = self._handle_help_clarify_query(
                    query, entities, intent, max_total_results
                )
                self.logger.info(
                    f"{intent} handler returned: {len(result.product_suggestions)} products, {len(result.blog_content)} blogs"
                )
                return result
            except Exception as e:
                self.logger.error(f"Error in {intent} handler: {e}")
                # Fallback to blog query
                self.logger.info("Falling back to blog query handler")
                return self._handle_blog_query(query, entities, max_total_results)

        elif intent in ["blog_query", "design_advice"]:
            # Blogs-first: Prioritize blog content with optional product suggestions
            blog_content = self._retrieve_blog_content(
                query, entities, max_total_results
            )

            # Only suggest products if explicitly mentioned or helpful for advice
            should_suggest_products = self._should_suggest_products(
                intent, entities, query
            )
            product_suggestions = []
            if should_suggest_products and intent == "design_advice":
                product_suggestions = self._retrieve_relevant_products(
                    query,
                    entities,
                    blog_content,
                    max_total_results // 4,  # Limited products
                )
            self.logger.info(
                f"Blog-first retrieval: {len(blog_content)} blogs, {len(product_suggestions)} products"
            )

        else:
            # Default: balanced retrieval
            blog_content = self._retrieve_blog_content(
                query, entities, max_total_results // 2
            )
            product_suggestions = self._retrieve_relevant_products(
                query, entities, blog_content, max_total_results // 2
            )
            self.logger.info(
                f"Balanced retrieval: {len(blog_content)} blogs, {len(product_suggestions)} products"
            )

        # Step 4: Create evidence summary
        evidence_summary = self._create_evidence_summary(
            blog_content, product_suggestions
        )

        # Step 5: Generate decision reasoning
        should_suggest_products = len(product_suggestions) > 0
        decision_reasoning = self._generate_decision_reasoning(
            intent,
            entities,
            should_suggest_products,
            len(blog_content),
            len(product_suggestions),
        )

        # Step 6: Create retrieval metadata
        retrieval_metadata = {
            "intent": intent,
            "retrieval_strategy": self._get_retrieval_strategy(intent),
            "total_results": len(blog_content) + len(product_suggestions),
            "blog_count": len(blog_content),
            "product_count": len(product_suggestions),
            "entities_used": entities,
        }

        return RetrievalResult(
            blog_content=blog_content,
            product_suggestions=product_suggestions,
            evidence_summary=evidence_summary,
            retrieval_metadata=retrieval_metadata,
            decision_reasoning=decision_reasoning,
        )

    def retrieve_for_openai(
        self,
        query: str,
        intent: str,
        entities: Dict[str, Any],
        conversation_history: str = "",
        max_total_results: int = 8,
    ) -> RetrievalResult:
        """
        Main retrieval method for OpenAI orchestrator
        Intent-driven retrieval strategy that aligns with OpenAI classification
        """

        self.logger.info(
            f"[OPENAI] OpenAI retrieval for query: '{query}' with intent: '{intent}'"
        )
        self.logger.info(f"[OPENAI] Entities: {entities}")

        # For OpenAI, we'll use the same logic as Qwen but with OpenAI-specific intent mapping
        # Map OpenAI intents to retrieval intents
        mapped_intent = self._map_openai_intent(intent)

        self.logger.info(f"[OPENAI] Mapped intent '{intent}' -> '{mapped_intent}'")

        result = self.retrieve_for_qwen(
            query=query,
            intent=mapped_intent,
            entities=entities,
            conversation_history=conversation_history,
            max_total_results=max_total_results,
        )

        self.logger.info(
            f"[OPENAI] OpenAI retrieval result: {len(result.blog_content)} blogs, {len(result.product_suggestions)} products"
        )

        return result

    def _map_openai_intent(self, openai_intent: str) -> str:
        """
        Map OpenAI orchestrator intents to retrieval intents
        """
        intent_mapping = {
            "greeting": "greeting",  # Keep as greeting - no retrieval needed
            "help": "blog_query",
            "category_list": "blog_query",
            "blog_query": "blog_query",
            "product_search": "product_search",
            "budget_query": "budget_query",
            "product_detail": "product_detail",
            "warranty_query": "warranty_query",
            "competitor_redirect": "blog_query",
            "clarify": "clarify",
            "design_advice": "design_advice",
            "invalid": "blog_query",
        }

        mapped_intent = intent_mapping.get(openai_intent, "blog_query")
        self.logger.info(
            f"[INTENT] OpenAI intent '{openai_intent}' -> Retrieval intent '{mapped_intent}'"
        )

        return mapped_intent

    def _get_retrieval_strategy(self, intent: str) -> str:
        """
        Get the retrieval strategy name for a given intent
        """
        strategy_mapping = {
            "greeting": "greeting_skip",
            "help": "blog_first",
            "category_list": "blog_first",
            "blog_query": "blog_first",
            "product_search": "product_first",
            "budget_query": "budget_query",
            "product_detail": "product_first",
            "warranty_query": "warranty_query",
            "competitor_redirect": "blog_first",
            "clarify": "blog_first",
            "design_advice": "blog_first",
            "invalid": "blog_first",
        }

        return strategy_mapping.get(intent, "balanced")

    def _retrieve_blog_content(
        self, query: str, entities: Dict[str, Any], k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant blog content using intent-aware search.
        """
        try:
            # Use the new intent-aware search method
            blog_docs = self.base_retriever.search_intent_aware(
                query, "design_advice", k
            )

            # Convert to blog format
            blogs = []
            for doc in blog_docs:
                if hasattr(doc, "metadata") and doc.metadata:
                    blog_info = self._extract_blog_info(doc)
                    if blog_info:
                        blogs.append(blog_info)

            self.logger.info(f"Retrieved {len(blogs)} blogs using intent-aware search")
            return blogs

        except Exception as e:
            self.logger.error(f"Error in blog retrieval: {e}")
            return []

    def _retrieve_relevant_products(
        self,
        query: str,
        entities: Dict[str, Any],
        conversation_history: str = "",
        k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant products using intent-aware search.
        """
        try:
            # Use the new intent-aware search method (product namespace)
            product_docs = self.base_retriever.search_intent_aware(
                query, "product_search", k
            )
            try:
                self.logger.info(
                    f"[SOURCE] products namespace=product_search, returned={len(product_docs)} docs"
                )
            except Exception:
                pass

            # Convert to product format with strict detection and diagnostics
            products = []
            for idx, doc in enumerate(product_docs):
                # Only accept documents positively identified as products
                try:
                    is_prod = hasattr(
                        self.base_retriever, "_is_product_document"
                    ) and self.base_retriever._is_product_document(doc)
                except Exception:
                    is_prod = False
                if not is_prod:
                    if idx < 3:
                        try:
                            self.logger.info(
                                f"[PRODUCT_DOC_CHECK] rejected_non_product keys={list(getattr(doc,'metadata',{}).keys())}"
                            )
                        except Exception:
                            pass
                    continue

                if hasattr(doc, "metadata") and doc.metadata:
                    product_info = self._extract_product_info(doc)
                    if product_info:
                        products.append(product_info)

            self.logger.info(
                f"Retrieved {len(products)} products using intent-aware search"
            )
            return products

        except Exception as e:
            self.logger.error(f"Error in product retrieval: {e}")
            return []

    def _retrieve_with_context(
        self,
        query: str,
        intent: str,
        entities: Dict[str, Any],
        conversation_history: str = "",
        k: int = 5,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Retrieve content using context-aware search.
        """
        try:
            # Use the new context-aware search method
            all_docs = self.base_retriever.search_with_context(
                query, conversation_history, intent, k * 2
            )

            # Separate products and blogs
            products = []
            blogs = []

            for doc in all_docs:
                if hasattr(doc, "metadata") and doc.metadata:
                    if self.base_retriever._is_product_document(doc):
                        product_info = self._extract_product_info(doc)
                        if product_info:
                            products.append(product_info)
                    elif self.base_retriever._is_blog_document(doc):
                        blog_info = self._extract_blog_info(doc)
                        if blog_info:
                            blogs.append(blog_info)

            self.logger.info(
                f"Context-aware retrieval: {len(products)} products, {len(blogs)} blogs"
            )
            return products, blogs

        except Exception as e:
            self.logger.error(f"Error in context-aware retrieval: {e}")
            return [], []

    def _should_suggest_products(
        self, intent: str, entities: Dict[str, Any], query: str
    ) -> bool:
        """
        Determine if products should be suggested based on:
        1. Intent classification
        2. Entity presence
        3. Query language
        """

        # Always suggest for explicit product intents
        if intent in ["product_search", "product_detail"]:
            return True

        # Check for product-seeking language
        product_keywords = [
            "show",
            "recommend",
            "suggest",
            "buy",
            "purchase",
            "find",
            "options",
            "available",
            "what",
            "which",
            "list",
            "display",
            "offer",
        ]

        query_lower = query.lower()
        has_product_language = any(
            keyword in query_lower for keyword in product_keywords
        )

        # Check for product-related entities
        has_product_entities = any(
            [
                entities.get("product_type"),
                entities.get("room"),  # Room often implies product need
                entities.get("budget"),  # Budget often implies purchase intent
            ]
        )

        # Decision logic: suggest if either condition is met
        return has_product_language or has_product_entities

    def _create_product_match(
        self,
        doc,
        query: str,
        entities: Dict[str, Any],
        blog_content: List[Dict[str, Any]],
    ) -> ProductMatch:
        """Create a structured product match with relevance scoring and preserved metadata"""

        # Extract product information
        metadata = doc.metadata
        price_str = metadata.get("price", "")

        # Parse price
        price = self._parse_price(price_str)

        # Calculate relevance score
        relevance_score = self._calculate_product_relevance(
            doc, query, entities, blog_content
        )

        # Check budget match - handle both dict and direct number formats
        budget_entity = entities.get("budget", {})
        budget_match = self._check_budget_match(price, budget_entity)

        # Generate why_relevant explanation
        why_relevant = self._explain_product_relevance(
            doc, query, entities, blog_content
        )

        # Create ProductMatch with all available fields
        product_match = ProductMatch(
            product_id=metadata.get("id", str(hash(doc.page_content))),
            title=metadata.get("title", "Untitled Product"),
            description=(
                doc.page_content[:200] + "..."
                if len(doc.page_content) > 200
                else doc.page_content
            ),
            category=metadata.get("category", ""),
            price=price,
            brand=metadata.get("brand_name", ""),
            material=metadata.get("primary_material", ""),
            color=metadata.get("colour", ""),
            style=metadata.get("style", ""),
            room_type=metadata.get("end_use", ""),
            relevance_score=relevance_score,
            why_relevant=why_relevant,
            budget_match=budget_match,
        )

        # Preserve ALL original metadata for detailed product information
        setattr(product_match, "original_metadata", metadata)

        self.logger.info(
            f"[PRODUCT_MATCH] Created product match for '{product_match.title}' with {len(metadata)} metadata fields"
        )

        return product_match

    def _enhance_query_with_entities(self, query: str, entities: Dict[str, Any]) -> str:
        """Enhance search query with entity information"""
        enhanced_parts = [query]

        # Add room context
        if entities.get("room"):
            enhanced_parts.append(f"room: {entities['room']}")

        # Add style context
        if entities.get("style"):
            enhanced_parts.append(f"style: {entities['style']}")

        # Add budget context for blog searches
        budget = entities.get("budget")
        if budget:
            if isinstance(budget, dict):
                # Dictionary format: {"amount": 50000, "comparator": "lte"}
                if budget.get("comparator") == "lte":
                    enhanced_parts.append(f"affordable budget-friendly")
                elif budget.get("comparator") == "gte":
                    enhanced_parts.append(f"premium luxury")
            elif isinstance(budget, (int, float)):
                # Direct number format: 50000
                enhanced_parts.append(f"affordable under {budget}")

        return " ".join(enhanced_parts)

    def _build_product_query(
        self, query: str, entities: Dict[str, Any], blog_content: List[Dict[str, Any]]
    ) -> str:
        """Build optimized product search query"""
        query_parts = []

        # Start with the original query (but limit length)
        if query:
            # Take only the first 50 characters to avoid overly long queries
            clean_query = query[:50].strip()
            if clean_query:
                query_parts.append(clean_query)

        # Add product type if specified
        if entities.get("product_type"):
            query_parts.append(entities["product_type"])

        # Add room context (but only if not already in query)
        if entities.get("room") and entities["room"].lower() not in query.lower():
            query_parts.append(entities["room"])

        # Add style context (but only if not already in query)
        if entities.get("style") and entities["style"].lower() not in query.lower():
            query_parts.append(entities["style"])

        # Limit to 3-4 terms maximum to avoid overly complex queries
        final_query = " ".join(query_parts[:4])

        self.logger.info(
            f"[QUERY] Built product query: '{final_query}' from parts: {query_parts}"
        )

        return final_query

    def _calculate_blog_relevance(
        self, doc, query: str, entities: Dict[str, Any]
    ) -> float:
        """Calculate relevance score for blog content"""
        score = 0.0

        # Base relevance from base retriever
        score += 0.5

        # Get content safely
        if hasattr(doc, "page_content"):
            content = doc.page_content
        else:
            content = doc.get("page_content", "")

        # Entity matching bonus
        if entities.get("room") and entities["room"].lower() in content.lower():
            score += 0.2

        if entities.get("style") and entities["style"].lower() in content.lower():
            score += 0.2

        if (
            entities.get("product_type")
            and entities["product_type"].lower() in content.lower()
        ):
            score += 0.1

        # Content quality bonus
        content_length = len(content)
        if 200 <= content_length <= 1000:  # Optimal length
            score += 0.1

        return min(1.0, score)

    def _calculate_product_relevance(
        self,
        doc,
        query: str,
        entities: Dict[str, Any],
        blog_content: List[Dict[str, Any]],
    ) -> float:
        """Calculate relevance score for product matches"""
        score = 0.0

        # Base relevance
        score += 0.3

        # Entity matching
        metadata = doc.metadata

        if (
            entities.get("room")
            and entities["room"].lower() in metadata.get("end_use", "").lower()
        ):
            score += 0.2

        if (
            entities.get("style")
            and entities["style"].lower() in metadata.get("style", "").lower()
        ):
            score += 0.2

        if (
            entities.get("product_type")
            and entities["product_type"].lower() in metadata.get("category", "").lower()
        ):
            score += 0.2

        # Blog content alignment
        blog_keywords = self._extract_blog_keywords(blog_content)

        # Get content safely
        if hasattr(doc, "page_content"):
            content_lower = doc.page_content.lower()
        else:
            content_lower = doc.get("page_content", "").lower()

        for keyword in blog_keywords[:5]:
            if keyword.lower() in content_lower:
                score += 0.1

        return min(1.0, score)

    def _extract_key_points(self, content: str) -> List[str]:
        """Extract key points from blog content"""
        # Simple extraction - split by sentences and take first few
        sentences = content.split(".")
        key_points = []

        for sentence in sentences[:3]:  # First 3 sentences
            sentence = sentence.strip()
            if len(sentence) > 20:  # Meaningful length
                key_points.append(sentence)

        return key_points

    def _extract_blog_keywords(self, blog_content: List[Dict[str, Any]]) -> List[str]:
        """Extract relevant keywords from blog content"""
        keywords = set()

        for blog in blog_content:
            # Extract from title and key points
            title_words = blog["title"].lower().split()
            keywords.update([word for word in title_words if len(word) > 3])

            # Extract from key points
            for point in blog["key_points"]:
                point_words = point.lower().split()
                keywords.update([word for word in point_words if len(word) > 3])

        # Filter out common words
        common_words = {
            "with",
            "that",
            "this",
            "they",
            "have",
            "from",
            "their",
            "will",
            "more",
            "some",
            "very",
            "when",
            "there",
            "can",
            "said",
            "each",
            "which",
            "she",
            "do",
            "how",
            "if",
            "go",
            "get",
            "just",
            "now",
            "him",
            "into",
            "time",
            "two",
            "has",
            "look",
            "more",
            "go",
            "no",
            "way",
            "could",
            "my",
            "than",
            "first",
            "been",
            "call",
            "who",
            "its",
            "now",
            "find",
            "long",
            "down",
            "day",
            "did",
            "get",
            "come",
            "made",
            "may",
            "part",
        }
        keywords = keywords - common_words

        return list(keywords)[:10]  # Top 10 keywords

    def _parse_price(self, price_str: str) -> Optional[float]:
        """Parse price string to float"""
        if not price_str:
            return None

        try:
            # Remove currency symbols and commas
            cleaned = (
                price_str.replace(",", "")
                .replace("₹", "")
                .replace("$", "")
                .replace("Rs.", "")
                .strip()
            )
            return float(cleaned)
        except ValueError:
            return None

    def _check_budget_match(
        self, price: Optional[float], budget_entity: Dict[str, Any]
    ) -> bool:
        """Check if product price matches budget constraints"""
        if not price:
            return True  # No price constraint

        # Handle direct number format (e.g., budget: 50000)
        if isinstance(budget_entity, (int, float)):
            return price <= float(budget_entity)

        # Handle dictionary format (e.g., budget: {"amount": 50000, "comparator": "lte"})
        if not isinstance(budget_entity, dict):
            return True  # No budget constraint

        amount = budget_entity.get("amount")
        comparator = budget_entity.get("comparator")

        if not amount or not comparator:
            return True

        if comparator == "lte":  # Less than or equal
            return price <= amount * (1 + self.config["budget_tolerance"])
        elif comparator == "gte":  # Greater than or equal
            return price >= amount * (1 - self.config["budget_tolerance"])
        elif comparator == "range":
            min_price = budget_entity.get("min", 0)
            max_price = budget_entity.get("max", float("inf"))
            return min_price <= price <= max_price

        return True

    def _explain_product_relevance(
        self,
        doc,
        query: str,
        entities: Dict[str, Any],
        blog_content: List[Dict[str, Any]],
    ) -> str:
        """Generate explanation for why product is relevant"""
        reasons = []
        metadata = doc.metadata

        # Room match
        if (
            entities.get("room")
            and entities["room"].lower() in metadata.get("end_use", "").lower()
        ):
            reasons.append(f"Perfect for {entities['room']}")

        # Style match
        if (
            entities.get("style")
            and entities["style"].lower() in metadata.get("style", "").lower()
        ):
            reasons.append(f"Matches {entities['style']} style")

        # Product type match
        if (
            entities.get("product_type")
            and entities["product_type"].lower() in metadata.get("category", "").lower()
        ):
            reasons.append(f"Exact {entities['product_type']} match")

        # Budget match
        if entities.get("budget"):
            reasons.append("Fits your budget")

        return "; ".join(reasons) if reasons else "Relevant to your query"

    def _create_evidence_summary(
        self,
        blog_content: List[Dict[str, Any]],
        product_suggestions: List[ProductMatch],
    ) -> str:
        """Create a concise evidence summary for Qwen"""
        summary_parts = []

        # Blog evidence summary
        if blog_content:
            blog_summary = (
                f"Found {len(blog_content)} relevant blog articles covering: "
            )
            blog_topics = [blog["title"] for blog in blog_content[:3]]
            blog_summary += ", ".join(blog_topics)
            summary_parts.append(blog_summary)

        # Product evidence summary
        if product_suggestions:
            product_summary = (
                f"Identified {len(product_suggestions)} matching products: "
            )
            # Handle both dict and object formats
            product_types = []
            for p in product_suggestions[:3]:
                if isinstance(p, dict):
                    category = p.get("category", "unknown")
                else:
                    category = getattr(p, "category", "unknown")
                if category and category != "unknown":
                    product_types.append(category)

            if product_types:
                product_summary += ", ".join(set(product_types))
            else:
                product_summary += "various categories"
            summary_parts.append(product_summary)

        return (
            " | ".join(summary_parts) if summary_parts else "Limited evidence available"
        )

    def _generate_decision_reasoning(
        self,
        intent: str,
        entities: Dict[str, Any],
        should_suggest_products: bool,
        blog_count: int,
        product_count: int,
    ) -> str:
        """Generate reasoning for retrieval decisions"""

        reasoning_parts = []

        # Intent-based reasoning
        if intent == "product_search":
            reasoning_parts.append("Intent explicitly requests products")
        elif intent == "design_advice":
            reasoning_parts.append(
                "Design advice intent - blogs primary, products conditional"
            )
        else:
            reasoning_parts.append(f"Intent: {intent} - blogs first approach")

        # Entity-based reasoning
        if entities.get("product_type"):
            reasoning_parts.append("Product type specified")
        if entities.get("budget"):
            reasoning_parts.append("Budget constraints present")
        if entities.get("room"):
            reasoning_parts.append("Room context available")

        # Retrieval results reasoning
        reasoning_parts.append(f"Retrieved {blog_count} blogs for grounding")
        if should_suggest_products:
            reasoning_parts.append(f"Added {product_count} product suggestions")
        else:
            reasoning_parts.append("No products suggested (informational focus)")

        return " | ".join(reasoning_parts)

    def _handle_budget_query(
        self, query: str, entities: Dict[str, Any], max_results: int = 5
    ) -> RetrievalResult:
        """
        Simplified budget query handler
        Uses single search query and filters by budget
        """
        self.logger.info(f"[BUDGET] Simplified budget query handler for: {query}")
        self.logger.info(f"[BUDGET] Budget entities: {entities}")

        budget_amount = self._extract_budget_amount(entities)
        if not budget_amount:
            self.logger.warning(
                "[BUDGET] No budget amount found, using default strategy"
            )
            return self._default_budget_retrieval(query, entities, max_results)

        self.logger.info(f"[BUDGET] Budget amount: INR {budget_amount}")

        # Simple approach: search for furniture and filter by budget
        try:
            # Search for furniture products
            furniture_query = "furniture"
            if entities.get("product_type"):
                furniture_query = entities["product_type"]

            self.logger.info(f"[BUDGET] Searching for: '{furniture_query}'")

            # Get products from base retriever
            product_docs = self.base_retriever.search_products(
                furniture_query, k=max_results * 3
            )
            self.logger.info(
                f"[BUDGET] Found {len(product_docs)} products before budget filtering"
            )

            # Filter by budget and convert to ProductMatch
            budget_products = []
            for doc in product_docs:
                try:
                    product_match = self._create_product_match(
                        doc, furniture_query, entities, []
                    )

                    # Check if product fits budget
                    if product_match.price and product_match.price <= budget_amount:
                        budget_products.append(product_match)
                        self.logger.info(
                            f"[BUDGET] Added {product_match.title} (INR {product_match.price})"
                        )
                    else:
                        self.logger.info(
                            f"[BUDGET] Skipped {product_match.title} (INR {product_match.price} > INR {budget_amount})"
                        )

                    if len(budget_products) >= max_results:
                        break

                except Exception as e:
                    self.logger.warning(f"[BUDGET] Error processing product: {e}")
                    continue

            # Get some budget shopping tips
            budget_blogs = self._get_simple_budget_tips(budget_amount)

            # Create evidence summary
            evidence_summary = f"Found {len(budget_products)} products under INR {budget_amount:,} from '{furniture_query}' search"

            # Generate decision reasoning
            decision_reasoning = f"Budget query with INR {budget_amount:,} constraint. Used simple '{furniture_query}' search and filtered by budget."

            self.logger.info(
                f"[BUDGET] Final result: {len(budget_products)} products, {len(budget_blogs)} blogs"
            )

            return RetrievalResult(
                blog_content=budget_blogs,
                product_suggestions=budget_products,
                evidence_summary=evidence_summary,
                retrieval_metadata={
                    "intent": "budget_query",
                    "retrieval_strategy": "budget_simple",
                    "total_results": len(budget_products) + len(budget_blogs),
                    "blog_count": len(budget_blogs),
                    "product_count": len(budget_products),
                    "budget_amount": budget_amount,
                    "search_query": furniture_query,
                    "entities_used": entities,
                },
                decision_reasoning=decision_reasoning,
            )

        except Exception as e:
            self.logger.error(f"[BUDGET] Error in simplified budget handler: {e}")
            import traceback

            self.logger.error(f"[BUDGET] Traceback: {traceback.format_exc()}")
            return self._default_budget_retrieval(query, entities, max_results)

    def _get_simple_budget_tips(self, budget_amount: float) -> List[Dict[str, Any]]:
        """Get simple budget shopping tips"""
        self.logger.info(f"[BUDGET] Getting simple budget tips for INR {budget_amount}")

        # Create a simple budget tip
        budget_tip = {
            "title": "Budget Shopping Tips",
            "content": f"With a budget of INR {budget_amount:,}, you can get good-quality furniture. Consider looking at multiple categories and comparing prices. Don't forget to check for sales and discounts!",
            "domain": "BUDGET_ADVICE",
            "category": "budget_tips",
            "relevance_score": 0.9,
            "key_points": [
                "Set your budget limit",
                "Compare across categories",
                "Look for sales and discounts",
            ],
            "metadata": {"source": "generated", "budget": budget_amount},
        }

        return [budget_tip]

    def _extract_budget_amount(self, entities: Dict[str, Any]) -> Optional[float]:
        """Extract budget amount from entities"""
        budget_entity = entities.get("budget", {})

        # Handle direct number format (e.g., budget: 50000)
        if isinstance(budget_entity, (int, float)):
            return float(budget_entity)

        # Handle dictionary format (e.g., budget: {"amount": 50000, "comparator": "lte"})
        if isinstance(budget_entity, dict):
            amount = budget_entity.get("amount")
            if amount and isinstance(amount, (int, float)):
                return float(amount)

        # Try to extract from query text
        if isinstance(budget_entity, str):
            try:
                # Look for numbers in the budget string
                import re

                numbers = re.findall(r"\d+", budget_entity)
                if numbers:
                    return float(numbers[0])
            except:
                pass

        self.logger.warning(
            f"[BUDGET] Could not extract budget amount from: {budget_entity}"
        )
        return None

    def _default_budget_retrieval(
        self, query: str, entities: Dict[str, Any], max_results: int
    ) -> RetrievalResult:
        """Fallback budget retrieval when budget amount is unclear"""
        self.logger.info("[BUDGET] Using default budget retrieval strategy")

        # Get general furniture advice
        blog_content = self._retrieve_blog_content(query, entities, max_results // 2)

        # Get some affordable product options
        product_suggestions = self._retrieve_relevant_products(
            query, entities, blog_content, max_results // 2
        )

        return RetrievalResult(
            blog_content=blog_content,
            product_suggestions=product_suggestions,
            evidence_summary="Budget query processed with general affordability focus",
            retrieval_metadata={
                "intent": "budget_query",
                "retrieval_strategy": "budget_general",
                "total_results": len(blog_content) + len(product_suggestions),
                "blog_count": len(blog_content),
                "product_count": len(product_suggestions),
                "entities_used": entities,
            },
            decision_reasoning="Budget amount unclear - provided general affordable options and tips",
        )

    def _handle_product_detail_query(
        self, query: str, entities: Dict[str, Any], max_results: int = 5
    ) -> RetrievalResult:
        """
        Smart product detail query handler
        Detects multiple products and asks for clarification when needed
        """
        self.logger.info(
            f"[PRODUCT_DETAIL] Smart product detail query handler for: {query}"
        )
        self.logger.info(f"[PRODUCT_DETAIL] Entities: {entities}")

        # Extract product identifier from query - use original query, not enhanced
        product_identifier = query.strip()
        if not product_identifier:
            self.logger.warning(
                "[PRODUCT_DETAIL] No product identifier found in query."
            )
            return self._default_product_detail_retrieval(query, entities, max_results)

        self.logger.info(
            f"[PRODUCT_DETAIL] Searching for product: '{product_identifier}'"
        )

        try:
            # Search for products by name
            product_docs = self.base_retriever.search_products(
                product_identifier, k=max_results * 2
            )
            self.logger.info(
                f"[PRODUCT_DETAIL] Found {len(product_docs)} potential products"
            )

            # Convert to structured format
            product_matches = []
            for doc in product_docs:
                try:
                    product_match = self._create_product_match(
                        doc, product_identifier, entities, []
                    )
                    # Apply exact match scoring using ORIGINAL query, not enhanced search
                    product_match = self._apply_exact_match_scoring(
                        product_match, product_identifier
                    )

                    # Debug: Verify scoring was applied
                    if hasattr(product_match, "exact_match_score"):
                        self.logger.info(
                            f"[DEBUG] Product '{product_match.title}' has score: {product_match.exact_match_score}"
                        )
                    else:
                        self.logger.warning(
                            f"[DEBUG] Product '{product_match.title}' missing exact_match_score!"
                        )

                    product_matches.append(product_match)
                except Exception as e:
                    self.logger.warning(
                        f"[PRODUCT_DETAIL] Error processing product: {e}"
                    )
                    continue

            # Sort by exact match score first, then by relevance
            product_matches.sort(
                key=lambda x: (x.exact_match_score, x.relevance_score), reverse=True
            )

            # Ensure all products have scores (fallback)
            for product in product_matches:
                if not hasattr(product, "exact_match_score"):
                    self.logger.warning(
                        f"[FALLBACK] Adding fallback score for '{product.title}'"
                    )
                    setattr(product, "exact_match_score", 0.5)  # Default fallback score

            # Check if we have an exact match (score > 0.7)
            exact_matches = [
                p for p in product_matches if p.exact_match_score > 0.7
            ]  # Lowered threshold
            partial_matches = [p for p in product_matches if p.exact_match_score <= 0.7]

            self.logger.info(
                f"[PRODUCT_DETAIL] Exact matches (score > 0.7): {len(exact_matches)}, Partial matches: {len(partial_matches)}"
            )

            # Debug: Show scoring for top products
            self.logger.info("[PRODUCT_DETAIL] Top 5 product scores:")
            for i, product in enumerate(product_matches[:5]):
                self.logger.info(
                    f"  {i+1}. '{product.title}' - Score: {product.exact_match_score:.2f}"
                )

            # Debug: Show which products are considered exact matches
            if exact_matches:
                self.logger.info("[PRODUCT_DETAIL] Products considered exact matches:")
                for product in exact_matches:
                    self.logger.info(
                        f"  - '{product.title}' (Score: {product.exact_match_score:.2f})"
                    )
            else:
                self.logger.info(
                    "[PRODUCT_DETAIL] No products scored above 0.7 threshold"
                )

            # If we have exact matches, prioritize them
            if exact_matches:
                # Deduplicate exact matches by title to avoid asking for clarification for duplicate products
                unique_exact_matches = []
                seen_titles = set()

                for product in exact_matches:
                    if product.title not in seen_titles:
                        unique_exact_matches.append(product)
                        seen_titles.add(product.title)

                self.logger.info(
                    f"[PRODUCT_DETAIL] Found {len(exact_matches)} total matches, {len(unique_exact_matches)} unique products after deduplication"
                )

                if len(unique_exact_matches) == 1:
                    # Single unique product - provide detailed information
                    self.logger.info(
                        f"[PRODUCT_DETAIL] Single unique exact match found: {unique_exact_matches[0].title}"
                    )

                    detailed_info = self._get_detailed_product_info(
                        unique_exact_matches[0]
                    )

                    return RetrievalResult(
                        blog_content=detailed_info,
                        product_suggestions=[
                            unique_exact_matches[0]
                        ],  # Only ONE product
                        evidence_summary=f"Found exact match for '{product_identifier}': {unique_exact_matches[0].title}",
                        retrieval_metadata={
                            "intent": "product_detail",
                            "retrieval_strategy": "product_detail_exact_match",
                            "total_results": 1 + len(detailed_info),
                            "blog_count": len(detailed_info),
                            "product_count": 1,  # Only ONE product
                            "product_identifier": product_identifier,
                            "needs_clarification": False,
                            "exact_match_found": True,
                            "single_product_mode": True,
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Exact match found for '{product_identifier}' - providing detailed information for single product",
                    )
                else:
                    # Multiple unique products - need clarification with product selection UI
                    self.logger.info(
                        f"[PRODUCT_DETAIL] Multiple unique exact matches found ({len(unique_exact_matches)}), need clarification"
                    )

                    clarification_tip = self._create_product_clarification_tip(
                        product_identifier, unique_exact_matches, "exact"
                    )

                    return RetrievalResult(
                        blog_content=[clarification_tip],
                        product_suggestions=unique_exact_matches[
                            :5
                        ],  # Show top 5 for selection
                        evidence_summary=f"Found {len(unique_exact_matches)} unique products matching '{product_identifier}'. Please select which one you'd like details about.",
                        retrieval_metadata={
                            "intent": "product_detail",
                            "retrieval_strategy": "product_detail_exact_clarification",
                            "total_results": len(unique_exact_matches),
                            "blog_count": 1,
                            "product_count": len(unique_exact_matches),
                            "product_identifier": product_identifier,
                            "needs_clarification": True,
                            "exact_match_found": True,
                            "single_product_mode": False,
                            "clarification_type": "product_selection",
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Multiple unique exact matches found for '{product_identifier}' - requesting user product selection",
                    )

            # If no exact matches but we have partial matches
            elif partial_matches:
                # Deduplicate partial matches by title to avoid asking for clarification for duplicate products
                unique_partial_matches = []
                seen_titles = set()

                for product in partial_matches:
                    if product.title not in seen_titles:
                        unique_partial_matches.append(product)
                        seen_titles.add(product.title)

                self.logger.info(
                    f"[PRODUCT_DETAIL] Found {len(partial_matches)} total partial matches, {len(unique_partial_matches)} unique products after deduplication"
                )

                # Check if we need clarification for partial matches
                if len(unique_partial_matches) > 1:
                    clarification_tip = self._create_product_clarification_tip(
                        product_identifier, unique_partial_matches, "partial"
                    )

                    return RetrievalResult(
                        blog_content=[clarification_tip],
                        product_suggestions=unique_partial_matches[
                            :5
                        ],  # Show top 5 for selection
                        evidence_summary=f"Found {len(unique_partial_matches)} unique similar products for '{product_identifier}'. Please select which one you'd like details about.",
                        retrieval_metadata={
                            "intent": "product_detail",
                            "retrieval_strategy": "product_detail_partial_clarification",
                            "total_results": len(unique_partial_matches),
                            "blog_count": 1,
                            "product_count": len(unique_partial_matches),
                            "product_identifier": product_identifier,
                            "needs_clarification": True,
                            "exact_match_found": False,
                            "single_product_mode": False,
                            "clarification_type": "product_selection",
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Multiple unique partial matches found for '{product_identifier}' - requesting user product selection",
                    )
                else:
                    # Single unique partial match - provide information for ONE product with similarity note
                    self.logger.info(
                        f"[PRODUCT_DETAIL] Single unique partial match found: {unique_partial_matches[0].title}"
                    )

                    detailed_info = self._get_detailed_product_info(
                        unique_partial_matches[0],
                        is_exact_match=False,
                        search_term=product_identifier,
                    )

                    return RetrievalResult(
                        blog_content=detailed_info,
                        product_suggestions=[
                            unique_partial_matches[0]
                        ],  # Only ONE product
                        evidence_summary=f"Found similar product for '{product_identifier}': {unique_partial_matches[0].title}",
                        retrieval_metadata={
                            "intent": "product_detail",
                            "retrieval_strategy": "product_detail_partial_match",
                            "total_results": 1 + len(detailed_info),
                            "blog_count": len(detailed_info),
                            "product_count": 1,  # Only ONE product
                            "product_identifier": product_identifier,
                            "needs_clarification": False,
                            "exact_match_found": False,
                            "single_product_mode": True,
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Partial match found for '{product_identifier}' - providing information for single product with similarity note",
                    )

            else:
                # No products found
                self.logger.info(
                    f"[PRODUCT_DETAIL] No products found for: '{product_identifier}'"
                )

                no_product_tip = self._create_no_product_found_tip(product_identifier)

                return RetrievalResult(
                    blog_content=[no_product_tip],
                    product_suggestions=[],
                    evidence_summary=f"No products found matching '{product_identifier}'",
                    retrieval_metadata={
                        "intent": "product_detail",
                        "retrieval_strategy": "product_detail_not_found",
                        "total_results": 1,
                        "blog_count": 1,
                        "product_count": 0,
                        "product_identifier": product_identifier,
                        "needs_clarification": False,
                        "entities_used": entities,
                    },
                    decision_reasoning=f"No products found for '{product_identifier}' - providing helpful guidance",
                )

        except Exception as e:
            self.logger.error(
                f"[PRODUCT_DETAIL] Error in smart product detail handler: {e}"
            )
            import traceback

            self.logger.error(f"[PRODUCT_DETAIL] Traceback: {traceback.format_exc()}")
            return self._default_product_detail_retrieval(query, entities, max_results)

    def _apply_exact_match_scoring(
        self, product: ProductMatch, search_term: str
    ) -> ProductMatch:
        """Apply exact match scoring to prioritize exact matches"""

        # Calculate exact match score (0.0 to 1.0)
        exact_match_score = 0.0

        # Normalize search term and product title for comparison
        search_lower = search_term.lower().strip()
        title_lower = self._safe_get_product_attr_lower(product, "title").strip()

        # Check title exact match (highest weight)
        if search_lower == title_lower:
            exact_match_score = 1.0  # Perfect match
        elif search_lower in title_lower.split():
            # Check if search term is a complete word in title
            title_words = title_lower.split()
            if search_lower in title_words:
                exact_match_score = 0.9  # Word match
            else:
                exact_match_score = 0.7  # Substring match
        elif search_lower in title_lower:
            exact_match_score = 0.6  # Substring match

        # Check category match (small bonus)
        category_lower = self._safe_get_product_attr_lower(product, "category")
        if search_lower in category_lower:
            exact_match_score += 0.05

        # Check brand match (small bonus)
        brand_lower = self._safe_get_product_attr_lower(product, "brand")
        if search_lower in brand_lower:
            exact_match_score += 0.05

        # Check material match (very small bonus)
        material_lower = self._safe_get_product_attr_lower(product, "material")
        if search_lower in material_lower:
            exact_match_score += 0.02

        # Cap at 1.0
        exact_match_score = min(1.0, exact_match_score)

        # Add exact_match_score to product
        setattr(product, "exact_match_score", exact_match_score)

        self.logger.info(
            f"[EXACT_MATCH] Product '{self._safe_get_product_attr(product, 'title', 'Unknown')}' scored: {exact_match_score:.2f} for search term '{search_term}'"
        )

        return product

    def _create_product_clarification_tip(
        self,
        product_identifier: str,
        products: List[ProductMatch],
        match_type: str = "general",
    ) -> Dict[str, Any]:
        """Create a clarification tip when multiple products are found - for UI product selection"""

        # Create product options for user to choose from
        product_options = []
        for i, product in enumerate(products[:5]):
            price_str = (
                f"₹{self._safe_get_product_attr(product, 'price', 0):,}"
                if self._safe_get_product_attr(product, "price", 0)
                else "Price not available"
            )
            match_indicator = (
                "🎯"
                if hasattr(product, "exact_match_score")
                and product.exact_match_score > 0.8
                else "🔍"
            )
            product_options.append(
                f"{match_indicator} {i+1}. {product.title} - {price_str}"
            )

        options_text = "\n".join(product_options)

        if match_type == "exact":
            clarification_content = f"""I found multiple **exact matches** for "{product_identifier}". 

**Please select which product you'd like detailed information about:**

{options_text}

🎯 = Exact match
🔍 = Similar product

**How to proceed:**
1. **Click on the product** you want details about, OR
2. **Reply with the product number** (1, 2, 3, etc.), OR  
3. **Provide more specific details** like brand, color, or price range

**Available product details for each selection:**
- Complete specifications
- Pricing information  
- Material and style details
- Product images and URLs
- Warranty information
- And much more!

Which product would you like me to show you the complete details for?"""
        else:
            clarification_content = f"""I found multiple **similar products** for "{product_identifier}". 

**Please select which product you'd like detailed information about:**

{options_text}

🔍 = Similar product

**How to proceed:**
1. **Click on the product** you want details about, OR
2. **Reply with the product number** (1, 2, 3, etc.), OR
3. **Provide more specific details** like brand, color, or price range

**Available product details for each selection:**
- Complete specifications
- Pricing information
- Material and style details  
- Product images and URLs
- Warranty information
- And much more!

Which product would you like me to show you the complete details for?"""

        return {
            "title": f"Multiple Products Found - Please Select One ({match_type.title()} matches)",
            "content": clarification_content,
            "domain": "PRODUCT_CLARIFICATION",
            "category": "clarification_tips",
            "relevance_score": 0.9,
            "key_points": [
                f"Multiple {match_type} matches found",
                "Please select ONE product",
                "Click product or reply with number",
                "Complete details available for selection",
            ],
            "metadata": {
                "source": "generated",
                "product_identifier": product_identifier,
                "product_count": len(products),
                "match_type": match_type,
                "clarification_needed": True,
                "ui_action_required": "product_selection",
                "selection_methods": [
                    "click_product",
                    "reply_number",
                    "provide_details",
                ],
            },
        }

    def _get_detailed_product_info(
        self, product: ProductMatch, is_exact_match: bool = True, search_term: str = ""
    ) -> List[Dict[str, Any]]:
        """Get detailed information for a single product with ALL available metadata"""

        if is_exact_match:
            # Get all available metadata from the original document
            original_metadata = getattr(product, "original_metadata", {})

            detailed_info = {
                "title": f"Complete Product Details: {self._safe_get_product_attr(product, 'title', 'Unknown')}",
                "content": f"""Here are the **complete details** for {self._safe_get_product_attr(product, 'title', 'Unknown')}:

## **Basic Information**
• **Title**: {self._safe_get_product_attr(product, 'title', 'Unknown')}
• **Category**: {self._safe_get_product_attr(product, 'category', 'Not specified')}
• **Sub Category**: {original_metadata.get('sub_category', 'Not specified')}
• **Brand**: {self._safe_get_product_attr(product, 'brand', 'Not specified')}

## **Pricing & Availability**
• **Price**: ₹{product.price:,}" if product.price else "Price not available"
• **Product URL**: {original_metadata.get('url', 'Not available')}
• **Product Image**: {original_metadata.get('product_image', 'Not available')}

## **Physical Specifications**
• **Primary Material**: {product.material if product.material else 'Not specified'}
• **Secondary Material**: {original_metadata.get('secondary_material', 'Not specified')}
• **Color**: {product.color if product.color else 'Not specified'}
• **Size**: {original_metadata.get('size', 'Not specified')}
• **Style**: {product.style if product.style else 'Not specified'}

## **Product Details**
• **Description**: {product.description}
• **Detailed Description**: {original_metadata.get('detailed_product_description', 'Not available')}
• **Warranty**: {original_metadata.get('warranty', 'Not specified')}

## **Why This Product is Relevant**
{product.why_relevant}

## **Additional Information**
• **Row ID**: {original_metadata.get('row', 'Not available')}
• **File Source**: {original_metadata.get('filename', 'Not available')}

Would you like me to:
- Compare this with similar products?
- Suggest complementary items?
- Provide styling tips for this product?
- Show products in the same category?""",
                "domain": "PRODUCT_DETAILS",
                "category": "product_information",
                "relevance_score": 0.95,
                "key_points": [
                    "Complete product specifications",
                    "Detailed pricing information",
                    "Material and style details",
                    "Product images and URLs",
                    "Warranty information",
                ],
                "metadata": {
                    "source": "generated",
                    "product_id": product.product_id,
                    "product_title": product.title,
                    "is_exact_match": True,
                    "all_metadata_available": True,
                },
            }
        else:
            # Partial match - note the similarity but still show all available details
            original_metadata = getattr(product, "original_metadata", {})

            detailed_info = {
                "title": f"Similar Product Found: {self._safe_get_product_attr(product, 'title', 'Unknown')}",
                "content": f"""I found a similar product to what you're looking for. While "{search_term}" wasn't an exact match, here are the **complete details** for {self._safe_get_product_attr(product, 'title', 'Unknown')}:

## **Basic Information**
• **Title**: {self._safe_get_product_attr(product, 'title', 'Unknown')}
• **Category**: {self._safe_get_product_attr(product, 'category', 'Not specified')}
• **Sub Category**: {original_metadata.get('sub_category', 'Not specified')}
• **Brand**: {self._safe_get_product_attr(product, 'brand', 'Not specified')}

## **Pricing & Availability**
• **Price**: ₹{product.price:,}" if product.price else "Price not available"
• **Product URL**: {original_metadata.get('url', 'Not available')}
• **Product Image**: {original_metadata.get('product_image', 'Not available')}

## **Physical Specifications**
• **Primary Material**: {product.material if product.material else 'Not specified'}
• **Secondary Material**: {original_metadata.get('secondary_material', 'Not specified')}
• **Color**: {product.color if product.color else 'Not specified'}
• **Size**: {original_metadata.get('size', 'Not specified')}
• **Style**: {product.style if product.style else 'Not specified'}

## **Product Details**
• **Description**: {product.description}
• **Detailed Description**: {original_metadata.get('detailed_product_description', 'Not available')}
• **Warranty**: {original_metadata.get('warranty', 'Not specified')}

## **Why This Product is Relevant**
{product.why_relevant}

**Note**: This is the closest match I found to "{search_term}". If this isn't what you're looking for, please try:
- Using more specific product names
- Adding brand or model information
- Specifying color, material, or style preferences

Would you like me to:
- Search for more similar products?
- Show you the complete category?
- Help you refine your search?""",
                "domain": "PRODUCT_DETAILS",
                "category": "product_information",
                "relevance_score": 0.85,
                "key_points": [
                    "Similar product found",
                    "Complete specifications",
                    "All metadata displayed",
                    "Search refinement suggestions",
                    "Alternative search options",
                ],
                "metadata": {
                    "source": "generated",
                    "product_id": product.product_id,
                    "product_title": product.title,
                    "is_exact_match": False,
                    "search_term": search_term,
                    "all_metadata_available": True,
                },
            }

        return [detailed_info]

    def _create_no_product_found_tip(self, product_identifier: str) -> Dict[str, Any]:
        """Create a helpful tip when no products are found"""

        return {
            "title": "Product Not Found",
            "content": f"""I couldn't find any products matching "{product_identifier}". Here are some suggestions:

• **Check the spelling** - Product names are case-sensitive
• **Try a broader search** - Use general terms like "bedside table" instead of specific names
• **Browse categories** - Look through furniture categories to find similar items
• **Use filters** - Specify room, style, or price range to narrow down options

Would you like me to:
- Show you available bedside tables?
- Help you search with different terms?
- Browse furniture categories?""",
            "domain": "PRODUCT_NOT_FOUND",
            "category": "help_tips",
            "relevance_score": 0.8,
            "key_points": [
                "Product not found",
                "Spelling suggestions",
                "Alternative search strategies",
                "Browse categories",
            ],
            "metadata": {
                "source": "generated",
                "product_identifier": product_identifier,
                "help_type": "product_not_found",
            },
        }

    def _default_product_detail_retrieval(
        self, query: str, entities: Dict[str, Any], max_results: int
    ) -> RetrievalResult:
        """Fallback product detail retrieval when product identifier is unclear"""
        self.logger.info(
            "[PRODUCT_DETAIL] Using default product detail retrieval strategy"
        )

        # Get general product advice
        blog_content = self._retrieve_blog_content(query, entities, max_results // 2)

        # Get some affordable product options
        product_suggestions = self._retrieve_relevant_products(
            query, entities, blog_content, max_results // 2
        )

        return RetrievalResult(
            blog_content=blog_content,
            product_suggestions=product_suggestions,
            evidence_summary="Product detail query processed with general information focus",
            retrieval_metadata={
                "intent": "product_detail",
                "retrieval_strategy": "product_detail_general",
                "total_results": len(blog_content) + len(product_suggestions),
                "blog_count": len(blog_content),
                "product_count": len(product_suggestions),
                "entities_used": entities,
            },
            decision_reasoning="Product identifier unclear - provided general information and tips",
        )

    def _handle_warranty_query(
        self, query: str, entities: Dict[str, Any], max_results: int = 5
    ) -> RetrievalResult:
        """
        Smart warranty query handler
        Retrieves product details and warranty information for a specific product.
        """
        self.logger.info(f"[WARRANTY] Smart warranty query handler for: {query}")
        self.logger.info(f"[WARRANTY] Entities: {entities}")

        # Extract product identifier from query - look for product names
        product_identifier = self._extract_product_name_from_warranty_query(query)
        if not product_identifier:
            self.logger.warning(
                "[WARRANTY] No product identifier found in warranty query."
            )
            return self._default_product_detail_retrieval(query, entities, max_results)

        self.logger.info(f"[WARRANTY] Extracted product name: '{product_identifier}'")

        try:
            # Search for products by extracted product name
            product_docs = self.base_retriever.search_products(
                product_identifier, k=max_results * 2
            )
            self.logger.info(f"[WARRANTY] Found {len(product_docs)} potential products")

            # Convert to structured format
            product_matches = []
            for doc in product_docs:
                try:
                    product_match = self._create_product_match(
                        doc, product_identifier, entities, []
                    )
                    # Apply exact match scoring using ORIGINAL query, not enhanced search
                    product_match = self._apply_exact_match_scoring(
                        product_match, product_identifier
                    )

                    # Debug: Verify scoring was applied
                    if hasattr(product_match, "exact_match_score"):
                        self.logger.info(
                            f"[DEBUG] Product '{product_match.title}' has score: {product_match.exact_match_score}"
                        )
                    else:
                        self.logger.warning(
                            f"[DEBUG] Product '{product_match.title}' missing exact_match_score!"
                        )

                    product_matches.append(product_match)
                except Exception as e:
                    self.logger.warning(f"[WARRANTY] Error processing product: {e}")
                    continue

            # Sort by exact match score first, then by relevance
            product_matches.sort(
                key=lambda x: (x.exact_match_score, x.relevance_score), reverse=True
            )

            # Ensure all products have scores (fallback)
            for product in product_matches:
                if not hasattr(product, "exact_match_score"):
                    self.logger.warning(
                        f"[FALLBACK] Adding fallback score for '{product.title}'"
                    )
                    setattr(product, "exact_match_score", 0.5)  # Default fallback score

            # Check if we have an exact match (score > 0.7)
            exact_matches = [
                p for p in product_matches if p.exact_match_score > 0.7
            ]  # Lowered threshold
            partial_matches = [p for p in product_matches if p.exact_match_score <= 0.7]

            self.logger.info(
                f"[WARRANTY] Exact matches (score > 0.7): {len(exact_matches)}, Partial matches: {len(partial_matches)}"
            )

            # Debug: Show scoring for top products
            self.logger.info("[WARRANTY] Top 5 product scores:")
            for i, product in enumerate(product_matches[:5]):
                self.logger.info(
                    f"  {i+1}. '{product.title}' - Score: {product.exact_match_score:.2f}"
                )

            # Debug: Show which products are considered exact matches
            if exact_matches:
                self.logger.info("[WARRANTY] Products considered exact matches:")
                for product in exact_matches:
                    self.logger.info(
                        f"  - '{product.title}' (Score: {product.exact_match_score:.2f})"
                    )
            else:
                self.logger.info("[WARRANTY] No products scored above 0.7 threshold")

            # If we have exact matches, prioritize them
            if exact_matches:
                # Deduplicate exact matches by title to avoid asking for clarification for duplicate products
                unique_exact_matches = []
                seen_titles = set()

                for product in exact_matches:
                    if product.title not in seen_titles:
                        unique_exact_matches.append(product)
                        seen_titles.add(product.title)

                self.logger.info(
                    f"[WARRANTY] Found {len(exact_matches)} total matches, {len(unique_exact_matches)} unique products after deduplication"
                )

                if len(unique_exact_matches) == 1:
                    # Single unique exact match - provide detailed information for ONE product only
                    self.logger.info(
                        f"[WARRANTY] Single unique exact match found: {unique_exact_matches[0].title}"
                    )

                    detailed_info = self._get_detailed_product_info(
                        unique_exact_matches[0]
                    )

                    return RetrievalResult(
                        blog_content=detailed_info,
                        product_suggestions=[
                            unique_exact_matches[0]
                        ],  # Only ONE product
                        evidence_summary=f"Found exact match for '{product_identifier}': {unique_exact_matches[0].title}",
                        retrieval_metadata={
                            "intent": "warranty_query",
                            "retrieval_strategy": "warranty_exact_match",
                            "total_results": 1 + len(detailed_info),
                            "blog_count": len(detailed_info),
                            "product_count": 1,  # Only ONE product
                            "product_identifier": product_identifier,
                            "needs_clarification": False,
                            "exact_match_found": True,
                            "single_product_mode": True,
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Exact match found for '{product_identifier}' - providing detailed warranty information for single product",
                    )
                else:
                    # Multiple unique exact matches - need clarification with product selection UI
                    self.logger.info(
                        f"[WARRANTY] Multiple unique exact matches found ({len(unique_exact_matches)}), need clarification"
                    )

                    clarification_tip = self._create_product_clarification_tip(
                        product_identifier, unique_exact_matches, "exact"
                    )

                    return RetrievalResult(
                        blog_content=[clarification_tip],
                        product_suggestions=unique_exact_matches[
                            :5
                        ],  # Show top 5 for selection
                        evidence_summary=f"Found {len(unique_exact_matches)} unique products matching '{product_identifier}'. Please select which one you'd like warranty details about.",
                        retrieval_metadata={
                            "intent": "warranty_query",
                            "retrieval_strategy": "warranty_exact_clarification",
                            "total_results": len(unique_exact_matches),
                            "blog_count": 1,
                            "product_count": len(unique_exact_matches),
                            "product_identifier": product_identifier,
                            "needs_clarification": True,
                            "exact_match_found": True,
                            "single_product_mode": False,
                            "clarification_type": "product_selection",
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Multiple unique exact matches found for '{product_identifier}' - requesting user product selection for warranty details",
                    )

            # If no exact matches but we have partial matches
            elif partial_matches:
                self.logger.info(
                    f"[WARRANTY] No exact matches, but {len(partial_matches)} partial matches found"
                )

                # Check if we need clarification for partial matches
                if len(partial_matches) > 1:
                    clarification_tip = self._create_product_clarification_tip(
                        product_identifier, partial_matches[:5], "partial"
                    )

                    return RetrievalResult(
                        blog_content=[clarification_tip],
                        product_suggestions=partial_matches[
                            :5
                        ],  # Show top 5 for selection
                        evidence_summary=f"Found {len(partial_matches)} similar products for '{product_identifier}'. Please select which one you'd like warranty details about.",
                        retrieval_metadata={
                            "intent": "warranty_query",
                            "retrieval_strategy": "warranty_partial_clarification",
                            "total_results": len(partial_matches),
                            "blog_count": 1,
                            "product_count": len(partial_matches),
                            "product_identifier": product_identifier,
                            "needs_clarification": True,
                            "exact_match_found": False,
                            "single_product_mode": False,
                            "clarification_type": "product_selection",
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Partial matches found for '{product_identifier}' - requesting user product selection for warranty details",
                    )
                else:
                    # Single partial match - provide information for ONE product with similarity note
                    self.logger.info(
                        f"[WARRANTY] Single partial match found: {partial_matches[0].title}"
                    )

                    detailed_info = self._get_detailed_product_info(
                        partial_matches[0],
                        is_exact_match=False,
                        search_term=product_identifier,
                    )

                    return RetrievalResult(
                        blog_content=detailed_info,
                        product_suggestions=[partial_matches[0]],  # Only ONE product
                        evidence_summary=f"Found similar product for '{product_identifier}': {partial_matches[0].title}",
                        retrieval_metadata={
                            "intent": "warranty_query",
                            "retrieval_strategy": "warranty_partial_match",
                            "total_results": 1 + len(detailed_info),
                            "blog_count": len(detailed_info),
                            "product_count": 1,  # Only ONE product
                            "product_identifier": product_identifier,
                            "needs_clarification": False,
                            "exact_match_found": False,
                            "single_product_mode": True,
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Partial match found for '{product_identifier}' - providing warranty information for single product with similarity note",
                    )

            else:
                # No products found
                self.logger.info(
                    f"[WARRANTY] No products found for: '{product_identifier}'"
                )

                no_product_tip = self._create_no_product_found_tip(product_identifier)

                return RetrievalResult(
                    blog_content=[no_product_tip],
                    product_suggestions=[],
                    evidence_summary=f"No products found matching '{product_identifier}' for warranty details.",
                    retrieval_metadata={
                        "intent": "warranty_query",
                        "retrieval_strategy": "warranty_not_found",
                        "total_results": 1,
                        "blog_count": 1,
                        "product_count": 0,
                        "product_identifier": product_identifier,
                        "needs_clarification": False,
                        "entities_used": entities,
                    },
                    decision_reasoning=f"No products found for '{product_identifier}' - providing helpful guidance for warranty",
                )

        except Exception as e:
            self.logger.error(f"[WARRANTY] Error in smart warranty handler: {e}")
            import traceback

            self.logger.error(f"[WARRANTY] Traceback: {traceback.format_exc()}")
            return self._default_product_detail_retrieval(query, entities, max_results)

    def _extract_product_name_from_warranty_query(self, query: str) -> str:
        """Extract product name from warranty query using simple text processing"""
        try:
            # Common warranty query patterns
            warranty_patterns = [
                r"warranty on (?:the )?([^?]+)",
                r"warranty for (?:the )?([^?]+)",
                r"warranty of (?:the )?([^?]+)",
                r"what is the warranty on (?:the )?([^?]+)",
                r"what's the warranty on (?:the )?([^?]+)",
                r"tell me about the warranty on (?:the )?([^?]+)",
                r"warranty information for (?:the )?([^?]+)",
                r"warranty details of (?:the )?([^?]+)",
            ]

            query_lower = query.lower().strip()

            # Try pattern matching first
            for pattern in warranty_patterns:
                import re

                match = re.search(pattern, query_lower)
                if match:
                    product_name = match.group(1).strip()
                    self.logger.info(
                        f"[WARRANTY] Pattern match found: '{product_name}'"
                    )
                    return product_name

            # Fallback: look for common product indicators
            if "cuba bedside table" in query_lower:
                return "Cuba Bedside Table"
            elif "bedside table" in query_lower:
                # Extract the brand/name before "bedside table"
                words = query_lower.split()
                try:
                    bedside_index = words.index("bedside")
                    if bedside_index > 0:
                        brand_name = " ".join(words[:bedside_index]).title()
                        return f"{brand_name} Bedside Table"
                except ValueError:
                    pass

            # Last resort: return the query as-is
            self.logger.warning(
                f"[WARRANTY] Could not extract product name from: '{query}'"
            )
            return query.strip()

        except Exception as e:
            self.logger.error(f"[WARRANTY] Error extracting product name: {e}")
            return query.strip()

    def _handle_help_clarify_query(
        self, query: str, entities: Dict[str, Any], intent: str, max_results: int = 5
    ) -> RetrievalResult:
        """
        Smart help/clarify query handler
        Detects multiple products and asks for clarification when needed.
        """
        self.logger.info(
            f"[HELP/CLARIFY] Smart {intent.upper()} query handler for: {query}"
        )
        self.logger.info(f"[HELP/CLARIFY] Entities: {entities}")

        # Extract product identifier from query - use original query, not enhanced
        product_identifier = query.strip()
        if not product_identifier:
            self.logger.warning(
                f"[HELP/CLARIFY] No product identifier found in {intent} query."
            )
            return self._default_product_detail_retrieval(query, entities, max_results)

        self.logger.info(
            f"[HELP/CLARIFY] Searching for product: '{product_identifier}'"
        )

        try:
            # Search for products by name
            product_docs = self.base_retriever.search_products(
                product_identifier, k=max_results * 2
            )
            self.logger.info(
                f"[HELP/CLARIFY] Found {len(product_docs)} potential products"
            )

            # Convert to structured format
            product_matches = []
            for doc in product_docs:
                try:
                    product_match = self._create_product_match(
                        doc, product_identifier, entities, []
                    )
                    # Apply exact match scoring using ORIGINAL query, not enhanced search
                    product_match = self._apply_exact_match_scoring(
                        product_match, product_identifier
                    )

                    # Debug: Verify scoring was applied
                    if hasattr(product_match, "exact_match_score"):
                        self.logger.info(
                            f"[DEBUG] Product '{product_match.title}' has score: {product_match.exact_match_score}"
                        )
                    else:
                        self.logger.warning(
                            f"[DEBUG] Product '{product_match.title}' missing exact_match_score!"
                        )

                    product_matches.append(product_match)
                except Exception as e:
                    self.logger.warning(f"[HELP/CLARIFY] Error processing product: {e}")
                    continue

            # Sort by exact match score first, then by relevance
            product_matches.sort(
                key=lambda x: (x.exact_match_score, x.relevance_score), reverse=True
            )

            # Ensure all products have scores (fallback)
            for product in product_matches:
                if not hasattr(product, "exact_match_score"):
                    self.logger.warning(
                        f"[FALLBACK] Adding fallback score for '{product.title}'"
                    )
                    setattr(product, "exact_match_score", 0.5)  # Default fallback score

            # Check if we have an exact match (score > 0.7)
            exact_matches = [
                p for p in product_matches if p.exact_match_score > 0.7
            ]  # Lowered threshold
            partial_matches = [p for p in product_matches if p.exact_match_score <= 0.7]

            self.logger.info(
                f"[HELP/CLARIFY] Exact matches (score > 0.7): {len(exact_matches)}, Partial matches: {len(partial_matches)}"
            )

            # Debug: Show scoring for top products
            self.logger.info(f"[HELP/CLARIFY] Top 5 product scores for {intent}:")
            for i, product in enumerate(product_matches[:5]):
                self.logger.info(
                    f"  {i+1}. '{product.title}' - Score: {product.exact_match_score:.2f}"
                )

            # Debug: Show which products are considered exact matches
            if exact_matches:
                self.logger.info(
                    f"[HELP/CLARIFY] Products considered exact matches for {intent}:"
                )
                for product in exact_matches:
                    self.logger.info(
                        f"  - '{product.title}' (Score: {product.exact_match_score:.2f})"
                    )
            else:
                self.logger.info(
                    f"[HELP/CLARIFY] No products scored above 0.7 threshold for {intent}"
                )

            # If we have exact matches, prioritize them
            if exact_matches:
                # Deduplicate exact matches by title to avoid asking for clarification for duplicate products
                unique_exact_matches = []
                seen_titles = set()

                for product in exact_matches:
                    if product.title not in seen_titles:
                        unique_exact_matches.append(product)
                        seen_titles.add(product.title)

                self.logger.info(
                    f"[HELP/CLARIFY] Found {len(exact_matches)} total matches, {len(unique_exact_matches)} unique products after deduplication for {intent}"
                )

                if len(unique_exact_matches) == 1:
                    # Single unique exact match - provide detailed information for ONE product only
                    self.logger.info(
                        f"[HELP/CLARIFY] Single unique exact match found for {intent}: {unique_exact_matches[0].title}"
                    )

                    detailed_info = self._get_detailed_product_info(
                        unique_exact_matches[0]
                    )

                    return RetrievalResult(
                        blog_content=detailed_info,
                        product_suggestions=[
                            unique_exact_matches[0]
                        ],  # Only ONE product
                        evidence_summary=f"Found exact match for '{product_identifier}' for {intent}.",
                        retrieval_metadata={
                            "intent": intent,
                            "retrieval_strategy": f"{intent}_exact_match",
                            "total_results": 1 + len(detailed_info),
                            "blog_count": len(detailed_info),
                            "product_count": 1,  # Only ONE product
                            "product_identifier": product_identifier,
                            "needs_clarification": False,
                            "exact_match_found": True,
                            "single_product_mode": True,
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Exact match found for '{product_identifier}' - providing detailed information for single product for {intent}",
                    )
                else:
                    # Multiple unique exact matches - need clarification with product selection UI
                    self.logger.info(
                        f"[HELP/CLARIFY] Multiple unique exact matches found ({len(unique_exact_matches)}) for {intent}, need clarification"
                    )

                    clarification_tip = self._create_product_clarification_tip(
                        product_identifier, unique_exact_matches, "exact"
                    )

                    return RetrievalResult(
                        blog_content=[clarification_tip],
                        product_suggestions=unique_exact_matches[
                            :5
                        ],  # Show top 5 for selection
                        evidence_summary=f"Found {len(unique_exact_matches)} unique products matching '{product_identifier}' for {intent}. Please select which one you'd like details about.",
                        retrieval_metadata={
                            "intent": intent,
                            "retrieval_strategy": f"{intent}_exact_clarification",
                            "total_results": len(unique_exact_matches),
                            "blog_count": 1,
                            "product_count": len(unique_exact_matches),
                            "product_identifier": product_identifier,
                            "needs_clarification": True,
                            "exact_match_found": True,
                            "single_product_mode": False,
                            "clarification_type": "product_selection",
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Multiple unique exact matches found for '{product_identifier}' - requesting user product selection for {intent}",
                    )

            # If no exact matches but we have partial matches
            elif partial_matches:
                self.logger.info(
                    f"[HELP/CLARIFY] No exact matches, but {len(partial_matches)} partial matches found for {intent}"
                )

                # Check if we need clarification for partial matches
                if len(partial_matches) > 1:
                    clarification_tip = self._create_product_clarification_tip(
                        product_identifier, partial_matches[:5], "partial"
                    )

                    return RetrievalResult(
                        blog_content=[clarification_tip],
                        product_suggestions=partial_matches[
                            :5
                        ],  # Show top 5 for selection
                        evidence_summary=f"Found {len(partial_matches)} similar products for '{product_identifier}' for {intent}. Please select which one you'd like details about.",
                        retrieval_metadata={
                            "intent": intent,
                            "retrieval_strategy": f"{intent}_partial_clarification",
                            "total_results": len(partial_matches),
                            "blog_count": 1,
                            "product_count": len(partial_matches),
                            "product_identifier": product_identifier,
                            "needs_clarification": True,
                            "exact_match_found": False,
                            "single_product_mode": False,
                            "clarification_type": "product_selection",
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Partial matches found for '{product_identifier}' - requesting user product selection for {intent}",
                    )
                else:
                    # Single partial match - provide information for ONE product with similarity note
                    self.logger.info(
                        f"[HELP/CLARIFY] Single partial match found for {intent}: {partial_matches[0].title}"
                    )

                    detailed_info = self._get_detailed_product_info(
                        partial_matches[0],
                        is_exact_match=False,
                        search_term=product_identifier,
                    )

                    return RetrievalResult(
                        blog_content=detailed_info,
                        product_suggestions=[partial_matches[0]],  # Only ONE product
                        evidence_summary=f"Found similar product for '{product_identifier}' for {intent}.",
                        retrieval_metadata={
                            "intent": intent,
                            "retrieval_strategy": f"{intent}_partial_match",
                            "total_results": 1 + len(detailed_info),
                            "blog_count": len(detailed_info),
                            "product_count": 1,  # Only ONE product
                            "product_identifier": product_identifier,
                            "needs_clarification": False,
                            "exact_match_found": False,
                            "single_product_mode": True,
                            "entities_used": entities,
                        },
                        decision_reasoning=f"Partial match found for '{product_identifier}' - providing information for single product with similarity note for {intent}",
                    )

            else:
                # No products found
                self.logger.info(
                    f"[HELP/CLARIFY] No products found for {intent}: '{product_identifier}'"
                )

                no_product_tip = self._create_no_product_found_tip(product_identifier)

                return RetrievalResult(
                    blog_content=[no_product_tip],
                    product_suggestions=[],
                    evidence_summary=f"No products found matching '{product_identifier}' for {intent}.",
                    retrieval_metadata={
                        "intent": intent,
                        "retrieval_strategy": f"{intent}_not_found",
                        "total_results": 1,
                        "blog_count": 1,
                        "product_count": 0,
                        "product_identifier": product_identifier,
                        "needs_clarification": False,
                        "entities_used": entities,
                    },
                    decision_reasoning=f"No products found for '{product_identifier}' - providing helpful guidance for {intent}",
                )

        except Exception as e:
            self.logger.error(f"[HELP/CLARIFY] Error in smart {intent} handler: {e}")
            import traceback

            self.logger.error(f"[HELP/CLARIFY] Traceback: {traceback.format_exc()}")
            return self._default_product_detail_retrieval(query, entities, max_results)

    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get retrieval performance statistics"""
        try:
            base_stats = self.base_retriever.get_content_statistics()

            enhanced_stats = {
                **base_stats,
                "enhanced_features": {
                    "blogs_first_grounding": True,
                    "intelligent_product_suggestions": True,
                    "entity_aware_retrieval": True,
                    "budget_matching": True,
                    "relevance_scoring": True,
                },
                "retrieval_config": self.config,
            }

            return enhanced_stats

        except Exception as e:
            self.logger.error(f"Error getting retrieval stats: {e}")
            return {"error": str(e)}

    def _extract_product_info(self, doc) -> Dict[str, Any]:
        """
        Extract product information from a document.
        """
        try:
            metadata = doc.metadata if hasattr(doc, "metadata") else {}
            content = doc.page_content if hasattr(doc, "page_content") else ""

            # Require a product id; normalize from common keys or derive a stable surrogate
            product_id = (
                metadata.get("id")
                or metadata.get("product_id")
                or metadata.get("productId")
                or metadata.get("sku")
                or metadata.get("code")
            )
            if not product_id:
                # Derive a deterministic surrogate ID to allow rendering when real ID is missing
                try:
                    import hashlib

                    basis = f"{metadata.get('title','')}-{metadata.get('brand_name','')}-{metadata.get('category','')}"
                    product_id = (
                        "gen_" + hashlib.md5(basis.encode("utf-8")).hexdigest()[:10]
                    )
                except Exception:
                    product_id = "gen_unknown"

            product_info = {
                "content_type": "product",
                "title": metadata.get("title", "Untitled Product"),
                "description": content,
                "category": metadata.get("category", ""),
                "sub_category": metadata.get("sub_category", ""),
                "brand": metadata.get("brand_name", ""),
                "material": metadata.get("primary_material", ""),
                "color": metadata.get("colour", ""),
                "size": metadata.get("size", ""),
                "style": metadata.get("style", ""),
                "room_type": metadata.get("end_use", ""),
                "price": metadata.get("price", ""),
                "metadata": {"product_id": str(product_id), **metadata},
                "relevance_score": 0.8,  # Default score
            }

            return product_info

        except Exception as e:
            self.logger.error(f"Error extracting product info: {e}")
            return {}

    def _extract_blog_info(self, doc) -> Dict[str, Any]:
        """
        Extract blog information from a document.
        """
        try:
            metadata = doc.metadata if hasattr(doc, "metadata") else {}
            content = doc.page_content if hasattr(doc, "page_content") else ""

            blog_info = {
                "title": metadata.get("title", "Untitled Blog"),
                "content": content,
                "domain": metadata.get("domain", "GENERAL"),
                "category": metadata.get("category", ""),
                "relevance_score": 0.8,  # Default score
                "key_points": self._extract_key_points(content),
                "metadata": metadata,
            }

            return blog_info

        except Exception as e:
            self.logger.error(f"Error extracting blog info: {e}")
            return {}

    def _extract_key_points(self, content: str) -> List[str]:
        """
        Extract key points from blog content.
        """
        try:
            if not content:
                return []

            # Simple key point extraction - first few sentences
            sentences = content.split(".")[:3]
            key_points = [s.strip() for s in sentences if len(s.strip()) > 20]

            return key_points[:2]  # Return max 2 key points

        except Exception as e:
            self.logger.error(f"Error extracting key points: {e}")
            return []

    def _safe_get_product_attr(self, product, attr_name: str, default: str = ""):
        """
        Safely get a product attribute, handling both dict and object formats.

        Args:
            product: Product object or dict
            attr_name: Attribute name to get
            default: Default value if attribute not found

        Returns:
            Attribute value or default
        """
        try:
            if isinstance(product, dict):
                return product.get(attr_name, default)
            else:
                return getattr(product, attr_name, default)
        except Exception:
            return default

    def _safe_get_product_attr_lower(self, product, attr_name: str, default: str = ""):
        """
        Safely get a product attribute and convert to lowercase, handling both dict and object formats.
        """
        value = self._safe_get_product_attr(product, attr_name, default)
        return str(value).lower() if value else default
