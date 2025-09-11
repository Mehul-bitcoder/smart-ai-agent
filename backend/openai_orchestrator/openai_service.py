"""
OpenAI Orchestrator Service
Cost-optimized orchestrator using OpenAI API for intent classification and response generation
"""

import json
import os
import time
import logging
import re
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

try:
    from openai import OpenAI
except ImportError as e:
    raise ImportError(f"Required dependencies not installed: {e}")

from .prompt_templates import HomeDecorPrompts
from .context_manager import ContextManager
from .interaction_logger import InteractionLogger
from .enhanced_retriever import EnhancedRetriever, RetrievalResult
from smart_agent.planning import (
    SmartPlanner,
    SmartExecutor,
    SmartCritic,
    build_retrieval_tool,
)


class OpenAIOrchestrator:
    """Main OpenAI orchestrator service - cost-optimized version"""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.logger = self._setup_logging()

        # Initialize components
        self.prompts = HomeDecorPrompts()
        self.interaction_logger = InteractionLogger()

        # Session-based context management
        self.session_contexts = {}  # session_id -> ContextManager

        # Initialize enhanced retriever (will be set when base retriever is available)
        self.enhanced_retriever = None

        # Initialize OpenAI client
        self.openai_client = None
        self._init_openai_client()

        # Performance tracking
        self.performance_stats = {
            "total_queries": 0,
            "avg_response_time": 0.0,
            "successful_queries": 0,
            "failed_queries": 0,
        }

        # OPTIMIZATION: Add simple caching for blog content processing
        self._blog_content_cache = {}  # Simple in-memory cache
        self._cache_ttl = 300  # 5 minutes TTL

        self.logger.info("OpenAI Orchestrator initialized successfully")

        # Phase 2 components
        self._planner = SmartPlanner()
        self._critic = SmartCritic()
        self._use_planning: bool = bool(self.config.get("use_planning", False))

    def process_query_with_planning(
        self,
        query: str,
        conversation_history: str = "",
        session_id: str = "default",
    ) -> Dict[str, Any]:
        """
        Phase 2 entrypoint: Planner → Executor → Critic loop wrapping existing helpers.
        Non-breaking: existing process_query remains the default.
        """

        # Build toolset adapters over existing internal methods
        def _analyze(q: str, history: str, sid: str):
            return self._combined_analysis(q, history, sid)

        def _propagate_entities(entities: Dict[str, Any], sid: str) -> Dict[str, Any]:
            ctx = self._get_session_context(sid)
            return ctx.propagate_entities(entities)

        # Dedicated retrieval tool wrapping EnhancedRetriever (preferred)
        retrieval_tool = build_retrieval_tool(self.enhanced_retriever)

        def _retrieve(search_terms: List[str], entities: Dict[str, Any], intent: str):
            # Prefer adapter; fallback to legacy helper if needed
            items = retrieval_tool(search_terms, entities, intent)
            if items:
                return items
            return self._enhanced_keyword_search(search_terms, entities, intent)

        def _generate_response(
            q: str,
            intent: str,
            entities: Dict[str, Any],
            retrieved: List[Dict[str, Any]],
            sid: str,
        ) -> str:
            return self._generate_response(q, intent, entities, retrieved, sid)

        def _build_final(
            q: str,
            intent: str,
            entities: Dict[str, Any],
            retrieved: List[Dict[str, Any]],
            response_text: str,
            sid: str,
        ) -> Dict[str, Any]:
            return self._build_final_response(
                q, intent, entities, retrieved, response_text, sid
            )

        def _get_ctx(sid: str):
            return self._get_session_context(sid)

        toolset = {
            "analyze": _analyze,
            "propagate_entities": _propagate_entities,
            "retrieve": _retrieve,
            "generate_response": _generate_response,
            "build_final_response": _build_final,
            "get_context_manager": _get_ctx,
        }

        executor = SmartExecutor(toolset, logger=self.logger)
        plan = self._planner.create_plan(query, {"session_id": session_id})
        result = executor.execute(
            plan,
            {
                "query": query,
                "conversation_history": conversation_history,
                "session_id": session_id,
            },
        )
        validation = self._critic.validate(result, query)
        try:
            trace = (result.artifacts or {}).get("trace", [])
            self.logger.info(
                f"[PLAN] steps={len(getattr(plan,'steps',[]))} trace={trace}"
            )
            self.logger.info(
                f"[CRITIC] valid={validation.is_valid} metrics={validation.metrics} feedback={validation.feedback}"
            )
        except Exception:
            pass

        if not validation.is_valid:
            # Single auto-revise cycle
            revised = self._planner.revise_plan(plan, validation.feedback)
            result = executor.execute(
                revised,
                {
                    "query": query,
                    "conversation_history": conversation_history,
                    "session_id": session_id,
                },
            )
            validation = self._critic.validate(result, query)
            try:
                trace = (result.artifacts or {}).get("trace", [])
                self.logger.info(
                    f"[REVISION] steps={len(getattr(revised,'steps',[]))} trace={trace}"
                )
                self.logger.info(
                    f"[CRITIC-REV] valid={validation.is_valid} metrics={validation.metrics} feedback={validation.feedback}"
                )
            except Exception:
                pass

        # Fallback to legacy flow if something went wrong
        if not result.response:
            return self.process_query(query, conversation_history, "", None, session_id)

        return result.response or {}

    def _setup_logging(self) -> logging.Logger:
        """Setup logging for the orchestrator"""
        logger = logging.getLogger("OpenAIOrchestrator")
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        logger.propagate = False

        return logger

    def _plan_retrieval(
        self,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        conversation_summary: str,
        query: str,
    ) -> Dict[str, Any]:
        """Lightweight LLM planner for retrieval. Only call in mixed/low-confidence cases.

        Returns a dict like:
          {
            "primary_source": "blogs"|"products",
            "allow_secondary": bool,
            "mixed_request": bool,
            "caps": {"products": int, "blogs": int},
            "reason": str,
            "confidence": float
          }
        """
        try:
            # Keep the prompt tiny; planner sees metadata only
            summary = (conversation_summary or "")[:200]
            ents = {
                k: v
                for k, v in (entities or {}).items()
                if v and k in {"room", "style", "product_type", "audience"}
            }

            user_prompt = (
                "Decide retrieval plan for a home-decor query. Respond JSON only.\n"
                f"intent: {intent}\nconfidence: {confidence}\n"
                f"entities: {ents}\nconversation: {summary}\n"
                f"query: {query}\n\n"
                "Rules: blogs for design/blog; products for product_search; product_detail only single product;"
                " allow secondary only if mixed; caps small (products<=5, blogs<=3)."
            )

            response = self.openai_client.chat.completions.create(
                model=self.config.get("model", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a retrieval planner. Output strict JSON with keys: primary_source,"
                            " allow_secondary, mixed_request, caps:{products,blogs}, reason, confidence."
                        ),
                    },
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=120,
                temperature=0.0,
            )

            text = response.choices[0].message.content.strip()
            # Best-effort JSON extraction
            import json as _json

            plan = {}
            try:
                plan = _json.loads(text)
            except Exception:
                # Attempt to locate JSON braces
                start = text.find("{")
                end = text.rfind("}")
                if start != -1 and end != -1 and end > start:
                    plan = _json.loads(text[start : end + 1])

            if not isinstance(plan, dict):
                raise ValueError("Planner returned non-dict")

            # Normalize and set safe defaults
            primary = plan.get("primary_source") or (
                "blogs" if intent in ["design_advice", "blog_query"] else "products"
            )
            allow_secondary = bool(plan.get("allow_secondary", False))
            mixed_request = bool(plan.get("mixed_request", False))
            caps = plan.get("caps") or {}
            caps = {
                "products": int(caps.get("products", 5)),
                "blogs": int(caps.get("blogs", 3)),
            }
            reason = plan.get("reason", "planner_default")
            pconf = float(plan.get("confidence", confidence))

            final_plan = {
                "primary_source": primary,
                "allow_secondary": allow_secondary,
                "mixed_request": mixed_request,
                "caps": caps,
                "reason": reason,
                "confidence": pconf,
            }

            self.logger.info(f"[RETRIEVAL_PLAN] planner={final_plan}")
            return final_plan

        except Exception as e:
            self.logger.warning(f"[RETRIEVAL_PLAN] planner failed: {e}; using defaults")
            # Safe defaults per intent
            if intent in ["design_advice", "blog_query"]:
                return {
                    "primary_source": "blogs",
                    "allow_secondary": False,
                    "mixed_request": False,
                    "caps": {"products": 5, "blogs": 3},
                    "reason": "fallback_default",
                    "confidence": confidence,
                }
            elif intent == "product_search":
                return {
                    "primary_source": "products",
                    "allow_secondary": False,
                    "mixed_request": False,
                    "caps": {"products": 5, "blogs": 3},
                    "reason": "fallback_default",
                    "confidence": confidence,
                }
            else:
                return {
                    "primary_source": "products",
                    "allow_secondary": False,
                    "mixed_request": False,
                    "caps": {"products": 5, "blogs": 3},
                    "reason": "fallback_default",
                    "confidence": confidence,
                }

    def _is_blog_domain(self, url: str) -> bool:
        try:
            if not url or not isinstance(url, str):
                return False
            lowered = url.lower()
            blog_domains = self.config.get(
                "blog_domains",
                [
                    "beautifulhomes.asianpaints.com",
                    "/blogs/",
                ],
            )
            return any(dom in lowered for dom in blog_domains)
        except Exception:
            return False

    def _is_valid_product_item(self, item: Dict[str, Any]) -> bool:
        try:
            if not isinstance(item, dict):
                return False
            if item.get("content_type") != "product":
                return False
            meta = item.get("metadata", {}) or {}
            product_id = meta.get("product_id")
            if not product_id or str(product_id).strip() == "":
                return False
            url = item.get("url") or meta.get("url") or ""
            if self._is_blog_domain(url):
                return False
            return True
        except Exception:
            return False

    def _get_session_context(self, session_id: str = "default") -> "ContextManager":
        """Get or create a context manager for a specific session"""
        if session_id not in self.session_contexts:
            self.session_contexts[session_id] = ContextManager()
        return self.session_contexts[session_id]

    def _init_openai_client(self):
        """Initialize OpenAI client"""
        try:
            from env_loader import load_environment_vars

            load_environment_vars()

            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment")

            self.openai_client = OpenAI(api_key=api_key)
            self.logger.info("OpenAI client initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize OpenAI client: {e}")
            raise

    def _maybe_resolve_option_selection(
        self, user_query: str, context_manager: ContextManager
    ) -> Optional[Dict[str, str]]:
        """Resolve 'option X' or numeric-only replies to a product using saved options.

        Returns a dict with {'id': product_id, 'title': title} if resolved; otherwise None.
        """
        try:
            text = (user_query or "").strip().lower()
            if not text:
                return None

            # Check for option patterns
            option_patterns = [
                r"option\s*(\d+)",
                r"^(\d+)$",
                r"^(\d+)\.\s*",
                r"^(\d+)\s*$",
            ]

            selected_index = None
            for pattern in option_patterns:
                match = re.search(pattern, text)
                if match:
                    selected_index = int(match.group(1)) - 1  # Convert to 0-based index
                    break

            if selected_index is None:
                return None

            # Get saved options from context
            options = context_manager.get_product_options()
            if not options or selected_index >= len(options):
                return None

            selected_option = options[selected_index]
            self.logger.info(
                f"[OPTION_RESOLUTION] Resolved '{text}' to option {selected_index + 1}: {selected_option}"
            )

            # Clear options after successful resolution
            context_manager.clear_product_options()

            return selected_option

        except Exception as e:
            self.logger.error(f"[OPTION_RESOLUTION] Error resolving option: {e}")
            return None

    def _get_single_product_by_id(
        self, product_id: str, session_id: str
    ) -> Optional[Dict[str, Any]]:
        """Get a single product by its ID to avoid ambiguity."""
        try:
            # Use the retriever to get the specific product
            retrieved_content = self._enhanced_keyword_search(
                [product_id], {}, "product_detail"
            )

            # Filter to exact product_id match
            for item in retrieved_content:
                if (
                    isinstance(item, dict)
                    and item.get("content_type") == "product"
                    and item.get("metadata", {}).get("product_id") == product_id
                ):
                    return item

            return None

        except Exception as e:
            self.logger.error(
                f"[SINGLE_PRODUCT] Error fetching product {product_id}: {e}"
            )
            return None

    def _handle_option_resolution(
        self, query: str, session_id: str
    ) -> Optional[Dict[str, Any]]:
        """Handle option resolution and return single product details."""
        context_manager = self._get_session_context(session_id)
        selected_product = self._maybe_resolve_option_selection(query, context_manager)

        if not selected_product:
            return None

        product_id = selected_product.get("id")
        if not product_id:
            return None

        # Get single product by ID
        product = self._get_single_product_by_id(product_id, session_id)
        if product:
            self.logger.info(
                f"[OPTION_RESOLUTION] Successfully resolved to product: {product.get('title', 'Unknown')}"
            )
            return product

        return None

    # NEW: Phase 3 - Conversation Flow Management
    def _handle_conversation_flow_transition(
        self,
        intent: str,
        query: str,
        context_manager: ContextManager,
        retrieved_content: List[Dict[str, Any]],
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Handle conversation flow transitions and context updates.
        Returns (updated_intent, updated_content)
        """
        # Get current flow state
        old_flow = context_manager.conversation_flow
        current_flow = context_manager.update_conversation_flow(intent, query)

        # Log flow transition
        if old_flow != current_flow:
            self.logger.info(f"[FLOW_TRANSITION] {old_flow} → {current_flow}")

        # Handle flow-specific logic
        if current_flow == "selection" and intent == "product_detail":
            # User is in selection mode - ensure we have products to choose from
            if len(retrieved_content) > 1:
                self.logger.info(
                    f"[FLOW] Selection mode: {len(retrieved_content)} products available"
                )
            else:
                # Single product - transition to details
                context_manager.set_selected_product(retrieved_content[0])
                current_flow = "details"
                self.logger.info(
                    f"[FLOW] Auto-transitioned to details for single product"
                )

        elif current_flow == "details" and intent == "product_search":
            # User wants to search for more products - clear selection
            context_manager.clear_selected_product()
            current_flow = "search"
            self.logger.info(f"[FLOW] Cleared selection for new search")

        return intent, retrieved_content

    def _detect_follow_up_with_llm(
        self,
        query: str,
        context_manager: ContextManager,
        conversation_history: str = "",
    ) -> bool:
        """
        Use LLM to intelligently detect if this is a follow-up query.
        This provides much better accuracy than hardcoded patterns.
        """
        try:
            # Prepare the context for LLM analysis
            context_parts = []

            # Add conversation flow context
            if context_manager.conversation_flow != "search":
                context_parts.append(
                    f"Conversation state: {context_manager.conversation_flow}"
                )

            # Add selected product context
            if context_manager.selected_product:
                context_parts.append(
                    f"Currently discussing: {context_manager.selected_product.get('title', '')}"
                )

            # Add displayed products context
            if context_manager.last_displayed_products:
                product_list = ", ".join(
                    [
                        p.get("title", "")
                        for p in context_manager.last_displayed_products[:3]
                    ]
                )
                context_parts.append(f"Recently shown products: {product_list}")

            # Add conversation history if provided
            if conversation_history:
                context_parts.append(f"Recent conversation: {conversation_history}")

            # Combine context
            full_context = (
                ". ".join(context_parts) if context_parts else "No specific context"
            )

            # Create prompt for LLM analysis
            prompt = f"""
            Analyze if the following user query is a follow-up to the previous conversation.
            
            Context:
            {full_context}
            
            User Query: "{query}"
            
            A follow-up query is one that:
            1. References previously discussed content (products, topics, etc.)
            2. Asks for more details about something already mentioned
            3. Uses pronouns like "it", "this", "that" to refer to previous content
            4. Is a continuation of the current conversation topic
            5. Would be unclear without the conversation context
            
            Examples of follow-up queries:
            - "tell me more about it"
            - "what about the first option?"
            - "does it come in other colors?"
            - "show me something similar"
            
            Examples of new queries (not follow-ups):
            - "I need a new sofa"
            - "What's the best rug for a living room?"
            - "Show me dining tables"
            
            Determine if this is a follow-up query. Respond with only "YES" or "NO".
            """

            # Use OpenAI to analyze the query
            response = self.openai_client.chat.completions.create(
                model=self.config.get("model", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that analyzes if user queries are follow-ups to previous conversation.",
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=10,
                temperature=0.1,
            )

            # Parse the response
            llm_response = response.choices[0].message.content.strip().upper()
            is_follow_up = "YES" in llm_response

            self.logger.info(
                f"[FOLLOW_UP_DETECTION] Query: '{query}' → LLM: {llm_response} → Follow-up: {is_follow_up}"
            )

            return is_follow_up

        except Exception as e:
            self.logger.warning(
                f"[FOLLOW_UP_DETECTION] LLM detection failed: {e}, falling back to basic detection"
            )
            # Fallback to basic detection if LLM fails
            return context_manager.is_follow_up_query(query)

    def _combined_analysis(
        self, query: str, conversation_history: str = "", session_id: str = "default"
    ) -> Dict[str, Any]:
        """Single OpenAI call for intent + entities + response generation"""
        try:
            # Prepare enhanced context for better intent classification
            context_manager = self._get_session_context(session_id)

            # Get conversation context for better intent understanding
            conversation_summary = context_manager.get_conversation_summary_for_llm()
            enhanced_context = conversation_history
            if conversation_summary:
                enhanced_context += (
                    f"{chr(10)}{chr(10)}Conversation Context: {conversation_summary}"
                )

            # Use the comprehensive prompt template for better intent classification
            from .prompt_templates import HomeDecorPrompts

            prompt = HomeDecorPrompts.get_combined_analysis_prompt(
                query, enhanced_context
            )

            # Use OpenAI for intent classification
            response = self.openai_client.chat.completions.create(
                model=self.config.get("model", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert AI that performs UNIFIED ANALYSIS of home decor conversations. Return ONLY valid JSON with intent, confidence, entities, search_terms, needs_clarification, clarify_question, and decision fields.",
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=300,
                temperature=0.1,
            )

            # Parse the comprehensive JSON response
            llm_response = response.choices[0].message.content.strip()

            # Default values
            intent = "clarify"
            confidence = 0.8
            entities = {}
            search_terms = [query]
            needs_clarification = False
            clarify_question = ""
            decision = {}

            try:
                # Try to parse as JSON first
                import json

                analysis_data = json.loads(llm_response)

                # Extract all fields from the comprehensive response
                intent = analysis_data.get("intent", "clarify")
                confidence = analysis_data.get("confidence", 0.8)
                entities = analysis_data.get("entities", {})
                search_terms = analysis_data.get("search_terms", [query])
                needs_clarification = analysis_data.get("needs_clarification", False)
                clarify_question = analysis_data.get("clarify_question", "")
                decision = analysis_data.get("decision", {})

            except json.JSONDecodeError:
                # Fallback to simple parsing if JSON fails
                self.logger.warning(f"Failed to parse JSON response: {llm_response}")

                try:
                    # Parse intent from response
                    if "intent:" in llm_response.lower():
                        intent_part = (
                            llm_response.split("intent:")[1].split(",")[0].strip()
                        )
                        intent = intent_part.lower()

                    # Parse confidence from response
                    if "confidence:" in llm_response.lower():
                        conf_part = llm_response.split("confidence:")[1].strip()
                        confidence = float(conf_part)
                except:
                    # Keep default values
                    pass

            # Validate and correct intent if needed
            valid_intents = [
                "greeting",
                "invalid",
                "design_advice",
                "blog_query",
                "product_search",
                "product_detail",
                "clarify",
                "help",
                "category_list",
                "budget_query",
                "warranty_query",
                "competitor_redirect",
            ]
            if intent not in valid_intents:
                # Log unexpected intent but use it
                self.logger.warning(
                    f"LLM returned unexpected intent: '{intent}', using as-is"
                )

            self.logger.info(
                f"[INTENT_CLASSIFICATION] Query: '{query}' → Intent: {intent}, Confidence: {confidence}"
            )

            # Use extracted entities from the comprehensive analysis
            # entities are already extracted above from the JSON response

            # Generate appropriate response based on intent
            if intent == "greeting":
                # For greetings, provide a warm welcome and offer help
                response = f"Hello! I'm your home decor and interior design specialist. I can help you with decorating your home, choosing furniture, selecting paint colors, planning room layouts, and creating beautiful living spaces. How can I assist you today?"
            elif intent == "invalid":
                # For invalid/off-topic queries, provide a natural, domain-focused redirect
                response = f"I'm a home decor and interior design specialist. I can help you with questions about decorating your home, choosing furniture, selecting paint colors, planning room layouts, and creating beautiful living spaces. Your question about '{query}' isn't related to home design, but I'd be happy to help you with any interior design or home decoration questions!"
            elif intent == "design_advice":
                # For design advice, we'll generate a comprehensive response later with actual content
                response = f"I'd be happy to help you with design ideas for {entities.get('room', 'your space')}! Let me share some expert tips and inspiration."
            elif intent == "blog_query":
                # For blog queries, we'll generate a comprehensive response later with actual content
                response = f"Great question! Let me share some valuable insights and knowledge about {entities.get('topic', 'this topic')}."
            elif intent == "product_search":
                response = f"I'll help you find the perfect {entities.get('product_type', 'products')} for your needs."
            else:
                response = f"I understand you're asking about {query}. Let me help you with that."

            return {
                "intent": intent,
                "confidence": confidence,
                "entities": entities,
                "search_terms": search_terms,  # Use extracted search_terms
                "response": response,
                "needs_clarification": needs_clarification,  # Use extracted needs_clarification
                "clarify_question": clarify_question,  # Use extracted clarify_question
                "decision": decision,  # Use extracted decision
            }

        except Exception as e:
            self.logger.error(f"Intent classification failed: {e}")
            # Fallback to basic classification
            return {
                "intent": "clarify",
                "confidence": 0.5,
                "entities": {},
                "search_terms": [query],  # Add missing search_terms field
                "response": "I'd be happy to help! Could you please provide more details about what you're looking for?",
                "needs_clarification": True,
                "clarify_question": "Are you looking for design advice, product recommendations, or something else?",
                "decision": {
                    "primary_source": "blogs",
                    "product_suggestion_allowed": False,
                    "reason": "fallback_due_to_error",
                },
            }

    def _extract_entities_from_query(self, query: str) -> Dict[str, Any]:
        """
        Extract basic entities from query for intent-based response generation.
        This is a simplified entity extraction for the new intent classification.
        """
        entities = {
            "room": "",
            "product_type": "",
            "color": "",
            "style": "",
            "budget": "",
            "material": "",
            "size": "",
            "brand": "",
        }

        query_lower = query.lower()

        # Extract room information
        room_keywords = [
            "bedroom",
            "living room",
            "kitchen",
            "bathroom",
            "dining room",
            "study",
            "balcony",
            "1 bhk",
            "home",
            "house",
        ]
        for keyword in room_keywords:
            if keyword in query.lower():
                entities["room"] = keyword
                break

        # Extract product type
        product_keywords = [
            "furniture",
            "rug",
            "curtain",
            "lighting",
            "decor",
            "paint",
            "wallpaper",
        ]
        for keyword in product_keywords:
            if keyword in query.lower():
                entities["product_type"] = keyword
                break

        # Extract style information
        style_keywords = [
            "modern",
            "traditional",
            "contemporary",
            "vintage",
            "minimalist",
            "bohemian",
            "scandinavian",
        ]
        for keyword in style_keywords:
            if keyword in query.lower():
                entities["style"] = keyword
                break

        return entities

    def _extract_knowledge_from_blogs(
        self,
        blogs: List[Dict[str, Any]],
        query: str,
        intent: str,
        entities: Dict[str, Any],
    ) -> str:
        """
        Extract and synthesize knowledge from blog content to provide meaningful advice.
        This is the core method that transforms raw blog data into actionable knowledge.
        OPTIMIZED for speed: Limited content processing and efficient prompts.
        """
        try:
            if not blogs:
                return "I don't have specific content to share at the moment, but I'd be happy to help with general design advice."

            # OPTIMIZATION: Process only top 3 blogs instead of 5 for faster processing
            blogs_to_process = blogs[:3]

            # Prepare blog content for LLM processing
            blog_summaries = []
            content_found = False

            for i, blog in enumerate(blogs_to_process):
                title = blog.get("title", "Unknown")
                # OPTIMIZATION: Use cached content for better performance
                content = self._get_cached_blog_content(f"blog_{i}", blog)

                # Log what we found for debugging
                self.logger.info(
                    f"[BLOG_CONTENT] Blog {i+1}: '{title}' - Content length: {len(content) if content else 0}"
                )
                if content:
                    self.logger.info(
                        f"[BLOG_CONTENT] Content preview: {content[:200]}..."
                    )
                    content_found = True
                else:
                    self.logger.info(
                        f"[BLOG_CONTENT] No content found for blog: {blog.keys()}"
                    )

                # Extract key information from blog
                if content:
                    # OPTIMIZATION: Reduce content length for faster LLM processing
                    content_preview = content[:500] if len(content) > 500 else content
                    blog_summaries.append(
                        f"Blog {i+1}: {title}{chr(10)}Content: {content_preview}"
                    )
                else:
                    blog_summaries.append(f"Blog {i+1}: {title}")

            # If we don't have enough content, provide expert advice instead
            if not content_found or len(blog_summaries) < 2:
                self.logger.warning(
                    "[KNOWLEDGE_EXTRACTION] Insufficient blog content, providing expert advice instead"
                )
                return self._generate_expert_advice(query, intent)

            # Intelligent audience-aware filtering using LLM understanding
            audience_context = ""
            if entities:
                audience_context = f"""
AUDIENCE INTELLIGENCE:
Analyze the user's query and extracted entities to understand their specific audience needs.
- If they mentioned specific preferences (boy/girl, male/female, teenager, etc.), focus ONLY on content relevant to that audience
- Use your understanding of design psychology and audience preferences to filter content intelligently
- Avoid mixing content meant for different audiences unless specifically requested
- Provide advice that naturally fits the specified audience's style and preferences

Extracted Entities: {entities}
"""

            # OPTIMIZATION: Use shorter, more focused prompt for faster processing
            knowledge_prompt = f"""
            You are an expert home decor consultant with deep understanding of audience-specific design psychology. The user asked: "{query}"
            
            {audience_context}
            
            Based on these blog articles, provide 3-4 practical design tips and 2-3 key ideas.
            Focus on actionable advice the user can implement today.
            
            INTELLIGENT FILTERING INSTRUCTIONS:
            - Analyze the user's query and context to understand their specific needs
            - If they specified an audience (e.g., "teenage boy", "girl's room"), ONLY extract content relevant to that audience
            - Use your design knowledge to filter out content meant for different audiences
            - Provide advice that naturally fits the specified audience's style and preferences
            - Avoid mixing boy/girl content unless specifically requested
            
            Blog Content:
            {chr(10).join(blog_summaries)}
            
            Provide a concise, helpful response with practical tips and ideas.
            Keep it under 200 words for faster processing.
            """

            # Use OpenAI to extract and synthesize knowledge
            response = self.openai_client.chat.completions.create(
                model=self.config.get("model", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert home decor consultant with expertise in audience-specific design psychology. You understand how to filter and present content based on specific audience needs and preferences.",
                    },
                    {"role": "user", "content": knowledge_prompt},
                ],
                # OPTIMIZATION: Reduce tokens for faster response
                max_tokens=400,
                temperature=0.3,
            )

            extracted_knowledge = response.choices[0].message.content.strip()

            self.logger.info(
                f"[KNOWLEDGE_EXTRACTION] Successfully extracted knowledge from {len(blogs_to_process)} blogs"
            )
            return extracted_knowledge

        except Exception as e:
            self.logger.error(f"Knowledge extraction failed: {e}")
            # Fallback: generate expert advice
            return self._generate_expert_advice(query, intent)

    def _extract_blog_content(self, blog: Dict[str, Any]) -> str:
        """
        Extract actual text content from blog data, handling different formats.
        """
        try:
            # Try different possible content fields
            content_fields = [
                "content",
                "text",
                "body",
                "description",
                "summary",
                "excerpt",
            ]

            for field in content_fields:
                if field in blog and blog[field]:
                    content = blog[field]
                    if isinstance(content, str) and len(content.strip()) > 10:
                        return content.strip()

            # If no content found, try to extract from metadata or other fields
            if "metadata" in blog and isinstance(blog["metadata"], dict):
                metadata = blog["metadata"]
                for field in content_fields:
                    if field in metadata and metadata[field]:
                        content = metadata[field]
                        if isinstance(content, str) and len(content.strip()) > 10:
                            return content.strip()

            # Last resort: check if the blog object has a __dict__ attribute
            if hasattr(blog, "__dict__"):
                for field in content_fields:
                    if hasattr(blog, field):
                        content = getattr(blog, field)
                        if isinstance(content, str) and len(content.strip()) > 10:
                            return content.strip()

            return ""

        except Exception as e:
            self.logger.warning(f"Failed to extract blog content: {e}")
            return ""

    def _generate_expert_advice(self, query: str, intent: str) -> str:
        """
        Generate expert advice when we don't have enough blog content to extract from.
        OPTIMIZED for speed: Shorter prompts and fewer tokens.
        """
        try:
            # OPTIMIZATION: Use shorter, more focused prompt for faster processing
            expert_prompt = f"""
            You are an expert home decor consultant. The user asked: "{query}"
            
            Provide 3 practical design tips and 2 key ideas they can implement today.
            Keep it concise and actionable.
            """

            # Use OpenAI to generate expert advice
            response = self.openai_client.chat.completions.create(
                model=self.config.get("model", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert home decor consultant who provides practical, actionable advice.",
                    },
                    {"role": "user", "content": expert_prompt},
                ],
                # OPTIMIZATION: Reduce tokens for faster response
                max_tokens=300,
                temperature=0.4,
            )

            expert_advice = response.choices[0].message.content.strip()
            self.logger.info(
                f"[EXPERT_ADVICE] Generated expert advice for query: {query}"
            )
            return expert_advice

        except Exception as e:
            self.logger.error(f"Expert advice generation failed: {e}")
            # Ultimate fallback: provide basic advice
            return (
                f"Based on your query about '{query}', here are some general design principles:{chr(10)}{chr(10)}"
                + "• Start with a cohesive color palette\n"
                + "• Consider the room's function and traffic flow\n"
                + "• Mix textures and materials for visual interest\n"
                + "• Don't forget about lighting - it can transform a space\n"
                + "• Personal touches make a house feel like a home"
            )

    def _generate_design_advice_response(
        self, query: str, blogs: List[Dict[str, Any]], entities: Dict[str, Any]
    ) -> str:
        """
        Generate a comprehensive design advice response with actual content and suggestions.
        """
        try:
            # Extract knowledge from blogs
            extracted_knowledge = self._extract_knowledge_from_blogs(
                blogs, query, "design_advice", entities
            )

            # Enhance with entity-specific advice
            room = entities.get("room", "your space")
            product_type = entities.get("product_type", "decor")
            style = entities.get("style", "")

            # Create personalized response
            personalized_intro = (
                f"I'd be happy to help you with design ideas for {room}!"
            )
            if style:
                personalized_intro += f" I see you're interested in {style} style."

            # Combine extracted knowledge with personalized advice
            full_response = (
                f"{personalized_intro}{chr(10)}{chr(10)}{extracted_knowledge}"
            )

            # Add specific recommendations if we have product type
            if product_type and product_type != "decor":
                full_response += f"{chr(10)}{chr(10)}For {product_type} specifically, consider:{chr(10)}"
                if product_type == "furniture":
                    full_response += (
                        "• Scale and proportion relative to your room size\n"
                    )
                    full_response += "• Functionality that matches your lifestyle\n"
                    full_response += "• Quality materials that will last\n"
                elif product_type == "lighting":
                    full_response += "• Layered lighting (ambient, task, accent)\n"
                    full_response += "• Energy-efficient LED options\n"
                    full_response += "• Dimmers for mood control\n"
                elif product_type == "rugs":
                    full_response += "• Size that anchors your furniture grouping\n"
                    full_response += (
                        "• Texture and pattern that complement your style\n"
                    )
                    full_response += "• Easy-care materials for high-traffic areas\n"

            return full_response

        except Exception as e:
            self.logger.error(f"Design advice response generation failed: {e}")
            # Fallback to expert advice
            return self._generate_expert_advice(query, "design_advice")

    def _create_clean_blog_references(
        self, blogs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Create clean, concise blog references to reduce space consumption.
        This removes verbose metadata and keeps only essential information.
        """
        clean_references = []

        for blog in blogs:
            # Extract only essential information
            clean_blog = {
                "title": self._extract_clean_title(blog.get("title", "Unknown")),
                "url": blog.get("url", ""),
                "source": self._extract_source_name(blog.get("url", "")),
                "key_points": self._extract_key_points(blog),
                "content_preview": self._extract_content_preview(blog, max_length=150),
            }

            # Remove empty fields
            clean_blog = {k: v for k, v in clean_blog.items() if v}
            clean_references.append(clean_blog)

        return clean_references

    def _extract_clean_title(self, title: str) -> str:
        """Extract a clean, readable title from verbose blog titles"""
        if not title:
            return "Design Tips & Ideas"

        # Remove common verbose prefixes
        title = title.replace("Beautifulhomes Asianpaints Com Blogs", "")
        title = title.replace("Beautifulhomes Asianpaints Com", "")
        title = title.replace("Asianpaints Com Blogs", "")
        title = title.replace("Asianpaints Com", "")
        title = title.replace("Blogs", "")
        title = title.replace("Com", "")

        # Clean up the title
        title = title.replace(".Html", "").replace(".html", "")
        title = title.replace("-", " ").replace("_", " ")
        title = title.replace("  ", " ").strip()

        # Capitalize properly
        title = title.title()

        # Limit length
        if len(title) > 60:
            title = title[:57] + "..."

        return title if title else "Design Tips & Ideas"

    def _extract_source_name(self, url: str) -> str:
        """Extract a clean source name from URL"""
        if not url:
            return "Design Blog"

        # Extract domain name
        if "beautifulhomes.asianpaints.com" in url:
            return "Beautiful Homes"
        elif "asianpaints.com" in url:
            return "Asian Paints"
        elif "beautifulhomes" in url:
            return "Beautiful Homes"
        else:
            return "Design Blog"

    def _extract_key_points(self, blog: Dict[str, Any]) -> List[str]:
        """Extract key points from blog content"""
        key_points = []

        # Try to get key points from metadata
        if "metadata" in blog and isinstance(blog["metadata"], dict):
            metadata = blog["metadata"]
            if "key_points" in metadata and metadata["key_points"]:
                points = metadata["key_points"]
                if isinstance(points, list):
                    key_points = points[:3]  # Limit to 3 points
                elif isinstance(points, str):
                    # Parse string key points
                    points = points.replace("•", "").replace("-", "").strip()
                    if points:
                        key_points = [points]

        # If no key points found, generate from content
        if not key_points:
            content = self._extract_blog_content(blog)
            if content:
                # Extract first few sentences as key points
                sentences = content.split(".")[:2]
                key_points = [s.strip() for s in sentences if len(s.strip()) > 20][:2]

        # Clean and limit key points
        clean_points = []
        for point in key_points:
            if isinstance(point, str) and len(point.strip()) > 10:
                clean_point = point.strip()[:100]  # Limit length
                if len(clean_point) == 100:
                    clean_point += "..."
                clean_points.append(clean_point)

        return clean_points[:2]  # Return max 2 key points

    def _extract_content_preview(
        self, blog: Dict[str, Any], max_length: int = 150
    ) -> str:
        """Extract a short content preview"""
        content = self._extract_blog_content(blog)
        if not content:
            return ""

        # Get first few sentences
        preview = content[:max_length]
        if len(content) > max_length:
            preview = preview[: preview.rfind(" ")] + "..."

        return preview

    def _get_cached_blog_content(
        self, blog_id: str, blog: Dict[str, Any]
    ) -> Optional[str]:
        """
        Get cached blog content to avoid reprocessing.
        This significantly improves performance for repeated queries.
        """
        try:
            # Create a simple cache key from blog title and URL
            cache_key = f"{blog.get('title', '')}_{blog.get('url', '')}"
            cache_key = cache_key[:100]  # Limit key length

            # Check if we have cached content
            if cache_key in self._blog_content_cache:
                cached_data = self._blog_content_cache[cache_key]
                if time.time() - cached_data["timestamp"] < self._cache_ttl:
                    self.logger.info(
                        f"[CACHE_HIT] Using cached content for blog: {blog.get('title', 'Unknown')[:30]}..."
                    )
                    return cached_data["content"]
                else:
                    # Expired cache entry
                    del self._blog_content_cache[cache_key]

            # Extract content and cache it
            content = self._extract_blog_content(blog)
            if content:
                self._blog_content_cache[cache_key] = {
                    "content": content,
                    "timestamp": time.time(),
                }
                self.logger.info(
                    f"[CACHE_MISS] Cached new content for blog: {blog.get('title', 'Unknown')[:30]}..."
                )

            return content

        except Exception as e:
            self.logger.warning(f"Cache operation failed: {e}")
            # Fallback to direct extraction
            return self._extract_blog_content(blog)

    def _cleanup_cache(self):
        """Clean up expired cache entries to prevent memory issues"""
        try:
            current_time = time.time()
            expired_keys = [
                key
                for key, data in self._blog_content_cache.items()
                if current_time - data["timestamp"] > self._cache_ttl
            ]

            for key in expired_keys:
                del self._blog_content_cache[key]

            if expired_keys:
                self.logger.info(
                    f"[CACHE_CLEANUP] Removed {len(expired_keys)} expired cache entries"
                )

        except Exception as e:
            self.logger.warning(f"Cache cleanup failed: {e}")

    def _validate_analysis(
        self, analysis: Dict[str, Any], query: str
    ) -> Dict[str, Any]:
        """Validate and enhance the analysis result"""
        # Ensure required fields exist
        required_fields = ["intent", "entities", "search_terms"]
        for field in required_fields:
            if field not in analysis:
                if field == "search_terms":
                    analysis[field] = self._generate_fallback_search_terms(
                        query, analysis.get("entities", {})
                    )
                else:
                    analysis[field] = "unknown" if field == "intent" else {}

        # Ensure entities is a dict
        if not isinstance(analysis.get("entities"), dict):
            analysis["entities"] = {}

        # Add confidence if missing
        if "confidence" not in analysis:
            analysis["confidence"] = 0.8

        return analysis

    def _generate_fallback_search_terms(
        self, query: str, entities: Dict[str, Any]
    ) -> List[str]:
        """Generate fallback search terms if OpenAI fails"""
        terms = [query]

        # Add entity-based terms
        if entities.get("room"):
            terms.append(entities["room"])
        if entities.get("product_type"):
            terms.append(entities["product_type"])
        if entities.get("color"):
            terms.append(entities["color"])
        if entities.get("style"):
            terms.append(entities["style"])

        return terms

    def _fallback_analysis(self, query: str) -> Dict[str, Any]:
        """Fallback analysis when OpenAI fails - no pattern matching"""
        # Simple, lightweight fallback without hardcoded patterns
        return {
            "intent": "product_search",  # Default to product search for most queries
            "confidence": 0.5,
            "entities": {
                "product_type": "furniture",
                "room": "",
                "style": "",
                "color": "",
                "budget": "",
                "material": "",
                "size": "",
                "brand": "",
            },
            "search_terms": [query],
            "needs_clarification": False,
            "clarify_question": "",
            "decision": {
                "primary_source": "products",
                "product_suggestion_allowed": True,
                "reason": "simple_fallback",
            },
            "validation_errors": ["OpenAI analysis failed, using simple fallback"],
            "confidence_score": 0.5,
            "was_summarized": False,
        }

    def _extract_product_name_from_query(self, search_terms: List[str]) -> str:
        """Extract clean product name from search terms - no OpenAI call"""
        try:
            # Simple heuristic: use the first search term that looks like a product name
            # This eliminates the extra OpenAI call that was slowing things down

            if not search_terms:
                return ""

            # Use the first search term (usually the most relevant)
            first_term = search_terms[0]

            # Clean up common prefixes/suffixes
            clean_name = first_term.strip()

            # Remove common query words
            query_words = [
                "details",
                "specs",
                "information",
                "about",
                "show me",
                "tell me",
                "what is",
                "how much",
            ]
            for word in query_words:
                clean_name = clean_name.replace(word, "").strip()

            # If we have a clean name, use it; otherwise fall back to original
            if clean_name and len(clean_name) > 3:
                self.logger.info(
                    f"[PRODUCT_EXTRACTION] Extracted: '{clean_name}' from {search_terms}"
                )
                return clean_name
            else:
                return first_term

        except Exception as e:
            self.logger.warning(
                f"Failed to extract product name: {e}, using first search term"
            )
            return search_terms[0] if search_terms else ""

    def _llm_extract_product_name(
        self, query: str, conversation_summary: str = ""
    ) -> str:
        """Low-cost LLM extractor to get precise product name from a user query.

        Returns a string product name; falls back to regex if LLM fails.
        """
        try:
            prompt = (
                "Extract only the product name/title the user is asking about. "
                'Return JSON: {"product_name": string}. No extra text.\n\n'
                f'Query: "{query}"\n'
                f"Context: {conversation_summary[:200]}"
            )
            response = self.openai_client.chat.completions.create(
                model=self.config.get("model", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise extractor. Output strict JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=40,
            )
            content = response.choices[0].message.content.strip()
            import json as _json

            try:
                obj = _json.loads(content)
            except Exception:
                start = content.find("{")
                end = content.rfind("}")
                obj = (
                    _json.loads(content[start : end + 1])
                    if start != -1 and end != -1 and end > start
                    else {}
                )
            name = (obj or {}).get("product_name", "").strip()
            if name:
                return name
        except Exception as e:
            self.logger.warning(f"[NAME_EXTRACTOR] LLM extraction failed: {e}")

        # Fallback: tail phrase after 'for' or 'about'
        try:
            import re

            m = re.search(r"(?:for|about)\s+(.+)$", (query or ""), flags=re.I)
            if m:
                return m.group(1).strip().strip("'\"")
        except Exception:
            pass
        return (query or "").strip()

    def _apply_context_aware_intent_detection(
        self, analysis: Dict[str, Any], query: str, context_manager
    ) -> Dict[str, Any]:
        """NEW: Phase 1 - Smart intent detection using conversation context"""
        try:
            query_lower = query.lower()

            # Rule 1: Auto-clear selected product when new search starts
            if analysis.get("intent") == "product_search":
                context_manager.clear_selected_product()
                self.logger.info("[CONTEXT] Cleared selected product for new search")

            # Rule 2: Detect product detail requests using context
            if any(
                phrase in query_lower
                for phrase in [
                    "this product",
                    "tell me about",
                    "details",
                    "more info",
                    "what about",
                    "does it have",
                    "show me details",
                ]
            ):
                if context_manager.selected_product:
                    # User wants details about selected product
                    analysis["intent"] = "product_detail"
                    analysis["search_terms"] = [
                        context_manager.selected_product["title"]
                    ] + analysis.get("search_terms", [])
                    analysis["needs_clarification"] = False
                    self.logger.info(
                        f"[CONTEXT] Detected product detail request for: {context_manager.selected_product['title']}"
                    )
                elif context_manager.last_displayed_products:
                    # User wants details about recently displayed products
                    analysis["intent"] = "product_detail"
                    analysis["needs_clarification"] = False
                    self.logger.info(
                        "[CONTEXT] Detected product detail request for displayed products"
                    )
                else:
                    # No context, ask for clarification
                    analysis["intent"] = "clarify"
                    analysis["needs_clarification"] = True
                    analysis["clarify_question"] = (
                        "Which product would you like details about?"
                    )
                    self.logger.info(
                        "[CONTEXT] No product context, asking for clarification"
                    )

            # Rule 3: Handle index-based references (first, second, etc.)
            elif any(
                word in query_lower
                for word in [
                    "first",
                    "second",
                    "third",
                    "1st",
                    "2nd",
                    "3rd",
                    "1",
                    "2",
                    "3",
                ]
            ):
                referenced_product = context_manager.get_product_by_reference(query)
                if referenced_product:
                    context_manager.set_selected_product(referenced_product)
                    analysis["intent"] = "product_detail"
                    analysis["search_terms"] = [referenced_product["title"]]
                    analysis["needs_clarification"] = False
                    self.logger.info(
                        f"[CONTEXT] Resolved reference to product: {referenced_product['title']}"
                    )
                else:
                    analysis["intent"] = "clarify"
                    analysis["needs_clarification"] = True
                    analysis["clarify_question"] = (
                        "I don't see any products to reference. Could you search for something first?"
                    )
                    self.logger.info(
                        "[CONTEXT] Index reference failed, no products to reference"
                    )

            # Rule 4: Graceful fallback for product detail without context
            elif (
                analysis.get("intent") == "product_detail"
                and not context_manager.selected_product
            ):
                if not context_manager.last_displayed_products:
                    analysis["intent"] = "clarify"
                    analysis["needs_clarification"] = True
                    analysis["clarify_question"] = (
                        "Can you tell me which product you'd like details about?"
                    )
                    self.logger.info(
                        "[CONTEXT] Product detail without context, asking for clarification"
                    )

            return analysis

        except Exception as e:
            self.logger.error(f"Context-aware intent detection failed: {e}")
            return analysis

    def _enhanced_keyword_search(
        self, search_terms: List[str], entities: Dict[str, Any], intent: str = None
    ) -> List[Dict[str, Any]]:
        """Enhanced keyword search using multiple search terms"""
        if not self.enhanced_retriever:
            self.logger.warning("No enhanced retriever available")
            return []

        try:
            self.logger.info(
                f"[SEARCH] Enhanced keyword search with terms: {search_terms}"
            )
            self.logger.info(f"[SEARCH] Entities: {entities}")
            self.logger.info(f"[SEARCH] Intent: {intent}")

            # For product_detail and warranty_query intents, extract clean product name using GPT
            if intent in ["product_detail", "warranty_query"]:
                # Prefer LLM-based extraction for precision
                conv_summary = ""
                try:
                    # We don't have session_id or query here; rely on search_terms
                    conv_summary = ""
                except Exception:
                    pass
                llm_source = " ".join(search_terms) if search_terms else ""
                llm_name = self._llm_extract_product_name(llm_source, conv_summary)
                clean_query = llm_name or self._extract_product_name_from_query(
                    search_terms
                )
                self.logger.info(
                    f"[SEARCH] Extracted clean product name: '{clean_query}' for {intent} intent"
                )
            else:
                clean_query = " ".join(search_terms)

            # Use enhanced retriever with clean query and actual intent
            retrieval_result = self.enhanced_retriever.retrieve_for_openai(
                query=clean_query,  # Use clean product name for product_detail, search terms for others
                intent=intent
                or "product_search",  # Use actual intent or fallback to product_search
                entities=entities,
                conversation_history="",
            )

            self.logger.info(
                f"[SEARCH] Retrieval result: {len(retrieval_result.blog_content)} blogs, {len(retrieval_result.product_suggestions)} products"
            )

            # Extract products and blogs from the retrieval result
            all_content = []

            # Add products
            if (
                hasattr(retrieval_result, "product_suggestions")
                and retrieval_result.product_suggestions
            ):
                self.logger.info(
                    f"[SEARCH] Adding {len(retrieval_result.product_suggestions)} products"
                )
                for product in retrieval_result.product_suggestions:
                    if hasattr(product, "__dict__"):
                        # Convert ProductMatch object to dict
                        product_dict = {
                            "content_type": "product",
                            "title": getattr(product, "title", "Unknown Product"),
                            "price": getattr(product, "price", "Price not available"),
                            "category": getattr(product, "category", ""),
                            "description": getattr(product, "description", ""),
                            "relevance_score": getattr(product, "relevance_score", 0.0),
                            "why_relevant": getattr(product, "why_relevant", ""),
                            "metadata": {
                                "product_id": getattr(product, "product_id", ""),
                                "brand": getattr(product, "brand", ""),
                                "material": getattr(product, "material", ""),
                                "color": getattr(product, "color", ""),
                                "style": getattr(product, "style", ""),
                                "room_type": getattr(product, "room_type", ""),
                            },
                        }
                        all_content.append(product_dict)
                    else:
                        # Product is already a dict - ensure content_type is set
                        try:
                            if isinstance(product, dict):
                                product.setdefault("content_type", "product")
                            all_content.append(product)
                        except Exception:
                            all_content.append(product)

            # Add blogs
            if (
                hasattr(retrieval_result, "blog_content")
                and retrieval_result.blog_content
            ):
                self.logger.info(
                    f"[SEARCH] Adding {len(retrieval_result.blog_content)} blogs"
                )
                for blog in retrieval_result.blog_content:
                    if isinstance(blog, dict):
                        blog["content_type"] = "blog"
                        all_content.append(blog)
                    else:
                        # Convert blog object to dict if needed
                        all_content.append(
                            {"content_type": "blog", "content": str(blog)}
                        )

            self.logger.info(
                f"[SEARCH] Total content returned: {len(all_content)} items"
            )
            return all_content

        except Exception as e:
            self.logger.error(f"Enhanced keyword search failed: {e}")
            import traceback

            self.logger.error(f"Traceback: {traceback.format_exc()}")
            return []

    # Removed _generate_final_response method - no longer needed with single-pass approach

    # Removed unused response generation methods - no longer needed with single-pass approach

    def process_query(
        self,
        query: str,
        conversation_history: str = "",
        rag_content: str = "",
        products: Optional[List] = None,
        session_id: str = "default",
    ) -> Dict[str, Any]:
        """
        Main method to process a complete user query.
        If config.use_planning is True, route via planning loop.
        """
        if getattr(self, "_use_planning", False):
            return self.process_query_with_planning(
                query=query,
                conversation_history=conversation_history,
                session_id=session_id,
            )
        start_time = time.time()
        retrieval_start_time = time.time()

        try:
            self.performance_stats["total_queries"] += 1

            # OPTIMIZATION: Clean up expired cache entries periodically
            if self.performance_stats["total_queries"] % 10 == 0:  # Every 10 queries
                self._cleanup_cache()

            # Step 1: Combined intent + entity + search terms analysis
            analysis = self._combined_analysis(query, conversation_history, session_id)

            intent = analysis["intent"]
            entities = analysis["entities"]
            confidence = analysis["confidence"]
            search_terms = analysis.get("search_terms", [query])
            decision = analysis.get("decision", {})
            needs_clarification = analysis.get("needs_clarification", False)
            clarify_question = analysis.get("clarify_question", "")

            # Step 2: Propagate entities from previous context
            context_manager = self._get_session_context(session_id)
            entities = context_manager.propagate_entities(entities)

            # NEW: Phase 2 - Smart Product Selection Detection
            # Gate product selection to true follow-ups WITH explicit selection patterns,
            # and only when the current intent is product-related
            product_selection = None
            is_follow_up = context_manager.is_follow_up_query(query)
            selection_candidate = context_manager.detect_product_selection_pattern(
                query
            )
            self.logger.info(
                f"[SELECTION_GUARD] follow_up={is_follow_up}, candidate={'yes' if selection_candidate else 'no'}, intent={intent}"
            )
            if (
                is_follow_up
                and selection_candidate
                and intent in ["product_detail", "product_search"]
            ):
                product_selection = context_manager.handle_product_selection(query)

            if product_selection:
                # Override intent to product_detail when product is selected
                intent = "product_detail"
                entities["product_type"] = entities.get("product_type", "") or ""
                search_terms = [product_selection.get("title", query)]

                self.logger.info(
                    f"[SMART_SELECTION] Detected product selection: {product_selection.get('title', 'Unknown')}"
                )

                # Skip retrieval since we have the selected product
                retrieved_content = [product_selection]

                # Update conversation flow
                context_manager.update_conversation_flow(intent, query)

                # Generate response using the selected product
                response_generation_start_time = time.time()
                response = self._generate_response(
                    query, intent, entities, retrieved_content, session_id
                )
                response_generation_time = time.time() - response_generation_start_time

                # Build final response
                final_response = self._build_final_response(
                    query, intent, entities, retrieved_content, response, session_id
                )

                # Log and return
                total_time = time.time() - start_time
                self.logger.info(
                    f"Product selection query processed successfully in {total_time:.3f}s"
                )
                return final_response

            # Clear stale selections when starting a new top-level query
            if (
                intent in ["design_advice", "blog_query", "product_search"]
                and not is_follow_up
            ):
                if (
                    context_manager.selected_product
                    or context_manager.last_displayed_products
                ):
                    context_manager.clear_selected_product()
                    context_manager.clear_displayed_products()
                    self.logger.info(
                        "[CONTEXT] Cleared stale selection for new top-level query"
                    )

            # NEW: Phase 3 - Conversation Flow Management
            # Update conversation flow based on intent and context
            current_flow = context_manager.update_conversation_flow(intent, query)
            self.logger.info(f"[FLOW_MANAGEMENT] Current flow: {current_flow}")

            # Inject dynamic context biasing for deictic queries ("this product", "it", etc.)
            try:
                last_product = context_manager.get_last_discussed_product()
                lower_q = (query or "").lower()
                is_deictic = any(
                    phrase in lower_q
                    for phrase in [
                        "this product",
                        "this rug",
                        "this one",
                        "it have",
                        "does it",
                        "about it",
                        "that product",
                        "that rug",
                    ]
                )
                if last_product and is_deictic:
                    title = last_product.get("title")
                    if title and title not in search_terms:
                        search_terms = [title] + search_terms
                        self.logger.info(
                            f"[CONTEXT_BIAS] Prepending last discussed product '{title}' to search_terms for deictic query"
                        )
                # Also bias product-related intents with last product if no explicit name is present
                product_intents = {"product_detail", "product_search", "warranty_query"}
                if intent in product_intents and last_product:
                    title = last_product.get("title")
                    # Heuristic: if none of the search terms look like a proper product title, prepend
                    has_explicit_name = any(
                        len((t or "").split()) >= 2 for t in search_terms
                    )
                    if title and not has_explicit_name and title not in search_terms:
                        search_terms = [title] + search_terms
                        self.logger.info(
                            f"[CONTEXT_BIAS] Prepending last discussed product '{title}' for intent '{intent}'"
                        )
            except Exception as _:
                pass

            # Step 3: Enhanced keyword search using search terms (skip for greetings and invalid queries)
            retrieved_content = []
            if intent not in ["greeting", "invalid"]:
                # NEW: Phase 3 - Use flow-aware context for better LLM understanding
                flow_context = context_manager.get_flow_aware_context(query, 400)
                conversation_state = context_manager.get_conversation_state()

                self.logger.info(
                    f"[FLOW_CONTEXT] Flow: {conversation_state['flow']}, Selected: {conversation_state['selected_product']}"
                )

                # Pass analyzed search_terms to avoid character-joined queries
                retrieved_content = self._enhanced_keyword_search(
                    search_terms, entities, intent
                )
                self.logger.info(
                    f"[RETRIEVAL] Retrieved {len(retrieved_content)} items for intent: {intent}"
                )

                # NEW: Phase 3 - Handle conversation flow transitions after retrieval
                intent, retrieved_content = self._handle_conversation_flow_transition(
                    intent, query, context_manager, retrieved_content
                )

                # NEW: Intent-smart retrieval planning (LLM only when needed)
                ql = (query or "").lower()
                mixed_cues = any(
                    w in ql for w in ["tips", "ideas", "how to", "style"]
                ) and any(
                    w in ql
                    for w in ["show", "recommend", "suggest", "buy", "options", "price"]
                )
                need_planner = mixed_cues or (
                    confidence is not None and confidence < 0.8
                )

                conversation_summary = (
                    context_manager.get_conversation_summary_for_llm()
                )
                plan = {
                    "primary_source": (
                        "blogs"
                        if intent in ["design_advice", "blog_query"]
                        else "products"
                    ),
                    "allow_secondary": False,
                    "mixed_request": False,
                    "caps": {"products": 5, "blogs": 3},
                    "reason": "default",
                    "confidence": confidence,
                }
                if need_planner:
                    plan = self._plan_retrieval(
                        intent, confidence, entities, conversation_summary, query
                    )

                self.logger.info(f"[RETRIEVAL_PLAN] intent={intent}, plan={plan}")

                # Post-filter retrieved content according to plan
                if plan["primary_source"] == "blogs" and not plan["allow_secondary"]:
                    before = len(retrieved_content)
                    retrieved_content = [
                        it
                        for it in retrieved_content
                        if isinstance(it, dict) and it.get("content_type") == "blog"
                    ]
                    self.logger.info(
                        f"[RETRIEVAL_PLAN] Filtered non-blogs for knowledge intent: {before}→{len(retrieved_content)}"
                    )
                elif (
                    plan["primary_source"] == "products" and not plan["allow_secondary"]
                ):
                    before = len(retrieved_content)
                    retrieved_content = [
                        it
                        for it in retrieved_content
                        if isinstance(it, dict) and it.get("content_type") == "product"
                    ]
                    self.logger.info(
                        f"[RETRIEVAL_PLAN] Filtered non-products for product intent: {before}→{len(retrieved_content)}"
                    )
                else:
                    products_cap = int(plan.get("caps", {}).get("products", 5))
                    blogs_cap = int(plan.get("caps", {}).get("blogs", 3))
                    products_list = [
                        it
                        for it in retrieved_content
                        if isinstance(it, dict) and it.get("content_type") == "product"
                    ][:products_cap]
                    blogs_list = [
                        it
                        for it in retrieved_content
                        if isinstance(it, dict) and it.get("content_type") == "blog"
                    ][:blogs_cap]
                    retrieved_content = products_list + blogs_list
                    self.logger.info(
                        f"[RETRIEVAL_PLAN] Mixed: capped products={len(products_list)} blogs={len(blogs_list)}"
                    )
            else:
                if intent == "greeting":
                    self.logger.info(
                        f"[RETRIEVAL] Skipping retrieval for greeting intent"
                    )
                else:  # invalid intent
                    self.logger.info(
                        f"[RETRIEVAL] Skipping retrieval for invalid intent: '{query}'"
                    )

            # Step 4a: If we previously asked for selection and the user replied with option X, resolve it
            context_manager = self._get_session_context(session_id)
            selected_product = self._handle_option_resolution(query, session_id)
            if selected_product:
                # Force product_detail flow with resolved selection
                intent = "product_detail"
                entities["product_type"] = entities.get("product_type", "") or ""

                # Use the resolved product directly - no need for retrieval
                retrieved_content = [selected_product]
                self.logger.info(
                    f"[RESOLVE_OPTION] Resolved '{query}' to product '{selected_product.get('title', 'Unknown')}' with ID-based resolution"
                )

                # Skip retrieval since we already have the product
                retrieval_time = time.time() - retrieval_start_time
                self.performance_stats["retrieval_time"] += retrieval_time

                # Step 5: Generate response using the resolved product
                response_generation_start_time = time.time()
                response = self._generate_response(
                    query, intent, entities, retrieved_content, session_id
                )
                response_generation_time = time.time() - response_generation_start_time
                self.performance_stats[
                    "response_generation_time"
                ] += response_generation_time

                # Step 6: Build final response
                final_response = self._build_final_response(
                    query, intent, entities, retrieved_content, response, session_id
                )

                # Step 7: Log and return
                total_time = time.time() - start_time
                self.logger.info(f"Query processed successfully in {total_time:.3f}s")

                return final_response

            # Prepare retrieval payloads for frontend mapping
            retrieval_products = []
            retrieval_blogs = []

            # Extract products and blogs from retrieved content (strict typing)
            for item in retrieved_content:
                if isinstance(item, dict):
                    if item.get("content_type") == "product":
                        # Validate product before accepting
                        if self._is_valid_product_item(item):
                            retrieval_products.append(item)
                        else:
                            try:
                                self.logger.info(
                                    f"[PRODUCT_VALIDATION] dropped_as_non_product: title={item.get('title','')}, meta={item.get('metadata',{})}"
                                )
                            except Exception:
                                pass
                    else:
                        retrieval_blogs.append(item)

            # Step 4: Generate comprehensive response based on intent and content
            # Skip response generation for invalid queries since we already have the response
            if intent == "invalid":
                response = analysis.get(
                    "response", "I'm sorry, but I can't help with that query."
                )
            elif intent in ["design_advice", "blog_query"] and retrieval_blogs:
                # For design advice and blog queries, extract actual knowledge and provide meaningful content
                if intent == "design_advice":
                    response = self._generate_design_advice_response(
                        query, retrieval_blogs, entities
                    )
                else:  # blog_query
                    response = self._extract_knowledge_from_blogs(
                        retrieval_blogs, query, intent, entities
                    )

                self.logger.info(
                    f"[RESPONSE_GENERATION] Generated comprehensive {intent} response with actual content"
                )
            else:
                # Use response from single analysis call for other intents
                response = analysis.get(
                    "response",
                    f"I understand you're asking about {query}. Let me help you with that.",
                )

            # Calculate performance metrics
            processing_time = time.time() - start_time
            retrieval_time = time.time() - retrieval_start_time
            self._update_performance_stats(processing_time, True)

            # Log interaction
            self._log_interaction(
                query,
                conversation_history,
                analysis,
                rag_content,
                products or [],
                processing_time,
                retrieval_time,
                response,
            )

            # Add to session-specific conversation history
            context_manager.add_turn(
                user_query=query,
                intent=intent,
                entities=entities,
                response=response,
                evidence_used=[],
                products_suggested=[],
            )

            # NEW: Phase 1 - Track displayed products only for product intents
            if intent in ["product_search", "product_detail"]:
                if retrieval_products and len(retrieval_products) > 0:
                    context_manager.set_displayed_products(retrieval_products)
                    self.logger.info(
                        f"[CONTEXT] Tracked {len(retrieval_products)} displayed products"
                    )
            else:
                # For design_advice/blog_query, ensure we don't carry product options forward
                if context_manager.last_displayed_products:
                    context_manager.clear_displayed_products()
                    self.logger.info(
                        "[CONTEXT] Cleared displayed products for knowledge-focused intent"
                    )

            # NEW: Phase 2 - Enhanced product detail handling with context awareness
            if intent == "product_detail":
                # Check if we have a selected product from context
                if context_manager.selected_product:
                    # User is asking about a previously selected product
                    self.logger.info(
                        f"[PRODUCT_DETAIL] Using selected product: {context_manager.selected_product.get('title', 'Unknown')}"
                    )
                    # Force single product result
                    if len(retrieval_products) > 1:
                        # Filter to exact match with selected product
                        exact_matches = [
                            p
                            for p in retrieval_products
                            if p.get("title", "").lower()
                            == context_manager.selected_product.get("title", "").lower()
                        ]
                        if exact_matches:
                            retrieval_products = exact_matches[:1]
                            self.logger.info(
                                f"[PRODUCT_DETAIL] Filtered to exact match: {retrieval_products[0].get('title', 'Unknown')}"
                            )

            # If product_detail returned multiple product candidates, force clarification
            # BUT only for product-related intents, not for design advice or blog queries
            if intent == "product_detail" and len(retrieval_products) != 1:
                needs_clarification = True
                self.logger.info(
                    f"[PRODUCT_DETAIL] Multiple products ({len(retrieval_products)}) - needs clarification"
                )
            elif intent in ["design_advice", "blog_query"] and len(retrieval_blogs) > 0:
                # For design advice and blog queries, we have content - no clarification needed
                needs_clarification = False
                self.logger.info(
                    f"[DESIGN_ADVICE] Found {len(retrieval_blogs)} blogs - no clarification needed"
                )
            elif intent in ["design_advice", "blog_query"]:
                # For design advice and blog queries, never need clarification - we can provide advice
                needs_clarification = False
                self.logger.info(
                    f"[DESIGN_ADVICE] Intent is {intent} - no clarification needed, can provide advice"
                )

            # If ambiguous product_detail, save options for deterministic selection
            if intent == "product_detail" and len(retrieval_products) > 1:
                options_to_save = []
                for p in retrieval_products[:5]:
                    pid = p.get("metadata", {}).get("product_id", "")
                    options_to_save.append({"id": pid, "title": p.get("title", "")})
                context_manager.save_product_options(options_to_save)
                self.logger.info(
                    f"[PRODUCT_DETAIL] Saved {len(options_to_save)} options for selection"
                )

            # Override AI's clarification decision for product_search when we have products
            if (
                intent == "product_search"
                and retrieval_products
                and len(retrieval_products) > 0
            ):
                needs_clarification = False
                self.logger.info(
                    f"[OVERRIDE] Forcing needs_clarification=False for product_search with {len(retrieval_products)} products"
                )
                # Also clear any clarify_question since we're proceeding with products
                clarify_question = ""
                self.logger.info(
                    f"[OVERRIDE] Cleared clarify_question for product_search"
                )

            # NEW: Phase 1 - Override clarification for product_detail with selected product
            if intent == "product_detail" and context_manager.selected_product:
                needs_clarification = False
                clarify_question = ""
                self.logger.info(
                    f"[CONTEXT] Overriding clarification for product_detail with selected product: {context_manager.selected_product.get('title', 'Unknown')}"
                )

            # Determine response type based on content and intent
            self.logger.info(
                f"[RESPONSE_DETERMINATION] Before calling _determine_response_type:"
            )
            self.logger.info(f"[RESPONSE_DETERMINATION] intent: {intent}")
            self.logger.info(
                f"[RESPONSE_DETERMINATION] products count: {len(retrieval_products)}"
            )
            self.logger.info(
                f"[RESPONSE_DETERMINATION] blogs count: {len(retrieval_blogs)}"
            )
            self.logger.info(
                f"[RESPONSE_DETERMINATION] needs_clarification: {needs_clarification}"
            )

            response_type = self._determine_response_type(
                intent, retrieval_products, retrieval_blogs, needs_clarification, query
            )

            self.logger.info(
                f"[RESPONSE_DETERMINATION] Final response_type: {response_type}"
            )

            # Build content blocks for frontend
            content_blocks = []
            # Skip content block building for invalid queries
            if intent != "invalid":
                if retrieval_products:
                    content_blocks.append(
                        {"type": "products", "content": retrieval_products}
                    )
                if retrieval_blogs:
                    # For design advice and blog queries, include both the extracted knowledge and the source blogs
                    if intent in ["design_advice", "blog_query"]:
                        # Create clean, concise blog references instead of verbose metadata
                        clean_blog_references = self._create_clean_blog_references(
                            retrieval_blogs[:3]
                        )

                        # Include the synthesized knowledge as the main content
                        knowledge_content = {
                            "type": "knowledge",
                            "title": f"Design Advice for: {query}",
                            "content": response,
                            "source_blogs": clean_blog_references,  # Use clean references
                        }
                        content_blocks.append(knowledge_content)
                    else:
                        # For other intents, include blogs as clean references
                        clean_blogs = self._create_clean_blog_references(
                            retrieval_blogs
                        )
                        content_blocks.append({"type": "blogs", "content": clean_blogs})

            result = {
                "intent": intent,
                "entities": entities,
                "confidence": confidence,
                "response": response,
                "processing_time": processing_time,
                "retrieval_time": retrieval_time,
                "needs_clarification": needs_clarification,
                "clarify_question": clarify_question,
                "decision": decision,
                "validation_errors": analysis.get("validation_errors", []),
                "confidence_score": analysis.get("confidence_score", confidence),
                "was_summarized": analysis.get("was_summarized", False),
                "retrieval_metadata": {"search_terms_used": search_terms},
                "retrieval_products": retrieval_products,
                "retrieval_blogs": retrieval_blogs,
                "response_type": response_type,  # Add response_type for frontend
                "content_blocks": content_blocks,  # Add content_blocks for frontend
                "status": "success",
            }

            self.logger.info(f"Query processed successfully in {processing_time:.3f}s")
            return result

        except Exception as e:
            processing_time = time.time() - start_time
            self._update_performance_stats(processing_time, False)

            self.logger.error(f"Query processing failed: {e}")
            return {
                "intent": "error",
                "entities": {},
                "confidence": 0.0,
                "response": "I apologize, but I'm experiencing technical difficulties. Please try again.",
                "processing_time": processing_time,
                "retrieval_time": 0.0,
                "needs_clarification": False,
                "clarify_question": "",
                "decision": {
                    "primary_source": "blogs",
                    "product_suggestion_allowed": False,
                    "reason": "error",
                },
                "validation_errors": [str(e)],
                "confidence_score": 0.0,
                "was_summarized": False,
                "retrieval_metadata": {},
                "response_type": "error",  # Add response_type for frontend
                "status": "error",
            }

    def _determine_response_type(
        self,
        intent: str,
        products: List[Dict],
        blogs: List[Dict],
        needs_clarification: bool,
        query: str,
    ) -> str:
        """
        Determine the response type for frontend rendering
        """
        self.logger.info(
            f"[RESPONSE_TYPE] Determining response type for intent: '{intent}', products: {len(products)}, blogs: {len(blogs)}"
        )

        # Priority 1: Fixed intents
        if intent == "greeting":
            self.logger.info(
                f"[RESPONSE_TYPE] Returning 'greeting' for greeting intent"
            )
            return "greeting"

        if needs_clarification:
            # Special case: if we have products and intent is product_search, don't return clarification
            if intent == "product_search" and products and len(products) > 0:
                self.logger.info(
                    f"[RESPONSE_TYPE] Overriding clarification for product_search with products, returning 'product_suggestion'"
                )
                return "product_suggestion"

            self.logger.info(
                f"[RESPONSE_TYPE] Returning 'clarification' for clarification needed"
            )
            return "clarification"

        # NEW: Phase 2 - Enhanced product detail handling
        if intent == "product_detail":
            if len(products) == 1:
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'product_detail' for product_detail intent with single product"
                )
                return "product_detail"
            elif len(products) > 1:
                # Multiple products - user needs to select
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'product_suggestion' for product_detail intent with multiple products (selection needed)"
                )
                return "product_suggestion"
            else:
                # No products found
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'product_detail' for product_detail intent (no products found)"
                )
                return "product_detail"

        # Priority 2: Product-related responses
        if intent == "product_search":
            if products and len(products) > 0:
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'product_suggestion' for product_search with products"
                )
                return "product_suggestion"
            elif blogs and len(blogs) > 0:
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'knowledge_blog' for product_search with blogs only"
                )
                return "knowledge_blog"
            else:
                # Even without products, if intent is product_search, return product_suggestion
                # Frontend can show "no products found" message
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'product_suggestion' for product_search (no content)"
                )
                return "product_suggestion"

        # Priority 3: Help and clarify queries (handle these before knowledge/advice)
        if intent in ["help", "clarify"]:
            self.logger.info(
                f"[RESPONSE_TYPE] Returning 'help_clarify' for {intent} intent"
            )
            return "help_clarify"

        # Priority 4: Knowledge and advice responses
        if intent in ["design_advice", "blog_query"]:
            if blogs and len(blogs) > 0:
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'knowledge_blog' for {intent} with blogs"
                )
                return "knowledge_blog"
            else:
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'text' for {intent} (no blog content)"
                )
                return "text"  # Fallback to text if no blog content

        # Priority 5: Category listing
        if intent == "category_list":
            self.logger.info(
                f"[RESPONSE_TYPE] Returning 'category_list' for category_list intent"
            )
            return "category_list"

        # Priority 6: Budget and warranty queries
        if intent == "budget_query":
            self.logger.info(
                f"[RESPONSE_TYPE] Returning 'budget_constraint' for budget_query intent"
            )
            return "budget_constraint"

        if intent == "warranty_query":
            self.logger.info(
                f"[RESPONSE_TYPE] Returning 'warranty_info' for warranty_query intent"
            )
            return "warranty_info"

        # Priority 7: Competitor redirect and invalid queries
        if intent == "competitor_redirect":
            self.logger.info(
                f"[RESPONSE_TYPE] Returning 'competitor_redirect' for competitor_redirect intent"
            )
            return "competitor_redirect"

        if intent == "invalid":
            self.logger.info(
                f"[RESPONSE_TYPE] Returning 'invalid_query' for invalid intent"
            )
            return "invalid_query"

        # Priority 8: Mixed content responses
        if products and blogs and len(products) > 0 and len(blogs) > 0:
            # Check if user wants both
            query_lower = query.lower()
            tips_indicators = [
                "tips",
                "advice",
                "ideas",
                "suggestions",
                "guide",
                "how to",
                "design",
                "help",
            ]
            product_indicators = [
                "show",
                "recommend",
                "suggest",
                "buy",
                "purchase",
                "options",
                "price",
            ]

            wants_tips = any(tip in query_lower for tip in tips_indicators)
            wants_products = any(prod in query_lower for prod in product_indicators)

            if wants_tips and wants_products:
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'mixed' for mixed content request"
                )
                return "mixed"
            elif wants_products:
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'product_suggestion' for product-focused mixed request"
                )
                return "product_suggestion"
            else:
                self.logger.info(
                    f"[RESPONSE_TYPE] Returning 'knowledge_blog' for tips-focused mixed request"
                )
                return "knowledge_blog"

        # Priority 9: Content-based decisions
        if products and len(products) > 0:
            self.logger.info(
                f"[RESPONSE_TYPE] Returning 'product_suggestion' based on available products"
            )
            return "product_suggestion"

        if blogs and len(blogs) > 0:
            self.logger.info(
                f"[RESPONSE_TYPE] Returning 'knowledge_blog' based on available blogs"
            )
            return "knowledge_blog"

        # Priority 9: Special cases (fallback)
        # Note: competitor_redirect and invalid are handled in Priority 6 above

        # Fallback
        self.logger.info(
            f"[RESPONSE_TYPE] Fallback: returning 'text' for intent '{intent}'"
        )
        return "text"

    def _log_interaction(
        self,
        query: str,
        conversation_history: str,
        analysis: Dict,
        rag_content: str,
        products: List,
        processing_time: float,
        retrieval_time: float,
        response: str,
    ) -> None:
        """Log interaction for fine-tuning dataset"""
        try:
            # Create validation result for logging
            from .response_validator import ValidationResult

            validation_result = ValidationResult(
                is_valid=True,
                cleaned_data=analysis,
                validation_errors=analysis.get("validation_errors", []),
                confidence_score=analysis.get(
                    "confidence_score", analysis.get("confidence", 0.0)
                ),
                needs_fallback=False,
            )

            # Estimate token count (rough approximation)
            token_count = len(query.split()) + len(response.split())

            self.interaction_logger.log_interaction(
                user_query=query,
                conversation_history=conversation_history,
                analysis_result=validation_result,
                evidence_used=[rag_content] if rag_content else [],
                products_suggested=products,
                response_generated=response,
                processing_time=processing_time,
                retrieval_time=retrieval_time,
                token_count=token_count,
                model_used="gpt-4o-mini",
            )
        except Exception as e:
            self.logger.warning(f"Failed to log interaction: {e}")

    def _update_performance_stats(self, processing_time: float, success: bool):
        """Update performance statistics"""
        if success:
            self.performance_stats["successful_queries"] += 1
        else:
            self.performance_stats["failed_queries"] += 1

        # Update average response time
        total_queries = self.performance_stats["total_queries"]
        current_avg = self.performance_stats["avg_response_time"]
        self.performance_stats["avg_response_time"] = (
            current_avg * (total_queries - 1) + processing_time
        ) / total_queries

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get current performance statistics"""
        return self.performance_stats.copy()

    def health_check(self) -> Dict[str, Any]:
        """Perform health check on the service"""
        try:
            # Test basic inference
            test_query = "Hello, I need help with home decoration"
            start_time = time.time()
            result = self.process_query(test_query)
            response_time = time.time() - start_time

            return {
                "status": "healthy",
                "openai_client": self.openai_client is not None,
                "test_response_time": response_time,
                "within_target": response_time <= 5.0,  # 5 second target
                "performance_stats": self.get_performance_stats(),
                "context_manager": {
                    "active_sessions": len(self.session_contexts),
                    "total_turns": sum(
                        len(ctx.conversation_history)
                        for ctx in self.session_contexts.values()
                    ),
                    "session_list": list(self.session_contexts.keys()),
                },
            }

        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "openai_client": self.openai_client is not None,
            }

    def set_enhanced_retriever(self, enhanced_retriever: EnhancedRetriever) -> None:
        """Set the enhanced retriever for RAG integration"""
        self.enhanced_retriever = enhanced_retriever
        self.logger.info("Enhanced retriever integrated successfully")

    def get_enhanced_retriever(self) -> Optional[EnhancedRetriever]:
        """Get the current enhanced retriever"""
        return self.enhanced_retriever

    def _generate_response(
        self,
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved_content: List[Dict[str, Any]],
        session_id: str,
    ) -> str:
        """Generate response using OpenAI"""
        try:
            # Fast-path for budget queries: if we have products, list them succinctly
            if intent == "budget_query" and retrieved_content:
                products = [
                    item
                    for item in retrieved_content
                    if isinstance(item, dict) and item.get("content_type") == "product"
                ]
                if products:
                    lines = ["Here are options within your budget:"]
                    for p in products[:8]:
                        title = p.get("title", "Unknown Product")
                        price_raw = p.get("price")
                        try:
                            price_val = (
                                int(float(price_raw))
                                if price_raw not in (None, "nan")
                                else None
                            )
                        except Exception:
                            price_val = None
                        price_str = f"₹{price_val:,}" if price_val else "Price N/A"
                        brand = p.get("metadata", {}).get("brand", "")
                        brand_str = (
                            f" | Brand: {brand}" if brand and brand != "nan" else ""
                        )
                        lines.append(f"- {title} | {price_str}{brand_str}")
                    lines.append("Want a specific style or size? I can refine further.")
                    return "\n".join(lines)

            # Get conversation context
            context_manager = self._get_session_context(session_id)
            conversation_history = context_manager.get_conversation_summary_for_llm()

            # Prepare prompt with enhanced context
            # NEW: Phase 3 - Include conversation flow context in prompt
            conversation_summary = context_manager.get_conversation_summary_for_llm()
            enhanced_context = conversation_history
            if conversation_summary:
                enhanced_context += (
                    f"{chr(10)}{chr(10)}Conversation Context: {conversation_summary}"
                )

            prompt = self.prompts.get_response_generation_prompt(
                intent=intent,
                entities=entities,
                retrieved_content=retrieved_content,
                original_query=query,
            )

            # Call OpenAI
            response = self.openai_client.chat.completions.create(
                model=self.config.get("model", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500,
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            self.logger.error(f"Error generating response: {e}")
            return "I apologize, but I encountered an error while generating a response. Please try again."

    def _build_final_response(
        self,
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved_content: List[Dict[str, Any]],
        response: str,
        session_id: str,
    ) -> Dict[str, Any]:
        """Build the final response structure"""
        try:
            # Extract products and blogs from retrieved content
            retrieval_products = []
            retrieval_blogs = []

            for item in retrieved_content:
                if isinstance(item, dict):
                    if item.get("content_type") == "product":
                        retrieval_products.append(item)
                    else:
                        retrieval_blogs.append(item)

            # Determine response type - only force clarification for product_detail with multiple products
            needs_clarification = (
                len(retrieval_products) > 1 if intent == "product_detail" else False
            )
            response_type = self._determine_response_type(
                intent, retrieval_products, retrieval_blogs, needs_clarification, query
            )

            # Build response structure
            result = {
                "response_type": response_type,
                "query": query,
                "message": response,
                "response": response,
                "session_id": session_id,
                "conversation_context": {
                    "decision": {"reason": "option_resolution"},
                    "retrieval_metadata": {"search_terms_used": []},
                    "entities_used": entities,
                },
                "content_blocks": [],  # Initialize content_blocks
            }

            # Add content blocks if products exist
            if retrieval_products:
                result["content_blocks"].append(
                    {"type": "products", "content": retrieval_products}
                )

            # Add blog content blocks for knowledge intents
            if retrieval_blogs:
                result["content_blocks"].append(
                    {"type": "blogs", "content": retrieval_blogs}
                )

            return result

        except Exception as e:
            self.logger.error(f"Error building final response: {e}")
            return {
                "response_type": "error",
                "query": query,
                "message": f"Error building response: {str(e)}",
                "session_id": session_id,
            }
