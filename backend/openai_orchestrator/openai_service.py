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
from smart_agent.llm_router import LLMToolRouter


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

        # Initialize LLM router
        self._use_llm_router = self.config.get("use_llm_router", False)
        if self._use_llm_router:
            self._llm_router = LLMToolRouter(
                self.openai_client,
                {
                    "blog_evidence_threshold": self.config.get(
                        "blog_evidence_threshold", 0.6
                    ),
                    "product_match_threshold": self.config.get(
                        "product_match_threshold", 0.55
                    ),
                },
            )

    def process_query_with_llm_router(
        self,
        query: str,
        conversation_history: str = "",
        session_id: str = "default",
        user_preferences: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Process query using LLM Tool Router with function calling.

        Args:
            query: User query string
            conversation_history: Previous conversation context
            session_id: Session identifier
            user_preferences: User preferences and constraints

        Returns:
            Response dictionary with structured output
        """
        if not self._use_llm_router:
            raise ValueError(
                "LLM Router not enabled. Set use_llm_router=True in config"
            )

        start_time = time.time()

        try:
            # Get or create session context
            if session_id not in self.session_contexts:
                self.session_contexts[session_id] = ContextManager()

            context_manager = self.session_contexts[session_id]

            # Build context for LLM router
            context = {
                "conversation_history": context_manager.get_conversation_history(),
                "user_preferences": user_preferences or {},
                "extracted_entities": context_manager.extract_entities(query),
                "session_id": session_id,
            }

            # Route and execute using LLM
            response = self._llm_router.route_and_execute(query, context)

            # Update context
            context_manager.add_interaction(query, response)

            # Log interaction
            try:
                from smart_agent.planning.types import ValidationResult

                analysis_result = ValidationResult(
                    is_valid=True,
                    feedback=[],
                    metrics={
                        "router": "llm_function_calling",
                        "processing_time": time.time() - start_time,
                        "tool_calls": response.get("telemetry", {}).get(
                            "tool_calls", []
                        ),
                        "guardrail_passed": response.get("telemetry", {}).get(
                            "guardrail_passed", False
                        ),
                    },
                )

                self.interaction_logger.log_interaction(
                    user_query=query,
                    conversation_history="",
                    analysis_result=analysis_result,
                    evidence_used=[],
                    products_suggested=[],
                    response_generated=response.get("why", ""),
                    processing_time=time.time() - start_time,
                    retrieval_time=0.0,
                    token_count=0,
                    model_used="gpt-4o-mini",
                )
            except Exception as e:
                self.logger.warning(f"Failed to log interaction: {e}")

            return response

        except Exception as e:
            self.logger.error(f"Error in LLM router processing: {e}")
            return {
                "plan": ["Please try rephrasing your question"],
                "why": f"I encountered an error: {str(e)}",
                "products": [],
                "sources": [],
                "telemetry": {
                    "evidence_score": 0.0,
                    "router": "llm_function_calling",
                    "error": True,
                },
            }

    def process_query_with_planning(
        self,
        query: str,
        conversation_history: str = "",
        session_id: str = "default",
        user_preferences: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Process query using the planning loop (Planner → Executor → Critic).

        Args:
            query: User query string
            conversation_history: Previous conversation context
            session_id: Session identifier
            user_preferences: User preferences and constraints

        Returns:
            Response dictionary with structured output
        """
        if not self._use_planning:
            raise ValueError("Planning not enabled. Set use_planning=True in config")

        start_time = time.time()

        try:
            # Get or create session context
            if session_id not in self.session_contexts:
                self.session_contexts[session_id] = ContextManager()

            context_manager = self.session_contexts[session_id]

            # Build retrieval tool
            retrieval_tool = build_retrieval_tool(self.enhanced_retriever)

            # Initialize executor with tools
            executor = SmartExecutor(
                toolset={
                    "analyze": self._analyze_query,
                    "retrieve": retrieval_tool,
                    "respond": self._generate_response,
                    "validate": self._validate_response,
                },
                logger=self.logger,
            )

            # Create execution plan
            plan = self._planner.create_plan(
                query, context_manager.get_conversation_history()
            )

            # Execute plan
            result = executor.execute(
                plan, query, context_manager.get_conversation_history()
            )

            # Update context
            context_manager.add_interaction(
                query, result.artifacts.get("final_response", {})
            )

            # Log interaction
            try:
                self.interaction_logger.log_interaction(
                    user_query=query,
                    conversation_history=conversation_history,
                    analysis_result=result.artifacts.get("validation_result"),
                    evidence_used=result.artifacts.get("retrieved_content", []),
                    products_suggested=[],
                    response_generated=result.artifacts.get("response_text", ""),
                    processing_time=time.time() - start_time,
                    retrieval_time=0.0,
                    token_count=0,
                    model_used="gpt-4o-mini",
                )
            except Exception as e:
                self.logger.warning(f"Failed to log interaction: {e}")

            return result.artifacts.get("final_response", {})

        except Exception as e:
            self.logger.error(f"Error in planning-based processing: {e}")
            # Fallback to legacy processing
            return self.process_query(
                query, conversation_history, session_id, user_preferences
            )

    def process_query(
        self,
        query: str,
        conversation_history: str = "",
        session_id: str = "default",
        user_preferences: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Process query using the legacy OpenAI-based approach.

        Args:
            query: User query string
            conversation_history: Previous conversation context
            session_id: Session identifier
            user_preferences: User preferences and constraints

        Returns:
            Response dictionary with structured output
        """
        start_time = time.time()

        try:
            # Get or create session context
            if session_id not in self.session_contexts:
                self.session_contexts[session_id] = ContextManager()

            context_manager = self.session_contexts[session_id]

            # Analyze query
            analysis_result = self._analyze_query(query, conversation_history)

            # Retrieve relevant content
            retrieval_result = self._retrieve_content(analysis_result, user_preferences)

            # Generate response
            response = self._generate_response(
                query, analysis_result, retrieval_result, conversation_history
            )

            # Update context
            context_manager.add_interaction(query, response)

            # Log interaction
            self.interaction_logger.log_interaction(
                user_query=query,
                conversation_history=conversation_history,
                analysis_result=analysis_result,
                evidence_used=retrieval_result.get("evidence", []),
                products_suggested=retrieval_result.get("products", []),
                response_generated=response.get("message", ""),
                processing_time=time.time() - start_time,
                retrieval_time=retrieval_result.get("retrieval_time", 0.0),
                token_count=response.get("token_count", 0),
                model_used="gpt-4o-mini",
            )

            # Update performance stats
            self._update_performance_stats(time.time() - start_time, True)

            return response

        except Exception as e:
            self.logger.error(f"Error processing query: {e}")
            self._update_performance_stats(time.time() - start_time, False)
        return {
            "message": "I encountered an error processing your request. Please try again.",
            "error": str(e),
            "intent": "error",
        }

    def _analyze_query(self, query: str, conversation_history: str) -> Dict[str, Any]:
        """Analyze query using OpenAI for intent classification and entity extraction."""
        try:
            # Prepare context
            context = (
                f"Previous conversation: {conversation_history}"
                if conversation_history
                else ""
            )

            # Create analysis prompt
            analysis_prompt = self.prompts.get_analysis_prompt(query, context)

            # Call OpenAI
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": analysis_prompt}],
                temperature=0.1,
                max_tokens=500,
            )

            # Parse response
            analysis_text = response.choices[0].message.content
            analysis_result = self._parse_analysis_response(analysis_text)

            return analysis_result

        except Exception as e:
            self.logger.error(f"Error analyzing query: {e}")
            return {
                "intent": "general",
                "entities": {},
                "search_terms": query.split(),
                "confidence": 0.5,
            }

    def _retrieve_content(
        self, analysis_result: Dict[str, Any], user_preferences: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Retrieve relevant content using enhanced retriever."""
        if not self.enhanced_retriever:
            return {"evidence": [], "products": [], "retrieval_time": 0.0}

        start_time = time.time()

        try:
            # Use enhanced retriever
            retrieval_result = self.enhanced_retriever.retrieve_for_openai(
                analysis_result, user_preferences
            )

            retrieval_time = time.time() - start_time

            return {
                "evidence": retrieval_result.get("evidence", []),
                "products": retrieval_result.get("products", []),
                "retrieval_time": retrieval_time,
            }

        except Exception as e:
            self.logger.error(f"Error retrieving content: {e}")
            return {"evidence": [], "products": [], "retrieval_time": 0.0}

    def _generate_response(
        self,
        query: str,
        analysis_result: Dict[str, Any],
        retrieval_result: Dict[str, Any],
        conversation_history: str,
    ) -> Dict[str, Any]:
        """Generate response using OpenAI."""
        try:
            # Prepare context
            context = (
                f"Previous conversation: {conversation_history}"
                if conversation_history
                else ""
            )

            # Create response prompt
            response_prompt = self.prompts.get_response_prompt(
                query, analysis_result, retrieval_result, context
            )

            # Call OpenAI
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": response_prompt}],
                temperature=0.3,
                max_tokens=1000,
            )

            # Parse response
            response_text = response.choices[0].message.content
            response_data = self._parse_response(response_text)

            return response_data

        except Exception as e:
            self.logger.error(f"Error generating response: {e}")
            return {
                "message": "I encountered an error generating a response. Please try again.",
                "intent": "error",
            }

    def _validate_response(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Validate response using critic."""
        try:
            validation_result = self._critic.validate(response)
            return validation_result
        except Exception as e:
            self.logger.error(f"Error validating response: {e}")
            return {"is_valid": True, "feedback": [], "metrics": {}}

    def _parse_analysis_response(self, analysis_text: str) -> Dict[str, Any]:
        """Parse analysis response from OpenAI."""
        try:
            # Try to parse as JSON first
            if analysis_text.strip().startswith("{"):
                return json.loads(analysis_text)
        except json.JSONDecodeError:
            pass

        # Fallback to regex parsing
        intent_match = re.search(r"Intent:\s*(\w+)", analysis_text)
        intent = intent_match.group(1).lower() if intent_match else "general"

        entities_match = re.search(r"Entities:\s*({.*?})", analysis_text, re.DOTALL)
        entities = {}
        if entities_match:
            try:
                entities = json.loads(entities_match.group(1))
            except json.JSONDecodeError:
                pass

        search_terms_match = re.search(r"Search Terms:\s*\[(.*?)\]", analysis_text)
        search_terms = []
        if search_terms_match:
            search_terms = [
                term.strip().strip('"')
                for term in search_terms_match.group(1).split(",")
            ]

        confidence_match = re.search(r"Confidence:\s*([\d.]+)", analysis_text)
        confidence = float(confidence_match.group(1)) if confidence_match else 0.5

        return {
            "intent": intent,
            "entities": entities,
            "search_terms": search_terms,
            "confidence": confidence,
        }

    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        """Parse response from OpenAI."""
        try:
            # Try to parse as JSON first
            if response_text.strip().startswith("{"):
                return json.loads(response_text)
        except json.JSONDecodeError:
            pass

            # Fallback to simple text response
            return {
                "message": response_text,
                "intent": "general",
                "confidence": 0.8,
            }

    def _update_performance_stats(self, response_time: float, success: bool):
        """Update performance statistics."""
        self.performance_stats["total_queries"] += 1
        if success:
            self.performance_stats["successful_queries"] += 1
        else:
            self.performance_stats["failed_queries"] += 1

        # Update average response time
        total = self.performance_stats["total_queries"]
        current_avg = self.performance_stats["avg_response_time"]
        self.performance_stats["avg_response_time"] = (
            current_avg * (total - 1) + response_time
        ) / total

    def _init_openai_client(self):
        """Initialize OpenAI client."""
        try:
            api_key = self.config.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not found in config or environment")

            self.openai_client = OpenAI(api_key=api_key)
            self.logger.info("OpenAI client initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize OpenAI client: {e}")
            raise

    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration."""
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def set_enhanced_retriever(self, retriever: EnhancedRetriever):
        """Set the enhanced retriever."""
        self.enhanced_retriever = retriever

        # Also set it on the LLM router if available
        if self._use_llm_router and hasattr(self, "_llm_router"):
            self._llm_router.set_enhanced_retriever(retriever)

        self.logger.info("Enhanced retriever set successfully")

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        return self.performance_stats.copy()

    def clear_cache(self):
        """Clear the blog content cache."""
        self._blog_content_cache.clear()
        self.logger.info("Blog content cache cleared")
