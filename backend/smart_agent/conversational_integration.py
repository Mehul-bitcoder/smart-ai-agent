"""
Integration layer for the conversational agent with existing data tools.
This bridges the conversational agent with our existing retrieval systems.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional

# Load environment variables first
try:
    from env_loader import load_environment_vars

    load_environment_vars()
except Exception:
    pass

from .conversational_agent import ConversationalAgent, ConversationContext


class ConversationalIntegration:
    """
    Integration layer that connects the conversational agent with existing data tools.
    This allows us to use the conversational agent while leveraging our existing
    retrieval and data systems.
    """

    def __init__(self, existing_tools: Dict[str, Any]):
        self.existing_tools = existing_tools
        self.conversational_agent = ConversationalAgent(self._create_data_tools())
        self.session_contexts: Dict[str, ConversationContext] = {}

    def _create_data_tools(self) -> Dict[str, Any]:
        """Create data tools that wrap our existing retrieval systems"""
        return {
            "search_blogs": self._search_blogs,
            "search_products": self._search_products,
            "get_room_ideas": self._get_room_ideas,
            "get_style_guide": self._get_style_guide,
        }

    def _extract_search_terms(
        self, query: str, conversation_history: str = "", session_id: str = "default"
    ) -> List[str]:
        """Extract meaningful search terms using LLM analysis (same as main orchestrator)"""
        try:
            # Use the same LLM query analysis that the main orchestrator uses
            from smart_agent.planning.llm_tools import llm_analyze

            analysis = llm_analyze(query, conversation_history, session_id)
            search_terms = analysis.get("search_terms", [query])

            # Fallback to original query if analysis fails
            if not search_terms:
                search_terms = [query]

            return search_terms
        except Exception as e:
            print(f"[ConversationalIntegration] Error in LLM query analysis: {e}")
            # Fallback to original query
            return [query]

    def _search_blogs(
        self, query: str, room: Optional[str] = None, style: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Search blogs using existing retrieval system"""
        try:
            # Use existing retrieval system
            if "retrieve" in self.existing_tools:
                # Extract meaningful search terms from conversational query
                # Get conversation history if available
                conversation_history = ""
                session_id = "blog_search"
                search_terms = self._extract_search_terms(
                    query, conversation_history, session_id
                )
                if room:
                    search_terms.append(f"{room} decor")
                if style:
                    search_terms.append(f"{style} style")

                # Prepare entities
                entities = {}
                if room:
                    entities["room"] = room
                if style:
                    entities["style"] = style

                # Retrieve using existing system
                print(
                    f"[ConversationalIntegration] Calling retrieve with: search_terms={search_terms}, entities={entities}"
                )
                results = self.existing_tools["retrieve"](
                    search_terms, entities, "blog_query"
                )
                print(f"[ConversationalIntegration] Retrieved {len(results)} results")

                # Format for conversational agent
                formatted_results = []
                for item in results[:5]:  # Limit to top 5
                    formatted_results.append(
                        {
                            "title": item.get("title", "Blog Article"),
                            "content": item.get("content", ""),
                            "url": item.get("url", ""),
                            "metadata": item.get("metadata", {}),
                        }
                    )

                print(
                    f"[ConversationalIntegration] Formatted {len(formatted_results)} results for conversational agent"
                )
                return formatted_results
            else:
                return []
        except Exception as e:
            print(f"[ConversationalIntegration] Error searching blogs: {e}")
            return []

    def _search_products(
        self,
        query: str,
        room: Optional[str] = None,
        style: Optional[str] = None,
        budget: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Search products using contextual search and return structured response"""
        try:
            from rag.llm_contextual_search import LLMContextualSearch
            from rag.retriever import ExcelRetriever
            import os

            data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
            base = ExcelRetriever(data_dir=data_dir, openai_api_key=None)
            llm = LLMContextualSearch(base.product_retriever, openai_api_key=None)

            plan = llm.search(query, k=10)
            exec_result = llm.execute_plan(plan, k=10)
            exact_docs = exec_result.get("exact_products", []) or []
            alt_docs = exec_result.get("alternative_products", []) or []

            def _format(doc):
                m = getattr(doc, "metadata", {}) or {}
                return {
                    "name": m.get("title", "Product"),
                    "category": f"{m.get('main_category','')} > {m.get('sub_category','')}",
                    "price": m.get("price", ""),
                    "metadata": m,
                    "snippet": (doc.page_content or "")[:140],
                }

            formatted_exact = [_format(d) for d in exact_docs[:10]]
            formatted_alt = [_format(d) for d in alt_docs[:10]]

            # Return structured response for LLM to process
            return {
                "exact_products": formatted_exact,
                "alternative_products": formatted_alt,
                "has_exact_matches": bool(formatted_exact),
                "has_alternatives": bool(formatted_alt),
                "is_showing_alternatives": exec_result.get(
                    "is_showing_alternatives", False
                ),
                "categories_returned": exec_result.get("categories_returned", {}),
                "query": query,
                "room": room,
                "style": style,
                "budget": budget,
            }
        except Exception as e:
            print(f"[ConversationalIntegration] Error searching products: {e}")
            return {
                "exact_products": [],
                "alternative_products": [],
                "has_exact_matches": False,
                "has_alternatives": False,
                "is_showing_alternatives": False,
                "categories_returned": {},
                "query": query,
                "room": room,
                "style": style,
                "budget": budget,
            }

    def _get_room_ideas(self, room: str) -> List[Dict[str, Any]]:
        """Get room-specific ideas using existing system"""
        try:
            if "retrieve" in self.existing_tools:
                search_terms = [
                    f"{room} design ideas",
                    f"{room} decor tips",
                    f"{room} layout",
                ]
                entities = {"room": room}

                results = self.existing_tools["retrieve"](
                    search_terms, entities, "design_advice"
                )

                formatted_results = []
                for item in results[:3]:  # Limit to top 3
                    formatted_results.append(
                        {
                            "idea": item.get("title", "Design Idea"),
                            "description": item.get("content", "")[:200] + "...",
                            "source": item.get("title", ""),
                        }
                    )

                return formatted_results
            else:
                return []
        except Exception as e:
            print(f"[ConversationalIntegration] Error getting room ideas: {e}")
            return []

    def _get_style_guide(self, style: str) -> List[Dict[str, Any]]:
        """Get style-specific guidance using existing system"""
        try:
            if "retrieve" in self.existing_tools:
                search_terms = [
                    f"{style} style guide",
                    f"{style} decor tips",
                    f"{style} design",
                ]
                entities = {"style": style}

                results = self.existing_tools["retrieve"](
                    search_terms, entities, "design_advice"
                )

                formatted_results = []
                for item in results[:3]:  # Limit to top 3
                    formatted_results.append(
                        {
                            "tip": item.get("title", "Style Tip"),
                            "description": item.get("content", "")[:200] + "...",
                            "source": item.get("title", ""),
                        }
                    )

                return formatted_results
            else:
                return []
        except Exception as e:
            print(f"[ConversationalIntegration] Error getting style guide: {e}")
            return []

    def process_message(self, user_message: str, session_id: str) -> Dict[str, Any]:
        """Process a user message using the conversational agent"""
        # Get or create conversation context
        if session_id not in self.session_contexts:
            self.session_contexts[session_id] = ConversationContext(
                session_id=session_id, conversation_history=[], user_preferences={}
            )

        context = self.session_contexts[session_id]

        # Add user message to conversation history
        context.conversation_history.append({"role": "user", "content": user_message})

        # Process with conversational agent
        response = self.conversational_agent.think_and_respond(user_message, context)

        # Add assistant response to conversation history
        context.conversation_history.append(
            {"role": "assistant", "content": response.get("message", "")}
        )

        # Update context based on response
        self._update_context_from_response(context, response)

        # Keep conversation history manageable (last 10 messages)
        if len(context.conversation_history) > 10:
            context.conversation_history = context.conversation_history[-10:]

        return response

    def _update_context_from_response(
        self, context: ConversationContext, response: Dict[str, Any]
    ):
        """Update conversation context based on the response"""
        # Extract user preferences from the conversation
        message = response.get("message", "").lower()

        # Look for room mentions
        rooms = [
            "living room",
            "bedroom",
            "kitchen",
            "bathroom",
            "dining room",
            "study",
            "office",
        ]
        for room in rooms:
            if room in message:
                context.user_preferences["room"] = room
                context.current_topic = room
                break

        # Look for style mentions
        styles = [
            "modern",
            "traditional",
            "minimal",
            "contemporary",
            "vintage",
            "bohemian",
            "industrial",
        ]
        for style in styles:
            if style in message:
                context.user_preferences["style"] = style
                break

        # Check if clarification is needed
        context.clarification_needed = len(response.get("follow_up_questions", [])) > 0

    def get_conversation_context(
        self, session_id: str
    ) -> Optional[ConversationContext]:
        """Get the conversation context for a session"""
        return self.session_contexts.get(session_id)

    def clear_conversation(self, session_id: str):
        """Clear conversation history for a session"""
        if session_id in self.session_contexts:
            del self.session_contexts[session_id]


# Factory function
def create_conversational_integration(
    existing_tools: Dict[str, Any],
) -> ConversationalIntegration:
    """Create a conversational integration with existing tools"""
    return ConversationalIntegration(existing_tools)
