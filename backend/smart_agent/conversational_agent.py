"""
Conversational Reasoning Agent - A natural, thinking agent that uses GPT's full reasoning power
while constraining it to use only our data sources.

This agent:
1. Thinks and reasons naturally like GPT-4
2. Uses our data sources as tools, not rigid pipelines
3. Maintains conversational context and flow
4. Asks clarifying questions when needed
5. Provides helpful responses based on available data
"""

from __future__ import annotations
import json
import os
from typing import Any, Dict, List, Optional, Iterator
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass

# Load environment variables first
try:
    from env_loader import load_environment_vars

    load_environment_vars()
except Exception:
    pass

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


@dataclass
class ConversationContext:
    """Context for maintaining conversation flow"""

    session_id: str
    conversation_history: List[Dict[str, str]]
    user_preferences: Dict[str, Any]
    current_topic: Optional[str] = None
    clarification_needed: bool = False


class ConversationalAgent:
    """
    A natural, reasoning-based agent that thinks like GPT-4 but uses our data sources.

    Key principles:
    - Let the model think and reason freely
    - Use our data as tools, not rigid constraints
    - Maintain conversational flow and context
    - Ask clarifying questions when needed
    - Provide helpful responses based on available data
    """

    def __init__(self, data_tools: Dict[str, Any]):
        self.data_tools = data_tools  # Our retrieval tools
        self.client = None

        if OpenAI:
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                self.client = OpenAI(api_key=api_key)
                print("[ConversationalAgent] OpenAI client initialized")
            else:
                print("[ConversationalAgent] No OpenAI API key found")
        else:
            print("[ConversationalAgent] OpenAI package not available")

    def think_and_respond(
        self, user_message: str, context: ConversationContext
    ) -> Dict[str, Any]:
        """
        LLM-driven approach: Let the model decide everything naturally

        The agent will:
        1. Let LLM analyze the request and decide what data it needs
        2. Retrieve data based on LLM's decision
        3. Let LLM generate response using the data
        4. Single LLM call for everything
        """
        if not self.client:
            return self._fallback_response(user_message, context)

        # Build conversation context
        conversation_text = self._build_conversation_context(context)

        # Let the LLM decide what to do in one comprehensive call
        return self._llm_driven_response(user_message, conversation_text, context)

    def _llm_driven_response(
        self, user_message: str, conversation_text: str, context: ConversationContext
    ) -> Dict[str, Any]:
        """Let the LLM decide everything: what data to get, how to respond, etc."""

        # Create a comprehensive prompt that lets the LLM think and act
        thinking_prompt = f"""You are a helpful home decor assistant for an India-based brand. You have access to our curated content and can help users with design advice, product recommendations, and decor ideas.

IMPORTANT: You must use ONLY the data sources provided to you. Do not use your training data for specific product recommendations or brand information.

Current conversation:
{conversation_text}

User's latest message: "{user_message}"

Your task:
1. THINK about what the user is asking and what information you need
2. DECIDE if you need to search our data sources for specific information
3. If you need data, use the available tools to search for relevant content
4. RESPOND naturally and helpfully based on what you find

Available tools:
- search_blogs(query, room=None, style=None): Search our blog content
- search_products(query, room=None, style=None, budget=None): Search our product catalog

Guiding principles (not strict rules):
- When the user is seeking or choosing specific items (e.g., "rugs", "sofa", "find", "show"), favor product recommendations first and complement with brief design guidance.
- When the user asks for general tips without requesting items, favor design/advice and optionally suggest products only if asked.
- Choose tools that best serve the user’s intent: products when choosing/buying, blogs to justify or enrich.
- Use blogs to ground and enrich, and products to help the user decide/buy.
- If a room or style is mentioned, incorporate it naturally into choices and advice.

Self-check (keep internal): Am I being asked to find/choose items or to give general advice? If items → product-first; else → advice-first.

Few-shot contrasts (for orientation, not rules):
1) "I want rugs for my modern living room under 30000" → intent: product_search; product_first: true; tools_to_use: ["search_products", "search_blogs"].
2) "How to choose a rug size?" → intent: design_advice; product_first: false; tools_to_use: ["search_blogs"].
3) "Show budget sofas for living room" → intent: product_search; product_first: true; tools_to_use: ["search_products"].
4) "Tell me about rugs that go with a navy sofa in a small living room" → intent: design_advice; product_first: false; tools_to_use: ["search_blogs"].
5) "I want rugs for a room with a navy sofa" → intent: product_search; product_first: true; tools_to_use: ["search_products", "search_blogs"].

Response quality:
- Provide concrete, actionable advice extracted from the provided data; avoid pure redirection to links.
- Keep responses concise (about 80–150 words) and helpful.
- Cite/mention sources lightly when helpful (no long citations).

Think step by step:
0. Self-check: items vs advice (set product_first true/false).
1. What is the user asking for?
2. Do I need specific information from our data sources? (Answer: YES for most queries)
3. What tools should I use?
4. How should I respond naturally and helpfully?

Respond in this JSON format:
{{
    "thinking": "Your reasoning process",
    "needs_data": true/false,
    "tools_to_use": ["tool1", "tool2"],
    "intent": "one of: product_search | design_advice | blog_query | help | greeting | general",
    "product_first": true/false,
    "response": "Your natural response to the user",
    "follow_up_questions": ["question1", "question2"],
    "confidence": 0.0-1.0
}}"""

        try:
            response = self.client.chat.completions.create(
                model=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful home decor assistant. Think step by step and use the provided tools when needed.",
                    },
                    {"role": "user", "content": thinking_prompt},
                ],
                temperature=0.3,
                max_tokens=420,
            )

            result_text = response.choices[0].message.content.strip()

            # Parse the JSON response
            if result_text.startswith("```json"):
                result_text = result_text[7:-3].strip()

            try:
                result = json.loads(result_text)
            except json.JSONDecodeError:
                # Fallback if JSON parsing fails
                result = {
                    "thinking": "Parsing failed, using fallback",
                    "needs_data": False,
                    "tools_to_use": [],
                    "response": result_text,
                    "follow_up_questions": [],
                    "confidence": 0.5,
                }

            # Debug: log LLM-decided intent and tools
            try:
                print(
                    f"[ConversationalAgent] LLM intent={result.get('intent')} tools={result.get('tools_to_use')} needs_data={result.get('needs_data')} product_first={result.get('product_first')}"
                )
                # Structured observability log
                self._log_observability_event(
                    {
                        "event": "llm_decision",
                        "intent": result.get("intent"),
                        "tools_to_use": result.get("tools_to_use", []),
                        "needs_data": result.get("needs_data", False),
                        "product_first": result.get("product_first", None),
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                )
            except Exception:
                pass

            # If the agent needs data, use our tools
            if result.get("needs_data", False):
                data_results = self._use_data_tools(
                    result.get("tools_to_use", []), user_message, context
                )
                # If product-first, we can short-circuit to reduce latency and ensure products are present
                try:
                    pf = result.get("product_first")
                    product_first_bool = (
                        True
                        if pf is True or (isinstance(pf, str) and pf.lower() == "true")
                        else False
                    )
                    if (
                        product_first_bool
                        and "products" in data_results
                        and isinstance(data_results.get("products"), list)
                        and len(data_results.get("products")) > 0
                    ):
                        # Synthesize compact products array
                        prod_items = data_results.get("products", [])
                        synthesized = []
                        for it in prod_items[:10]:
                            synthesized.append(
                                {
                                    "name": it.get("name")
                                    or it.get("title")
                                    or "Product",
                                    "price": it.get("price")
                                    or it.get("metadata", {}).get("price", ""),
                                    "url": it.get("url")
                                    or it.get("metadata", {}).get("url", ""),
                                    "description": (
                                        it.get("description") or it.get("content") or ""
                                    ).strip()[:80],
                                }
                            )
                        result["products"] = synthesized
                        # Provide a concise response to pair with product cards
                        room = context.user_preferences.get(
                            "room"
                        ) or self._extract_room(user_message)
                        style = context.user_preferences.get(
                            "style"
                        ) or self._extract_style(user_message)
                        result.setdefault(
                            "response",
                            f"Here are some options{f' for your {room}' if room else ''}{f' in a {style} style' if style else ''}.",
                        )
                    elif (
                        product_first_bool
                        and isinstance(data_results.get("products"), dict)
                        and (
                            len(
                                (data_results.get("products") or {}).get(
                                    "exact_products", []
                                )
                            )
                            + len(
                                (data_results.get("products") or {}).get(
                                    "alternative_products", []
                                )
                            )
                        )
                        > 0
                    ):
                        # Synthesize from structured exact/alternative products
                        prod_data = data_results.get("products") or {}
                        exact_products = prod_data.get("exact_products", [])
                        alt_products = prod_data.get("alternative_products", [])
                        combined = exact_products + alt_products
                        synthesized = []
                        for it in combined[:10]:
                            synthesized.append(
                                {
                                    "name": it.get("name")
                                    or it.get("title")
                                    or "Product",
                                    "price": it.get("price")
                                    or (it.get("metadata", {}) or {}).get("price", ""),
                                    "url": (it.get("metadata", {}) or {}).get(
                                        "url", ""
                                    ),
                                    "description": (
                                        it.get("description")
                                        or it.get("snippet")
                                        or (it.get("metadata", {}) or {}).get(
                                            "description", ""
                                        )
                                    ).strip()[:120],
                                    "category": it.get("category", ""),
                                    "metadata": it.get("metadata", {}),
                                }
                            )
                        if synthesized:
                            result["products"] = synthesized
                            room = context.user_preferences.get(
                                "room"
                            ) or self._extract_room(user_message)
                            style = context.user_preferences.get(
                                "style"
                            ) or self._extract_style(user_message)
                            result.setdefault(
                                "response",
                                f"Here are some options{f' for your {room}' if room else ''}{f' in a {style} style' if style else ''}.",
                            )
                    else:
                        # If advice-first and we have blogs, build a concise summary without another LLM call
                        if (
                            not product_first_bool
                            and isinstance(data_results.get("blogs"), list)
                            and len(data_results.get("blogs")) > 0
                        ):
                            blogs = data_results.get("blogs", [])
                            tips: List[str] = []
                            for item in blogs[:2]:
                                tips.extend(
                                    self._extract_key_points(item.get("content", ""))[
                                        :2
                                    ]
                                )
                            tips = tips[:4] if tips else []
                            summary = (
                                "; ".join(tips)
                                if tips
                                else "Here are some pointers from our articles."
                            )
                            result.setdefault("response", summary)
                            # sources_used from titles
                            sources = []
                            for item in blogs[:3]:
                                t = item.get("title") or item.get("metadata", {}).get(
                                    "title"
                                )
                                if t:
                                    sources.append(str(t))
                            result["sources_used"] = sources
                        else:
                            # Let the model incorporate the data into its response
                            result = self._incorporate_data(
                                result, data_results, user_message, context
                            )
                except Exception:
                    # Fallback to incorporation path on any error
                    result = self._incorporate_data(
                        result, data_results, user_message, context
                    )
                # Structured log of tool results size
                try:
                    self._log_observability_event(
                        {
                            "event": "tool_results",
                            "counts": {
                                k: len(v or []) for k, v in data_results.items()
                            },
                            "timestamp": datetime.utcnow().isoformat(),
                        }
                    )
                except Exception:
                    pass

            # Enrich products with metadata (e.g., product_image) before formatting
            try:
                self._enrich_products_with_metadata(result, data_results)
            except Exception:
                pass

            # Observability: log final keys and product count
            try:
                self._log_observability_event(
                    {
                        "event": "final_result",
                        "keys": list(result.keys()),
                        "products_count": len(
                            result.get("products", [])
                            if isinstance(result.get("products"), list)
                            else []
                        ),
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                )
            except Exception:
                pass

            return self._format_final_response(result, context)

        except Exception as e:
            print(f"[ConversationalAgent] Error: {e}")
            return self._fallback_response(user_message, context)

    def _incorporate_data(
        self,
        result: Dict[str, Any],
        data_results: Dict[str, Any],
        user_message: str,
        context: ConversationContext,
    ) -> Dict[str, Any]:
        """Let the LLM incorporate retrieved data into its response"""
        data_summary = self._summarize_data(data_results)

        # Check if we have structured product data from contextual search
        product_data = data_results.get("products", {})
        if isinstance(product_data, dict) and "exact_products" in product_data:
            # Handle structured product response with premium, slightly sarcastic tone
            incorporation_prompt = f"""You are a premium home decor assistant with a slightly sarcastic, witty personality. The user asked: "{user_message}"

Here's what we found in our curated collection:
{data_summary}

PRODUCT SEARCH RESULTS:
- Exact matches found: {len(product_data.get('exact_products', []))} items
- Alternative suggestions: {len(product_data.get('alternative_products', []))} items
- Showing alternatives only: {product_data.get('is_showing_alternatives', False)}

TONE GUIDELINES:
- Be slightly sarcastic and witty, like a knowledgeable friend who knows their stuff
- Use phrases like "Well, well, well..." or "Oh, you're looking for..." or "Surprise, surprise..."
- Sound premium and confident, like you have the best collection
- Be helpful but with a touch of attitude

RESPONSE RULES:
- If exact matches: "Perfect! We've got exactly what you're looking for..." (list exact products)
- If only alternatives: "Oops, we can't find your exact taste, but we have these gems that might change your mind..." (list alternatives)
- If both: "We found some matches, and because we're generous, here are some bonus options too..." (list both)
- Keep response under 150 words
- Include up to 6 products as JSON array under "products"
- Each product: name, price, description (<=80 chars), category

Respond in JSON format:
{{
    "thinking": "Your witty reasoning incorporating the data",
    "response": "Your premium, slightly sarcastic response (under 150 words)",
    "follow_up_questions": ["question1", "question2"],
    "confidence": 0.0-1.0,
    "sources_used": ["source1", "source2"],
    "products": [
      {{"name": "...", "price": "...", "description": "...", "category": "..."}}
    ]
}}"""
        else:
            # Standard incorporation for non-product data
            incorporation_prompt = f"""You are a home decor assistant. The user asked: "{user_message}"

You previously decided you needed data, and here's what was found:
{data_summary}

CRITICAL INSTRUCTIONS:
- DO NOT just redirect users to external links
- PROVIDE concrete, actionable advice from the content
- SUMMARIZE key tips and insights from the articles
- Keep response under 150 words with specific, helpful information
- Extract the most valuable advice from each source
- Make it practical and actionable for the user

If product data is available in the provided data, you SHOULD also:
- Include up to 6 product suggestions as a JSON array under the key "products"
- Each product should have: name (string), price (string or number if known), url (string if known), description (<=80 chars)
- Briefly reference the products in the response text (do not list all details in the text)

Respond in JSON format:
{{
    "thinking": "Your reasoning incorporating the data",
    "response": "Your response with specific, actionable advice from the data (under 150 words)",
    "follow_up_questions": ["question1", "question2"],
    "confidence": 0.0-1.0,
    "sources_used": ["source1", "source2"],
    "products": [
      {{"name": "...", "price": "...", "url": "...", "description": "..."}}
    ]
}}"""

        try:
            response = self.client.chat.completions.create(
                model=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful home decor assistant. Use the provided data sources.",
                    },
                    {"role": "user", "content": incorporation_prompt},
                ],
                temperature=0.2,
                max_tokens=400,
            )

            result_text = response.choices[0].message.content.strip()
            if result_text.startswith("```json"):
                result_text = result_text[7:-3].strip()

            try:
                new_result = json.loads(result_text)
                # Merge with original result, keeping original thinking
                new_result["thinking"] = (
                    result.get("thinking", "") + "\n\n" + new_result.get("thinking", "")
                )
                # If products missing or empty, synthesize a minimal list from retrieved data
                if (
                    "products" not in new_result
                    or not isinstance(new_result.get("products"), list)
                    or len(new_result.get("products") or []) == 0
                ):
                    prod_data = data_results.get("products", {})
                    synthesized = []

                    if isinstance(prod_data, dict) and "exact_products" in prod_data:
                        # Handle structured product response
                        exact_products = prod_data.get("exact_products", [])
                        alt_products = prod_data.get("alternative_products", [])

                        # Prioritize exact matches, then alternatives
                        all_products = exact_products + alt_products
                        for it in all_products[:6]:
                            synthesized.append(
                                {
                                    "name": it.get("name", "Product"),
                                    "price": it.get("price", ""),
                                    "description": it.get("snippet", "")[:120],
                                    "category": it.get("category", ""),
                                    "metadata": it.get("metadata", {}),
                                }
                            )
                    else:
                        # Legacy product format
                        for it in (prod_data if isinstance(prod_data, list) else [])[
                            :6
                        ]:
                            synthesized.append(
                                {
                                    "name": it.get("name")
                                    or it.get("title")
                                    or "Product",
                                    "price": it.get("price")
                                    or it.get("metadata", {}).get("price", ""),
                                    "url": it.get("url")
                                    or it.get("metadata", {}).get("url", ""),
                                    "description": (
                                        it.get("description")
                                        or it.get("content")
                                        or it.get("metadata", {}).get("description", "")
                                        or it.get("metadata", {}).get(
                                            "detailed_product_description", ""
                                        )
                                    ).strip()[:120],
                                    "product_id": it.get("product_id")
                                    or it.get("metadata", {}).get("product_id", ""),
                                    "metadata": it.get("metadata", {}),
                                }
                            )
                    if synthesized:
                        new_result["products"] = synthesized
                return new_result
            except json.JSONDecodeError:
                # If parsing fails, return original result with data summary
                result["response"] = (
                    f"{result.get('response', '')}\n\nBased on our data: {data_summary[:200]}..."
                )
                return result

        except Exception as e:
            print(f"[ConversationalAgent] Data incorporation error: {e}")
            # Fallback: append data summary to response
            result["response"] = (
                f"{result.get('response', '')}\n\nBased on our data: {data_summary[:200]}..."
            )
            return result

    def _smart_retrieve(
        self,
        user_message: str,
        context: ConversationContext,
        intent_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Smart retrieval based on intent analysis"""
        if not intent_info["needs_data"]:
            return {}

        # Determine tools needed
        tools_to_use = []
        if intent_info["intent"] in ["design_advice", "general"]:
            tools_to_use.append("search_blogs")
        if intent_info["intent"] in ["product_query", "general"]:
            tools_to_use.append("search_products")

        if not tools_to_use:
            tools_to_use = ["search_blogs"]  # Default fallback

        return self._use_data_tools(tools_to_use, user_message, context)

    def _generate_response_with_data(
        self,
        user_message: str,
        context: ConversationContext,
        data_results: Dict[str, Any],
        intent_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Generate response with retrieved data in a single LLM call"""
        conversation_text = self._build_conversation_context(context)
        data_summary = self._summarize_data(data_results)

        # Create focused prompt based on intent
        if intent_info["intent"] == "greeting":
            prompt = self._create_greeting_prompt(user_message, conversation_text)
        elif intent_info["intent"] == "help":
            prompt = self._create_help_prompt(user_message, conversation_text)
        else:
            prompt = self._create_data_driven_prompt(
                user_message, conversation_text, data_summary, intent_info
            )

        try:
            response = self.client.chat.completions.create(
                model=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful home decor assistant. Provide concise, helpful responses.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=400,
            )

            result_text = response.choices[0].message.content.strip()

            # Parse JSON response
            if result_text.startswith("```json"):
                result_text = result_text[7:-3].strip()

            try:
                result = json.loads(result_text)
            except json.JSONDecodeError:
                result = {
                    "thinking": "Parsing failed, using fallback",
                    "response": result_text,
                    "follow_up_questions": [],
                    "confidence": 0.5,
                    "sources_used": [],
                }

            # Add sources if missing
            if "sources_used" not in result:
                result["sources_used"] = []
                for data_type, items in data_results.items():
                    for item in items[:3]:
                        title = item.get("title", "")
                        if title:
                            result["sources_used"].append(title)

            return self._format_final_response(result, context)

        except Exception as e:
            print(f"[ConversationalAgent] Error: {e}")
            return self._fallback_response(user_message, context)

    def _quick_retry(
        self,
        user_message: str,
        context: ConversationContext,
        data_results: Dict[str, Any],
        intent_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Quick retry with more explicit instructions"""
        conversation_text = self._build_conversation_context(context)
        data_summary = self._summarize_data(data_results)

        retry_prompt = f"""You are a home decor assistant. The user asked: "{user_message}"

Available data:
{data_summary}

IMPORTANT: You MUST use the provided data sources. Reference specific sources by name. If you have data, don't say "no specific data found".

Respond in JSON format:
{{
    "thinking": "Your reasoning",
    "response": "Your response using the provided data",
    "follow_up_questions": ["question1", "question2"],
    "confidence": 0.0-1.0,
    "sources_used": ["source1", "source2"]
}}"""

        try:
            response = self.client.chat.completions.create(
                model=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful home decor assistant. Use the provided data sources.",
                    },
                    {"role": "user", "content": retry_prompt},
                ],
                temperature=0.1,
                max_tokens=300,
            )

            result_text = response.choices[0].message.content.strip()
            if result_text.startswith("```json"):
                result_text = result_text[7:-3].strip()

            try:
                result = json.loads(result_text)
            except json.JSONDecodeError:
                result = {
                    "thinking": "Retry parsing failed",
                    "response": result_text,
                    "follow_up_questions": [],
                    "confidence": 0.4,
                    "sources_used": [],
                }

            return self._format_final_response(result, context)

        except Exception as e:
            print(f"[ConversationalAgent] Retry error: {e}")
            return self._fallback_response(user_message, context)

    def _use_data_tools(
        self, tools_to_use: List[str], user_message: str, context: ConversationContext
    ) -> Dict[str, Any]:
        """Use our data tools to get relevant information"""
        results = {}
        print(f"[ConversationalAgent] Using tools: {tools_to_use}")

        for tool in tools_to_use:
            try:
                if tool == "search_blogs":
                    # Extract room/style from context or message
                    room = self._extract_room(
                        user_message
                    ) or context.user_preferences.get("room")
                    style = self._extract_style(
                        user_message
                    ) or context.user_preferences.get("style")

                    print(
                        f"[ConversationalAgent] Searching blogs for: '{user_message}', room: {room}, style: {style}"
                    )

                    if "search_blogs" in self.data_tools:
                        blog_results = self.data_tools["search_blogs"](
                            user_message, room=room, style=style
                        )
                        print(
                            f"[ConversationalAgent] Found {len(blog_results)} blog results"
                        )
                        results["blogs"] = blog_results
                    else:
                        print("[ConversationalAgent] search_blogs tool not available")

                elif tool == "search_products":
                    room = self._extract_room(
                        user_message
                    ) or context.user_preferences.get("room")
                    style = self._extract_style(
                        user_message
                    ) or context.user_preferences.get("style")
                    budget = context.user_preferences.get("budget")

                    if "search_products" in self.data_tools:
                        results["products"] = self.data_tools["search_products"](
                            user_message, room=room, style=style, budget=budget
                        )

                elif tool == "get_room_ideas":
                    room = context.user_preferences.get("room") or self._extract_room(
                        user_message
                    )
                    if room and "get_room_ideas" in self.data_tools:
                        results["room_ideas"] = self.data_tools["get_room_ideas"](room)

                elif tool == "get_style_guide":
                    style = context.user_preferences.get(
                        "style"
                    ) or self._extract_style(user_message)
                    if style and "get_style_guide" in self.data_tools:
                        results["style_guide"] = self.data_tools["get_style_guide"](
                            style
                        )

            except Exception as e:
                print(f"[ConversationalAgent] Error using tool {tool}: {e}")
                results[tool] = []

        return results

    def _incorporate_data(
        self,
        result: Dict[str, Any],
        data_results: Dict[str, Any],
        user_message: str,
        context: ConversationContext,
    ) -> Dict[str, Any]:
        """Let the model incorporate the retrieved data into its response"""
        if not self.client:
            return result

        # Prepare data summary for the model
        data_summary = self._summarize_data(data_results)

        incorporation_json_format = """
Respond in this JSON format:
{
    "thinking": "Updated thinking with data incorporation",
    "response": "Your natural response incorporating the data",
    "follow_up_questions": ["question1", "question2"],
    "confidence": 0.0-1.0,
    "sources_used": ["source1", "source2"],
    "products": [
      {"name": "...", "price": "...", "url": "...", "description": "..."}
    ]
}
"""

        incorporation_prompt = (
            f"""You previously decided to search for data. Here's what you found:

{data_summary}

Original user message: "{user_message}"
Your previous thinking: {result.get('thinking', '')}

Now incorporate this data into a natural, helpful response. Be specific and reference the sources when relevant.

Gentle output rubric (not rules):
- If product-first: include up to 6 items as a structured products array; keep the message under 150 words with 2–4 practical tips; cite sources minimally.
- If advice-first: concise tips; optionally suggest products only if explicitly asked.
"""
            + incorporation_json_format
        )

        try:
            response = self.client.chat.completions.create(
                model=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful home decor assistant. Incorporate the data naturally into your response.",
                    },
                    {"role": "user", "content": incorporation_prompt},
                ],
                temperature=0.3,
                max_tokens=380,
            )

            result_text = response.choices[0].message.content.strip()
            if result_text.startswith("```json"):
                result_text = result_text[7:-3].strip()

            try:
                updated_result = json.loads(result_text)
                # Merge with original result
                result.update(updated_result)

                # If products missing but available in data, synthesize minimal list
                if "products" not in result or not isinstance(
                    result.get("products"), list
                ):
                    prod_data = data_results.get("products", {})
                    synthesized = []

                    if isinstance(prod_data, dict) and "exact_products" in prod_data:
                        # Structured product response from contextual search
                        exact_products = prod_data.get("exact_products", [])
                        alt_products = prod_data.get("alternative_products", [])
                        all_products = exact_products + alt_products
                        for it in all_products[:6]:
                            synthesized.append(
                                {
                                    "name": it.get("name")
                                    or it.get("title")
                                    or "Product",
                                    "price": it.get("price")
                                    or it.get("metadata", {}).get("price", ""),
                                    "url": it.get("url")
                                    or it.get("metadata", {}).get("url", ""),
                                    "description": (
                                        it.get("description")
                                        or it.get("snippet")
                                        or it.get("content")
                                        or it.get("metadata", {}).get("description", "")
                                    ).strip()[:120],
                                    "category": it.get("category", ""),
                                    "metadata": it.get("metadata", {}),
                                }
                            )
                    else:
                        # Legacy product list format
                        prod_items = prod_data if isinstance(prod_data, list) else []
                        for it in prod_items[:6]:
                            synthesized.append(
                                {
                                    "name": it.get("name")
                                    or it.get("title")
                                    or "Product",
                                    "price": it.get("price")
                                    or it.get("metadata", {}).get("price", ""),
                                    "url": it.get("url")
                                    or it.get("metadata", {}).get("url", ""),
                                    "description": (
                                        it.get("description") or it.get("content") or ""
                                    ).strip()[:80],
                                }
                            )
                    if synthesized:
                        result["products"] = synthesized

            except json.JSONDecodeError:
                # If parsing fails, synthesize products when available
                try:
                    if "products" not in result or not isinstance(
                        result.get("products"), list
                    ):
                        prod_items = data_results.get("products", [])
                        synthesized = []
                        for it in prod_items[:6]:
                            synthesized.append(
                                {
                                    "name": it.get("name")
                                    or it.get("title")
                                    or "Product",
                                    "price": it.get("price")
                                    or it.get("metadata", {}).get("price", ""),
                                    "url": it.get("url")
                                    or it.get("metadata", {}).get("url", ""),
                                    "description": (
                                        it.get("description")
                                        or it.get("content")
                                        or it.get("metadata", {}).get("description", "")
                                        or it.get("metadata", {}).get(
                                            "detailed_product_description", ""
                                        )
                                    ).strip()[:120],
                                    "product_id": it.get("product_id")
                                    or it.get("metadata", {}).get("product_id", ""),
                                    "metadata": it.get("metadata", {}),
                                }
                            )
                        if synthesized:
                            result["products"] = synthesized
                except Exception:
                    pass

        except Exception as e:
            print(f"[ConversationalAgent] Error incorporating data: {e}")

        return result

    def _enrich_products_with_metadata(
        self, result: Dict[str, Any], data_results: Dict[str, Any]
    ) -> None:
        """Attach metadata (including product_image) to products if missing.

        Best-effort: match by product_id when available, otherwise by normalized name/title.
        """
        try:
            products = result.get("products")
            if not isinstance(products, list) or not products:
                return

            source_items = data_results.get("products", []) or []
            if not source_items:
                return

            # Build lookup maps
            by_id = {}
            by_name = {}
            for it in source_items:
                meta = it.get("metadata", {}) or {}
                pid = it.get("product_id") or meta.get("product_id")
                if pid:
                    by_id[str(pid)] = it
                title = (it.get("title") or it.get("name") or "").strip().lower()
                if title:
                    by_name[title] = it

            for p in products:
                if not isinstance(p, dict):
                    continue
                # Skip if metadata already present with product_image
                existing_meta = p.get("metadata") or {}
                if existing_meta.get("product_image"):
                    continue

                # Try product_id
                pid = p.get("product_id")
                match = None
                if pid and str(pid) in by_id:
                    match = by_id[str(pid)]
                else:
                    # Try name/title match
                    key = (p.get("name") or "").strip().lower()
                    if key and key in by_name:
                        match = by_name[key]

                if match:
                    meta = match.get("metadata", {}) or {}
                    # Attach metadata and ensure product_id present
                    p["metadata"] = meta
                    if not p.get("product_id"):
                        pid_src = match.get("product_id") or meta.get("product_id")
                        if pid_src:
                            p["product_id"] = pid_src
        except Exception:
            # Non-fatal
            pass

    def _summarize_data(self, data_results: Dict[str, Any]) -> str:
        """Summarize the retrieved data for the model with actionable insights"""
        summary_parts = []

        for data_type, items in data_results.items():
            if not items:
                continue

            if data_type == "blogs":
                summary_parts.append("BLOG ARTICLES WITH ACTIONABLE ADVICE:")
                for item in items[:3]:  # Top 3
                    title = item.get("title", "Untitled")
                    content = item.get("content", "")

                    # Extract key actionable points from content
                    key_points = self._extract_key_points(content)
                    summary_parts.append(f"- {title}:")
                    for point in key_points[:3]:  # Top 3 key points
                        summary_parts.append(f"  • {point}")
                    summary_parts.append("")  # Empty line for readability

            elif data_type == "products":
                # Handle structured product response
                if isinstance(items, dict) and "exact_products" in items:
                    exact_products = items.get("exact_products", [])
                    alt_products = items.get("alternative_products", [])
                    has_exact = items.get("has_exact_matches", False)
                    has_alt = items.get("has_alternatives", False)
                    is_showing_alt = items.get("is_showing_alternatives", False)

                    if has_exact:
                        summary_parts.append("EXACT MATCHES FOUND:")
                        for item in exact_products[:3]:
                            name = item.get("name", "Unknown Product")
                            price = item.get("price", "Price not available")
                            category = item.get("category", "")
                            summary_parts.append(f"- {name} (₹{price}) - {category}")
                        summary_parts.append("")

                    if has_alt and (not has_exact or is_showing_alt):
                        summary_parts.append("ALTERNATIVE SUGGESTIONS:")
                        for item in alt_products[:3]:
                            name = item.get("name", "Unknown Product")
                            price = item.get("price", "Price not available")
                            category = item.get("category", "")
                            summary_parts.append(f"- {name} (₹{price}) - {category}")
                        summary_parts.append("")
                else:
                    # Legacy product format
                    summary_parts.append("PRODUCTS:")
                    for item in items[:3]:  # Top 3
                        name = item.get("name", "Unknown Product")
                        price = item.get("price", "Price not available")
                        description = item.get("description", "")[:150]
                        summary_parts.append(f"- {name} (₹{price}): {description}...")

            elif data_type == "room_ideas":
                summary_parts.append("ROOM IDEAS:")
                for item in items[:3]:
                    idea = item.get("idea", "Design idea")
                    summary_parts.append(f"- {idea}")

            elif data_type == "style_guide":
                summary_parts.append("STYLE GUIDE:")
                for item in items[:3]:
                    tip = item.get("tip", "Style tip")
                    summary_parts.append(f"- {tip}")

        return "\n".join(summary_parts) if summary_parts else "No specific data found."

    def _extract_key_points(self, content: str) -> List[str]:
        """Extract key actionable points from blog content"""
        if not content:
            return []

        # Simple extraction of bullet points, numbered lists, and key phrases
        lines = content.split("\n")
        key_points = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Look for bullet points, numbered lists, or key phrases
            if (
                line.startswith("•")
                or line.startswith("-")
                or line.startswith("*")
                or line.startswith(("1.", "2.", "3.", "4.", "5."))
                or any(
                    keyword in line.lower()
                    for keyword in [
                        "tip:",
                        "advice:",
                        "suggest:",
                        "recommend:",
                        "try:",
                        "consider:",
                    ]
                )
            ):

                # Clean up the line
                cleaned = line.lstrip("•-*123456789. ").strip()
                if len(cleaned) > 10 and len(cleaned) < 200:  # Reasonable length
                    key_points.append(cleaned)

        # If no structured points found, extract sentences with key words
        if not key_points:
            sentences = content.split(".")
            for sentence in sentences[:5]:  # First 5 sentences
                sentence = sentence.strip()
                if (
                    len(sentence) > 20
                    and len(sentence) < 150
                    and any(
                        keyword in sentence.lower()
                        for keyword in [
                            "design",
                            "decor",
                            "color",
                            "furniture",
                            "style",
                            "room",
                            "bedroom",
                        ]
                    )
                ):
                    key_points.append(sentence + ".")

        return key_points[:5]  # Return top 5 key points

    def _build_conversation_context(self, context: ConversationContext) -> str:
        """Build conversation context for the model"""
        if not context.conversation_history:
            return "This is the start of the conversation."

        context_parts = []
        for i, msg in enumerate(context.conversation_history[-6:]):  # Last 6 messages
            role = msg.get("role", "user")
            content = msg.get("content", "")
            context_parts.append(f"{role.title()}: {content}")

        return "\n".join(context_parts)

    def _quick_intent_analysis(self, user_message: str) -> Dict[str, Any]:
        """Fast heuristic-based intent analysis (no LLM call)"""
        message_lower = user_message.lower()

        # Quick intent detection
        if any(
            word in message_lower
            for word in ["hi", "hello", "hey", "good morning", "good evening"]
        ):
            intent = "greeting"
        elif any(
            word in message_lower
            for word in ["help", "what can you do", "how do you work"]
        ):
            intent = "help"
        else:
            # Phrase-based distinction between product search and design advice
            product_phrases = [
                "i want ",
                "show me",
                "find ",
                "looking for",
                "recommend ",
                "buy ",
                "purchase",
                "under ",
                "budget",
                "price",
            ]
            advice_phrases = [
                "tell me about",
                "how to",
                "how do i",
                "what goes with",
                "what rug size",
                "which size",
                "what color",
                "ideas for",
                "tips for",
            ]

            product_hits = any(p in message_lower for p in product_phrases)
            advice_hits = any(a in message_lower for a in advice_phrases)

            if product_hits and not advice_hits:
                intent = "product_query"
            elif advice_hits and not product_hits:
                intent = "design_advice"
            else:
                # Fall back to keyword buckets if ambiguous
                if any(
                    word in message_lower
                    for word in [
                        "design",
                        "decor",
                        "ideas",
                        "tips",
                        "advice",
                        "room",
                        "bedroom",
                        "living",
                        "kitchen",
                    ]
                ):
                    intent = "design_advice"
                elif any(
                    word in message_lower
                    for word in [
                        "buy",
                        "purchase",
                        "product",
                        "furniture",
                        "price",
                        "cost",
                        "budget",
                        "sofa",
                        "rug",
                        "curtain",
                        "table",
                        "chair",
                    ]
                ):
                    intent = "product_query"
                else:
                    intent = "general"

        # Extract entities quickly
        room = self._extract_room(user_message)
        style = self._extract_style(user_message)

        return {
            "intent": intent,
            "room": room,
            "style": style,
            "needs_data": intent in ["design_advice", "product_query", "general"],
        }

    def _needs_retry(
        self, response: Dict[str, Any], data_results: Dict[str, Any]
    ) -> bool:
        """Quick quality check to determine if retry is needed"""
        # Check if response is too short
        response_text = response.get("response", "")
        if len(response_text.strip()) < 50:
            return True

        # Check if we have data but response doesn't use it
        has_data = any(len(items) > 0 for items in data_results.values())
        if has_data and not response.get("sources_used"):
            return True

        # Check confidence level
        confidence = response.get("confidence", 0)
        if confidence < 0.3:
            return True

        return False

    def _create_greeting_prompt(self, user_message: str, conversation_text: str) -> str:
        """Create a focused prompt for greeting responses"""
        return f"""You are a friendly home decor assistant. The user said: "{user_message}"

Respond naturally and ask about their decor needs. Keep it warm and helpful.

Respond in JSON format:
{{
    "thinking": "Your reasoning",
    "response": "Your friendly response",
    "follow_up_questions": ["What room are you working on?", "What's your style preference?"],
    "confidence": 0.9,
    "sources_used": []
}}"""

    def _create_help_prompt(self, user_message: str, conversation_text: str) -> str:
        """Create a focused prompt for help responses"""
        return f"""You are a home decor assistant. The user asked for help: "{user_message}"

Explain what you can help with: design advice, room ideas, product recommendations, etc.

Respond in JSON format:
{{
    "thinking": "Your reasoning",
    "response": "Your helpful explanation",
    "follow_up_questions": ["What specific help do you need?"],
    "confidence": 0.9,
    "sources_used": []
}}"""

    def _create_data_driven_prompt(
        self,
        user_message: str,
        conversation_text: str,
        data_summary: str,
        intent_info: Dict[str, Any],
    ) -> str:
        """Create a focused prompt for data-driven responses"""
        return f"""You are a home decor assistant for an India-based brand. The user asked: "{user_message}"

Available data from our sources:
{data_summary}

IMPORTANT: Use the provided data sources. Reference specific sources by name. Don't say "no specific data found" if you have data.

Respond in JSON format:
{{
    "thinking": "Your reasoning process",
    "response": "Your response using the provided data",
    "follow_up_questions": ["question1", "question2"],
    "confidence": 0.0-1.0,
    "sources_used": ["source1", "source2"]
}}"""

    def _determine_tools_needed(
        self, user_message: str, context: ConversationContext
    ) -> List[str]:
        """Determine which tools are needed based on the user message"""
        message_lower = user_message.lower()
        tools = []

        # Always search blogs for design advice, room ideas, decor questions
        if any(
            keyword in message_lower
            for keyword in [
                "design",
                "decor",
                "ideas",
                "tips",
                "advice",
                "room",
                "bedroom",
                "living",
                "kitchen",
                "bathroom",
                "style",
                "theme",
                "color",
            ]
        ):
            tools.append("search_blogs")

        # Search products for shopping, buying, product recommendations
        if any(
            keyword in message_lower
            for keyword in [
                "buy",
                "purchase",
                "product",
                "furniture",
                "sofa",
                "chair",
                "table",
                "price",
                "cost",
                "budget",
                "shopping",
            ]
        ):
            tools.append("search_products")

        # If no specific tools determined, default to blogs
        if not tools:
            tools.append("search_blogs")

        return tools

    def _extract_room(self, message: str) -> Optional[str]:
        """Extract room from user message"""
        message_lower = message.lower()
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
            if room in message_lower:
                return room
        return None

    def _extract_style(self, message: str) -> Optional[str]:
        """Extract style from user message"""
        message_lower = message.lower()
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
            if style in message_lower:
                return style
        return None

    def _format_final_response(
        self, result: Dict[str, Any], context: ConversationContext
    ) -> Dict[str, Any]:
        """Format the final response"""
        return {
            "message": result.get(
                "response", "I'm here to help with your home decor needs!"
            ),
            "follow_up_questions": result.get("follow_up_questions", []),
            "confidence": result.get("confidence", 0.8),
            "thinking": result.get("thinking", ""),
            "sources_used": result.get("sources_used", []),
            "products": result.get("products", []),
            "conversation_context": {
                "current_topic": context.current_topic,
                "user_preferences": context.user_preferences,
                "clarification_needed": context.clarification_needed,
            },
        }

    def _fallback_response(
        self, user_message: str, context: ConversationContext
    ) -> Dict[str, Any]:
        """Fallback response when LLM is not available"""
        return {
            "message": "I'd love to help you with your home decor needs! Could you tell me which room you're working on and what style you prefer?",
            "follow_up_questions": [
                "Which room are you decorating?",
                "What style do you like?",
                "Do you have a budget range?",
            ],
            "confidence": 0.5,
            "thinking": "Using fallback response",
            "sources_used": [],
            "conversation_context": {
                "current_topic": None,
                "user_preferences": {},
                "clarification_needed": True,
            },
        }

    def _log_observability_event(self, payload: Dict[str, Any]) -> None:
        """Write a lightweight observability event to backend/logs/observability.jsonl"""
        try:
            # Determine backend/logs path relative to this file
            current_file = Path(__file__).resolve()
            backend_dir = current_file.parent.parent
            logs_dir = backend_dir / "logs"
            logs_dir.mkdir(exist_ok=True)
            log_file = logs_dir / "observability.jsonl"

            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            # Silent failure to avoid impacting user flow
            pass


# Factory function to create the conversational agent
def create_conversational_agent(data_tools: Dict[str, Any]) -> ConversationalAgent:
    """Create a conversational agent with the provided data tools"""
    return ConversationalAgent(data_tools)
