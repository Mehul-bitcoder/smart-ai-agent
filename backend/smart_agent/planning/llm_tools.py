from __future__ import annotations

import json
import hashlib
from pathlib import Path
from diskcache import Cache
import os
from typing import Any, Dict, List, Iterator

# Ensure environment variables are loaded from project .env before reading OPENAI_API_KEY
try:
    from env_loader import load_environment_vars

    load_environment_vars()
except Exception:
    # If env loader is unavailable, continue with OS env
    pass

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


class LLMTools:
    """LLM-backed implementations for agentic tools using OpenAI."""

    def __init__(self):
        self.client = None
        # Setup analysis cache (disk-backed)
        try:
            cache_dir = os.getenv(
                "ANALYSIS_CACHE_DIR",
                str(
                    Path(__file__).parent.parent.parent
                    / "data_source"
                    / "faiss_index"
                    / "embedding_cache"
                ),
            )
            os.makedirs(cache_dir, exist_ok=True)
            self.analysis_cache = Cache(cache_dir)
        except Exception:
            self.analysis_cache = None
        if OpenAI:
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                self.client = OpenAI(api_key=api_key)
                print(f"[LLM] OpenAI client initialized successfully")
            else:
                print(f"[LLM] No OpenAI API key found")
        else:
            print(f"[LLM] OpenAI package not available")

    def analyze(
        self, query: str, conversation_history: str, session_id: str
    ) -> Dict[str, Any]:
        """LLM-powered query analysis for intent, entities, search terms."""
        # Check analysis cache first
        cache_key = None
        try:
            norm_query = (query or "").strip().lower()
            # Very light hash of query + coarse history length bucket
            hist_bucket = len(conversation_history or "") // 200
            key_src = f"v1|{norm_query}|h{hist_bucket}"
            cache_key = hashlib.sha256(key_src.encode()).hexdigest()
            if self.analysis_cache is not None:
                cached = self.analysis_cache.get(cache_key)
                if cached:
                    return cached
        except Exception:
            pass

        if not self.client:
            from config.feature_flags import USE_NON_LLM_FALLBACKS

            if USE_NON_LLM_FALLBACKS:
                result = self._fallback_analyze(query)
                try:
                    if cache_key and self.analysis_cache is not None:
                        self.analysis_cache.set(cache_key, result, expire=3600 * 24 * 7)
                except Exception:
                    pass
                return result
            return {"intent": "clarification", "entities": {}, "search_terms": [query]}

        prompt = (
            "Analyze this home decor query and extract structured routing info.\n\n"
            f'Query: "{query}"\n'
            f"Context: {conversation_history[:200] if conversation_history else 'No prior context'}\n\n"
            "Return a JSON object with:\n"
            '- intent: one of ["blog_query", "product_search", "design_advice", "clarification"]\n'
            "- entities: object with room, style, color, budget, audience (if mentioned)\n"
            "- search_terms: array of 2-4 search terms (include the best single-phrase paraphrase)\n"
            "- attributes: map of routing attributes (e.g., audience, room, style)\n"
            '- paraphrases: 2-4 alternative phrasings (short, query-like). Include one like "teenage boy bedroom designs" when relevant\n'
            '- terms: {"must_have":[], "nice_to_have":[], "avoid":[]}\n\n'
            "Examples:\n"
            'Query: "teenage bedroom ideas"\n'
            "{\n"
            '  "intent": "blog_query",\n'
            '  "entities": {"room": "bedroom", "audience": "teenage"},\n'
            '  "search_terms": ["teenage bedroom ideas"],\n'
            '  "attributes": {"audience": ["teen"], "room": ["bedroom"]},\n'
            '  "paraphrases": ["teenage bedroom ideas", "teen room design"],\n'
            '  "terms": {"must_have": ["teen", "bedroom"], "nice_to_have": [], "avoid": []}\n'
            "}\n\n"
            'Query: "modern sofa under 50k"\n'
            '{"intent": "product_search", "entities": {"style": "modern", "product_type": "sofa", "budget": 50000}, "search_terms": ["modern sofa", "sofa under 50000", "contemporary seating"]}\n\n'
            "Analyze the query above:"
        )

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=300,
            )

            result_text = response.choices[0].message.content.strip()
            if result_text.startswith("```json"):
                result_text = result_text[7:-3].strip()
            elif result_text.startswith("```"):
                result_text = result_text[3:-3].strip()

            result = json.loads(result_text)
            print(f"[LLM] Analyzed query '{query}' -> {result}")
            # Store in cache
            try:
                if cache_key and self.analysis_cache is not None:
                    self.analysis_cache.set(cache_key, result, expire=3600 * 24 * 7)
            except Exception:
                pass
            return result

        except Exception as e:
            print(f"[LLM] Analysis failed: {e}, using fallback")
            result = self._fallback_analyze(query)
            try:
                if cache_key and self.analysis_cache is not None:
                    self.analysis_cache.set(cache_key, result, expire=3600 * 24 * 7)
            except Exception:
                pass
            return result

    def _fallback_analyze(self, query: str) -> Dict[str, Any]:
        """Simple fallback analysis."""
        q = query.lower()
        intent = (
            "product_search"
            if any(t in q for t in ["product", "price", "buy", "under"])
            else "blog_query"
        )
        entities = {}

        # Room detection
        for room in ["bedroom", "living room", "kitchen", "bathroom", "dining"]:
            if room in q:
                entities["room"] = room
                break

        # Style detection
        for style in ["modern", "scandinavian", "minimal", "traditional", "industrial"]:
            if style in q:
                entities["style"] = style
                break

        # Audience detection
        for audience in ["teenage", "teen", "kids", "children", "baby"]:
            if audience in q:
                entities["audience"] = audience
                break

        return {"intent": intent, "entities": entities, "search_terms": [query]}

    def generate_response(
        self,
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        session_id: str,
    ) -> str:
        """LLM-powered response generation based on retrieved content.
        Greeting/help fast-path: return a warm greeting and pivot with follow-ups,
        no heavy grounding required.
        """
        intent_l = (intent or "").lower()
        if intent_l in {"greeting", "help", "clarification"}:
            greet_prompt = (
                "You are a friendly home decor assistant for an India-based brand."
                " If the user's message is a greeting/small-talk, respond warmly"
                " (one short paragraph) and gracefully pivot to ask 2-3 concise"
                " follow-up questions that help you give decor advice (room, style, budget)."
                " Keep it natural and human, 35–70 words."
                f"\n\nUser: {query}"
            )
            try:
                response = self.client.chat.completions.create(
                    model=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"),
                    messages=[{"role": "user", "content": greet_prompt}],
                    temperature=0.4,
                    max_tokens=120,
                )
                return response.choices[0].message.content.strip()
            except Exception:
                return (
                    "Hi! Great to see you here. I can help with decor ideas."
                    " Which room are you working on, what style do you like,"
                    " and do you have a budget range?"
                )

    # Unified, single-call classifier/greet tool for fast-path routing
    def classify_or_greet(self, query: str, session_id: str) -> Dict[str, Any]:
        prompt = (
            "You are a router+greeter for a home decor assistant. Read the user's message and:"
            " 1) intent: one of [greeting, help, clarification, blog_query, product_search, design_advice]."
            " 2) If intent is greeting/help/clarification, compose a warm, natural 'message' (35-70 words)"
            " and also return 'follow_up_questions' (2-3 short questions about room, style, budget)."
            " 3) Include a minimal 'entities' object if obvious (e.g., room)."
            " Return strict JSON with keys: intent, message, follow_up_questions (array), entities (object)."
            f"\n\nUser: {query}"
        )
        try:
            # Lightweight cache to avoid repeated calls for identical greetings
            cache_key = None
            try:
                import hashlib

                cache_key = (
                    "route:" + hashlib.sha1((query or "").encode("utf-8")).hexdigest()
                )
                if cache_key and self.analysis_cache is not None:
                    cached = self.analysis_cache.get(cache_key)
                    if cached:
                        return cached
            except Exception:
                pass

            response = self.client.chat.completions.create(
                model=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
            )
            txt = response.choices[0].message.content.strip()
            if txt.startswith("```json"):
                txt = txt[7:-3].strip()
            import json as _json

            data = _json.loads(txt)
            result = {
                "intent": data.get("intent", "clarification"),
                "message": data.get(
                    "message", "Hi! Which room, what style, and budget?"
                ),
                "follow_up_questions": data.get("follow_up_questions", []),
                "entities": data.get("entities", {}),
                "analysis": {
                    "intent": data.get("intent", "clarification"),
                    "entities": data.get("entities", {}),
                },
            }
            try:
                if cache_key and self.analysis_cache is not None:
                    self.analysis_cache.set(cache_key, result, expire=60 * 60)
            except Exception:
                pass
            return result
        except Exception:
            return {
                "intent": "greeting",
                "message": "Hi! Great to see you here. Which room are you updating, what style do you like, and do you have a budget range?",
                "follow_up_questions": [
                    "Which room are you working on?",
                    "Any preferred style (modern, minimal, traditional)?",
                    "Do you have a budget range?",
                ],
                "entities": {},
                "analysis": {"intent": "greeting", "entities": {}},
            }
        # Heuristic fallback when no LLM client available
        if not self.client:
            from config.feature_flags import USE_NON_LLM_FALLBACKS

            if USE_NON_LLM_FALLBACKS:
                tips: List[str] = []
                for item in (retrieved or [])[:3]:
                    title = item.get("title") or item.get("metadata", {}).get(
                        "title", ""
                    )
                    content = item.get("content", "")
                    if title or content:
                        tips.append(f"- {title or 'Tip'}: {content[:140]}...")
                tips_text = (
                    "\n".join(tips)
                    if tips
                    else "- Layer lighting, mix textures, and balance color palette."
                )
                room = entities.get("room") or "your space"
                return f"Here are some ideas for {room}.\n" + tips_text
            return ""

        # Prepare a concise content summary from retrieved items
        content_summary: List[str] = []
        for item in (retrieved or [])[:5]:
            title = item.get("title") or item.get("metadata", {}).get("title", "")
            content = item.get("content", "")
            if title and content:
                content_summary.append(f"- {title}: {content[:180]}...")
            elif content:
                content_summary.append(f"- {content[:200]}...")
        content_text = (
            "\n".join(content_summary)
            if content_summary
            else "Limited content available"
        )

        # Extract clean titles for citation
        clean_titles = []
        for item in (retrieved or [])[:3]:
            title = item.get("title", "")
            if title:
                # Extract readable part from URL-like titles
                clean_title = (
                    title.replace("Beautifulhomes Asianpaints Com Blogs ", "")
                    .replace(".Html", "")
                    .replace("-", " ")
                    .title()
                )
                clean_titles.append(clean_title)

        prompt = f"""You are a senior home decor advisor for an India-based brand. Use INR currency and local context.
You MUST ground your answer in the retrieved sources below and mention at least one source by name.
If there are no retrieved sources, do NOT answer generically. Ask the user for a shorter, more search-friendly phrase (e.g., "teenage boy bedroom designs"). Then stop.
Write a helpful, specific answer.

User Query: "{query}"
Intent: {intent}
User Context: {entities}

Retrieved Evidence (summaries):
{content_text}

Source titles to reference: {', '.join(clean_titles[:2])}

Requirements:
- Be concrete and actionable (bullets are fine)
- Include at least one source title like "Teenage Bedroom Theme Ideas" in your response text
- Keep to 80–140 words
- If evidence is weak, say so briefly and give general best-practice tips
"""

        try:
            response = self.client.chat.completions.create(
                model=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=170,
            )
            result = response.choices[0].message.content.strip()
            print(f"[LLM] Generated response: {result[:120]}...")
            return result
        except Exception as e:
            print(f"[LLM] Response generation failed: {e}")
            from config.feature_flags import USE_NON_LLM_FALLBACKS

            if USE_NON_LLM_FALLBACKS:
                tips: List[str] = []
                for item in (retrieved or [])[:3]:
                    title = item.get("title") or item.get("metadata", {}).get(
                        "title", ""
                    )
                    content = item.get("content", "")
                    if title or content:
                        tips.append(f"- {title or 'Tip'}: {content[:140]}...")
                tips_text = (
                    "\n".join(tips)
                    if tips
                    else "- Layer lighting, mix textures, and balance color palette."
                )
                room = entities.get("room") or "your space"
                return f"Here are some ideas for {room}.\n" + tips_text
            return ""

    def compute_style_compatibility_llm(
        self, entities: Dict[str, Any], passages: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if not self.client:
            return {}
        try:
            style = entities.get("style", "unknown")
            snippet = "\n".join(
                [
                    f"- {p.get('title','')}: {p.get('content','')[:140]}..."
                    for p in (passages or [])[:3]
                    if isinstance(p, dict)
                ]
            )
            prompt = f"""Given user style '{style}', suggest 2-3 compatible styles and a confidence (0-1) based on these passages. Return JSON {"{"}"base_style"{":"} str, "compatible_with": [str], "confidence": float{"}"}.
Passages:\n{snippet}
"""
            resp = self.client.chat.completions.create(
                model=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=180,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```json"):
                text = text[7:-3].strip()
            return json.loads(text)
        except Exception:
            return {}

    def generate_response_stream(
        self,
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        session_id: str,
    ) -> Iterator[str]:
        """Stream a response progressively. Yields text chunks."""
        if not self.client:
            yield f"Based on your request about {query}, here are some suggestions from our curated content."
            return

        content_summary = []
        for item in (retrieved or [])[:3]:
            title = item.get("title", "")
            content = item.get("content", "")
            if title and content:
                content_summary.append(f"- {title}: {content[:120]}...")
        content_text = (
            "\n".join(content_summary)
            if content_summary
            else "Limited content available"
        )

        prompt = f"""You are a home decor expert. Generate a helpful, specific response based on the retrieved content.

User Query: "{query}"
Intent: {intent}
User Context: {entities}

Retrieved Content:
{content_text}

Generate a conversational, helpful response in 120-180 words."""

        try:
            stream = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=250,
                stream=True,
            )
            for chunk in stream:
                delta = getattr(chunk.choices[0].delta, "content", None)
                if delta:
                    yield delta
        except Exception:
            yield f"Based on your request about {query}, here are some suggestions from our curated content."

        # Prepare content summary
        content_summary = []
        for item in (retrieved or [])[:5]:
            title = item.get("title", "")
            content = item.get("content", "")
            if title and content:
                content_summary.append(f"- {title}: {content[:150]}...")

        content_text = (
            "\n".join(content_summary)
            if content_summary
            else "Limited content available"
        )

        prompt = f"""You are a home decor expert. Generate a helpful, specific response based on the retrieved content.

User Query: "{query}"
Intent: {intent}
User Context: {entities}

Retrieved Content:
{content_text}

Generate a conversational, helpful response that:
1. Directly addresses their query
2. References specific content when available
3. Provides actionable advice
4. Stays within 150-200 words
5. Sounds natural and engaging

Response:"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=250,
            )

            result = response.choices[0].message.content.strip()
            print(f"[LLM] Generated response: {result[:100]}...")
            return result

        except Exception as e:
            print(f"[LLM] Response generation failed: {e}")
            return f"Based on your request about {query}, here are some suggestions from our curated content."

    def generate_followups(
        self,
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        session_id: str,
    ) -> List[str]:
        """LLM-powered follow-up question generation."""
        if not self.client:
            return [
                "Would you like more specific suggestions?",
                "Any particular style preferences?",
            ]

        prompt = f"""Generate 2-3 helpful follow-up questions based on this home decor query.

Query: "{query}"
Context: {entities}

Requirements:
- Questions should help narrow down or expand the user's request
- Keep each question under 60 characters
- Make them actionable and specific
- Return as JSON array

Examples:
["What's your budget range?", "Which room size?", "Prefer modern or traditional?"]

Generate follow-ups:"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                max_tokens=150,
            )

            result_text = response.choices[0].message.content.strip()
            if result_text.startswith("```json"):
                result_text = result_text[7:-3].strip()
            elif result_text.startswith("```"):
                result_text = result_text[3:-3].strip()

            result = json.loads(result_text)
            return (
                result[:3] if isinstance(result, list) else ["Any other preferences?"]
            )

        except Exception:
            return [
                "Would you like more specific suggestions?",
                "Any particular style preferences?",
            ]

    def generate_complements(
        self,
        query: str,
        intent: str,
        entities: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
        session_id: str,
    ) -> List[str]:
        """LLM-powered complementary tips generation."""
        if not self.client:
            return [
                "Consider lighting to enhance the space",
                "Mix textures for visual interest",
            ]

        room = entities.get("room", "room")
        style = entities.get("style", "any style")

        prompt = f"""Generate 2-3 practical design tips for this request.

Query: "{query}"
Room: {room}
Style: {style}

Requirements:
- Actionable tips that complement the main request
- Keep each tip under 80 characters
- Focus on lighting, textures, colors, or accessories
- Return as JSON array

Examples:
["Add warm lighting for cozy ambiance", "Layer rugs for texture depth", "Use mirrors to expand the space"]

Generate tips:"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                max_tokens=150,
            )

            result_text = response.choices[0].message.content.strip()
            if result_text.startswith("```json"):
                result_text = result_text[7:-3].strip()
            elif result_text.startswith("```"):
                result_text = result_text[3:-3].strip()

            result = json.loads(result_text)
            return (
                result[:3]
                if isinstance(result, list)
                else ["Consider complementary accessories"]
            )

        except Exception:
            return [
                "Consider lighting to enhance the space",
                "Mix textures for visual interest",
            ]


# Global instance
_llm_tools = LLMTools()


# Export functions with the expected signatures
def llm_analyze(
    query: str, conversation_history: str, session_id: str
) -> Dict[str, Any]:
    return _llm_tools.analyze(query, conversation_history, session_id)


def llm_generate_response(
    query: str,
    intent: str,
    entities: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
    session_id: str,
) -> str:
    return _llm_tools.generate_response(query, intent, entities, retrieved, session_id)


def llm_classify_or_greet(query: str, session_id: str) -> Dict[str, Any]:
    return _llm_tools.classify_or_greet(query, session_id)


def llm_generate_response_stream(
    query: str,
    intent: str,
    entities: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
    session_id: str,
) -> Iterator[str]:
    return _llm_tools.generate_response_stream(
        query, intent, entities, retrieved, session_id
    )


def llm_generate_followups(
    query: str,
    intent: str,
    entities: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
    session_id: str,
) -> List[str]:
    return _llm_tools.generate_followups(query, intent, entities, retrieved, session_id)


def llm_generate_complements(
    query: str,
    intent: str,
    entities: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
    session_id: str,
) -> List[str]:
    return _llm_tools.generate_complements(
        query, intent, entities, retrieved, session_id
    )
