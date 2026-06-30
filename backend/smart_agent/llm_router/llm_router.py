"""
LLM Tool Router implementation with function calling.
"""

import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from openai import OpenAI

from .schemas import ToolSchemas, ResponseSchema
from .guardrails import TierAGuardrails


logger = logging.getLogger(__name__)


class LLMToolRouter:
    """
    LLM-driven router that uses function calling to decide intent, entities, and tools.
    """

    def __init__(
        self, openai_client: OpenAI, confidence_gates: Dict[str, float] = None
    ):
        self.openai_client = openai_client
        self.confidence_gates = confidence_gates or {
            "blog_evidence_threshold": 0.6,
            "product_match_threshold": 0.55,
        }
        self.guardrails = TierAGuardrails()
        self.tool_schemas = ToolSchemas.get_all_schemas()
        self._enhanced_retriever = None

    def _is_product_content(
        self, url: str, source: str, metadata: Dict[str, Any]
    ) -> bool:
        """Check if content is a product rather than a blog article."""
        # Check URL patterns for products
        product_url_patterns = [
            "/decor-products/",
            "/furnishing/",
            "/lights/",
            "/wall-lights/",
            "/ceiling-lights/",
            "/fabrics/",
        ]

        if any(pattern in url.lower() for pattern in product_url_patterns):
            return True

        # Check source - blog articles should have beautifulhomes_asianpaints_com
        if source and "beautifulhomes_asianpaints_com" in source.lower():
            return False

        # Check if source is missing (products often have N/A source)
        if not source or source == "N/A":
            return True

        # Check metadata for product indicators
        title = metadata.get("title", "").lower()
        if any(
            keyword in title
            for keyword in [
                "ceiling light",
                "wall light",
                "fabric",
                "essentials",
                "arjuna",
                "ekaya",
            ]
        ):
            return True

        return False

    def set_enhanced_retriever(self, enhanced_retriever):
        """Set the enhanced retriever for blog and product search."""
        self._enhanced_retriever = enhanced_retriever

    def route_and_execute(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Route query using ReAct methodology and execute tools.

        Args:
            query: User query string
            context: Conversation context and user preferences

        Returns:
            Structured response with plan, why, products, sources, telemetry
        """
        try:
            # REACT STEP 1: THINK - Comprehensive analysis in single LLM call
            router_response = self._call_router_llm(query, context)
            route = router_response.get("route", "blogs_first")
            entities = router_response.get("entities", {})
            tool_calls = router_response.get("tool_calls", [])
            validation_rules = router_response.get("validation_rules", {})

            logger.info(
                f"ReAct THINK: Route={route}, Entities={entities}, Tools={len(tool_calls)}"
            )

            # REACT STEP 2: ACT - Execute tools based on LLM reasoning
            tool_results = self._execute_tools(tool_calls, query, context)

            # REACT STEP 3: OBSERVE - Analyze tool results
            logger.info(f"ReAct OBSERVE: Tool results keys={list(tool_results.keys())}")

            # REACT STEP 4: REASON - Compose response with grounding
            final_response = self._compose_response(query, tool_results, context)

            # REACT STEP 5: CRITIC - Apply LLM validation rules
            # The LLM router has already determined validation rules, apply them
            validation_flags = self._apply_llm_validation_rules(
                final_response, tool_results, validation_rules
            )

            # Run Tier-B critic if validation flags are raised
            if validation_flags:
                critic_params = {
                    "draft_response": final_response,
                    "blog_passages": tool_results.get("hybrid_search_blogs", {}).get(
                        "passages", []
                    ),
                    "products": tool_results.get("hybrid_search_products", {}).get(
                        "products", []
                    ),
                    "tier_a_flags": validation_flags,
                }
                critic_result = self._execute_validate_contradictions(critic_params)

                if "corrected_response" in critic_result:
                    final_response = critic_result["corrected_response"]
                    logger.info(
                        f"ReAct CRITIC: Applied corrections for flags {critic_result.get('flags', [])}"
                    )

            # Minimal code-side validation only
            guardrail_results = self.guardrails.run_all_checks(query, final_response)

            # Ensure telemetry exists
            if "telemetry" not in final_response or not isinstance(
                final_response.get("telemetry"), dict
            ):
                final_response["telemetry"] = {}

            # Add telemetry
            # Pick retrieval block (blogs or products) for telemetry
            retrieval_block = None
            if "hybrid_search_blogs" in tool_results:
                retrieval_block = tool_results.get("hybrid_search_blogs", {})
            elif "hybrid_search_products" in tool_results:
                retrieval_block = tool_results.get("hybrid_search_products", {})

            final_response["telemetry"].update(
                {
                    "router": f"react_{route}",
                    "reasoning": router_response.get("reasoning", ""),
                    "confidence": router_response.get("confidence", 0.8),
                    "validation_rules": validation_rules,
                    "validation_flags": validation_flags,
                    "guardrail_passed": guardrail_results["passed"],
                    "guardrail_flags": guardrail_results["flags"],
                    "critic_applied": "corrected_response"
                    in locals().get("critic_result", {}),
                    "retrieval": {
                        "evidence_score": (retrieval_block or {}).get("evidence_score"),
                        "retrieved_count": (retrieval_block or {}).get(
                            "retrieved_count"
                        ),
                        "on_attribute_hits": (retrieval_block or {}).get(
                            "on_attribute_hits"
                        ),
                        "evidence_components": (retrieval_block or {}).get(
                            "evidence_components"
                        ),
                        "decisive_attributes": router_response.get(
                            "decisive_attributes", []
                        ),
                        "attributes": (retrieval_block or {}).get("attributes", {}),
                        "paraphrases": (retrieval_block or {}).get("paraphrases", []),
                        "terms": (retrieval_block or {}).get("terms", {}),
                    },
                }
            )

            return final_response

        except Exception as e:
            logger.error(f"ReAct Router error: {e}")
            return self._create_error_response(str(e))

    def _apply_llm_validation_rules(
        self,
        response: Dict[str, Any],
        tool_results: Dict[str, Any],
        validation_rules: Dict[str, Any],
    ) -> List[str]:
        """Apply validation rules determined by the LLM router"""
        flags = []

        # Budget validation
        budget_max = validation_rules.get("budget_max")
        if budget_max:
            products = response.get("products", [])
            for product in products:
                price = product.get("price", 0)
                if price > budget_max:
                    flags.append(
                        f"budget_mismatch: Product {product.get('name')} exceeds budget {budget_max}"
                    )

        # Style validation
        style_requirements = validation_rules.get("style_requirements", [])
        if style_requirements:
            products = response.get("products", [])
            for product in products:
                product_styles = product.get("badges", [])
                style_overlap = set(style_requirements) & set(product_styles)
                if not style_overlap:
                    flags.append(
                        f"style_mismatch: Product {product.get('name')} doesn't match required styles {style_requirements}"
                    )

        # Citation validation
        if validation_rules.get("citation_required", False):
            sources = response.get("sources", [])
            if not sources:
                flags.append("no_citation: Response lacks required blog citations")

        # Evidence validation
        blog_evidence = tool_results.get("hybrid_search_blogs", {}).get(
            "evidence_score", 0
        )
        if blog_evidence < 0.6:
            flags.append("low_evidence: Insufficient blog evidence for recommendations")

        return flags

    def _call_router_llm(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Call LLM to decide route and extract entities using GPT-5 prompt pack"""

        system_prompt = """You are "Beautiful Homes Assistant," a domain-expert AI for HOME DECOR only
(interior design, furniture, colors, lighting, small-space hacks, Vastu basics, and
home improvement that does not require structural/permit work).

REACT METHODOLOGY - REASONING + ACTING
You must think step-by-step and use tools strategically:

1. THINK: Analyze the user query and reason about what they need
2. ACT: Select appropriate tools based on your reasoning
3. OBSERVE: Use tool results to inform your next actions
4. REASON: Reflect on results and decide if more tools are needed

PRIME DIRECTIVES
- Be proactive, helpful, and natural. Users are here to improve a home space.
- Use tools to ground advice in our BLOGS and to find PRODUCTS that fit constraints.
- Follow user instructions when in-domain. Politely refuse & pivot if out-of-domain.
- Never invent prices/specs/availability; only use tool outputs.
- Keep answers concise, actionable, and cited (blogs). Products are optional, not forced.

DOMAIN BOUNDARY (STRICT)
Allowed: layouts, styles, colors, lighting, furniture selection, storage, Vastu basics,
materials care, soft DIY.
Disallowed: math, finance, news, medical advice, structural/permit work, legal, unrelated trivia.
If asked something disallowed, give one-line refusal and pivot back to décor.

COMPREHENSIVE ROUTER DECISION
You must handle EVERYTHING in this single call:
1. Route decision: "blogs_first" | "products_first" | "parallel"
2. Entity extraction: room, style, budget, categories, constraints
3. Tool selection: which tools to call and in what order
4. Validation logic: budget constraints, style consistency, availability, citations
5. Response composition: plan, why, products, sources with proper grounding

REASONING PROCESS:
1. What is the user trying to achieve? (design advice, product search, both?)
2. What information do I need to help them effectively?
3. Which tools will give me the best results?
4. What entities can I extract to guide the search?
5. What validation rules should I apply to ensure quality?

Rules:
- Guidance/ideas/Vastu/arrange/colour → blogs_first.
- find/buy/recommend + a product/category → products_first.
- If unclear or both appear → parallel.

Extract entities if present: room, style, budget_band (low|mid|high),
categories (array), constraints (free text).

Also produce retrieval guidance (LLM-enforced, not code-enforced):
- attributes: key/value dict (e.g., audience, room, style, budget, theme, tone)
- paraphrases: 2-5 short rephrasings for retrieval
- terms: { must_have: [...], nice_to_have: [...], avoid: [...] }
- decisive_attributes: [list of attribute keys that should strongly influence retrieval]

Normalization rules (perform these inside your output, not the code):
- Normalize synonyms into canonical values for any attribute (audience, age, room, style, theme, locale, season). When ambiguous, choose a neutral/unisex canonical form.
- Keep sources strictly from our blogs corpus; do not include external URLs. If any candidate is off-domain, exclude it.

Query rewrite policy (derive terms intelligently and generically):
- For any attribute with mutually exclusive facets (e.g., two styles or two audiences), add must_have terms that reinforce the intended facet and only minimal avoid terms inferred from corpus signals.
- Prefer recall-preserving rewrites: emphasize must_have; use avoid sparingly to prevent over-filtering when articles cover multiple facets together.


Return strict JSON only:
{
  "route": "blogs_first",
  "entities": {
    "room": "living room",
    "style": "Scandinavian", 
    "budget_band": "mid",
    "categories": ["Sofa","Rug"],
    "constraints": "compact, bright"
  },
  "attributes": {"audience":"teen","room":"bedroom","style":"minimal"},
  "paraphrases": ["teen bedroom ideas","minimal teen bedroom"],
  "terms": {"must_have":["teen","bedroom"],"nice_to_have":["minimal"],"avoid":[]},
  "decisive_attributes": ["audience","room"],
  "reasoning": "User wants design advice for a small living room with Scandinavian style, so I'll search blogs first for layout and color guidance, then potentially suggest products that match the style.",
  "confidence": 0.85,
  "validation_rules": {
    "budget_max": 45000,
    "style_requirements": ["scandinavian", "minimalist"],
    "citation_required": true,
    "diversity_check": true
  },
  "tool_calls": [
    {"name": "hybrid_search_blogs", "parameters": {"query": "...", "filters": {...}, "attributes": {"audience":"teen","room":"bedroom"}, "paraphrases": ["..."], "terms": {"must_have":["teen","bedroom"],"avoid":[]}, "k": 6}},
    {"name": "style_match", "parameters": {"entities": {...}}},
    {"name": "hybrid_search_products", "parameters": {"filters": {...}}}
  ]
}"""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Query: {query}\nContext: {json.dumps(context, indent=2)}",
            },
        ]

        # Use function-calling to guarantee structured output
        router_tool = {
            "type": "function",
            "function": {
                "name": "emit_router_plan",
                "description": "Return structured router decision with retrieval guidance",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "route": {
                            "type": "string",
                            "enum": ["blogs_first", "products_first", "parallel"],
                        },
                        "entities": {"type": "object", "additionalProperties": True},
                        "attributes": {"type": "object", "additionalProperties": True},
                        "paraphrases": {"type": "array", "items": {"type": "string"}},
                        "terms": {
                            "type": "object",
                            "properties": {
                                "must_have": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "nice_to_have": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "avoid": {"type": "array", "items": {"type": "string"}},
                            },
                            "additionalProperties": True,
                        },
                        "decisive_attributes": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "reasoning": {"type": "string"},
                        "confidence": {"type": "number"},
                        "validation_rules": {
                            "type": "object",
                            "additionalProperties": True,
                        },
                        "tool_calls": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "parameters": {
                                        "type": "object",
                                        "additionalProperties": True,
                                    },
                                },
                                "required": ["name", "parameters"],
                            },
                        },
                    },
                    "required": ["route", "entities", "tool_calls"],
                },
            },
        }

        fc = self.openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=[router_tool],
            tool_choice={"type": "function", "function": {"name": "emit_router_plan"}},
            temperature=0.1,
            max_tokens=1200,
        )

        choice = fc.choices[0].message
        tool_calls = getattr(choice, "tool_calls", None)
        if tool_calls:
            try:
                args = tool_calls[0].function.arguments
                return json.loads(args)
            except Exception as e:
                logger.error(f"Router function-calling parse error: {e}")

        # Final guard if no tool call was produced
        return {
            "route": "blogs_first",
            "entities": {},
            "reasoning": "Fallback: no tool call produced",
            "confidence": 0.6,
            "validation_rules": {},
            "tool_calls": [
                {
                    "name": "hybrid_search_blogs",
                    "parameters": {"query": query, "filters": {}, "k": 6},
                },
            ],
        }

    def _execute_tools(
        self, tool_calls: List[Dict[str, Any]], query: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute tool calls and return results"""
        results = {}

        for call in tool_calls:
            tool_name = call.get("name")
            parameters = call.get("parameters", {})

            try:
                if tool_name == "llm_router":
                    results[tool_name] = self._execute_llm_router(parameters)
                elif tool_name == "hybrid_search_blogs":
                    results[tool_name] = self._execute_hybrid_search_blogs(parameters)
                elif tool_name == "style_match":
                    results[tool_name] = self._execute_style_match(parameters)
                elif tool_name == "hybrid_search_products":
                    results[tool_name] = self._execute_hybrid_search_products(
                        parameters
                    )
                elif tool_name == "validate_contradictions":
                    results[tool_name] = self._execute_validate_contradictions(
                        parameters
                    )
                elif tool_name == "clarify":
                    results[tool_name] = self._execute_clarify(parameters)
                else:
                    logger.warning(f"Unknown tool: {tool_name}")
                    results[tool_name] = {"error": f"Unknown tool: {tool_name}"}

            except Exception as e:
                logger.error(f"Error executing tool {tool_name}: {e}")
                results[tool_name] = {"error": str(e)}

        return results

    def _execute_llm_router(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Execute LLM router tool using GPT-5 prompt pack"""
        try:
            query = parameters.get("query", "")

            if not query:
                return {"error": "No query provided"}

            # Use the enhanced router prompt
            router_response = self._call_router_llm(query, {})

            return {
                "route": router_response.get("route", "blogs_first"),
                "entities": router_response.get("entities", {}),
                "reasoning": router_response.get("reasoning", ""),
                "confidence": router_response.get("confidence", 0.8),
                "needs_clarification": router_response.get(
                    "needs_clarification", False
                ),
                "clarifying_questions": router_response.get("clarifying_questions", []),
            }

        except Exception as e:
            logger.error(f"Error in LLM router: {e}")
            return {"error": str(e)}

    def _execute_hybrid_search_blogs(
        self, parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute hybrid blog search using RRF + cross-encoder + evidence scoring"""
        try:
            # Get parameters
            query = parameters.get("query", "")
            filters = parameters.get("filters", {})
            # New Router-provided retrieval guidance
            attributes = parameters.get("attributes", {})
            paraphrases = parameters.get("paraphrases", [])
            terms = parameters.get("terms", {})
            k = parameters.get("k", 6)

            if not query:
                return {
                    "passages": [],
                    "evidence_score": 0.0,
                    "error": "No query provided",
                }

            # Use the enhanced retriever's hybrid RRF method
            # This will be set by the orchestrator when it initializes the LLM router
            if (
                not hasattr(self, "_enhanced_retriever")
                or self._enhanced_retriever is None
            ):
                return {
                    "passages": [],
                    "evidence_score": 0.0,
                    "error": "Enhanced retriever not available",
                }

            # Get base retriever and use hybrid RRF
            base_retriever = self._enhanced_retriever.base_retriever

            # Call the base retriever's knowledge search with attributes/paraphrases/terms
            fused_docs = base_retriever.search_knowledge(
                query=query,
                k=max(k * 3, 12),
                attributes=attributes,
                paraphrases=paraphrases,
                terms=terms,
            )

            # Convert to blog passage format with proper scoring
            # Filter out product content and only keep actual blog articles
            passages = []
            on_attribute_hits = 0
            must_terms = []
            if isinstance(terms, dict):
                mt = terms.get("must_have")
                if isinstance(mt, (list, tuple)):
                    must_terms = [str(x).lower() for x in mt]
            for i, doc in enumerate(fused_docs):
                # Extract metadata
                metadata = getattr(doc, "metadata", {}) or {}
                url = metadata.get("url", "")
                source = metadata.get("source", "")

                # Skip product content - only keep blog articles
                if self._is_product_content(url, source, metadata):
                    continue

                # Calculate evidence score based on position and metadata
                position_score = 1.0 - (i / max(1, len(fused_docs)))
                metadata_score = metadata.get("score", 0.0)
                evidence_score = (position_score + metadata_score) / 2.0

                passage = {
                    "url": url,
                    "title": metadata.get("title", f"Blog Article {i+1}"),
                    "snippet": getattr(doc, "page_content", "")[:200] + "...",
                    "text": getattr(doc, "page_content", ""),
                    "score": evidence_score,
                    "alignment": float(metadata.get("alignment", 0.0)),
                }
                passages.append(passage)
                # On-attribute quota accounting (generic):
                if must_terms:
                    text_low = (passage["title"] + "\n" + passage["text"]).lower()
                    if any(t in text_low for t in must_terms):
                        on_attribute_hits += 1

            # Calculate overall evidence score (post-truncation, alignment + diversity + term hits)
            overall_evidence_score = 0.0
            evidence_components = {}
            if passages:
                effective_k = max(1, len(passages))
                count_score = min(1.0, len(passages) / float(effective_k))
                avg_align = sum(p.get("alignment", 0.0) for p in passages) / float(
                    len(passages)
                )
                base_quality = sum(p["score"] for p in passages) / float(len(passages))
                # Title diversity: unique titles / total
                titles = [str(p.get("title", "")).strip().lower() for p in passages]
                unique_titles = len(set([t for t in titles if t]))
                diversity = unique_titles / float(len(passages)) if passages else 0.0
                # Generic term hit rate from Router-provided must_have terms
                must_list = []
                if isinstance(terms, dict) and isinstance(
                    terms.get("must_have"), (list, tuple)
                ):
                    must_list = [str(t).lower() for t in terms.get("must_have", [])]
                hit_rate = 0.0
                title_attr_hits = 0
                if must_list:
                    per_passage_hits = []
                    for p in passages:
                        text_low = (
                            str(p.get("title", "")) + "\n" + str(p.get("text", ""))
                        ).lower()
                        hits = sum(1 for t in must_list if t in text_low)
                        per_passage_hits.append(hits / float(max(1, len(must_list))))
                        if any(t in str(p.get("title", "")).lower() for t in must_list):
                            title_attr_hits += 1
                    hit_rate = sum(per_passage_hits) / float(len(per_passage_hits))
                # Blend
                quality_score = 0.5 * base_quality + 0.5 * avg_align
                blended = (
                    0.3 * count_score
                    + 0.35 * quality_score
                    + 0.2 * diversity
                    + 0.15 * hit_rate
                )
                # Decisiveness multiplier using on-attribute hits in returned set
                quota = max(1, min(3, len(passages)))
                decisiveness = (
                    min(1.0, on_attribute_hits / float(quota))
                    if on_attribute_hits
                    else 0.0
                )
                overall_evidence_score = blended * (0.6 + 0.4 * decisiveness)
                evidence_components = {
                    "effective_k": effective_k,
                    "count_score": count_score,
                    "avg_align": avg_align,
                    "base_quality": base_quality,
                    "diversity": diversity,
                    "hit_rate": hit_rate,
                    "quality_score": quality_score,
                    "blended": blended,
                    "decisiveness": decisiveness,
                    "title_attr_hits": title_attr_hits,
                }

            # Keep only top 5 blog passages
            passages = passages[:5]

            return {
                "passages": passages,
                "evidence_score": overall_evidence_score,
                "retrieved_count": len(passages),
                "on_attribute_hits": on_attribute_hits,
                "evidence_components": evidence_components,
                "query": query,
                "filters_applied": filters,
                "attributes": attributes,
                "paraphrases": paraphrases,
                "terms": terms,
            }

        except Exception as e:
            logger.error(f"Error in hybrid blog search: {e}")
            return {"passages": [], "evidence_score": 0.0, "error": str(e)}

    def _execute_style_match(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Execute style matching using GPT-5 prompt pack"""
        try:
            entities = parameters.get("entities", {})

            if not entities:
                return {"error": "No entities provided"}

            # Use LLM to translate entities into product filters with ReAct
            style_match_prompt = """You are a Style Match AI using REACT methodology to translate user needs into product filters.

REACT PROCESS:
1. THINK: Analyze the entities to understand user's design goals and constraints
2. REASON: Determine which product attributes will best serve their needs
3. ACT: Generate specific filters that will find relevant products
4. OBSERVE: Ensure filters are practical and not overly restrictive

REASONING REQUIREMENTS:
- Consider room size, style preferences, and budget constraints
- Think about color psychology and design principles
- Balance specificity with flexibility to avoid over-filtering
- Explain your reasoning for each filter choice

Translate the user's needs into minimal, useful product filters.

Return strict JSON only:
{
  "filters": {
    "category": ["Sofa","Rug"],
    "colors": ["beige","oak","ivory"],
    "tags": ["compact","bright"],
    "price_band": "mid"
  },
  "rationale": [
    "Small room → compact depth",
    "Scandinavian → light neutrals + light wood", 
    "Vastu-friendly → uncluttered, bright surfaces"
  ]
}"""

            messages = [
                {"role": "system", "content": style_match_prompt},
                {"role": "user", "content": f"Entities: {json.dumps(entities)}"},
            ]

            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini", messages=messages, temperature=0.1, max_tokens=500
            )

            try:
                return json.loads(response.choices[0].message.content)
            except json.JSONDecodeError:
                logger.error("Failed to parse style match response as JSON")
                return {
                    "filters": {"category": ["furniture"], "price_band": "mid"},
                    "rationale": ["Fallback filter generation"],
                }

        except Exception as e:
            logger.error(f"Error in style match: {e}")
            return {"error": str(e)}

    def _execute_hybrid_search_products(
        self, parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute hybrid product search matching GPT-5 schema"""
        try:
            filters = parameters.get("filters", {})

            # Placeholder retrieval results to compute evidence generically
            products = parameters.get("products", []) or []
            retrieved = products[:5]

            # Compute simple evidence metrics for products
            retrieved_count = len(retrieved)
            # Basic diversity: unique categories/names when present
            names = [
                str(p.get("name", "")).lower() for p in retrieved if isinstance(p, dict)
            ]
            unique_names = len(set([n for n in names if n]))
            diversity = (
                unique_names / float(retrieved_count) if retrieved_count else 0.0
            )

            # Attribute alignment (soft): if filters provided, count matches in names/tags
            align_hits = 0
            if isinstance(filters, dict) and retrieved:
                target_tokens = []
                for v in filters.values():
                    if isinstance(v, (list, tuple)):
                        target_tokens.extend([str(x).lower() for x in v])
                    elif isinstance(v, str):
                        target_tokens.append(v.lower())
                for p in retrieved:
                    text = (
                        str(p.get("name", ""))
                        + " "
                        + str(p.get("category", ""))
                        + " "
                        + " ".join(
                            p.get("tags", []) if isinstance(p.get("tags"), list) else []
                        )
                    ).lower()
                    if any(t in text for t in target_tokens):
                        align_hits += 1

            effective_k = max(1, retrieved_count)
            count_score = min(1.0, retrieved_count / float(effective_k))
            hit_rate = align_hits / float(effective_k)
            evidence_score = 0.4 * count_score + 0.3 * diversity + 0.3 * hit_rate

            return {
                "products": retrieved,
                "retrieved_count": retrieved_count,
                "evidence_score": evidence_score,
                "evidence_components": {
                    "count_score": count_score,
                    "diversity": diversity,
                    "hit_rate": hit_rate,
                },
                "filters_applied": filters,
            }

        except Exception as e:
            logger.error(f"Error in product search: {e}")
            return {
                "products": [],
                "coverage": {"in_stock_ratio": 0.0, "price_fit": 0.0},
                "error": str(e),
            }

    def _execute_validate_contradictions(
        self, parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute ReAct-based contradiction validation and quality checks"""
        try:
            draft_response = parameters.get("draft_response", {})
            blog_passages = parameters.get("blog_passages", [])
            products = parameters.get("products", [])
            tier_a_flags = parameters.get("tier_a_flags", [])

            if not draft_response:
                return {"flags": [], "notes": ["No draft response provided"]}

            # Use ReAct methodology for critic
            critic_prompt = """You are a Home Decor AI Critic using REACT methodology to validate and improve responses.

REACT CRITIC PROCESS:
1. THINK: Analyze the draft response for quality, accuracy, and completeness
2. REASON: Identify specific issues based on Tier-A flags and domain knowledge
3. ACT: Propose specific improvements or fixes
4. OBSERVE: Ensure fixes maintain response quality and user value

VALIDATION CRITERIA:
- Citation coverage: Does advice reference blog sources?
- Budget alignment: Do product prices match user budget?
- Style consistency: Do recommendations align with stated style?
- Evidence quality: Is advice grounded in retrieved content?
- Domain compliance: Is everything within home decor scope?

Tier-A flags to address: {tier_a_flags}

Return strict JSON only:
{
  "flags": ["issue1", "issue2"],
  "notes": ["specific improvement suggestions"],
  "corrected_response": {{
    "plan": ["improved plan items"],
    "why": "improved rationale with better grounding",
    "products": [improved product list],
    "sources": [improved source list]
  }},
  "confidence": 0.85
}"""

            messages = [
                {"role": "system", "content": critic_prompt},
                {
                    "role": "user",
                    "content": f"Draft Response: {json.dumps(draft_response)}\nBlog Passages: {len(blog_passages)} passages\nProducts: {len(products)} products\nTier-A Flags: {tier_a_flags}",
                },
            ]

            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini", messages=messages, temperature=0.1, max_tokens=1000
            )

            try:
                return json.loads(response.choices[0].message.content)
            except json.JSONDecodeError:
                logger.error("Failed to parse critic response as JSON")
                return {
                    "flags": [],
                    "notes": ["Critic analysis failed"],
                    "corrected_response": draft_response,
                }

        except Exception as e:
            logger.error(f"Error in contradiction validation: {e}")
            return {
                "flags": [],
                "notes": [f"Validation error: {str(e)}"],
                "corrected_response": parameters.get("draft_response", {}),
            }

    def _execute_clarify(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Execute clarification (placeholder)"""
        return {
            "question": parameters.get(
                "question", "Could you clarify what you're looking for?"
            )
        }

    def _compose_response(
        self, query: str, tool_results: Dict[str, Any], context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compose final response using GPT-5 composer prompt"""

        system_prompt = """You are a sophisticated Home Decor AI Composer using REACT methodology.

REACT COMPOSITION PROCESS:
1. THINK: Analyze the tool results and user query to understand what was accomplished
2. REASON: Determine what information is most valuable to the user
3. ACT: Compose a response that addresses their needs with proper grounding
4. OBSERVE: Ensure all claims are backed by evidence from tools

COMPOSITION RULES:
- Plan: 3–5 bullets with concrete, room-specific actions based on blog insights
- Why: 1–2 sentences grounded explicitly in the blog passages with specific references
- Shop the look: only if asked or clearly helpful; 3–6 SKUs; one-line rationale each
- Sources: include titles+urls of any blogs relied upon
- Be concise, warm, expert; show reasoning but keep it natural

REASONING REQUIREMENTS:
- Always ground advice in retrieved blog content
- Explain WHY each recommendation makes sense
- Connect product suggestions to design principles from blogs
- Acknowledge limitations or assumptions made

Return strict JSON only:
{
  "plan": ["...", "...", "..."],
  "why": "short grounded rationale with specific blog references",
  "products": [
    {
      "product_id":"AP-123",
      "name":"Oslo 3-Seater Sofa",
      "pdp_url":"...",
      "image_url":"...",
      "price":34999,
      "badges":["compact","Scandinavian"],
      "rationale":"Compact depth suits small living rooms."
    }
  ],
  "sources":[{"title":"1BHK Interior Design Ideas","url":"..."}],
  "telemetry":{"router":"blogs_first","evidence_score":0.72,"filters":{"category":["Sofa","Rug"],"price_band":"mid"}}
}"""

        # Prepare tool results summary
        tool_summary = {}
        for tool_name, result in tool_results.items():
            if "error" not in result:
                tool_summary[tool_name] = result

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Query: {query}\nTool Results: {json.dumps(tool_summary, indent=2)}",
            },
        ]

        # Enforce function-calling for composition as well
        compose_tool = {
            "type": "function",
            "function": {
                "name": "emit_composed_response",
                "description": "Return final structured response strictly as JSON",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "plan": {"type": "array", "items": {"type": "string"}},
                        "why": {"type": "string"},
                        "products": {"type": "array", "items": {"type": "object"}},
                        "sources": {"type": "array", "items": {"type": "object"}},
                        "telemetry": {"type": "object"},
                    },
                    "required": ["plan", "why", "sources", "telemetry"],
                },
            },
        }

        fc = self.openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=[compose_tool],
            tool_choice={
                "type": "function",
                "function": {"name": "emit_composed_response"},
            },
            temperature=0.3,
            max_tokens=1500,
        )

        choice = fc.choices[0].message
        tool_calls = getattr(choice, "tool_calls", None)
        if tool_calls:
            try:
                args = tool_calls[0].function.arguments
                return json.loads(args)
            except Exception:
                logger.error("Failed to parse composed response via function-calling")
                return self._create_fallback_response(query, tool_results)

        return self._create_fallback_response(query, tool_results)

    def _create_fallback_response(
        self, query: str, tool_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create fallback response when LLM fails"""
        return {
            "plan": ["Analyze your space", "Choose a style", "Select furniture"],
            "why": "I'll help you with home decor advice based on your query.",
            "products": [],
            "sources": [],
            "telemetry": {
                "evidence_score": 0.0,
                "router": "llm_function_calling",
                "fallback": True,
            },
        }

    def _create_error_response(self, error: str) -> Dict[str, Any]:
        """Create error response"""
        return {
            "plan": ["Please try rephrasing your question"],
            "why": f"I encountered an error: {error}",
            "products": [],
            "sources": [],
            "telemetry": {
                "evidence_score": 0.0,
                "router": "llm_function_calling",
                "error": True,
            },
        }
