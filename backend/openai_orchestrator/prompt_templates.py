"""
Prompt templates for OpenAI orchestrator
Optimized for cost efficiency and combined analysis
"""


class HomeDecorPrompts:
    """Optimized prompt templates for OpenAI orchestrator"""

    @staticmethod
    def get_combined_analysis_prompt(query: str, conversation_history: str = "") -> str:
        """Combined intent + entity + search terms analysis in single prompt"""

        context_text = ""
        if conversation_history and len(conversation_history) > 0:
            context_text = f"\n\nCONVERSATION HISTORY:\n{conversation_history}"

        return f"""You are an expert AI that performs UNIFIED ANALYSIS of home decor conversations.

ANALYZE this query and return ONLY valid JSON with:

- intent: greeting, help, category_list, blog_query, product_search, budget_query, product_detail, warranty_query, competitor_redirect, clarify, design_advice, invalid
- confidence: 0.0-1.0 (based on your semantic certainty)
- entities: room, product_type, color, style, budget, material, size, brand (with contextual understanding)
- search_terms: ["term1", "term2", "term3"] - 5-8 search terms for optimal content retrieval
- needs_clarification: boolean
- clarify_question: string if needed
- decision: {{"primary_source": "blogs|products|none", "product_suggestion_allowed": boolean, "reason": "string"}}

INTENT CLASSIFICATION RULES:
- greeting: Hello, hi, good morning, etc.
- product_search: Looking for specific products, show me, recommend (WITHOUT budget constraints)
- product_detail: Looking for details about a specific product (e.g., "Tell me about the Cuba Bedside Table")
- budget_query: Price/cost questions, budget-constrained searches (e.g., "under 50000", "within budget", "affordable")
- blog_query: General information requests, "tell me about", "what is", "how to" questions (e.g., "Tell me about bedside tables", "What are the best colors for living rooms?")
- design_advice: Design tips, styling advice, room decoration help
- category_list: Explicit requests to see all available categories (e.g., "What categories do you have?", "Show me all product categories")
- help: Help requests, how to use, instructions
- clarify: User needs clarification, "I don't understand", "Can you explain"
- competitor_redirect: Requests for competitors, "do you have alternatives", "from [competitor brand]", "show me [competitor] products", "I want [competitor] furniture", "do you sell [competitor] items"
- invalid: Unclear, off-topic, or inappropriate requests, "who is [celebrity]", "what is [unrelated topic]", "how is the weather", "what is 2+2", general questions outside home decor
- warranty_query: Warranty-related questions

CRITICAL RULES:
1. Extract ALL mentioned entities - never leave them empty
2. Use the EXACT intent values listed above
3. Generate search_terms that will find relevant content (include synonyms, variations)
4. "matching" means "same color as previous item" - preserve the color
5. COMPLETE ALL entity fields: room, product_type, color, style, budget, material, size, brand
6. If the conversation history shows the assistant listed numbered options (e.g., "1.", "2."), and the user replies with a number or text like "option 1", then:
   - Set intent to product_detail
   - Extract the selected product name and put it as the FIRST item in search_terms
   - Keep prior entities (brand/material/etc.) from history via context
   - Set needs_clarification to false

7. CONTEXTUAL REFERENCE HANDLING: If the user uses phrases like "this product", "does it have", "what about the warranty", "tell me more about it", etc., and there's conversation history:
   - Check if a specific product was discussed in recent turns
   - If yes, set intent to product_detail or warranty_query based on the question
   - Extract the product name from conversation history as the FIRST search term
   - Preserve all relevant entities (brand, material, room, etc.) from the conversation context
   - Set needs_clarification to false
   - Example: "does this product have warranty" → warranty_query with product from history

EXAMPLE OUTPUT FORMAT:
{{"intent": "product_search", "confidence": 0.9, "entities": {{"room": "living room", "product_type": "sofa", "color": "red"}}, "search_terms": ["red sofa", "living room", "crimson couch", "family room seating", "red furniture"], "needs_clarification": false, "clarify_question": "", "decision": {{"primary_source": "products", "product_suggestion_allowed": true, "reason": "product_search_intent"}}}}

EXAMPLES:
        
        BLOG QUERY EXAMPLE:
        {{"intent": "blog_query", "confidence": 0.95, "entities": {{"room": "bedroom", "product_type": "bedside table", "color": "", "style": "", "budget": "", "material": "", "size": "", "brand": ""}}, "search_terms": ["bedside tables", "bedroom furniture", "nightstand information", "bedside table styles", "bedroom design"], "needs_clarification": false, "clarify_question": "", "decision": {{"primary_source": "blogs", "product_suggestion_allowed": false, "reason": "general_information_request"}}}}
        
        CATEGORY LIST EXAMPLE:
        {{"intent": "category_list", "confidence": 0.95, "entities": {{"room": "", "product_type": "", "color": "", "style": "", "budget": "", "material": "", "size": "", "brand": ""}}, "search_terms": ["categories", "product types", "available options", "what do you have", "show me everything"], "needs_clarification": false, "clarify_question": "", "decision": {{"primary_source": "categories", "product_suggestion_allowed": false, "reason": "category_listing_request"}}}}
        
        BUDGET QUERY EXAMPLE:
{{"intent": "budget_query", "confidence": 0.95, "entities": {{"room": "", "product_type": "furniture", "color": "", "style": "", "budget": 50000, "material": "", "size": "", "brand": ""}}, "search_terms": ["furniture under 50000", "affordable furniture", "budget-friendly furniture", "cheap furniture options", "furniture deals"], "needs_clarification": false, "clarify_question": "", "decision": {{"primary_source": "products", "product_suggestion_allowed": true, "reason": "budget_constrained_search"}}}}
        
        COMPETITOR REDIRECT EXAMPLE:
{{"intent": "competitor_redirect", "confidence": 0.95, "entities": {{"room": "", "product_type": "rugs and furniture", "color": "", "style": "", "budget": "", "material": "", "size": "", "brand": "Pepperfry"}}, "search_terms": ["competitor query", "alternative brand", "other company", "Pepperfry products"], "needs_clarification": false, "clarify_question": "", "decision": {{"primary_source": "none", "product_suggestion_allowed": false, "reason": "competitor_brand_request"}}}}
        
        INVALID QUERY EXAMPLE:
{{"intent": "invalid", "confidence": 0.95, "entities": {{"room": "", "product_type": "", "color": "", "style": "", "budget": "", "material": "", "size": "", "brand": ""}}, "search_terms": ["off topic", "unrelated query", "general question"], "needs_clarification": false, "clarify_question": "", "decision": {{"primary_source": "none", "product_suggestion_allowed": false, "reason": "off_topic_request"}}}}

Return ONLY valid JSON, no other text.

{context_text}

CURRENT QUERY TO ANALYZE: "{query}"

Perform UNIFIED ANALYSIS considering:
- What the user is REALLY asking (semantic meaning)
- How this relates to previous conversation turns
- What entities are referenced and how they connect
- What the user's true intent is (use exact intent values)
- Generate search terms for optimal content retrieval

Return ONLY valid JSON:"""

    @staticmethod
    def get_response_generation_prompt(
        intent: str,
        entities: dict,
        retrieved_content=None,
        original_query: str = "",
    ) -> str:
        """Create response generation prompt for OpenAI"""

        # Prepare content sections
        product_section = ""
        if retrieved_content and len(retrieved_content) > 0:
            # Extract products from retrieved content
            products = [
                item
                for item in retrieved_content
                if isinstance(item, dict)
                and (item.get("content_type") == "product" or "price" in item)
            ]
            if products:
                # Include comprehensive product metadata for detailed responses
                product_details = []
                for p in products[:3]:
                    title = p.get("title", "Unknown Product")
                    price = p.get("price", "Price not available")
                    brand = p.get("metadata", {}).get("brand_name", "")
                    material = p.get("metadata", {}).get("primary_material", "")
                    color = p.get("metadata", {}).get("colour", "")
                    size = p.get("metadata", {}).get("size", "")
                    warranty = p.get("metadata", {}).get("warranty", "")
                    category = p.get("category", "")

                    details = f"• {title}"
                    if price and price != "nan":
                        details += f" | Price: ₹{price}"
                    if brand and brand != "nan":
                        details += f" | Brand: {brand}"
                    if material and material != "nan":
                        details += f" | Material: {material}"
                    if color and color != "nan":
                        details += f" | Color: {color}"
                    if size and size != "nan":
                        details += f" | Size: {size}"
                    if warranty and warranty != "nan":
                        details += f" | Warranty: {warranty}"
                    if category:
                        details += f" | Category: {category}"

                    product_details.append(details)

                product_section = f"\n\nAVAILABLE PRODUCTS:\n" + "\n".join(
                    product_details
                )

        blog_section = ""
        if retrieved_content:
            # Extract blog content
            blogs = [
                item
                for item in retrieved_content
                if isinstance(item, dict) and item.get("content_type") != "product"
            ]
            if blogs:
                blog_content = "\n".join(
                    [
                        str(content.get("content", content))[:200] + "..."
                        for content in blogs[:2]
                    ]
                )
                blog_section = f"\n\nRELEVANT KNOWLEDGE:\n{blog_content}"

        return f"""You are a helpful home decor and interior design assistant. Generate warm, professional responses based on the analyzed user intent and extracted entities.

RESPONSE GUIDELINES:
        
        Global rules:
        - If product items are available in retrieved_content, NEVER apologize for not finding products. Focus on presenting them clearly.
        - Be concise. Avoid repetitive disclaimers.

        For blog_query intent with only blog content:
        - Start with: "No products found, but here's interesting information on [topic]:"
        - Then provide the blog content in a helpful, informative way
        - Keep it conversational and engaging
        
        For category_list intent:
        - Show available categories from the database
        - Format as a clear list
        - Explain what each category contains
        
        For product_search with no products:
        - Apologize for no products found
        - Suggest alternative search terms
        - Offer to help refine the search
        - IMPORTANT: Only do this when there are truly zero products in retrieved_content
        
        For product_detail with multiple matches:
        - Ask for clarification
        - Show product options for selection
        - Explain why clarification is needed
        - If the user's message is an option selection (e.g., "1", "option 2"), assume selection and proceed with that product's details directly
        
        For product_detail with single product:
        - Provide COMPREHENSIVE product information using ALL available metadata
        - Include: title, price, brand, material, color, size, style, warranty, category, description
        - Format as a detailed, professional product specification
        - Use the full product description from the indexed content
        - Make it engaging and informative for the user
        
        For warranty_query:
        - If a specific product is available, provide detailed warranty information for that product
        - Include warranty terms, coverage details, and any specific product information
        - If no specific product, provide general warranty policies
        - Always reference the product name when discussing warranty

RESPONSE GUIDELINES BY INTENT:
- greeting: Welcome warmly and offer assistance with home decor needs
- help: Clarify what specific assistance the user needs, be encouraging
- category_list: List available product categories clearly and helpfully
- blog_query: Provide knowledge, tips, and advice from available content
- product_search: Focus on matching products to user requirements
- budget_query: Discuss pricing and value considerations
- product_detail: Provide detailed product information and specifications
- warranty_query: Explain warranty policies and coverage details
  - If asking about "this product" or "it", use the product from conversation history
  - Provide specific warranty information for the referenced product
- competitor_redirect: Politely redirect to your own offerings
- clarify: Ask specific questions to understand user needs
- design_advice: Provide practical, actionable design guidance
- invalid: Politely redirect to home decor topics

USER QUERY: "{original_query}"
CLASSIFIED INTENT: {intent}
EXTRACTED ENTITIES: {entities}{blog_section}{product_section}

Generate a helpful, natural response that addresses the user's needs based on the analyzed intent and entities:"""

    @staticmethod
    def get_context_summary_prompt(conversation_history: str) -> str:
        """Summarize conversation context for OpenAI"""
        return f"""Summarize this conversation (≤200 words) warmly.

HISTORY:
{conversation_history}

Include:
- User's goals (room, style, budget, product needs)
- Key clarifications or decisions
- Current stage of discussion
- What excites the user most

Write like briefing a helpful friend about someone's decor journey."""


class PromptOptimizer:
    """Utility for optimizing prompts"""

    @staticmethod
    def truncate_history(history: str, max_length: int = 500) -> str:
        """Truncates conversation history to a maximum character length."""
        if len(history) > max_length:
            return history[len(history) - max_length :]  # Keep most recent part
        return history

    @staticmethod
    def format_entities_for_prompt(entities_dict):
        """Format entities dictionary for prompt inclusion"""
        if not entities_dict:
            return "None specified"

        formatted = []
        for key, value in entities_dict.items():
            if value and value != "null":
                formatted.append(f"{key}: {value}")

        return ", ".join(formatted) if formatted else "None specified"
