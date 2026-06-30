"""
API endpoint for testing the conversational agent.
This provides a simple endpoint to test the new conversational approach.
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Dict, Any, Optional, Generator
import sys
import os
import json
import asyncio

# Add the backend directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables first
from env_loader import load_environment_vars

load_environment_vars()

from smart_agent.conversational_integration import create_conversational_integration

# Global conversational integration instance
conversational_integration = None


def initialize_conversational_agent(existing_tools: Dict[str, Any]):
    """Initialize the conversational agent with existing tools"""
    global conversational_integration
    conversational_integration = create_conversational_integration(existing_tools)
    print("[ConversationalEndpoint] Conversational agent initialized")


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    message: str
    follow_up_questions: list = []
    confidence: float = 0.0
    thinking: str = ""
    sources_used: list = []
    products: list = []
    conversation_context: Dict[str, Any] = {}


# Create router
router = APIRouter()


@router.post("/conversational-chat", response_model=ChatResponse)
async def conversational_chat(request: ChatRequest):
    """
    Chat endpoint using the conversational agent.
    This provides a natural, reasoning-based conversation experience.
    """
    global conversational_integration

    if not conversational_integration:
        raise HTTPException(
            status_code=500,
            detail="Conversational agent not initialized. Please initialize with existing tools first.",
        )

    try:
        # Process the message
        response = conversational_integration.process_message(
            request.message, request.session_id
        )

        return ChatResponse(
            message=response.get("message", "I'm here to help!"),
            follow_up_questions=response.get("follow_up_questions", []),
            confidence=response.get("confidence", 0.0),
            thinking=response.get("thinking", ""),
            sources_used=response.get("sources_used", []),
            products=response.get("products", []),
            conversation_context=response.get("conversation_context", {}),
        )

    except Exception as e:
        print(f"[ConversationalEndpoint] Error: {e}")
        raise HTTPException(
            status_code=500, detail=f"Error processing message: {str(e)}"
        )


@router.post("/conversational-chat-stream")
async def conversational_chat_stream(request: ChatRequest):
    """
    Stream chat with the conversational agent.
    This provides a real-time streaming experience like ChatGPT.
    """
    global conversational_integration

    if not conversational_integration:
        raise HTTPException(
            status_code=500,
            detail="Conversational agent not initialized. Please initialize with existing tools first.",
        )

    async def generate_stream():
        try:
            # Step 1: Send thinking process
            yield f"data: {json.dumps({'type': 'thinking', 'content': 'Analyzing your request...'})}\n\n"
            await asyncio.sleep(0.5)

            # Step 2: Send data retrieval status
            yield f"data: {json.dumps({'type': 'data_retrieval', 'content': 'Searching our knowledge base...'})}\n\n"
            await asyncio.sleep(0.3)

            # Step 3: Process the message
            response = conversational_integration.process_message(
                request.message, request.session_id
            )

            # Step 4: Stream the main response (faster, larger chunks)
            message = response.get("message", "")
            for i in range(0, len(message), 36):  # Larger chunk size for speed
                chunk = message[i : i + 36]
                yield f"data: {json.dumps({'type': 'message_chunk', 'content': chunk})}\n\n"
                await asyncio.sleep(0.015)

            # Step 5: Stream sources
            sources = response.get("sources_used", [])
            for source in sources:
                yield f"data: {json.dumps({'type': 'source', 'content': source})}\n\n"
                await asyncio.sleep(0.08)

            # Step 6: Stream follow-up questions
            questions = response.get("follow_up_questions", [])
            for question in questions:
                yield f"data: {json.dumps({'type': 'question', 'content': question})}\n\n"
                await asyncio.sleep(0.12)

            # Step 7: Send final response
            yield f"data: {json.dumps({'type': 'complete', 'response': response})}\n\n"

        except Exception as e:
            print(f"[ConversationalEndpoint] Streaming error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return StreamingResponse(
        generate_stream(),
        media_type="text/plain",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.get("/conversational-context/{session_id}")
async def get_conversation_context(session_id: str):
    """Get the conversation context for a session"""
    global conversational_integration

    if not conversational_integration:
        raise HTTPException(
            status_code=500, detail="Conversational agent not initialized"
        )

    context = conversational_integration.get_conversation_context(session_id)

    if not context:
        return {"message": "No conversation context found for this session"}

    return {
        "session_id": context.session_id,
        "conversation_history": context.conversation_history,
        "user_preferences": context.user_preferences,
        "current_topic": context.current_topic,
        "clarification_needed": context.clarification_needed,
    }


@router.delete("/conversational-context/{session_id}")
async def clear_conversation(session_id: str):
    """Clear conversation history for a session"""
    global conversational_integration

    if not conversational_integration:
        raise HTTPException(
            status_code=500, detail="Conversational agent not initialized"
        )

    conversational_integration.clear_conversation(session_id)
    return {"message": f"Conversation cleared for session {session_id}"}


@router.get("/conversational-health")
async def health_check():
    """Health check for the conversational agent"""
    global conversational_integration

    if not conversational_integration:
        return {
            "status": "unhealthy",
            "message": "Conversational agent not initialized",
        }

    return {
        "status": "healthy",
        "message": "Conversational agent is ready",
        "active_sessions": len(conversational_integration.session_contexts),
    }
