from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import os
import uuid
from env_loader import load_environment_vars
from rag.retriever import ExcelRetriever
from orchestrator_factory import OrchestratorFactory
from openai_orchestrator.enhanced_retriever import EnhancedRetriever
from smart_agent.planning.tools import build_default_toolset
from smart_agent.planning.orchestrator import (
    PlannerExecutorCriticOrchestrator,
)
from smart_agent.planning.llm_tools import (
    llm_analyze,
    llm_generate_response_stream,
)
from conversational_endpoint import (
    router as conversational_router,
    initialize_conversational_agent,
)
from fastapi.responses import StreamingResponse

# Response type classification now handled by response_contract, response_type_classifier
from typing import Optional
import time
import datetime

# Setup logging for intent classification
# from logging_config import setup_intent_classification_logging

# Load environment variables (ensure .env takes precedence over OS)
load_environment_vars()

# Debug flag - set to True to enable verbose logging
DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() == "true"

# Import config after loading environment variables
from config import (
    get_openai_key,
    validate_openai_key,
    ORCHESTRATOR_TYPE,
    ORCHESTRATOR_CONFIGS,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# Validate OpenAI API key
if not validate_openai_key():
    raise ValueError(
        "Missing or invalid OpenAI API Key. Please set OPENAI_API_KEY in your environment or .env file."
    )

OPENAI_API_KEY = get_openai_key()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    # Startup
    print("🚀 Starting backend initialization...")

    # Initialize orchestrator based on configuration
    print(f"🎯 Initializing {ORCHESTRATOR_TYPE} orchestrator...")
    try:
        # Preload heavy components to avoid first-request latency
        retriever.preload_cross_encoder()
        print("🧠 Cross-encoder reranker preloaded")
    except Exception:
        pass

    print("🎯 Backend ready to serve requests!")

    yield

    # Shutdown
    print("🛑 Shutting down backend...")


app = FastAPI(lifespan=lifespan)

# Allow CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include conversational router
app.include_router(conversational_router, prefix="/api/v1")


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


# Initialize retriever and agentic orchestrator at startup
retriever = ExcelRetriever(DATA_DIR, OPENAI_API_KEY)
enhanced_retriever = EnhancedRetriever(retriever)

# Build agentic toolset and orchestrator (Planner → Executor → Critic)
toolset = build_default_toolset(enhanced_retriever)
# Reduce retries to avoid doubling latency during tuning; can re-enable later
orchestrator = PlannerExecutorCriticOrchestrator(toolset=toolset, max_retries=0)

print("✅ Agentic Orchestrator initialized successfully")

# Initialize conversational agent with existing tools
initialize_conversational_agent(toolset)
print("✅ Conversational Agent initialized successfully")

# Store last attempt artifacts for debugging
LAST_ATTEMPT: dict | None = None


def debug_log(message: str, data: any = None):
    """Conditional debug logging - only logs when DEBUG_MODE is True"""
    if DEBUG_MODE:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if data:
            print(f"[{timestamp}] 🔍 DEBUG: {message}")
            print(f"[{timestamp}] 🔍 DEBUG DATA: {data}")
        else:
            print(f"[{timestamp}] 🔍 DEBUG: {message}")


import json


@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    start_time = time.time()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"[{timestamp}] Received chat request: {request.message}")
    user_message = request.message

    try:
        print(f"[{timestamp}] Calling Agentic Orchestrator...")

        # Use client-provided session_id (frontend always provides one)
        session_id = request.session_id
        if not session_id:
            print(f"[{timestamp}] WARNING: No session_id provided by frontend")
            session_id = "fallback_session"
        else:
            print(f"[{timestamp}] Using frontend session ID: {session_id}")

        # Pass session_id for proper conversation context management (history is managed server-side)
        orchestrator_result = orchestrator.run(
            query=user_message, session_id=session_id, conversation_history=""
        )
        print(f"[{timestamp}] Agentic Orchestrator completed successfully")
        # Capture last attempt for debugging
        try:
            global LAST_ATTEMPT
            attempts = (orchestrator_result or {}).get("attempts") or []
            LAST_ATTEMPT = attempts[-1] if attempts else None
            if LAST_ATTEMPT:
                art = LAST_ATTEMPT.get("artifacts", {})
                logs = art.get("logs", [])
                retrieved = art.get("retrieved_content", []) or []
                first_titles = []
                for it in retrieved[:2]:
                    t = it.get("title") or it.get("metadata", {}).get("title")
                    if t:
                        first_titles.append(str(t))
                print(f"[debug] logs={logs}")
                print(f"[debug] retrieved_count={len(retrieved)} titles={first_titles}")
        except Exception:
            pass

    except Exception as e:
        end_time = time.time()
        response_time = end_time - start_time
        print(f"[{timestamp}] Error in Agentic Orchestrator: {e}")
        print(f"[{timestamp}] Response time: {response_time:.2f} seconds")
        import traceback

        traceback.print_exc()
        result = {
            "response": "Sorry, I encountered an error processing your request.",
            "type": "text",
        }
        print(f"[{timestamp}] Returning error result: {result}")
        return result

    end_time = time.time()
    response_time = end_time - start_time

    # Transform orchestrator result into frontend AIResponse shape
    ai_response = _build_frontend_response(
        orchestrator_result, user_message, response_time, session_id
    )

    # Log response summary
    print(
        f"[{timestamp}] Response summary: type={ai_response['response_type']}, time={response_time:.2f}s"
    )

    # Debug logging (only when DEBUG_MODE is True)
    debug_log("Full AI response", ai_response)

    return ai_response


@app.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest):
    """Progressively stream the assistant response text to the frontend."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    user_message = request.message
    session_id = request.session_id or "fallback_session"

    # Run the agentic planner/executor to get retrieval context and analysis
    result = orchestrator.run(
        query=user_message, session_id=session_id, conversation_history=""
    )
    artifacts = (
        (result or {}).get("attempts", [{}])[-1].get("artifacts", {}) if result else {}
    )
    analysis = artifacts.get("analysis") or {}
    entities = analysis.get("entities") or {}
    retrieved = artifacts.get("retrieved_content") or []
    intent = analysis.get("intent") or "blog_query"

    def token_stream():
        try:
            yield ""  # kick off response immediately
            for chunk in llm_generate_response_stream(
                user_message, intent, entities, retrieved, session_id
            ):
                yield chunk
        except Exception as e:
            yield "Sorry, streaming is temporarily unavailable."

    return StreamingResponse(token_stream(), media_type="text/plain")


def _build_frontend_response(
    orchestrator_result: dict, query: str, response_time: float, session_id: str
) -> dict:
    """Map orchestrator payload to frontend AIResponse structure using new response contract."""

    # Use the new response contract builder
    from response_contract import build_frontend_response

    # If coming from agentic orchestrator, unwrap the final attempt's frontend-ready payload
    try:
        if isinstance(orchestrator_result, dict) and "attempts" in orchestrator_result:
            attempts = orchestrator_result.get("attempts") or []
            last = attempts[-1] if attempts else {}
            artifacts = last.get("artifacts", {}) if isinstance(last, dict) else {}
            final_response = artifacts.get("final_response")
            # Prefer the fully built final_response if present
            if isinstance(final_response, dict) and final_response:
                # If already in unified ResponseBuilder shape, pass through
                if (
                    "content_items" in final_response
                    or "enhancements" in final_response
                ):
                    final_response.setdefault("session_id", session_id)
                    final_response.setdefault("query", query)
                    return final_response
                # Else map via legacy builder
                return build_frontend_response(
                    orchestrator_result=final_response,
                    query=query,
                    response_time=response_time,
                    session_id=session_id,
                )
            # Fallback to response_text with minimal wrapper
            response_text = artifacts.get("response_text") or ""
            minimal = {
                "response_type": "text",
                "intent": (artifacts.get("analysis") or {}).get("intent", "unknown"),
                "entities": (artifacts.get("analysis") or {}).get("entities", {}),
                "message": response_text,
                "content_blocks": [],
                "confidence": (artifacts.get("meta") or {}).get("confidence", 0.0),
            }
            return build_frontend_response(
                orchestrator_result=minimal,
                query=query,
                response_time=response_time,
                session_id=session_id,
            )
    except Exception:
        pass

    # Legacy/Direct path
    return build_frontend_response(
        orchestrator_result=orchestrator_result,
        query=query,
        response_time=response_time,
        session_id=session_id,
    )


@app.get("/debug/last-artifacts")
async def debug_last_artifacts():
    try:
        if LAST_ATTEMPT is None:
            return {"status": "none"}
        art = LAST_ATTEMPT.get("artifacts", {})
        analysis = art.get("analysis", {})
        retrieved = art.get("retrieved_content", []) or []
        titles = []
        for it in retrieved[:5]:
            t = it.get("title") or it.get("metadata", {}).get("title")
            if t:
                titles.append(str(t))
        return {
            "status": "ok",
            "analysis_search_terms": analysis.get("search_terms") or [],
            "retrieved_count": len(retrieved),
            "retrieved_titles": titles,
            "logs": art.get("logs", []),
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}


@app.get("/debug/retrieve")
async def debug_retrieve(q: str):
    """Run a direct knowledge retrieval for debugging and return top titles."""
    try:
        base = getattr(enhanced_retriever, "base_retriever", None)
        titles = []
        used_path = ""
        if base is not None:
            # Prefer search_knowledge if available
            if hasattr(base, "search_knowledge"):
                used_path = "search_knowledge"
                terms = {
                    "must_have": [t for t in q.lower().split() if t],
                    "nice_to_have": [],
                    "avoid": [],
                }
                docs = base.search_knowledge(
                    q, k=8, attributes={}, paraphrases=[q], terms=terms
                )
                for d in (docs or [])[:8]:
                    meta = getattr(d, "metadata", {}) or {}
                    t = meta.get("title") or "Untitled"
                    titles.append(t)
            elif hasattr(base, "blog_retriever"):
                used_path = "blog_retriever.get_relevant_documents"
                docs = base.blog_retriever.get_relevant_documents(q, k=8)
                for d in (docs or [])[:8]:
                    meta = getattr(d, "metadata", {}) or {}
                    t = meta.get("title") or "Untitled"
                    titles.append(t)
        return {
            "status": "ok",
            "path": used_path,
            "q": q,
            "titles": titles,
            "count": len(titles),
        }
    except Exception as e:
        import traceback

        traceback.print_exc()
        return {"status": "error", "error": str(e)}


@app.get("/ready")
async def readiness_check():
    """Lightweight readiness check - just verifies server is responding"""
    return {
        "status": "ready",
        "timestamp": datetime.datetime.now().isoformat(),
        "message": "Server is ready to accept requests",
    }


@app.get("/health")
async def health_check():
    """Comprehensive health check endpoint to verify system status"""
    try:
        orchestrator_status = orchestrator.health_check()
        return orchestrator_status
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


@app.get("/debug/toggle")
async def toggle_debug_mode():
    """Toggle debug mode on/off"""
    global DEBUG_MODE
    DEBUG_MODE = not DEBUG_MODE
    return {
        "debug_mode": DEBUG_MODE,
        "message": f"Debug mode {'enabled' if DEBUG_MODE else 'disabled'}",
    }


@app.get("/debug/status")
async def debug_status():
    """Get current debug status and system info"""
    return {
        "debug_mode": DEBUG_MODE,
        "timestamp": datetime.datetime.now().isoformat(),
        "environment": {
            "python_version": os.sys.version,
            "openai_key_set": bool(OPENAI_API_KEY),
            "data_dir": DATA_DIR,
            "retriever_initialized": retriever is not None,
            "orchestrator_initialized": orchestrator is not None,
        },
    }


@app.get("/debug/response-contract")
async def debug_response_contract():
    """Get response contract information and test response building"""
    from response_contract import ResponseType, ResponseBuilder

    return {
        "available_response_types": [rt.value for rt in ResponseType],
        "response_builder_methods": [
            method
            for method in dir(ResponseBuilder)
            if method.startswith("build_")
            and callable(getattr(ResponseBuilder, method))
        ],
        "example_response": ResponseBuilder.build_greeting_response(
            query="Hello",
            intent="greeting",
            confidence=0.9,
            entities={},
            main_message="Hello! How can I help you with home decoration today?",
            response_time=0.5,
            session_id="test",
        ),
    }


@app.get("/orchestrator/status")
async def get_orchestrator_status():
    """Get current orchestrator status and available options"""
    try:
        from orchestrator_factory import OrchestratorFactory

        available_orchestrators = OrchestratorFactory.get_available_orchestrators()
        current_orchestrator = ORCHESTRATOR_TYPE

        # Get health status of current orchestrator
        current_health = orchestrator.health_check()

        return {
            "current_orchestrator": current_orchestrator,
            "available_orchestrators": available_orchestrators,
            "current_health": current_health,
            "configuration": ORCHESTRATOR_CONFIGS[current_orchestrator],
            "timestamp": datetime.datetime.now().isoformat(),
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}


@app.get("/orchestrator/test/openai")
async def test_openai_orchestrator():
    """Test OpenAI orchestrator with a simple query"""
    try:
        from orchestrator_factory import OrchestratorFactory

        # Create test orchestrator
        test_orchestrator = OrchestratorFactory.create_orchestrator(
            "openai", ORCHESTRATOR_CONFIGS["openai"]
        )

        # Test with simple query
        test_query = "Hello, I need help with home decoration"
        start_time = time.time()

        try:
            result = test_orchestrator.process_query(test_query)
            response_time = time.time() - start_time

            return {
                "orchestrator_type": "openai",
                "test_query": test_query,
                "response_time": response_time,
                "result": result,
                "status": "success",
            }
        except Exception as e:
            return {
                "orchestrator_type": "openai",
                "test_query": test_query,
                "error": str(e),
                "status": "failed",
            }

    except Exception as e:
        return {"status": "error", "error": str(e)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
