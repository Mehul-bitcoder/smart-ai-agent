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


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


# Initialize retriever and orchestrator at startup
retriever = ExcelRetriever(DATA_DIR, OPENAI_API_KEY)
enhanced_retriever = EnhancedRetriever(retriever)

# Use factory to create orchestrator
orchestrator = OrchestratorFactory.create_orchestrator(
    ORCHESTRATOR_TYPE, ORCHESTRATOR_CONFIGS[ORCHESTRATOR_TYPE]
)
orchestrator.set_enhanced_retriever(enhanced_retriever)

print(f"✅ {ORCHESTRATOR_TYPE.upper()} Orchestrator initialized successfully")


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
        print(f"[{timestamp}] Calling {ORCHESTRATOR_TYPE.upper()} Orchestrator...")

        # Use client-provided session_id (frontend always provides one)
        session_id = request.session_id
        if not session_id:
            print(f"[{timestamp}] WARNING: No session_id provided by frontend")
            session_id = "fallback_session"
        else:
            print(f"[{timestamp}] Using frontend session ID: {session_id}")

        # Pass session_id for proper conversation context management (history is managed server-side)
        orchestrator_result = orchestrator.process_query(
            query=user_message, conversation_history="", session_id=session_id
        )
        print(
            f"[{timestamp}] {ORCHESTRATOR_TYPE.upper()} Orchestrator completed successfully"
        )

    except Exception as e:
        end_time = time.time()
        response_time = end_time - start_time
        print(f"[{timestamp}] Error in {ORCHESTRATOR_TYPE.upper()} Orchestrator: {e}")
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


def _build_frontend_response(
    orchestrator_result: dict, query: str, response_time: float, session_id: str
) -> dict:
    """Map orchestrator payload to frontend AIResponse structure using new response contract."""

    # Use the new response contract builder
    from response_contract import build_frontend_response

    return build_frontend_response(
        orchestrator_result=orchestrator_result,
        query=query,
        response_time=response_time,
        session_id=session_id,
    )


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
