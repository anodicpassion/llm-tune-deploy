"""FastAPI inference API with OpenAI-compatible endpoints."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    HealthResponse,
    ModelInfo,
    ModelList,
    UsageInfo,
)

logger = logging.getLogger(__name__)

# ── Global state ────────────────────────────────────────────────────

_config: dict[str, Any] = {}
_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialize engine on startup."""
    global _engine, _config
    import os

    from src.api.dependencies import get_engine, load_config

    config_path = os.environ.get("INFERENCE_CONFIG", "configs/inference_config.yaml")
    _config = load_config(config_path)

    try:
        _engine = get_engine(config=_config)
        logger.info("Inference engine ready")
    except Exception as e:
        logger.warning(f"Engine initialization deferred: {e}")
        _engine = None

    yield

    # Cleanup
    logger.info("Shutting down inference engine")


# ── App creation ────────────────────────────────────────────────────

app = FastAPI(
    title="LLM Fine-Tune Deploy API",
    description="High-performance LLM inference API with OpenAI-compatible endpoints",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helper functions ────────────────────────────────────────────────


def _format_chat_prompt(messages: list[ChatMessage]) -> str:
    """Convert chat messages to a single prompt string."""
    parts = []
    for msg in messages:
        if msg.role == "system":
            parts.append(f"System: {msg.content}")
        elif msg.role == "user":
            parts.append(f"User: {msg.content}")
        elif msg.role == "assistant":
            parts.append(f"Assistant: {msg.content}")
    parts.append("Assistant:")
    return "\n".join(parts)


def _get_engine():
    """Get the active inference engine or raise an error."""
    if _engine is None:
        raise HTTPException(
            status_code=503,
            detail="Inference engine not initialized. Check server logs.",
        )
    return _engine


# ── Endpoints ──────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check():
    """Health check endpoint."""
    engine_type = _config.get("engine", {}).get("type", "unknown")
    return HealthResponse(
        status="healthy" if _engine is not None else "degraded",
        model_loaded=_engine is not None,
        engine=engine_type,
    )


@app.get("/v1/models", response_model=ModelList, tags=["models"])
async def list_models():
    """List available models."""
    model_name = _config.get("model", {}).get("name", "llm-fine-tuned")
    engine_type = _config.get("engine", {}).get("type", "vllm")

    models = [
        ModelInfo(
            id=model_name,
            engine=engine_type,
            ready=_engine is not None,
        )
    ]
    return ModelList(data=models)


@app.post("/v1/completions", response_model=CompletionResponse, tags=["inference"])
async def create_completion(request: CompletionRequest):
    """Create a text completion (OpenAI-compatible)."""
    engine = _get_engine()
    start_time = time.time()

    try:
        results = engine.generate(
            prompts=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            repetition_penalty=request.repetition_penalty,
            stop=request.stop,
            n=request.n,
        )

        choices = [
            CompletionChoice(
                index=i,
                text=r["text"],
                finish_reason=r.get("finish_reason", "stop"),
            )
            for i, r in enumerate(results)
        ]

        total_tokens = sum(r.get("tokens", 0) for r in results)
        elapsed = time.time() - start_time
        logger.info(f"Completion: {total_tokens} tokens in {elapsed:.2f}s")

        return CompletionResponse(
            model=request.model,
            choices=choices,
            usage=UsageInfo(
                completion_tokens=total_tokens,
                total_tokens=total_tokens,
            ),
        )

    except Exception as e:
        logger.error(f"Completion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["inference"],
)
async def create_chat_completion(request: ChatCompletionRequest):
    """Create a chat completion (OpenAI-compatible)."""
    engine = _get_engine()
    start_time = time.time()

    try:
        # Format chat messages into a prompt
        prompt = _format_chat_prompt(request.messages)

        results = engine.generate(
            prompts=prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            repetition_penalty=request.repetition_penalty,
            stop=request.stop,
            n=request.n,
        )

        choices = [
            ChatCompletionChoice(
                index=i,
                message=ChatMessage(role="assistant", content=r["text"].strip()),
                finish_reason=r.get("finish_reason", "stop"),
            )
            for i, r in enumerate(results)
        ]

        total_tokens = sum(r.get("tokens", 0) for r in results)
        elapsed = time.time() - start_time
        logger.info(f"Chat completion: {total_tokens} tokens in {elapsed:.2f}s")

        return ChatCompletionResponse(
            model=request.model,
            choices=choices,
            usage=UsageInfo(
                completion_tokens=total_tokens,
                total_tokens=total_tokens,
            ),
        )

    except Exception as e:
        logger.error(f"Chat completion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
