"""Pydantic request/response models for the inference API."""

from __future__ import annotations

import time
import uuid
from typing import Optional

from pydantic import BaseModel, Field


# ── Chat Models (OpenAI-compatible) ────────────────────────────────


class ChatMessage(BaseModel):
    """A single message in a chat conversation."""

    role: str = Field(..., description="Role: system, user, or assistant")
    content: str = Field(..., description="Message content")


class ChatCompletionRequest(BaseModel):
    """Request body for chat completions endpoint."""

    model: str = Field(default="default", description="Model identifier")
    messages: list[ChatMessage] = Field(..., description="List of chat messages")
    max_tokens: int = Field(default=512, ge=1, le=8192, description="Max tokens to generate")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    top_p: float = Field(default=0.9, ge=0.0, le=1.0, description="Nucleus sampling probability")
    top_k: int = Field(default=50, ge=0, description="Top-k sampling")
    repetition_penalty: float = Field(default=1.1, ge=1.0, description="Repetition penalty")
    stop: Optional[list[str]] = Field(default=None, description="Stop sequences")
    stream: bool = Field(default=False, description="Stream the response")
    n: int = Field(default=1, ge=1, le=5, description="Number of completions")


class ChatCompletionChoice(BaseModel):
    """A single completion choice."""

    index: int
    message: ChatMessage
    finish_reason: Optional[str] = "stop"


class UsageInfo(BaseModel):
    """Token usage information."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    """Response from chat completions endpoint."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:8]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "default"
    choices: list[ChatCompletionChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)


# ── Completion Models ──────────────────────────────────────────────


class CompletionRequest(BaseModel):
    """Request body for text completions endpoint."""

    model: str = Field(default="default", description="Model identifier")
    prompt: str = Field(..., description="Text prompt")
    max_tokens: int = Field(default=512, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0)
    repetition_penalty: float = Field(default=1.1, ge=1.0)
    stop: Optional[list[str]] = None
    n: int = Field(default=1, ge=1, le=5)


class CompletionChoice(BaseModel):
    """A single text completion choice."""

    index: int
    text: str
    finish_reason: Optional[str] = "stop"


class CompletionResponse(BaseModel):
    """Response from text completions endpoint."""

    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4().hex[:8]}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "default"
    choices: list[CompletionChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)


# ── Model Info ─────────────────────────────────────────────────────


class ModelInfo(BaseModel):
    """Information about a loaded model."""

    id: str
    object: str = "model"
    owned_by: str = "local"
    engine: str = "vllm"
    ready: bool = True


class ModelList(BaseModel):
    """List of available models."""

    object: str = "list"
    data: list[ModelInfo]


# ── Health ─────────────────────────────────────────────────────────


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    model_loaded: bool = False
    engine: str = "unknown"
    version: str = "0.1.0"
