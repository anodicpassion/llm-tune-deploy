"""Tests for the FastAPI inference API."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from src.api.schemas import (
    ChatCompletionRequest,
    ChatMessage,
    CompletionRequest,
    HealthResponse,
)


@pytest.fixture
def client():
    """Create a test client with mocked engine."""
    # Patch the engine before importing the app
    with patch("src.api.main._engine") as mock_engine, \
         patch("src.api.main._config") as mock_config:

        mock_engine.generate = MagicMock(return_value=[
            {"text": "Hello! How can I help?", "tokens": 6, "finish_reason": "stop"}
        ])
        mock_engine.get_model_info = MagicMock(return_value={
            "model_path": "test-model",
            "engine": "vllm",
        })

        # Set config
        mock_config.get = MagicMock(side_effect=lambda key, default=None: {
            "engine": {"type": "vllm"},
            "model": {"name": "test-model"},
        }.get(key, default))
        mock_config.__getitem__ = mock_config.get

        from src.api.main import app
        yield TestClient(app)


class TestHealthEndpoint:
    """Tests for the health check endpoint."""

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded"]
        assert "model_loaded" in data


class TestModelsEndpoint:
    """Tests for the models listing endpoint."""

    def test_list_models(self, client):
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "list"
        assert isinstance(data["data"], list)


class TestCompletionEndpoint:
    """Tests for the completions endpoint."""

    def test_completion(self, client):
        response = client.post(
            "/v1/completions",
            json={
                "prompt": "Hello, world!",
                "max_tokens": 50,
                "temperature": 0.7,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "choices" in data
        assert len(data["choices"]) > 0
        assert "text" in data["choices"][0]


class TestChatCompletionEndpoint:
    """Tests for the chat completions endpoint."""

    def test_chat_completion(self, client):
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "Hello!"},
                ],
                "max_tokens": 50,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "choices" in data
        assert data["choices"][0]["message"]["role"] == "assistant"


class TestSchemas:
    """Tests for Pydantic schemas."""

    def test_completion_request_defaults(self):
        req = CompletionRequest(prompt="test")
        assert req.max_tokens == 512
        assert req.temperature == 0.7
        assert req.model == "default"

    def test_chat_message(self):
        msg = ChatMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"

    def test_health_response(self):
        health = HealthResponse(status="healthy", model_loaded=True, engine="vllm")
        assert health.status == "healthy"
        assert health.model_loaded is True
