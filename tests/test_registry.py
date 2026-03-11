"""Tests for the model registry."""

import json
import pytest

from src.registry.model_registry import ModelRegistry


@pytest.fixture
def registry(tmp_path):
    """Create a temporary model registry."""
    return ModelRegistry(registry_path=str(tmp_path / "registry"))


@pytest.fixture
def sample_model(tmp_path):
    """Create a sample model directory."""
    model_dir = tmp_path / "sample_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "test"}')
    (model_dir / "weights.bin").write_bytes(b"fake_weights")
    return str(model_dir)


class TestModelRegistry:
    """Tests for the ModelRegistry."""

    def test_init_creates_directory(self, tmp_path):
        registry_path = tmp_path / "new_registry"
        registry = ModelRegistry(registry_path=str(registry_path))
        assert registry_path.exists()

    def test_register_model(self, registry, sample_model):
        info = registry.register_model(
            model_path=sample_model,
            model_name="test-model",
            metadata={"accuracy": 0.95},
        )
        assert info["model_name"] == "test-model"
        assert info["version"] == "v1"
        assert info["metadata"]["accuracy"] == 0.95

    def test_auto_increment_version(self, registry, sample_model):
        registry.register_model(model_path=sample_model, model_name="test-model")
        info = registry.register_model(model_path=sample_model, model_name="test-model")
        assert info["version"] == "v2"

    def test_get_model_path(self, registry, sample_model):
        registry.register_model(model_path=sample_model, model_name="test-model")
        path = registry.get_model_path("test-model")
        assert "test-model" in path
        assert "v1" in path

    def test_get_model_path_not_found(self, registry):
        with pytest.raises(ValueError, match="not found"):
            registry.get_model_path("nonexistent")

    def test_list_models(self, registry, sample_model):
        registry.register_model(model_path=sample_model, model_name="model-a")
        registry.register_model(model_path=sample_model, model_name="model-b")
        models = registry.list_models()
        assert "model-a" in models
        assert "model-b" in models

    def test_get_metadata(self, registry, sample_model):
        registry.register_model(
            model_path=sample_model,
            model_name="test-model",
            metadata={"lr": 0.001},
        )
        meta = registry.get_metadata("test-model")
        assert meta["metadata"]["lr"] == 0.001

    def test_delete_version(self, registry, sample_model):
        registry.register_model(model_path=sample_model, model_name="test-model")
        registry.register_model(model_path=sample_model, model_name="test-model")

        registry.delete_version("test-model", "v1")
        models = registry.list_models()
        assert "v1" not in models["test-model"]["versions"]
        assert models["test-model"]["latest"] == "v2"

    def test_manifest_persistence(self, tmp_path, sample_model):
        registry_path = str(tmp_path / "persistent_registry")

        # Register with first instance
        reg1 = ModelRegistry(registry_path=registry_path)
        reg1.register_model(model_path=sample_model, model_name="test-model")

        # Load with second instance
        reg2 = ModelRegistry(registry_path=registry_path)
        models = reg2.list_models()
        assert "test-model" in models
