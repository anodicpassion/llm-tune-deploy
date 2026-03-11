"""Tests for the training module: LoRA config and trainer setup."""

import pytest

from src.training.lora_config import (
    create_lora_config,
    create_quantization_config,
    get_target_modules,
    DEFAULT_TARGET_MODULES,
)


class TestLoraConfig:
    """Tests for LoRA configuration."""

    def test_create_lora_config_defaults(self):
        config = create_lora_config()
        assert config.r == 16
        assert config.lora_alpha == 32
        assert config.lora_dropout == 0.05

    def test_create_lora_config_custom(self):
        config = create_lora_config(r=8, alpha=16, dropout=0.1)
        assert config.r == 8
        assert config.lora_alpha == 16
        assert config.lora_dropout == 0.1

    def test_create_lora_config_target_modules(self):
        modules = ["q_proj", "v_proj"]
        config = create_lora_config(target_modules=modules)
        assert set(config.target_modules) == set(modules)

    def test_get_target_modules_llama(self):
        modules = get_target_modules("LlamaForCausalLM")
        assert "q_proj" in modules
        assert "v_proj" in modules
        assert len(modules) > 2  # Llama has more modules

    def test_get_target_modules_custom(self):
        custom = ["custom_a", "custom_b"]
        modules = get_target_modules(custom_modules=custom)
        assert modules == custom

    def test_get_target_modules_default(self):
        modules = get_target_modules("UnknownArchitecture")
        assert modules == DEFAULT_TARGET_MODULES["default"]


class TestQuantizationConfig:
    """Tests for quantization configuration."""

    def test_4bit_config(self):
        config = create_quantization_config(bits=4)
        assert config.load_in_4bit is True

    def test_8bit_config(self):
        config = create_quantization_config(bits=8)
        assert config.load_in_8bit is True

    def test_invalid_bits(self):
        with pytest.raises(ValueError, match="Unsupported quantization bits"):
            create_quantization_config(bits=3)

    def test_4bit_nf4(self):
        config = create_quantization_config(bits=4, quant_type="nf4")
        assert config.bnb_4bit_quant_type == "nf4"

    def test_double_quant(self):
        config = create_quantization_config(bits=4, double_quant=True)
        assert config.bnb_4bit_use_double_quant is True
