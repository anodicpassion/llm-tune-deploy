"""Shared dependencies and singletons for the FastAPI application."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any, Optional, Union

import yaml

logger = logging.getLogger(__name__)

# Global inference engine instance
_engine_instance = None


def load_config(config_path: Optional[str] = None) -> dict[str, Any]:
    """Load inference configuration from YAML file.

    Priority: config_path arg > INFERENCE_CONFIG env var > default path.
    """
    if config_path is None:
        config_path = os.environ.get("INFERENCE_CONFIG", "configs/inference_config.yaml")

    if not os.path.exists(config_path):
        logger.warning(f"Config not found: {config_path}. Using defaults.")
        return {}

    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded config from: {config_path}")
    return config


def get_engine(
    config: Optional[dict[str, Any]] = None,
    config_path: Optional[str] = None,
):
    """Get or create the singleton inference engine.

    Creates a VLLMEngine or TritonClient based on configuration.
    """
    global _engine_instance

    if _engine_instance is not None:
        return _engine_instance

    if config is None:
        config = load_config(config_path)

    engine_type = config.get("engine", {}).get("type", "vllm")

    if engine_type == "vllm":
        from src.inference.vllm_engine import VLLMEngine

        vllm_cfg = config.get("engine", {}).get("vllm", {})
        model_path = config.get("model", {}).get("path", "")

        _engine_instance = VLLMEngine(
            model_path=model_path,
            tensor_parallel_size=vllm_cfg.get("tensor_parallel_size", 1),
            gpu_memory_utilization=vllm_cfg.get("gpu_memory_utilization", 0.85),
            max_model_len=vllm_cfg.get("max_model_len"),
            dtype=vllm_cfg.get("dtype", "auto"),
            quantization=vllm_cfg.get("quantization"),
        )
        _engine_instance.initialize()

    elif engine_type == "triton":
        from src.inference.triton_client import TritonClient

        triton_cfg = config.get("engine", {}).get("triton", {})
        _engine_instance = TritonClient(
            server_url=triton_cfg.get("server_url", "localhost:8001"),
            model_name=triton_cfg.get("model_name", "llm_model"),
            model_version=triton_cfg.get("model_version", "1"),
            protocol=triton_cfg.get("protocol", "grpc"),
        )

    else:
        raise ValueError(f"Unknown engine type: {engine_type}")

    logger.info(f"Initialized {engine_type} engine")
    return _engine_instance


def reset_engine():
    """Reset the engine singleton (useful for testing)."""
    global _engine_instance
    _engine_instance = None


def get_generation_defaults(config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Get default generation parameters from config."""
    if config is None:
        config = load_config()

    gen_cfg = config.get("generation", {})
    return {
        "max_tokens": gen_cfg.get("max_tokens", 512),
        "temperature": gen_cfg.get("temperature", 0.7),
        "top_p": gen_cfg.get("top_p", 0.9),
        "top_k": gen_cfg.get("top_k", 50),
        "repetition_penalty": gen_cfg.get("repetition_penalty", 1.1),
        "stop": gen_cfg.get("stop_sequences", []),
    }
