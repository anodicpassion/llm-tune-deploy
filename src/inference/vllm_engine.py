"""vLLM-based high-performance inference engine."""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Optional, Union

import yaml

logger = logging.getLogger(__name__)


class VLLMEngine:
    """High-performance inference engine using vLLM.

    Supports synchronous and streaming generation with configurable
    tensor parallelism and GPU memory management.
    """

    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.85,
        max_model_len: Optional[int] = None,
        dtype: str = "auto",
        quantization: Optional[str] = None,
        enforce_eager: bool = False,
        swap_space: int = 4,
    ):
        self.model_path = model_path
        self.config = {
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "dtype": dtype,
            "quantization": quantization,
            "enforce_eager": enforce_eager,
            "swap_space": swap_space,
        }
        self.engine = None
        self.tokenizer = None

    @classmethod
    def from_config(cls, config_path: str) -> "VLLMEngine":
        """Create a VLLMEngine from a YAML config file."""
        with open(config_path) as f:
            config = yaml.safe_load(f)

        model_cfg = config.get("model", {})
        engine_cfg = config.get("engine", {}).get("vllm", {})

        return cls(
            model_path=model_cfg.get("path", ""),
            tensor_parallel_size=engine_cfg.get("tensor_parallel_size", 1),
            gpu_memory_utilization=engine_cfg.get("gpu_memory_utilization", 0.85),
            max_model_len=engine_cfg.get("max_model_len"),
            dtype=engine_cfg.get("dtype", "auto"),
            quantization=engine_cfg.get("quantization"),
            enforce_eager=engine_cfg.get("enforce_eager", False),
            swap_space=engine_cfg.get("swap_space", 4),
        )

    def initialize(self) -> None:
        """Initialize the vLLM engine."""
        try:
            from vllm import LLM

            logger.info(f"Initializing vLLM engine with model: {self.model_path}")

            init_kwargs = {
                "model": self.model_path,
                "tensor_parallel_size": self.config["tensor_parallel_size"],
                "gpu_memory_utilization": self.config["gpu_memory_utilization"],
                "dtype": self.config["dtype"],
                "enforce_eager": self.config["enforce_eager"],
                "swap_space": self.config["swap_space"],
            }

            if self.config["max_model_len"]:
                init_kwargs["max_model_len"] = self.config["max_model_len"]
            if self.config["quantization"]:
                init_kwargs["quantization"] = self.config["quantization"]

            self.engine = LLM(**init_kwargs)
            self.tokenizer = self.engine.get_tokenizer()

            logger.info("vLLM engine initialized successfully")
        except ImportError:
            raise ImportError("vLLM is not installed. Install with: pip install vllm")

    def generate(
        self,
        prompts: Union[str, list[str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        stop: Optional[list[str]] = None,
        n: int = 1,
    ) -> list[dict[str, Any]]:
        """Generate completions for one or more prompts.

        Args:
            prompts: Single prompt string or list of prompts.
            max_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling probability.
            top_k: Top-k sampling parameter.
            repetition_penalty: Penalty for repeated tokens.
            stop: Stop sequences.
            n: Number of completions per prompt.

        Returns:
            List of result dicts with 'text', 'tokens', 'finish_reason'.
        """
        if self.engine is None:
            self.initialize()

        from vllm import SamplingParams

        if isinstance(prompts, str):
            prompts = [prompts]

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop=stop or [],
            n=n,
        )

        logger.info(f"Generating for {len(prompts)} prompts (max_tokens={max_tokens})")
        outputs = self.engine.generate(prompts, sampling_params)

        results = []
        for output in outputs:
            for completion in output.outputs:
                results.append(
                    {
                        "text": completion.text,
                        "tokens": len(completion.token_ids),
                        "finish_reason": completion.finish_reason,
                        "prompt": output.prompt,
                    }
                )

        return results

    async def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream generate tokens one at a time.

        This is a simplified streaming interface. For production use,
        consider using vLLM's AsyncLLMEngine directly.
        """
        result = self.generate(
            prompts=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            **kwargs,
        )

        if result:
            text = result[0]["text"]
            # Simulate streaming by yielding word by word
            words = text.split()
            for word in words:
                yield word + " "

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the loaded model."""
        return {
            "model_path": self.model_path,
            "engine": "vllm",
            "config": self.config,
            "loaded": self.engine is not None,
        }
