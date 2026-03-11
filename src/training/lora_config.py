"""LoRA and QLoRA configuration for PEFT fine-tuning."""

from __future__ import annotations

import logging
from typing import Any, Optional

import yaml
from peft import LoraConfig, TaskType
from transformers import BitsAndBytesConfig

import torch

logger = logging.getLogger(__name__)

# Default LoRA target modules per architecture
DEFAULT_TARGET_MODULES: dict[str, list[str]] = {
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "mistral": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "phi": ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
    "gpt_neox": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "falcon": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "default": ["q_proj", "v_proj"],
}


def get_target_modules(
    architecture: Optional[str] = None,
    custom_modules: Optional[list[str]] = None,
) -> list[str]:
    """Get target modules for LoRA based on model architecture."""
    if custom_modules:
        return custom_modules

    if architecture:
        arch_lower = architecture.lower()
        for key, modules in DEFAULT_TARGET_MODULES.items():
            if key in arch_lower:
                logger.info(f"Using {key} target modules: {modules}")
                return modules

    logger.info(f"Using default target modules: {DEFAULT_TARGET_MODULES['default']}")
    return DEFAULT_TARGET_MODULES["default"]


def create_lora_config(
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules: Optional[list[str]] = None,
    bias: str = "none",
    task_type: str = "CAUSAL_LM",
    modules_to_save: Optional[list[str]] = None,
) -> LoraConfig:
    """Create a PEFT LoraConfig for fine-tuning.

    Args:
        r: LoRA rank (dimension of the low-rank matrices).
        alpha: LoRA alpha (scaling factor). Typical: alpha = 2 * r.
        dropout: Dropout probability for LoRA layers.
        target_modules: List of module names to apply LoRA to.
        bias: Bias handling: "none", "all", or "lora_only".
        task_type: Task type string (CAUSAL_LM, SEQ_2_SEQ_LM, etc.).
        modules_to_save: Additional modules to save (not LoRA-ified).

    Returns:
        Configured LoraConfig instance.
    """
    task_type_enum = getattr(TaskType, task_type, TaskType.CAUSAL_LM)

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules or DEFAULT_TARGET_MODULES["default"],
        bias=bias,
        task_type=task_type_enum,
        modules_to_save=modules_to_save,
    )

    logger.info(
        f"Created LoRA config: r={r}, alpha={alpha}, dropout={dropout}, "
        f"target_modules={config.target_modules}"
    )
    return config


def create_quantization_config(
    bits: int = 4,
    quant_type: str = "nf4",
    compute_dtype: str = "bfloat16",
    double_quant: bool = True,
) -> BitsAndBytesConfig:
    """Create a BitsAndBytesConfig for QLoRA quantization.

    Args:
        bits: Quantization bits (4 or 8).
        quant_type: Quantization type ("nf4" or "fp4").
        compute_dtype: Computation dtype for quantized layers.
        double_quant: Whether to use nested/double quantization.

    Returns:
        Configured BitsAndBytesConfig instance.
    """
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    compute_dt = dtype_map.get(compute_dtype, torch.bfloat16)

    if bits == 4:
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_compute_dtype=compute_dt,
            bnb_4bit_use_double_quant=double_quant,
        )
    elif bits == 8:
        config = BitsAndBytesConfig(load_in_8bit=True)
    else:
        raise ValueError(f"Unsupported quantization bits: {bits}. Use 4 or 8.")

    logger.info(f"Created {bits}-bit quantization config (type={quant_type}, dtype={compute_dtype})")
    return config


def create_configs_from_yaml(
    config_path: str,
) -> tuple[LoraConfig, Optional[BitsAndBytesConfig]]:
    """Create LoRA and quantization configs from a YAML training config.

    Returns:
        Tuple of (LoraConfig, BitsAndBytesConfig or None).
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    lora_cfg = config.get("lora", {})
    quant_cfg = config.get("quantization", {})

    lora_config = create_lora_config(
        r=lora_cfg.get("r", 16),
        alpha=lora_cfg.get("alpha", 32),
        dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("target_modules"),
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
    )

    quant_config = None
    if quant_cfg.get("enabled", False):
        quant_config = create_quantization_config(
            bits=quant_cfg.get("bits", 4),
            quant_type=quant_cfg.get("quant_type", "nf4"),
            compute_dtype=quant_cfg.get("compute_dtype", "bfloat16"),
            double_quant=quant_cfg.get("double_quant", True),
        )

    return lora_config, quant_config
