"""Fine-tuning engine using SFTTrainer with LoRA/QLoRA."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional, Union

import torch
import yaml
from datasets import Dataset, DatasetDict
from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    TrainingArguments,
)
from trl import SFTTrainer

from src.training.callbacks import CheckpointCallback, WandBCallback
from src.training.lora_config import create_configs_from_yaml, create_lora_config

logger = logging.getLogger(__name__)


class FineTuner:
    """End-to-end fine-tuning engine wrapping HF SFTTrainer with LoRA/QLoRA."""

    def __init__(
        self,
        model_name: str,
        config_path: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
    ):
        self.model_name = model_name
        self.config = config or {}
        self.config_path = config_path

        if config_path and not config:
            with open(config_path) as f:
                self.config = yaml.safe_load(f)

        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None
        self.trainer: Optional[SFTTrainer] = None

    def load_model(self) -> PreTrainedModel:
        """Load the base model with optional quantization."""
        model_cfg = self.config.get("model", {})
        quant_cfg = self.config.get("quantization", {})

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": model_cfg.get("trust_remote_code", False),
            "torch_dtype": torch.bfloat16,
        }

        # Add quantization config if enabled
        if quant_cfg.get("enabled", False):
            from src.training.lora_config import create_quantization_config

            bnb_config = create_quantization_config(
                bits=quant_cfg.get("bits", 4),
                quant_type=quant_cfg.get("quant_type", "nf4"),
                compute_dtype=quant_cfg.get("compute_dtype", "bfloat16"),
                double_quant=quant_cfg.get("double_quant", True),
            )
            model_kwargs["quantization_config"] = bnb_config
        else:
            model_kwargs["device_map"] = "auto"

        logger.info(f"Loading model: {self.model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            revision=model_cfg.get("revision", "main"),
            **model_kwargs,
        )

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=model_cfg.get("trust_remote_code", False),
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        logger.info(f"Model loaded: {self.model.config._name_or_path}")
        logger.info(f"Model parameters: {self.model.num_parameters():,}")
        return self.model

    def prepare_model(self) -> PreTrainedModel:
        """Apply LoRA adapters to the model."""
        if self.model is None:
            self.load_model()

        quant_cfg = self.config.get("quantization", {})

        # Prepare for k-bit training if quantized
        if quant_cfg.get("enabled", False):
            self.model = prepare_model_for_kbit_training(
                self.model, use_gradient_checkpointing=True
            )
            logger.info("Model prepared for quantized training")

        # Create and apply LoRA config
        lora_cfg = self.config.get("lora", {})
        lora_config = create_lora_config(
            r=lora_cfg.get("r", 16),
            alpha=lora_cfg.get("alpha", 32),
            dropout=lora_cfg.get("dropout", 0.05),
            target_modules=lora_cfg.get("target_modules"),
            bias=lora_cfg.get("bias", "none"),
            task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

        return self.model

    def _create_training_args(self) -> TrainingArguments:
        """Create TrainingArguments from config."""
        train_cfg = self.config.get("training", {})
        wandb_cfg = self.config.get("wandb", {})

        # Set up W&B reporting
        report_to = "wandb" if wandb_cfg.get("enabled", False) else "none"
        if wandb_cfg.get("enabled", False):
            os.environ.setdefault("WANDB_PROJECT", wandb_cfg.get("project", "llm-fine-tuning"))

        return TrainingArguments(
            output_dir=train_cfg.get("output_dir", "./outputs"),
            num_train_epochs=train_cfg.get("num_epochs", 3),
            per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 4),
            per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 4),
            gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 4),
            learning_rate=train_cfg.get("learning_rate", 2e-4),
            weight_decay=train_cfg.get("weight_decay", 0.01),
            warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
            lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
            fp16=train_cfg.get("fp16", False),
            bf16=train_cfg.get("bf16", True),
            gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
            logging_steps=train_cfg.get("logging_steps", 10),
            save_steps=train_cfg.get("save_steps", 100),
            eval_steps=train_cfg.get("eval_steps", 100),
            evaluation_strategy="steps" if train_cfg.get("eval_steps") else "no",
            save_total_limit=train_cfg.get("save_total_limit", 3),
            seed=train_cfg.get("seed", 42),
            optim=train_cfg.get("optim", "paged_adamw_32bit"),
            report_to=report_to,
            run_name=wandb_cfg.get("run_name"),
            remove_unused_columns=False,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )

    def train(
        self,
        dataset: Union[Dataset, DatasetDict],
        max_seq_length: Optional[int] = None,
        resume_from_checkpoint: Optional[str] = None,
    ) -> dict[str, float]:
        """Run the fine-tuning training loop.

        Args:
            dataset: The formatted dataset (must have 'text' column) or DatasetDict
                     with 'train' and optionally 'validation' keys.
            max_seq_length: Maximum sequence length for training.
            resume_from_checkpoint: Path to checkpoint to resume from.

        Returns:
            Dictionary of training metrics.
        """
        if self.model is None:
            self.prepare_model()

        # Handle DatasetDict vs Dataset
        if isinstance(dataset, DatasetDict):
            train_dataset = dataset["train"]
            eval_dataset = dataset.get("validation")
        else:
            train_dataset = dataset
            eval_dataset = None

        training_args = self._create_training_args()
        train_cfg = self.config.get("training", {})
        max_seq_length = max_seq_length or train_cfg.get("max_seq_length", 2048)

        # Set up callbacks
        callbacks = []
        wandb_cfg = self.config.get("wandb", {})
        if wandb_cfg.get("enabled", False):
            callbacks.append(
                WandBCallback(
                    project=wandb_cfg.get("project", "llm-fine-tuning"),
                    run_name=wandb_cfg.get("run_name"),
                    tags=wandb_cfg.get("tags", []),
                    config_dict=self.config,
                )
            )
        callbacks.append(CheckpointCallback(save_freq=train_cfg.get("save_steps", 500)))

        # Create SFTTrainer
        self.trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            max_seq_length=max_seq_length,
            dataset_text_field="text",
            callbacks=callbacks,
        )

        logger.info("Starting training...")
        logger.info(f"  Epochs: {training_args.num_train_epochs}")
        logger.info(f"  Batch size: {training_args.per_device_train_batch_size}")
        logger.info(f"  Gradient accumulation: {training_args.gradient_accumulation_steps}")
        logger.info(f"  Learning rate: {training_args.learning_rate}")
        logger.info(f"  Max seq length: {max_seq_length}")

        # Train
        result = self.trainer.train(resume_from_checkpoint=resume_from_checkpoint)

        logger.info(f"Training completed. Metrics: {result.metrics}")
        return result.metrics

    def save(
        self,
        output_dir: Optional[str] = None,
        save_full_model: bool = False,
    ) -> str:
        """Save the fine-tuned model.

        Args:
            output_dir: Directory to save to. Defaults to config output_dir.
            save_full_model: If True, merge LoRA weights and save full model.

        Returns:
            Path to the saved model.
        """
        train_cfg = self.config.get("training", {})
        output_dir = output_dir or os.path.join(
            train_cfg.get("output_dir", "./outputs"), "final_model"
        )

        os.makedirs(output_dir, exist_ok=True)

        if save_full_model and isinstance(self.model, PeftModel):
            logger.info("Merging LoRA weights and saving full model...")
            merged_model = self.model.merge_and_unload()
            merged_model.save_pretrained(output_dir)
        else:
            logger.info("Saving LoRA adapter weights...")
            self.model.save_pretrained(output_dir)

        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Model saved to: {output_dir}")

        return output_dir
