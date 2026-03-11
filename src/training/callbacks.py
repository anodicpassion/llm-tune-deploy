"""W&B logging and checkpoint callbacks for training."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = logging.getLogger(__name__)


class WandBCallback(TrainerCallback):
    """Callback for enhanced Weights & Biases logging during training.

    Logs additional metadata, hyperparameters, and custom metrics beyond
    what the default W&B integration provides.
    """

    def __init__(
        self,
        project: str = "llm-fine-tuning",
        run_name: Optional[str] = None,
        tags: Optional[list[str]] = None,
        config_dict: Optional[dict[str, Any]] = None,
    ):
        self.project = project
        self.run_name = run_name
        self.tags = tags or []
        self.config_dict = config_dict or {}
        self._wandb = None

    def _init_wandb(self):
        """Lazily initialize W&B."""
        if self._wandb is not None:
            return

        try:
            import wandb

            self._wandb = wandb

            if not wandb.run:
                wandb.init(
                    project=self.project,
                    name=self.run_name,
                    tags=self.tags,
                    config=self.config_dict,
                    reinit=True,
                )
                logger.info(f"Initialized W&B run: {wandb.run.name} ({wandb.run.url})")
        except ImportError:
            logger.warning("wandb not installed. Skipping W&B logging.")
            self._wandb = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """Log training configuration at the start."""
        self._init_wandb()
        if self._wandb and self._wandb.run:
            self._wandb.config.update(
                {
                    "training_args": {
                        "learning_rate": args.learning_rate,
                        "num_train_epochs": args.num_train_epochs,
                        "per_device_train_batch_size": args.per_device_train_batch_size,
                        "gradient_accumulation_steps": args.gradient_accumulation_steps,
                        "warmup_ratio": args.warmup_ratio,
                        "weight_decay": args.weight_decay,
                        "fp16": args.fp16,
                        "bf16": args.bf16,
                    }
                },
                allow_val_change=True,
            )

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Optional[dict[str, float]] = None,
        **kwargs,
    ):
        """Log metrics with additional context."""
        if self._wandb and self._wandb.run and logs:
            # Add global step for clarity
            enhanced_logs = {**logs, "global_step": state.global_step}
            self._wandb.log(enhanced_logs, step=state.global_step)

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """Log final summary and finish run."""
        if self._wandb and self._wandb.run:
            self._wandb.summary.update(
                {
                    "total_steps": state.global_step,
                    "best_metric": state.best_metric,
                    "total_flos": state.total_flos,
                }
            )
            logger.info(f"W&B run completed: {self._wandb.run.url}")


class CheckpointCallback(TrainerCallback):
    """Callback for additional checkpoint management."""

    def __init__(
        self,
        save_freq: int = 500,
        max_checkpoints: int = 3,
        output_dir: Optional[str] = None,
    ):
        self.save_freq = save_freq
        self.max_checkpoints = max_checkpoints
        self.output_dir = output_dir
        self._checkpoints: list[str] = []

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """Save checkpoint at specified frequency."""
        if state.global_step > 0 and state.global_step % self.save_freq == 0:
            output_dir = self.output_dir or args.output_dir
            ckpt_dir = os.path.join(output_dir, f"checkpoint-{state.global_step}")
            self._checkpoints.append(ckpt_dir)

            # Clean up old checkpoints
            while len(self._checkpoints) > self.max_checkpoints:
                old_ckpt = self._checkpoints.pop(0)
                if os.path.exists(old_ckpt):
                    import shutil

                    shutil.rmtree(old_ckpt)
                    logger.info(f"Removed old checkpoint: {old_ckpt}")

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """Log checkpoint summary."""
        logger.info(f"Training complete. Active checkpoints: {self._checkpoints}")
