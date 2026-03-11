"""Model evaluation with standard NLP metrics."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluates language models with standard metrics: perplexity, BLEU, ROUGE."""

    def __init__(
        self,
        model: Optional[PreTrainedModel] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        model_path: Optional[str] = None,
        device: str = "auto",
    ):
        if model is not None:
            self.model = model
            self.tokenizer = tokenizer
        elif model_path:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.bfloat16, device_map=device
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        else:
            raise ValueError("Either model or model_path must be provided")

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()
        self.results: dict[str, Any] = {}

    @torch.no_grad()
    def compute_perplexity(
        self,
        texts: list[str],
        max_length: int = 2048,
        batch_size: int = 4,
    ) -> float:
        """Compute perplexity over a list of texts."""
        total_loss = 0.0
        total_tokens = 0

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encodings = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=True,
            )

            input_ids = encodings["input_ids"].to(self.model.device)
            attention_mask = encodings["attention_mask"].to(self.model.device)

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )

            # Sum loss weighted by number of tokens
            num_tokens = attention_mask.sum().item()
            total_loss += outputs.loss.item() * num_tokens
            total_tokens += num_tokens

        avg_loss = total_loss / total_tokens if total_tokens > 0 else float("inf")
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        self.results["perplexity"] = perplexity
        logger.info(f"Perplexity: {perplexity:.4f}")
        return perplexity

    def compute_bleu(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict[str, float]:
        """Compute BLEU score between predictions and references."""
        try:
            import evaluate

            bleu_metric = evaluate.load("bleu")
            results = bleu_metric.compute(predictions=predictions, references=references)
            self.results["bleu"] = results
            logger.info(f"BLEU: {results['bleu']:.4f}")
            return results
        except ImportError:
            logger.warning("'evaluate' package not installed. Skipping BLEU.")
            return {"bleu": 0.0}

    def compute_rouge(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict[str, float]:
        """Compute ROUGE scores between predictions and references."""
        try:
            import evaluate

            rouge_metric = evaluate.load("rouge")
            results = rouge_metric.compute(predictions=predictions, references=references)
            self.results["rouge"] = results
            logger.info(f"ROUGE-L: {results.get('rougeL', 0):.4f}")
            return results
        except ImportError:
            logger.warning("'evaluate' package not installed. Skipping ROUGE.")
            return {}

    def generate_responses(
        self,
        prompts: list[str],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        batch_size: int = 4,
    ) -> list[str]:
        """Generate responses for a batch of prompts."""
        all_responses = []

        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
                padding=True,
            ).to(self.model.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            # Decode only the generated portion
            for j, output in enumerate(outputs):
                input_len = inputs["input_ids"][j].shape[0]
                generated = self.tokenizer.decode(
                    output[input_len:], skip_special_tokens=True
                )
                all_responses.append(generated.strip())

        return all_responses

    def evaluate(
        self,
        eval_data: list[dict[str, str]],
        metrics: list[str] | None = None,
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        """Run full evaluation suite.

        Args:
            eval_data: List of dicts with 'prompt' and 'reference' keys.
            metrics: List of metrics to compute. Options: perplexity, bleu, rouge.
            max_new_tokens: Max tokens to generate for generation-based metrics.

        Returns:
            Dictionary of all computed metrics.
        """
        metrics = metrics or ["perplexity", "bleu", "rouge"]

        prompts = [d["prompt"] for d in eval_data]
        references = [d["reference"] for d in eval_data]

        if "perplexity" in metrics:
            self.compute_perplexity(references)

        if "bleu" in metrics or "rouge" in metrics:
            logger.info(f"Generating responses for {len(prompts)} prompts...")
            predictions = self.generate_responses(prompts, max_new_tokens=max_new_tokens)

            if "bleu" in metrics:
                self.compute_bleu(predictions, references)
            if "rouge" in metrics:
                self.compute_rouge(predictions, references)

        return self.results

    def save_results(self, output_path: str) -> None:
        """Save evaluation results to JSON."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"Results saved to: {output_path}")

    def log_to_wandb(self, run_name: Optional[str] = None) -> None:
        """Log results to Weights & Biases."""
        try:
            import wandb

            if not wandb.run:
                wandb.init(project="llm-evaluation", name=run_name)

            wandb.log({"eval": self.results})
            logger.info("Results logged to W&B")
        except ImportError:
            logger.warning("wandb not installed. Skipping W&B logging.")
