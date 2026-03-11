"""RAG evaluation using the Ragas framework."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)


class RagasEvaluator:
    """Evaluates RAG pipelines using Ragas metrics.

    Metrics:
    - Faithfulness: Are answers grounded in the given context?
    - Answer Relevancy: Is the answer relevant to the question?
    - Context Precision: Is relevant context ranked higher?
    - Context Recall: Is all ground-truth info present in context?
    """

    def __init__(
        self,
        metrics: Optional[list[str]] = None,
    ):
        self.metric_names = metrics or [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        ]
        self.results: dict[str, Any] = {}
        self._ragas_metrics = None

    def _load_metrics(self):
        """Lazily load Ragas metric instances."""
        if self._ragas_metrics is not None:
            return

        try:
            from ragas.metrics import (
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )

            metric_registry = {
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
                "context_precision": context_precision,
                "context_recall": context_recall,
            }

            self._ragas_metrics = [
                metric_registry[name]
                for name in self.metric_names
                if name in metric_registry
            ]

            logger.info(f"Loaded Ragas metrics: {self.metric_names}")
        except ImportError:
            raise ImportError(
                "Ragas is not installed. Install it with: pip install ragas"
            )

    def evaluate(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        ground_truths: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """Run Ragas evaluation.

        Args:
            questions: List of questions/prompts.
            answers: List of model-generated answers.
            contexts: List of context lists (each question can have multiple contexts).
            ground_truths: Optional list of ground truth answers.

        Returns:
            Dictionary of metric name -> score.
        """
        self._load_metrics()

        try:
            from datasets import Dataset
            from ragas import evaluate as ragas_evaluate

            # Prepare evaluation dataset
            eval_data = {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
            }
            if ground_truths:
                eval_data["ground_truth"] = ground_truths

            eval_dataset = Dataset.from_dict(eval_data)

            logger.info(f"Running Ragas evaluation on {len(questions)} samples...")
            result = ragas_evaluate(
                dataset=eval_dataset,
                metrics=self._ragas_metrics,
            )

            self.results = dict(result)
            logger.info(f"Ragas results: {self.results}")
            return self.results

        except Exception as e:
            logger.error(f"Ragas evaluation failed: {e}")
            raise

    def save_results(self, output_path: str) -> None:
        """Save evaluation results to JSON."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"Ragas results saved to: {output_path}")

    def log_to_wandb(self, run_name: Optional[str] = None) -> None:
        """Log Ragas results to Weights & Biases."""
        try:
            import wandb

            if not wandb.run:
                wandb.init(project="llm-rag-evaluation", name=run_name)

            wandb.log({"ragas": self.results})
            logger.info("Ragas results logged to W&B")
        except ImportError:
            logger.warning("wandb not installed. Skipping W&B logging.")
