"""Benchmark runner for systematic model comparison."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """Orchestrates evaluation across multiple metrics and models for comparison."""

    def __init__(self, output_dir: str = "./benchmark_results"):
        self.output_dir = output_dir
        self.results: list[dict[str, Any]] = []
        os.makedirs(output_dir, exist_ok=True)

    def run_benchmark(
        self,
        model_path: str,
        eval_data: list[dict[str, str]],
        model_name: Optional[str] = None,
        metrics: Optional[list[str]] = None,
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        """Run a complete benchmark for a single model.

        Args:
            model_path: Path to the model to evaluate.
            eval_data: List of dicts with 'prompt' and 'reference' keys.
            model_name: Human-readable name for the model.
            metrics: List of metrics to compute.
            max_new_tokens: Max tokens for generation.

        Returns:
            Benchmark results dictionary.
        """
        from src.evaluation.evaluator import ModelEvaluator

        model_name = model_name or os.path.basename(model_path)
        metrics = metrics or ["perplexity", "bleu", "rouge"]

        logger.info(f"Benchmarking model: {model_name} ({model_path})")

        evaluator = ModelEvaluator(model_path=model_path)
        eval_results = evaluator.evaluate(
            eval_data=eval_data,
            metrics=metrics,
            max_new_tokens=max_new_tokens,
        )

        benchmark_entry = {
            "model_name": model_name,
            "model_path": model_path,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metrics": eval_results,
            "config": {
                "max_new_tokens": max_new_tokens,
                "num_samples": len(eval_data),
            },
        }

        self.results.append(benchmark_entry)
        return benchmark_entry

    def compare_models(
        self,
        model_paths: list[str],
        eval_data: list[dict[str, str]],
        model_names: Optional[list[str]] = None,
        metrics: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Run benchmarks for multiple models and generate comparison.

        Args:
            model_paths: List of model paths to compare.
            eval_data: Shared evaluation data.
            model_names: Names for each model.
            metrics: Metrics to compute.

        Returns:
            List of benchmark results for all models.
        """
        model_names = model_names or [os.path.basename(p) for p in model_paths]

        for path, name in zip(model_paths, model_names):
            self.run_benchmark(
                model_path=path,
                eval_data=eval_data,
                model_name=name,
                metrics=metrics,
            )

        return self.results

    def generate_report(self) -> str:
        """Generate a markdown comparison report."""
        if not self.results:
            return "No benchmark results available."

        lines = [
            "# Model Benchmark Report",
            f"\nGenerated: {datetime.now(timezone.utc).isoformat()}",
            f"\nModels evaluated: {len(self.results)}",
            "\n## Results Summary\n",
        ]

        # Collect all metric names
        all_metrics = set()
        for r in self.results:
            for key in r["metrics"]:
                if isinstance(r["metrics"][key], (int, float)):
                    all_metrics.add(key)

        # Build comparison table
        headers = ["Model"] + sorted(all_metrics)
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

        for r in self.results:
            row = [r["model_name"]]
            for metric in sorted(all_metrics):
                val = r["metrics"].get(metric)
                if isinstance(val, float):
                    row.append(f"{val:.4f}")
                elif val is not None:
                    row.append(str(val))
                else:
                    row.append("N/A")
            lines.append("| " + " | ".join(row) + " |")

        report = "\n".join(lines)
        return report

    def save_results(self, filename: str = "benchmark_results.json") -> str:
        """Save all benchmark results to JSON."""
        output_path = os.path.join(self.output_dir, filename)
        with open(output_path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"Benchmark results saved to: {output_path}")
        return output_path

    def save_report(self, filename: str = "benchmark_report.md") -> str:
        """Save markdown report to file."""
        report = self.generate_report()
        output_path = os.path.join(self.output_dir, filename)
        with open(output_path, "w") as f:
            f.write(report)
        logger.info(f"Benchmark report saved to: {output_path}")
        return output_path
