"""Tests for the evaluation module."""

import pytest


class TestModelEvaluator:
    """Tests for ModelEvaluator (with mocked models)."""

    def test_evaluator_requires_model_or_path(self):
        from src.evaluation.evaluator import ModelEvaluator

        with pytest.raises(ValueError, match="Either model or model_path"):
            ModelEvaluator()


class TestBenchmarkRunner:
    """Tests for the BenchmarkRunner."""

    def test_runner_init(self, tmp_path):
        from src.evaluation.benchmark import BenchmarkRunner

        runner = BenchmarkRunner(output_dir=str(tmp_path / "benchmarks"))
        assert runner.results == []

    def test_empty_report(self, tmp_path):
        from src.evaluation.benchmark import BenchmarkRunner

        runner = BenchmarkRunner(output_dir=str(tmp_path))
        report = runner.generate_report()
        assert "No benchmark results" in report

    def test_save_results(self, tmp_path):
        import json

        from src.evaluation.benchmark import BenchmarkRunner

        runner = BenchmarkRunner(output_dir=str(tmp_path))
        runner.results = [
            {
                "model_name": "test-model",
                "metrics": {"perplexity": 10.5, "bleu": 0.45},
            }
        ]

        output_path = runner.save_results()
        assert (tmp_path / "benchmark_results.json").exists()

        with open(output_path) as f:
            saved = json.load(f)
        assert len(saved) == 1
        assert saved[0]["model_name"] == "test-model"

    def test_generate_report_with_results(self, tmp_path):
        from src.evaluation.benchmark import BenchmarkRunner

        runner = BenchmarkRunner(output_dir=str(tmp_path))
        runner.results = [
            {
                "model_name": "model-a",
                "metrics": {"perplexity": 10.5, "bleu": 0.45},
            },
            {
                "model_name": "model-b",
                "metrics": {"perplexity": 8.2, "bleu": 0.52},
            },
        ]

        report = runner.generate_report()
        assert "model-a" in report
        assert "model-b" in report
        assert "perplexity" in report
