"""CLI entry point: evaluate a fine-tuned model."""

from __future__ import annotations

import argparse
import json
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned LLM")
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the model to evaluate",
    )
    parser.add_argument(
        "--eval-data",
        type=str,
        required=True,
        help="Path to evaluation data JSON (list of {prompt, reference})",
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=["perplexity", "bleu", "rouge"],
        help="Metrics to compute",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./outputs/eval_results.json",
        help="Path to save results",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Max tokens for generation-based metrics",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Log results to Weights & Biases",
    )
    args = parser.parse_args()

    try:
        from src.evaluation.evaluator import ModelEvaluator

        logger.info(f"=" * 60)
        logger.info(f"LLM Evaluation Pipeline")
        logger.info(f"Model: {args.model_path}")
        logger.info(f"Metrics: {args.metrics}")
        logger.info(f"=" * 60)

        # Load evaluation data
        with open(args.eval_data) as f:
            eval_data = json.load(f)
        logger.info(f"Loaded {len(eval_data)} evaluation samples")

        # Run evaluation
        evaluator = ModelEvaluator(model_path=args.model_path)
        results = evaluator.evaluate(
            eval_data=eval_data,
            metrics=args.metrics,
            max_new_tokens=args.max_new_tokens,
        )

        # Save results
        evaluator.save_results(args.output)

        # Log to W&B
        if args.wandb:
            evaluator.log_to_wandb()

        logger.info(f"=" * 60)
        logger.info(f"Evaluation complete!")
        logger.info(f"Results: {json.dumps(results, indent=2, default=str)}")
        logger.info(f"Saved to: {args.output}")
        logger.info(f"=" * 60)

    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
