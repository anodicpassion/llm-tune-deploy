"""CLI entry point: run LLM fine-tuning."""

from __future__ import annotations

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune an LLM with LoRA/QLoRA")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--data-config",
        type=str,
        default="configs/data_config.yaml",
        help="Path to data config YAML",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint path",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge LoRA weights after training and save full model",
    )
    args = parser.parse_args()

    try:
        import yaml

        from src.data.loader import DatasetLoader
        from src.data.preprocessor import DataPreprocessor
        from src.training.trainer import FineTuner

        # Load configs
        with open(args.config) as f:
            train_config = yaml.safe_load(f)

        model_name = train_config["model"]["name"]
        logger.info(f"=" * 60)
        logger.info(f"LLM Fine-Tuning Pipeline")
        logger.info(f"Model: {model_name}")
        logger.info(f"Config: {args.config}")
        logger.info(f"=" * 60)

        # Step 1: Load dataset
        logger.info("Step 1/4: Loading dataset...")
        loader = DatasetLoader.from_config(args.data_config)
        raw_dataset = loader.load()
        logger.info(f"Loaded {len(raw_dataset)} samples")

        # Step 2: Preprocess
        logger.info("Step 2/4: Preprocessing dataset...")
        preprocessor = DataPreprocessor.from_config(args.data_config, tokenizer=model_name)

        with open(args.data_config) as f:
            data_config = yaml.safe_load(f)

        val_ratio = data_config.get("dataset", {}).get("val_split", 0.1)
        processed = preprocessor.prepare(raw_dataset, val_ratio=val_ratio, tokenize=False)
        logger.info(
            f"Processed: train={len(processed['train'])}, "
            f"val={len(processed.get('validation', []))}"
        )

        # Step 3: Fine-tune
        logger.info("Step 3/4: Starting fine-tuning...")
        finetuner = FineTuner(model_name=model_name, config=train_config)
        metrics = finetuner.train(
            dataset=processed,
            resume_from_checkpoint=args.resume,
        )
        logger.info(f"Training metrics: {metrics}")

        # Step 4: Save model
        logger.info("Step 4/4: Saving model...")
        output_dir = finetuner.save(
            output_dir=args.output_dir,
            save_full_model=args.merge,
        )

        logger.info(f"=" * 60)
        logger.info(f"Fine-tuning complete!")
        logger.info(f"Model saved to: {output_dir}")
        logger.info(f"=" * 60)

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
