"""CLI entry point: merge LoRA weights and export model."""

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
    parser = argparse.ArgumentParser(description="Export and merge LoRA model")
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Base model name or path",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        required=True,
        help="Path to LoRA adapter weights",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Path to save the merged model",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push merged model to Hugging Face Hub",
    )
    parser.add_argument(
        "--hub-model-id",
        type=str,
        default=None,
        help="Hub model ID (e.g., username/model-name)",
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="Register model in local registry",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Name for model registry",
    )
    args = parser.parse_args()

    try:
        from src.registry.model_registry import ModelRegistry

        logger.info(f"=" * 60)
        logger.info(f"Model Export Pipeline")
        logger.info(f"Base model: {args.base_model}")
        logger.info(f"Adapter: {args.adapter_path}")
        logger.info(f"Output: {args.output_path}")
        logger.info(f"=" * 60)

        # Merge LoRA weights
        output_path = ModelRegistry.merge_lora(
            base_model_name=args.base_model,
            adapter_path=args.adapter_path,
            output_path=args.output_path,
            push_to_hub=args.push_to_hub,
            hub_model_id=args.hub_model_id,
        )

        # Register in local registry
        if args.register:
            model_name = args.model_name or "merged-model"
            registry = ModelRegistry()
            registry.register_model(
                model_path=output_path,
                model_name=model_name,
                metadata={
                    "base_model": args.base_model,
                    "adapter_path": args.adapter_path,
                    "merged": True,
                },
            )
            logger.info(f"Registered as: {model_name}")

        logger.info(f"=" * 60)
        logger.info(f"Export complete! Model saved to: {output_path}")
        logger.info(f"=" * 60)

    except Exception as e:
        logger.error(f"Export failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
