"""CLI entry point: launch the inference API server."""

from __future__ import annotations

import argparse
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Launch LLM inference API server")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/inference_config.yaml",
        help="Path to inference config YAML",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Server host (overrides config)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Server port (overrides config)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of workers (overrides config)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )
    args = parser.parse_args()

    try:
        import yaml
        import uvicorn

        # Load config for server settings
        config = {}
        if os.path.exists(args.config):
            with open(args.config) as f:
                config = yaml.safe_load(f)

        server_cfg = config.get("server", {})
        host = args.host or server_cfg.get("host", "0.0.0.0")
        port = args.port or server_cfg.get("port", 8000)
        workers = args.workers or server_cfg.get("workers", 1)

        # Set config path for the app
        os.environ["INFERENCE_CONFIG"] = args.config

        logger.info(f"=" * 60)
        logger.info(f"LLM Inference API Server")
        logger.info(f"Config: {args.config}")
        logger.info(f"Server: {host}:{port} (workers={workers})")
        logger.info(f"Docs: http://{host}:{port}/docs")
        logger.info(f"=" * 60)

        uvicorn.run(
            "src.api.main:app",
            host=host,
            port=port,
            workers=workers,
            reload=args.reload,
            log_level="info",
        )

    except Exception as e:
        logger.error(f"Server failed to start: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
