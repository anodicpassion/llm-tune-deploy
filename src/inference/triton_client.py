"""Triton Inference Server client for LLM inference."""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import yaml

logger = logging.getLogger(__name__)


class TritonClient:
    """Client for NVIDIA Triton Inference Server.

    Supports both gRPC and HTTP protocols for inference requests.
    """

    def __init__(
        self,
        server_url: str = "localhost:8001",
        model_name: str = "llm_model",
        model_version: str = "1",
        protocol: str = "grpc",
    ):
        self.server_url = server_url
        self.model_name = model_name
        self.model_version = model_version
        self.protocol = protocol
        self._client = None

    @classmethod
    def from_config(cls, config_path: str) -> "TritonClient":
        """Create a TritonClient from a YAML config file."""
        with open(config_path) as f:
            config = yaml.safe_load(f)

        triton_cfg = config.get("engine", {}).get("triton", {})
        return cls(
            server_url=triton_cfg.get("server_url", "localhost:8001"),
            model_name=triton_cfg.get("model_name", "llm_model"),
            model_version=triton_cfg.get("model_version", "1"),
            protocol=triton_cfg.get("protocol", "grpc"),
        )

    def _get_client(self):
        """Lazily initialize the Triton client."""
        if self._client is not None:
            return self._client

        try:
            if self.protocol == "grpc":
                import tritonclient.grpc as grpcclient

                self._client = grpcclient.InferenceServerClient(url=self.server_url)
            else:
                import tritonclient.http as httpclient

                self._client = httpclient.InferenceServerClient(url=self.server_url)

            logger.info(
                f"Connected to Triton server at {self.server_url} ({self.protocol})"
            )
            return self._client
        except ImportError:
            raise ImportError(
                "tritonclient not installed. Install with: pip install tritonclient[all]"
            )

    def health_check(self) -> bool:
        """Check if the Triton server is healthy."""
        try:
            client = self._get_client()
            is_ready = client.is_server_ready()
            logger.info(f"Triton server ready: {is_ready}")
            return is_ready
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False

    def get_model_metadata(self) -> dict[str, Any]:
        """Get model metadata from the Triton server."""
        client = self._get_client()
        metadata = client.get_model_metadata(
            model_name=self.model_name,
            model_version=self.model_version,
        )

        if self.protocol == "grpc":
            return {
                "name": metadata.name,
                "versions": list(metadata.versions),
                "platform": metadata.platform,
                "inputs": [
                    {"name": inp.name, "datatype": inp.datatype, "shape": list(inp.shape)}
                    for inp in metadata.inputs
                ],
                "outputs": [
                    {"name": out.name, "datatype": out.datatype, "shape": list(out.shape)}
                    for out in metadata.outputs
                ],
            }
        else:
            return metadata

    def infer(
        self,
        input_text: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> dict[str, Any]:
        """Run inference on the Triton server.

        Args:
            input_text: Input text/prompt for the model.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling probability.

        Returns:
            Dictionary with 'text' and metadata.
        """
        client = self._get_client()

        # Prepare input tensors
        input_data = np.array([[input_text]], dtype=object)
        max_tokens_data = np.array([[max_tokens]], dtype=np.int32)
        temperature_data = np.array([[temperature]], dtype=np.float32)
        top_p_data = np.array([[top_p]], dtype=np.float32)

        if self.protocol == "grpc":
            import tritonclient.grpc as grpcclient

            inputs = [
                grpcclient.InferInput("text_input", input_data.shape, "BYTES"),
                grpcclient.InferInput("max_tokens", max_tokens_data.shape, "INT32"),
                grpcclient.InferInput("temperature", temperature_data.shape, "FP32"),
                grpcclient.InferInput("top_p", top_p_data.shape, "FP32"),
            ]
            inputs[0].set_data_from_numpy(input_data)
            inputs[1].set_data_from_numpy(max_tokens_data)
            inputs[2].set_data_from_numpy(temperature_data)
            inputs[3].set_data_from_numpy(top_p_data)

            outputs = [grpcclient.InferRequestedOutput("text_output")]

            response = client.infer(
                model_name=self.model_name,
                model_version=self.model_version,
                inputs=inputs,
                outputs=outputs,
            )

            output_text = response.as_numpy("text_output")[0].decode("utf-8")

        else:
            import tritonclient.http as httpclient

            inputs = [
                httpclient.InferInput("text_input", input_data.shape, "BYTES"),
                httpclient.InferInput("max_tokens", max_tokens_data.shape, "INT32"),
                httpclient.InferInput("temperature", temperature_data.shape, "FP32"),
                httpclient.InferInput("top_p", top_p_data.shape, "FP32"),
            ]
            inputs[0].set_data_from_numpy(input_data)
            inputs[1].set_data_from_numpy(max_tokens_data)
            inputs[2].set_data_from_numpy(temperature_data)
            inputs[3].set_data_from_numpy(top_p_data)

            outputs = [httpclient.InferRequestedOutput("text_output")]

            response = client.infer(
                model_name=self.model_name,
                model_version=self.model_version,
                inputs=inputs,
                outputs=outputs,
            )

            output_text = response.as_numpy("text_output")[0].decode("utf-8")

        return {
            "text": output_text,
            "model": self.model_name,
            "model_version": self.model_version,
        }

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the Triton-hosted model."""
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "server_url": self.server_url,
            "protocol": self.protocol,
            "engine": "triton",
            "healthy": self.health_check(),
        }
