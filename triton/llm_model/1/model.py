"""Triton Python backend for LLM inference."""

import json
import logging

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import triton_python_backend_utils as pb_utils

logger = logging.getLogger(__name__)


class TritonPythonModel:
    """Triton Python backend model for LLM text generation."""

    def initialize(self, args):
        """Load the model and tokenizer."""
        model_config = json.loads(args["model_config"])

        # Get model path from parameters
        model_path = "/models/llm"
        for key, value in model_config.get("parameters", {}).items():
            if key == "model_path":
                model_path = value["string_value"]

        logger.info(f"Loading model from: {model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()
        logger.info("Model loaded successfully")

    def execute(self, requests):
        """Process inference requests."""
        responses = []

        for request in requests:
            # Extract inputs
            text_input = (
                pb_utils.get_input_tensor_by_name(request, "text_input")
                .as_numpy()
                .flatten()[0]
                .decode("utf-8")
            )

            max_tokens = int(
                pb_utils.get_input_tensor_by_name(request, "max_tokens")
                .as_numpy()
                .flatten()[0]
            )

            temperature = float(
                pb_utils.get_input_tensor_by_name(request, "temperature")
                .as_numpy()
                .flatten()[0]
            )

            top_p = float(
                pb_utils.get_input_tensor_by_name(request, "top_p")
                .as_numpy()
                .flatten()[0]
            )

            # Tokenize and generate
            inputs = self.tokenizer(
                text_input,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            ).to(self.model.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=max(temperature, 0.01),
                    top_p=top_p,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            # Decode generated tokens (exclude prompt)
            input_length = inputs["input_ids"].shape[1]
            generated_text = self.tokenizer.decode(
                outputs[0][input_length:], skip_special_tokens=True
            )

            # Create output tensor
            output_tensor = pb_utils.Tensor(
                "text_output",
                np.array([[generated_text]], dtype=object),
            )

            response = pb_utils.InferenceResponse(output_tensors=[output_tensor])
            responses.append(response)

        return responses

    def finalize(self):
        """Cleanup resources."""
        logger.info("Model unloaded")
