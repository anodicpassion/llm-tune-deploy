"""Model versioning and registry for managing fine-tuned models."""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Local model registry for versioning, saving, and managing fine-tuned models.

    Registry structure:
        registry_path/
        ├── manifest.json          # Index of all model versions
        ├── model-name/
        │   ├── v1/                # Version directory
        │   │   ├── model files...
        │   │   └── metadata.json
        │   └── v2/
        └── another-model/
    """

    def __init__(self, registry_path: str = "./model_registry"):
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.registry_path / "manifest.json"
        self.manifest = self._load_manifest()

    def _load_manifest(self) -> dict[str, Any]:
        """Load or create the registry manifest."""
        if self.manifest_path.exists():
            with open(self.manifest_path) as f:
                return json.load(f)
        return {"models": {}, "created": datetime.now(timezone.utc).isoformat()}

    def _save_manifest(self) -> None:
        """Save the registry manifest."""
        self.manifest["updated"] = datetime.now(timezone.utc).isoformat()
        with open(self.manifest_path, "w") as f:
            json.dump(self.manifest, f, indent=2)

    def register_model(
        self,
        model_path: str,
        model_name: str,
        version: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        copy_files: bool = True,
    ) -> dict[str, Any]:
        """Register a model version in the registry.

        Args:
            model_path: Path to the model files to register.
            model_name: Name for the model.
            version: Version string (auto-incremented if None).
            metadata: Additional metadata (training config, metrics, etc.).
            copy_files: If True, copy model files to registry. If False, just register path.

        Returns:
            Registration info dictionary.
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model path not found: {model_path}")

        # Auto-increment version
        if version is None:
            existing = self.manifest.get("models", {}).get(model_name, {}).get("versions", [])
            version = f"v{len(existing) + 1}"

        # Create version directory
        version_dir = self.registry_path / model_name / version
        version_dir.mkdir(parents=True, exist_ok=True)

        # Copy or link model files
        if copy_files:
            if model_path.is_dir():
                shutil.copytree(model_path, version_dir, dirs_exist_ok=True)
            else:
                shutil.copy2(model_path, version_dir)
            logger.info(f"Copied model files to: {version_dir}")
        else:
            # Just save reference
            (version_dir / "model_path.txt").write_text(str(model_path))

        # Save metadata
        reg_info = {
            "model_name": model_name,
            "version": version,
            "source_path": str(model_path),
            "registry_path": str(version_dir),
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        }

        with open(version_dir / "metadata.json", "w") as f:
            json.dump(reg_info, f, indent=2)

        # Update manifest
        if model_name not in self.manifest.get("models", {}):
            self.manifest.setdefault("models", {})[model_name] = {
                "versions": [],
                "latest": None,
            }

        model_entry = self.manifest["models"][model_name]
        model_entry["versions"].append(version)
        model_entry["latest"] = version
        self._save_manifest()

        logger.info(f"Registered model: {model_name} {version}")
        return reg_info

    def get_model_path(
        self, model_name: str, version: Optional[str] = None
    ) -> str:
        """Get the path to a registered model version.

        Args:
            model_name: Name of the model.
            version: Version string. If None, returns latest.

        Returns:
            Path to the model version directory.
        """
        model_entry = self.manifest.get("models", {}).get(model_name)
        if model_entry is None:
            raise ValueError(f"Model '{model_name}' not found in registry")

        version = version or model_entry["latest"]
        version_dir = self.registry_path / model_name / version

        if not version_dir.exists():
            raise FileNotFoundError(f"Version directory not found: {version_dir}")

        # Check if it's a reference
        ref_file = version_dir / "model_path.txt"
        if ref_file.exists():
            return ref_file.read_text().strip()

        return str(version_dir)

    def list_models(self) -> dict[str, Any]:
        """List all registered models and their versions."""
        return self.manifest.get("models", {})

    def get_metadata(
        self, model_name: str, version: Optional[str] = None
    ) -> dict[str, Any]:
        """Get metadata for a model version."""
        model_path = self.get_model_path(model_name, version)
        metadata_file = Path(model_path) / "metadata.json"

        if metadata_file.exists():
            with open(metadata_file) as f:
                return json.load(f)
        return {}

    def delete_version(self, model_name: str, version: str) -> None:
        """Delete a model version from the registry."""
        version_dir = self.registry_path / model_name / version

        if version_dir.exists():
            shutil.rmtree(version_dir)
            logger.info(f"Deleted: {model_name}/{version}")

        model_entry = self.manifest.get("models", {}).get(model_name, {})
        if version in model_entry.get("versions", []):
            model_entry["versions"].remove(version)
            if model_entry["latest"] == version:
                model_entry["latest"] = (
                    model_entry["versions"][-1] if model_entry["versions"] else None
                )
            self._save_manifest()

    @staticmethod
    def merge_lora(
        base_model_name: str,
        adapter_path: str,
        output_path: str,
        push_to_hub: bool = False,
        hub_model_id: Optional[str] = None,
    ) -> str:
        """Merge LoRA adapter weights with the base model.

        Args:
            base_model_name: HF model name or path for the base model.
            adapter_path: Path to the LoRA adapter weights.
            output_path: Path to save the merged model.
            push_to_hub: Whether to push to Hugging Face Hub.
            hub_model_id: Hub model ID (required if push_to_hub is True).

        Returns:
            Path to the merged model.
        """
        logger.info(f"Loading base model: {base_model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        logger.info(f"Loading LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(base_model, adapter_path)

        logger.info("Merging LoRA weights...")
        merged_model = model.merge_and_unload()

        # Save merged model
        os.makedirs(output_path, exist_ok=True)
        merged_model.save_pretrained(output_path)

        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        tokenizer.save_pretrained(output_path)

        logger.info(f"Merged model saved to: {output_path}")

        # Push to Hub if requested
        if push_to_hub and hub_model_id:
            logger.info(f"Pushing to Hub: {hub_model_id}")
            merged_model.push_to_hub(hub_model_id)
            tokenizer.push_to_hub(hub_model_id)
            logger.info(f"Pushed to Hub: https://huggingface.co/{hub_model_id}")

        return output_path

    @staticmethod
    def push_to_hub(
        model_path: str,
        hub_model_id: str,
        private: bool = True,
    ) -> str:
        """Push a model to Hugging Face Hub.

        Args:
            model_path: Path to the model to push.
            hub_model_id: Hub model ID (e.g., "username/model-name").
            private: Whether to make the repo private.

        Returns:
            URL of the Hub model.
        """
        from huggingface_hub import HfApi

        api = HfApi()

        logger.info(f"Pushing {model_path} to Hub: {hub_model_id}")
        api.upload_folder(
            folder_path=model_path,
            repo_id=hub_model_id,
            repo_type="model",
            create_pr=False,
        )

        url = f"https://huggingface.co/{hub_model_id}"
        logger.info(f"Uploaded to: {url}")
        return url
