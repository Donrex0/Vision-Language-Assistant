"""Configuration helpers for models, paths, and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
DEFAULT_VQA_MODEL = "Salesforce/blip-vqa-base"
DEFAULT_TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-en-fr"
OPTIONAL_LARGE_CAPTION_MODEL = "Salesforce/blip-image-captioning-large"


MODEL_SETS = {
    "caption-only": [DEFAULT_CAPTION_MODEL],
    "base": [DEFAULT_CAPTION_MODEL, DEFAULT_VQA_MODEL, DEFAULT_TRANSLATION_MODEL],
    "advanced": [
        DEFAULT_CAPTION_MODEL,
        OPTIONAL_LARGE_CAPTION_MODEL,
        DEFAULT_VQA_MODEL,
        DEFAULT_TRANSLATION_MODEL,
    ],
}


def str_to_bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def safe_model_dirname(model_id: str) -> str:
    """Convert Hugging Face repo IDs to folder-safe names.

    Example:
        Salesforce/blip-vqa-base -> Salesforce--blip-vqa-base
    """
    return model_id.replace("/", "--")


def resolve_model_source(model_or_path: str, models_dir: str | Path, local_only: bool) -> str:
    """Resolve a model ID to a local folder if available.

    Priority:
        1. Direct path if model_or_path is already a local folder.
        2. `models_dir/safe_model_dirname(model_or_path)` if it exists.
        3. Hugging Face model ID if local_only is False.
    """
    direct_path = Path(model_or_path)
    if direct_path.exists():
        return str(direct_path)

    local_path = Path(models_dir) / safe_model_dirname(model_or_path)
    if local_path.exists():
        return str(local_path)

    if local_only:
        raise FileNotFoundError(
            f"Local model not found for '{model_or_path}'. Expected folder: {local_path}. "
            "Run `python scripts/download_models.py --model-set base` first, "
            "or set VLA_LOCAL_ONLY=0 to allow automatic downloads."
        )

    return model_or_path


@dataclass(frozen=True)
class AppConfig:
    caption_model: str = DEFAULT_CAPTION_MODEL
    vqa_model: str = DEFAULT_VQA_MODEL
    translation_model: str = DEFAULT_TRANSLATION_MODEL
    models_dir: str = "models"
    local_only: bool = False
    device: str = "auto"

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            caption_model=os.getenv("VLA_CAPTION_MODEL", DEFAULT_CAPTION_MODEL),
            vqa_model=os.getenv("VLA_VQA_MODEL", DEFAULT_VQA_MODEL),
            translation_model=os.getenv("VLA_TRANSLATION_MODEL", DEFAULT_TRANSLATION_MODEL),
            models_dir=os.getenv("VLA_MODELS_DIR", "models"),
            local_only=str_to_bool(os.getenv("VLA_LOCAL_ONLY"), default=False),
            device=os.getenv("VLA_DEVICE", "auto"),
        )

    def caption_source(self) -> str:
        return resolve_model_source(self.caption_model, self.models_dir, self.local_only)

    def vqa_source(self) -> str:
        return resolve_model_source(self.vqa_model, self.models_dir, self.local_only)

    def translation_source(self) -> str:
        return resolve_model_source(self.translation_model, self.models_dir, self.local_only)
