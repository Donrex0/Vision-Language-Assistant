"""Image preprocessing helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def ensure_pil_rgb(image: Any) -> Image.Image:
    """Convert a user-provided image into a RGB PIL image.

    Gradio can return PIL images, NumPy arrays, or file paths depending on configuration.
    This function makes the rest of the pipeline independent of the source format.
    """
    if image is None:
        raise ValueError("No image was provided.")

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")

    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        if image.shape[-1] == 4:
            image = image[:, :, :3]
        return Image.fromarray(image.astype("uint8")).convert("RGB")

    raise TypeError(f"Unsupported image type: {type(image)!r}")
