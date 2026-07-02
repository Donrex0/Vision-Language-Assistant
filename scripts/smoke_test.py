"""Smoke test for local setup.

This script creates a simple synthetic image and runs captioning, translation, and VQA.
It requires the models to be downloaded or internet access to Hugging Face.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig
from src.pipeline import VisionLanguageAssistant


def make_test_image() -> Image.Image:
    image = Image.new("RGB", (640, 420), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 250, 590, 330), fill="gray")
    draw.ellipse((120, 220, 220, 320), outline="black", width=8)
    draw.ellipse((420, 220, 520, 320), outline="black", width=8)
    draw.line((170, 270, 300, 160, 470, 270), fill="black", width=6)
    draw.line((300, 160, 300, 110), fill="black", width=6)
    draw.ellipse((275, 75, 325, 125), fill="black")
    draw.line((300, 125, 260, 210), fill="black", width=6)
    draw.line((300, 125, 360, 210), fill="black", width=6)
    return image


def main() -> None:
    config = AppConfig.from_env()
    assistant = VisionLanguageAssistant(config=config)
    image = make_test_image()

    print("Running captioning...")
    caption = assistant.describe_image(image, style="Short", decoding="Beam search", translate_to_french=True)
    print(caption)

    print("\nRunning VQA...")
    answer = assistant.answer_question(image, "What is drawn in the image?", translate_answer=True)
    print(answer)

    print("\nSmoke test completed.")


if __name__ == "__main__":
    main()
