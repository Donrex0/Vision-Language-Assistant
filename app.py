"""Gradio app for the Vision-Language Assistant.

Run:
    python app.py
"""

from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import Any

import gradio as gr
from dotenv import load_dotenv

from src.pipeline import VisionLanguageAssistant
from src.config import AppConfig

load_dotenv()


@lru_cache(maxsize=1)
def get_assistant() -> VisionLanguageAssistant:
    """Load the assistant once and reuse it across Gradio calls."""
    config = AppConfig.from_env()
    return VisionLanguageAssistant(config=config)


def _format_metadata(metadata: dict[str, Any]) -> str:
    lines = []
    for key, value in metadata.items():
        lines.append(f"**{key}:** {value}")
    return "\n\n".join(lines)


def caption_image(image, style: str, decoding: str, translate_to_french: bool):
    if image is None:
        raise gr.Error("Please upload an image first.")

    start = time.perf_counter()
    assistant = get_assistant()
    result = assistant.describe_image(
        image=image,
        style=style,
        decoding=decoding,
        translate_to_french=translate_to_french,
    )
    elapsed = time.perf_counter() - start

    metadata = {
        "Caption model": result.get("caption_model", "unknown"),
        "Translation model": result.get("translation_model", "not used"),
        "Device": result.get("device", "unknown"),
        "Caption style": style,
        "Decoding": decoding,
        "Processing time": f"{elapsed:.2f} seconds",
    }

    return result["english_caption"], result.get("french_caption", ""), _format_metadata(metadata)


def answer_question(image, question: str, translate_answer: bool):
    if image is None:
        raise gr.Error("Please upload an image first.")
    if not question or not question.strip():
        raise gr.Error("Please type a question about the image.")

    start = time.perf_counter()
    assistant = get_assistant()
    result = assistant.answer_question(
        image=image,
        question=question.strip(),
        translate_answer=translate_answer,
    )
    elapsed = time.perf_counter() - start

    metadata = {
        "VQA model": result.get("vqa_model", "unknown"),
        "Translation model": result.get("translation_model", "not used"),
        "Device": result.get("device", "unknown"),
        "Processing time": f"{elapsed:.2f} seconds",
    }

    return result["answer"], result.get("french_answer", ""), _format_metadata(metadata)


def combined_assistant(image, question: str, style: str, decoding: str):
    if image is None:
        raise gr.Error("Please upload an image first.")

    assistant = get_assistant()
    caption_result = assistant.describe_image(
        image=image,
        style=style,
        decoding=decoding,
        translate_to_french=True,
    )

    answer = ""
    french_answer = ""
    if question and question.strip():
        vqa_result = assistant.answer_question(
            image=image,
            question=question.strip(),
            translate_answer=True,
        )
        answer = vqa_result["answer"]
        french_answer = vqa_result.get("french_answer", "")

    return (
        caption_result["english_caption"],
        caption_result.get("french_caption", ""),
        answer,
        french_answer,
    )


ABOUT_TEXT = """
# Vision-Language Assistant

This prototype combines computer vision and natural language processing.

**Implemented tasks:**

- Image captioning: image → English text description
- Multilingual extension: English caption → French caption
- Visual Question Answering: image + question → answer

**Default models:**

- `Salesforce/blip-image-captioning-base` for caption generation
- `Salesforce/blip-vqa-base` for image-based question answering
- `Helsinki-NLP/opus-mt-en-fr` for English→French translation

**Academic points to explain in the report:**

- Transformers and self-attention
- Vision Transformers and image patch embeddings
- Vision-language representation learning
- BLIP architecture for understanding and generation
- Image-text embedding spaces
- Caption evaluation with BLEU, ROUGE-L, CIDEr/BERTScore, and human analysis
- Limitations such as hallucination, counting errors, and dataset bias
"""

EVALUATION_TEXT = """
# Evaluation instructions

Use the script below after adding image paths and reference captions to `evaluation/sample_references.csv`.

```bash
python evaluation/evaluate_captions.py --csv evaluation/sample_references.csv --output outputs/evaluation_results.csv
```

Optional semantic metric:

```bash
python evaluation/evaluate_captions.py --csv evaluation/sample_references.csv --output outputs/evaluation_results.csv --bertscore
```

Recommended report table:

| Model | BLEU-1 | BLEU-4 | ROUGE-L | BERTScore F1 | Human Score |
|---|---:|---:|---:|---:|---:|
| BLIP base | fill after running | fill after running | fill after running | fill after running | fill manually |

Also include a qualitative error gallery:

- Correct caption
- Hallucinated object
- Wrong count
- Missed small object
- Wrong color or attribute
- Translation issue
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Vision-Language Assistant", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Vision-Language Assistant for Image Understanding
            Upload an image, generate English and French captions, and ask questions about the visual content.
            """
        )

        with gr.Tab("Captioning"):
            with gr.Row():
                with gr.Column(scale=1):
                    caption_image_input = gr.Image(type="pil", label="Upload image")
                    caption_style = gr.Dropdown(
                        choices=["Short", "Detailed", "Accessibility"],
                        value="Short",
                        label="Caption style",
                    )
                    caption_decoding = gr.Dropdown(
                        choices=["Beam search", "Sampling"],
                        value="Beam search",
                        label="Decoding strategy",
                    )
                    caption_translate = gr.Checkbox(value=True, label="Generate French translation")
                    caption_button = gr.Button("Generate caption", variant="primary")
                with gr.Column(scale=1):
                    english_caption = gr.Textbox(label="English caption", lines=3)
                    french_caption = gr.Textbox(label="French caption", lines=3)
                    caption_metadata = gr.Markdown()

            caption_button.click(
                fn=caption_image,
                inputs=[caption_image_input, caption_style, caption_decoding, caption_translate],
                outputs=[english_caption, french_caption, caption_metadata],
            )

        with gr.Tab("Visual Question Answering"):
            with gr.Row():
                with gr.Column(scale=1):
                    vqa_image_input = gr.Image(type="pil", label="Upload image")
                    question_input = gr.Textbox(
                        label="Question",
                        placeholder="Example: What is the person doing?",
                        lines=2,
                    )
                    translate_answer = gr.Checkbox(value=True, label="Translate answer to French")
                    vqa_button = gr.Button("Answer question", variant="primary")
                with gr.Column(scale=1):
                    answer_output = gr.Textbox(label="English answer", lines=2)
                    french_answer_output = gr.Textbox(label="French answer", lines=2)
                    vqa_metadata = gr.Markdown()

            vqa_button.click(
                fn=answer_question,
                inputs=[vqa_image_input, question_input, translate_answer],
                outputs=[answer_output, french_answer_output, vqa_metadata],
            )

        with gr.Tab("Full Assistant"):
            with gr.Row():
                with gr.Column(scale=1):
                    full_image = gr.Image(type="pil", label="Upload image")
                    full_question = gr.Textbox(
                        label="Optional question",
                        placeholder="Example: How many people are visible?",
                        lines=2,
                    )
                    full_style = gr.Dropdown(
                        choices=["Short", "Detailed", "Accessibility"],
                        value="Detailed",
                        label="Caption style",
                    )
                    full_decoding = gr.Dropdown(
                        choices=["Beam search", "Sampling"],
                        value="Beam search",
                        label="Decoding strategy",
                    )
                    full_button = gr.Button("Run assistant", variant="primary")
                with gr.Column(scale=1):
                    full_caption_en = gr.Textbox(label="English caption", lines=3)
                    full_caption_fr = gr.Textbox(label="French caption", lines=3)
                    full_answer_en = gr.Textbox(label="English answer", lines=2)
                    full_answer_fr = gr.Textbox(label="French answer", lines=2)

            full_button.click(
                fn=combined_assistant,
                inputs=[full_image, full_question, full_style, full_decoding],
                outputs=[full_caption_en, full_caption_fr, full_answer_en, full_answer_fr],
            )

        with gr.Tab("Evaluation"):
            gr.Markdown(EVALUATION_TEXT)

        with gr.Tab("About"):
            gr.Markdown(ABOUT_TEXT)

    return demo


if __name__ == "__main__":
    config = AppConfig.from_env()
    demo = build_demo()
    demo.launch(
        server_name=os.getenv("VLA_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("VLA_SERVER_PORT", "7860")),
        share=os.getenv("VLA_SHARE", "0").lower() in {"1", "true", "yes"},
    )
