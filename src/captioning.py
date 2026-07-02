"""BLIP image captioning module."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import BlipForConditionalGeneration, BlipProcessor

from src.device import choose_device, move_batch_to_device
from src.preprocessing import ensure_pil_rgb


STYLE_PROMPTS = {
    "Short": None,
    "Detailed": "a detailed description of",
    "Accessibility": "an accessible description of",
}


@dataclass
class CaptionResult:
    caption: str
    model_name: str
    device: str


class ImageCaptioner:
    """Image caption generator using BLIP.

    BLIP image captioning supports unconditional generation and prompt-conditioned generation.
    For short captions we use unconditional generation. For detailed/accessibility captions,
    we condition the decoder with a light prompt and then clean the output.
    """

    def __init__(self, model_name_or_path: str, device: str = "auto", local_files_only: bool = False):
        self.model_name_or_path = model_name_or_path
        self.device = choose_device(device)
        self.processor = BlipProcessor.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        image,
        style: str = "Short",
        decoding: str = "Beam search",
        max_new_tokens: int | None = None,
    ) -> CaptionResult:
        pil_image = ensure_pil_rgb(image)
        prompt = STYLE_PROMPTS.get(style, None)

        if prompt:
            inputs = self.processor(pil_image, prompt, return_tensors="pt")
        else:
            inputs = self.processor(pil_image, return_tensors="pt")
        inputs = move_batch_to_device(inputs, self.device)

        generation_kwargs = self._generation_kwargs(
            style=style,
            decoding=decoding,
            max_new_tokens=max_new_tokens,
        )

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **generation_kwargs)

        caption = self.processor.decode(output_ids[0], skip_special_tokens=True).strip()
        caption = self._clean_caption(caption=caption, prompt=prompt, style=style)
        return CaptionResult(caption=caption, model_name=self.model_name_or_path, device=self.device)

    @staticmethod
    def _generation_kwargs(style: str, decoding: str, max_new_tokens: int | None) -> dict:
        if max_new_tokens is None:
            max_new_tokens = 35 if style == "Short" else 60

        kwargs = {
            "max_new_tokens": max_new_tokens,
            "min_length": 5,
            "repetition_penalty": 1.1,
        }

        if decoding == "Sampling":
            kwargs.update(
                {
                    "do_sample": True,
                    "top_p": 0.9,
                    "temperature": 0.8,
                    "num_beams": 1,
                }
            )
        else:
            kwargs.update(
                {
                    "do_sample": False,
                    "num_beams": 5,
                    "early_stopping": True,
                }
            )

        return kwargs

    @staticmethod
    def _clean_caption(caption: str, prompt: str | None, style: str) -> str:
        caption = " ".join(caption.split())
        if prompt and caption.lower().startswith(prompt.lower()):
            caption = caption[len(prompt) :].strip(" :,-")

        if caption and caption[-1] not in ".!?":
            caption += "."

        if style == "Accessibility" and caption:
            # Keep wording cautious because the model can be uncertain.
            caption = f"The image appears to show {caption[0].lower() + caption[1:]}"

        return caption
