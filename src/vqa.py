"""BLIP Visual Question Answering module."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import BlipForQuestionAnswering, BlipProcessor

from src.device import choose_device, move_batch_to_device
from src.preprocessing import ensure_pil_rgb


@dataclass
class VQAResult:
    answer: str
    model_name: str
    device: str


class VisualQuestionAnswerer:
    """Answer natural-language questions about an image using BLIP VQA."""

    def __init__(self, model_name_or_path: str, device: str = "auto", local_files_only: bool = False):
        self.model_name_or_path = model_name_or_path
        self.device = choose_device(device)
        self.processor = BlipProcessor.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.model = BlipForQuestionAnswering.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.model.to(self.device)
        self.model.eval()

    def answer(self, image, question: str, max_new_tokens: int = 20) -> VQAResult:
        if not question or not question.strip():
            raise ValueError("A non-empty question is required.")

        pil_image = ensure_pil_rgb(image)
        inputs = self.processor(pil_image, question.strip(), return_tensors="pt")
        inputs = move_batch_to_device(inputs, self.device)

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)

        answer = self.processor.decode(output_ids[0], skip_special_tokens=True).strip()
        answer = " ".join(answer.split())
        if answer and answer[-1] not in ".!?":
            answer += "."
        return VQAResult(answer=answer, model_name=self.model_name_or_path, device=self.device)
