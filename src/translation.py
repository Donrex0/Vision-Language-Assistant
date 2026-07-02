"""English to French translation module."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.device import choose_device, move_batch_to_device


@dataclass
class TranslationResult:
    text: str
    model_name: str
    device: str


class EnglishFrenchTranslator:
    """Translate English text into French using a seq2seq translation model."""

    def __init__(self, model_name_or_path: str, device: str = "auto", local_files_only: bool = False):
        self.model_name_or_path = model_name_or_path
        self.device = choose_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.model.to(self.device)
        self.model.eval()

    def translate(self, text: str, max_new_tokens: int = 80) -> TranslationResult:
        text = (text or "").strip()
        if not text:
            return TranslationResult(text="", model_name=self.model_name_or_path, device=self.device)

        inputs = self.tokenizer([text], return_tensors="pt", padding=True, truncation=True)
        inputs = move_batch_to_device(inputs, self.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=5,
                early_stopping=True,
            )

        translated = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        translated = " ".join(translated.split())
        if translated and translated[-1] not in ".!?":
            translated += "."
        return TranslationResult(text=translated, model_name=self.model_name_or_path, device=self.device)
