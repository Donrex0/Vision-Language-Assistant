"""High-level pipeline combining captioning, translation, and VQA."""

from __future__ import annotations

from src.captioning import ImageCaptioner
from src.config import AppConfig
from src.translation import EnglishFrenchTranslator
from src.vqa import VisualQuestionAnswerer


class VisionLanguageAssistant:
    """Lazy-loading assistant for all supported tasks."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._captioner: ImageCaptioner | None = None
        self._vqa: VisualQuestionAnswerer | None = None
        self._translator: EnglishFrenchTranslator | None = None

    @property
    def captioner(self) -> ImageCaptioner:
        if self._captioner is None:
            self._captioner = ImageCaptioner(
                model_name_or_path=self.config.caption_source(),
                device=self.config.device,
                local_files_only=self.config.local_only,
            )
        return self._captioner

    @property
    def vqa(self) -> VisualQuestionAnswerer:
        if self._vqa is None:
            self._vqa = VisualQuestionAnswerer(
                model_name_or_path=self.config.vqa_source(),
                device=self.config.device,
                local_files_only=self.config.local_only,
            )
        return self._vqa

    @property
    def translator(self) -> EnglishFrenchTranslator:
        if self._translator is None:
            self._translator = EnglishFrenchTranslator(
                model_name_or_path=self.config.translation_source(),
                device=self.config.device,
                local_files_only=self.config.local_only,
            )
        return self._translator

    def describe_image(
        self,
        image,
        style: str = "Short",
        decoding: str = "Beam search",
        translate_to_french: bool = True,
    ) -> dict:
        caption_result = self.captioner.generate(image=image, style=style, decoding=decoding)

        french_caption = ""
        translation_model = "not used"
        if translate_to_french:
            translation_result = self.translator.translate(caption_result.caption)
            french_caption = translation_result.text
            translation_model = translation_result.model_name

        return {
            "english_caption": caption_result.caption,
            "french_caption": french_caption,
            "caption_model": caption_result.model_name,
            "translation_model": translation_model,
            "device": caption_result.device,
        }

    def answer_question(self, image, question: str, translate_answer: bool = True) -> dict:
        vqa_result = self.vqa.answer(image=image, question=question)

        french_answer = ""
        translation_model = "not used"
        if translate_answer:
            translation_result = self.translator.translate(vqa_result.answer)
            french_answer = translation_result.text
            translation_model = translation_result.model_name

        return {
            "answer": vqa_result.answer,
            "french_answer": french_answer,
            "vqa_model": vqa_result.model_name,
            "translation_model": translation_model,
            "device": vqa_result.device,
        }
