from __future__ import annotations

import os
# Force Hugging Face cache to reside on the F: drive in the project workspace
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HOME"] = os.path.join(PROJECT_ROOT, "output", "hf_cache")

import logging
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)


class SceneVQA:
    """Lazy BLIP VQA runner for event scene analysis."""

    MODEL_NAME = "Salesforce/blip-vqa-capfilt-large"
    ANALYSIS_QUESTIONS = [
        "How crowded does this event venue appear?",
        "What type of event is taking place in this image?",
        "What is the approximate crowd density - low, medium, or high?",
        "Is the venue indoor or outdoor?",
        "What is the dominant color scheme of this event?",
        "Are there any safety concerns visible in this image?",
        "What is the overall atmosphere or mood of this event?",
        "Estimate what percentage of the venue space is occupied by people.",
    ]

    def __init__(self) -> None:
        self.processor: Any | None = None
        self.model: Any | None = None
        self.torch: Any | None = None
        self.device = "cpu"
        self.dtype: Any | None = None

    def _load_model(self) -> None:
        """Load BLIP processor and model on first use."""
        if self.processor is not None and self.model is not None:
            return

        try:
            import torch
            from transformers import BlipForQuestionAnswering, BlipProcessor
        except ImportError as exc:
            raise ImportError(
                "BLIP VQA requires torch and transformers. Install dependencies with "
                "`pip install -r requirements.txt` from the EventSight project."
            ) from exc

        self.torch = torch
        cuda_available = torch.cuda.is_available()
        self.device = "cuda" if cuda_available else "cpu"
        self.dtype = torch.float16 if cuda_available else torch.float32

        if not cuda_available:
            warning = (
                "CUDA is not available. BLIP will run on CPU."
            )
            print(warning)
            logger.warning(warning)

        try:
            self.processor = BlipProcessor.from_pretrained(self.MODEL_NAME)
            self.model = BlipForQuestionAnswering.from_pretrained(
                self.MODEL_NAME,
                torch_dtype=self.dtype,
            )
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            logger.exception("Failed to load BLIP model: %s", self.MODEL_NAME)
            self.processor = None
            self.model = None
            raise RuntimeError(
                "Could not load BLIP model "
                f"'{self.MODEL_NAME}'. Check your internet connection, available "
                "memory, and installed torch/transformers versions."
            ) from exc

    def answer_question(self, image_pil: Image.Image, question: str) -> str:
        """Answer one natural-language question about a PIL image."""
        self._validate_image(image_pil)
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string.")

        self._load_model()

        try:
            inputs = self.processor(
                images=image_pil.convert("RGB"),
                text=question.strip(),
                return_tensors="pt",
            )
            inputs = {
                key: value.to(device=self.device, dtype=self.dtype)
                if hasattr(value, "to") and value.is_floating_point()
                else value.to(self.device)
                if hasattr(value, "to")
                else value
                for key, value in inputs.items()
            }

            with self.torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=50,
                    num_beams=4,
                )

            answer = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
            )[0].strip()
            return answer
        except Exception as exc:
            logger.exception("BLIP failed to answer question: %s", question)
            raise RuntimeError(
                "BLIP could not answer the visual question. Try a smaller image, "
                "confirm torch/transformers are installed correctly, or skip VQA on CPU."
            ) from exc

    def run_predefined_analysis(self, image_pil: Image.Image) -> dict[str, str]:
        """Run all predefined EventSight VQA prompts."""
        self._validate_image(image_pil)
        return {
            question: self.answer_question(image_pil, question)
            for question in self.ANALYSIS_QUESTIONS
        }

    @staticmethod
    def _validate_image(image_pil: Image.Image) -> None:
        if not isinstance(image_pil, Image.Image):
            raise TypeError("image_pil must be a PIL.Image.Image instance.")
