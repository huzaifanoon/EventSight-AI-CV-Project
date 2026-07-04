"""Groq API scene chat integration for EventSight."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SceneChat:
    """Scene-aware conversational assistant backed by Groq."""

    MODEL_NAME = "llama-3.3-70b-versatile"
    MAX_HISTORY_MESSAGES = 10
    MISSING_API_KEY_MESSAGE = (
        "Groq chat is not configured. Add GROQ_API_KEY to your .env file to enable "
        "free-form scene conversation."
    )

    def __init__(self) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        self.api_key = os.getenv("GROQ_API_KEY")
        self.model_name = os.getenv("GROQ_MODEL", self.MODEL_NAME)
        self.client: Any | None = None
        self.scene_summary: dict[str, Any] = {}
        self.conversation_history: list[dict[str, str]] = []

        if not self.api_key:
            logger.warning("GROQ_API_KEY is not set.")
            return

        try:
            from groq import Groq

            self.client = Groq(api_key=self.api_key)
        except Exception as exc:
            logger.exception("Failed to initialize Groq client.")
            self.client = None
            self.initialization_error = (
                "Groq chat could not be initialized. Confirm the groq package is "
                "installed and your API key is valid."
            )
            self.initialization_exception = exc
        else:
            self.initialization_error = ""
            self.initialization_exception = None

    def set_scene_context(self, scene_summary: dict[str, Any]) -> None:
        """Store event analysis results for future chat prompts."""
        self.scene_summary = scene_summary or {}

    def chat(self, user_message: str) -> str:
        """Send a user message to Groq and return the assistant response."""
        if not user_message or not user_message.strip():
            return "Please enter a question about the event scene."

        clean_message = user_message.strip()
        self.conversation_history.append({"role": "user", "content": clean_message})
        self._trim_history()

        if not self.api_key:
            return self._append_fallback_response(clean_message, "Groq API key is not configured.")

        if self.client is None:
            reason = getattr(
                self,
                "initialization_error",
                "Groq chat is unavailable because the client could not be initialized.",
            )
            return self._append_fallback_response(clean_message, reason)

        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            *self.conversation_history,
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.3,
                max_tokens=250,
            )
            assistant_message = response.choices[0].message.content.strip()
        except Exception as exc:
            logger.exception("Groq chat request failed.")
            lowered = str(exc).lower()
            if "rate limit" in lowered or "429" in lowered:
                reason = "Groq is rate limiting requests right now."
            else:
                reason = "Groq could not answer from the remote API."
            return self._append_fallback_response(clean_message, reason)

        self.conversation_history.append(
            {"role": "assistant", "content": assistant_message}
        )
        self._trim_history()
        return assistant_message

    def clear_history(self) -> None:
        """Reset the chat history while keeping the current scene context."""
        self.conversation_history = []

    def get_history(self) -> list[dict[str, str]]:
        """Return a copy of the current conversation history."""
        return list(self.conversation_history)

    def _build_system_prompt(self) -> str:
        person_count = self.scene_summary.get("person_count", 0)
        raw_person_count = self.scene_summary.get("raw_person_count", person_count)
        count_method = str(self.scene_summary.get("count_method", "yolo_boxes")).replace("_", " ")
        object_counts = self.scene_summary.get("object_counts", {})
        space_utilization = float(self.scene_summary.get("space_utilization", 0.0) or 0.0)
        crowd_density_label = self.scene_summary.get("crowd_density_label", "Unknown")
        safety_level = self.scene_summary.get("safety_level", "Unknown")
        vqa_summary = self._format_vqa_summary(
            self.scene_summary.get("vqa_answers", {})
        )

        return f"""You are EventSight AI, an expert event analytics assistant. You are analyzing an event image with the following detected data:
- People detected: {person_count}
- Person count method: {count_method}
- Raw YOLO person boxes: {raw_person_count}
- Objects detected: {object_counts}
- Space utilization: {space_utilization:.1f}%
- Crowd density: {crowd_density_label}
- Safety assessment: {safety_level}
- Scene analysis: {vqa_summary}

Answer questions about this specific event scene concisely and professionally. 
Focus on event management insights: crowd flow, safety, space optimization, and event quality.
Keep responses under 3 sentences unless detail is requested."""

    def _append_fallback_response(self, user_message: str, reason: str) -> str:
        response = self._local_scene_response(user_message, reason)
        self.conversation_history.append({"role": "assistant", "content": response})
        self._trim_history()
        return response

    def _local_scene_response(self, user_message: str, reason: str) -> str:
        person_count = int(self.scene_summary.get("person_count", 0) or 0)
        raw_person_count = int(self.scene_summary.get("raw_person_count", person_count) or 0)
        count_method = str(self.scene_summary.get("count_method", "yolo_boxes")).replace("_", " ")
        density = self.scene_summary.get("crowd_density_label", "Unknown")
        safety = self.scene_summary.get("safety_level", "Unknown")
        recommendation = self.scene_summary.get("safety_recommendation", "")
        utilization = float(self.scene_summary.get("space_utilization", 0.0) or 0.0)
        zones = int(self.scene_summary.get("num_segments", 0) or 0)
        objects = self.scene_summary.get("object_counts", {}) or {}
        message = user_message.lower()

        prefix = f"Using local YOLO/SAM data because {reason} "
        if "safety" in message or "risk" in message or "danger" in message:
            return (
                f"{prefix}Safety is {safety}: {recommendation} "
                f"The scene has {person_count} people ({count_method}; {raw_person_count} visible boxes), "
                f"{density.lower()} density, and {utilization:.1f}% crowd-zone utilization."
            )
        if "segment" in message or "zone" in message or "utilization" in message:
            return (
                f"{prefix}SAM found {zones} crowd-related zones after filtering non-crowd masks, "
                f"with {utilization:.1f}% of the frame marked as crowd-zone utilization."
            )
        if "count" in message or "people" in message or "person" in message or "crowd" in message:
            return (
                f"{prefix}The current people count is {person_count}. "
                f"That uses {count_method}; YOLO directly found {raw_person_count} visible person boxes."
            )
        if "object" in message:
            return f"{prefix}Detected object counts are: {objects}."

        return (
            f"{prefix}Current scene summary: {person_count} people ({count_method}), "
            f"{density.lower()} crowd density, {zones} crowd zones, {utilization:.1f}% utilization, "
            f"and safety level {safety}. {recommendation}"
        )

    def _trim_history(self) -> None:
        self.conversation_history = self.conversation_history[-self.MAX_HISTORY_MESSAGES :]

    @staticmethod
    def _format_vqa_summary(vqa_answers: dict[str, Any]) -> str:
        if not vqa_answers:
            return "No VQA scene analysis is available."
        return "; ".join(
            f"{question}: {answer}" for question, answer in vqa_answers.items()
        )
