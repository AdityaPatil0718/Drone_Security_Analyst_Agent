"""Gemini calls through LangChain with validated structured output and retries."""

import os
import asyncio
import base64
import logging
import time
from pathlib import Path
from typing import Any, Protocol, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.agents import prompts
from app.config import Settings
from app.schemas.analysis import BatchObservation, FrameObservation, TemporalAssessment
from app.schemas.chat import GroundedAnswer
from app.services.frame_sheet import make_sheet

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class VisionLanguageModel(Protocol):
    """Describes images (ingestion)."""

    async def analyze_frame(self, image: Path, context: str) -> FrameObservation: ...
    async def analyze_sequence(
        self, frames: list[tuple[float, Path]], context: str
    ) -> TemporalAssessment: ...


class AnswerModel(Protocol):
    """Answers questions from retrieved text (chat)."""

    async def answer(
        self, question: str, history: str, evidence: str,
        frames: list[tuple[int, Path]],
    ) -> GroundedAnswer: ...


def image_part(image: Path | bytes) -> dict[str, Any]:
    raw = image if isinstance(image, bytes) else image.read_bytes()
    data = base64.b64encode(raw).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


class GeminiService:
    def __init__(self, settings: Settings, model: str, timeout: int | None = None) -> None:
        self.settings = settings
        self.model = model
        self.timeout = timeout or settings.gemini_timeout_seconds
        self._cool_until: dict[bool, float] = {}  # is_backup -> monotonic time
        self._llm: Any = None
        self._backup_llm: Any = None
        # The other configured model steps in when this one is overloaded.
        self.backup = (
            settings.google_model if model != settings.google_model
            else settings.google_vision_model
        )
        self._limit = asyncio.Semaphore(settings.gemini_concurrency)

    def _model(self, backup: bool = False) -> Any:
        attribute = "_backup_llm" if backup else "_llm"
        if getattr(self, attribute) is None:
            if not self.settings.google_api_key.get_secret_value():
                raise RuntimeError("GOOGLE_API_KEY is not set")
            from langchain_google_genai import ChatGoogleGenerativeAI

            options: dict[str, Any] = {}
            if self.settings.google_base_url:
                options["base_url"] = self.settings.google_base_url
            llm = ChatGoogleGenerativeAI(
                model=self.backup if backup else self.model,
                google_api_key=os.getenv("GOOGLE_API_KEY") or self.settings.google_api_key,
                max_retries=1,  # one try: _structured does the retrying
                timeout=self.timeout,
                **options,
            )
            setattr(self, attribute, llm)
        return getattr(self, attribute)

    def _cooling(self, backup: bool) -> bool:
        return self._cool_until.get(backup, 0.0) > time.monotonic()

    async def _structured(self, schema: type[T], messages: list[BaseMessage]) -> T:
        # Remember an overloaded model, so later requests don't wait for it to time out again.
        backup = self._cooling(False) and not self._cooling(True)
        attempts = self.settings.gemini_max_attempts
        for attempt in range(1, attempts + 1):
            try:
                runnable = self._model(backup).with_structured_output(
                    schema, method="json_schema"
                )
                async with self._limit:
                    result = await runnable.ainvoke(messages)
                return schema.model_validate(
                    result.model_dump() if isinstance(result, BaseModel) else result
                )
            except Exception as exc:
                if attempt == attempts:
                    raise RuntimeError(f"Gemini {schema.__name__} failed: {exc}") from exc
                log.warning("Gemini %s attempt %s failed: %s", schema.__name__, attempt, exc)
                text = f"{type(exc).__name__} {exc}"
                limited = "429" in text or "RESOURCE_EXHAUSTED" in text
                overloaded = any(s in text for s in (
                    "503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED", "Timeout", "timed out"
                ))
                if limited or overloaded:
                    cooldown = self.settings.overload_cooldown_seconds
                    self._cool_until[backup] = time.monotonic() + (60 if limited else cooldown)
                    if not self._cooling(not backup):  # other model has its own quota
                        backup = not backup
                        continue
                await asyncio.sleep(20 * attempt if limited else 2 ** (attempt - 1))
        raise AssertionError("unreachable")

    def _system(self, template: str) -> SystemMessage:
        rules = f"Site rules: {self.settings.site_rules}" if self.settings.site_rules else ""
        return SystemMessage(
            content=template.format(
                event_types=", ".join(self.settings.event_types), site_rules=rules
            )
        )

    async def _image_parts(self, frames: list[tuple[str, Path]]) -> list[dict[str, Any]]:
        """The frames as labelled grids, so several of them cost one image."""
        size = self.settings.frames_per_image
        parts: list[dict[str, Any]] = []
        for i in range(0, len(frames), size):
            group = frames[i : i + size]
            if len(group) == 1:  # keep full resolution
                parts += [{"type": "text", "text": f"{group[0][0]}:"}, image_part(group[0][1])]
                continue
            sheet = await asyncio.to_thread(
                make_sheet, group, self.settings.sheet_tile_width,
                self.settings.sheet_columns, size, self.settings.crop_box,
            )
            labels = ", ".join(label for label, _ in group)
            parts += [
                {"type": "text", "text": (
                    "One grid image of separate video frames, read left to right then top to "
                    f"bottom, each labelled in its bottom-left corner: {labels}."
                )},
                image_part(sheet),
            ]
        return parts

    async def analyze_frame(self, image: Path, context: str) -> FrameObservation:
        content = [{"type": "text", "text": context}, image_part(image)]
        return await self._structured(
            FrameObservation,
            [self._system(prompts.FRAME_SYSTEM), HumanMessage(content=content)],
        )

    async def analyze_frames(self, frames: list[tuple[Path, str]]) -> list[FrameObservation]:
        """Describe several (image, context) pairs with one request, in the order given."""
        content: list[Any] = [{"type": "text", "text": (
            f"Below are {len(frames)} separate frames. Analyse each one on its own and return "
            "exactly one entry per frame, with its frame_index."
        )}]
        for i, (_, context) in enumerate(frames):
            content.append({"type": "text", "text": f"Frame {i}. {context}"})
        content += await self._image_parts(
            [(f"Frame {i}", image) for i, (image, _) in enumerate(frames)]
        )
        result = await self._structured(
            BatchObservation,
            [self._system(prompts.FRAME_SYSTEM), HumanMessage(content=content)],
        )
        by_index = {f.frame_index: f for f in result.frames}
        if sorted(by_index) != list(range(len(frames))) or len(result.frames) != len(frames):
            raise RuntimeError("Gemini did not return exactly one analysis per frame")
        return [
            FrameObservation.model_validate(by_index[i].model_dump(exclude={"frame_index"}))
            for i in range(len(frames))
        ]

    async def analyze_sequence(
        self, frames: list[tuple[float, Path]], context: str
    ) -> TemporalAssessment:
        content: list[Any] = [{"type": "text", "text": context}]
        content += await self._image_parts(
            [(f"t={timestamp:.2f}s", path) for timestamp, path in frames]
        )
        return await self._structured(
            TemporalAssessment,
            [self._system(prompts.TEMPORAL_SYSTEM), HumanMessage(content=content)],
        )

    async def answer(
        self, question: str, history: str, evidence: str,
        frames: list[tuple[int, Path]],
    ) -> GroundedAnswer:
        """One request that sees both the saved records and the pictures."""
        content: list[Any] = [{"type": "text", "text": (
            f"Chat history:\n{history or '(none)'}\n\nFrame records:\n{evidence}\n\n"
            f"Question: {question}"
        )}]
        if frames:
            content.append({"type": "text", "text": "Images of a sample of those frames:"})
            content += await self._image_parts(
                [(f"Frame {number}", path) for number, path in frames]
            )
        return await self._structured(
            GroundedAnswer,
            [SystemMessage(content=prompts.ANSWER_SYSTEM), HumanMessage(content=content)],
        )
