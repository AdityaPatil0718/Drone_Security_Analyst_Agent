"""Image description with Groq's vision model. Questions are answered by Gemini.

The free tier allows 1000 output tokens per minute, so the model is asked for a small JSON
shape which is then expanded to the full FrameObservation the rest of the app stores.
"""

import asyncio
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.agents import prompts
from app.config import Settings
from app.schemas.analysis import FrameObservation, TemporalAssessment
from app.services.gemini_service import image_part

log = logging.getLogger(__name__)
T = TypeVar("T")

EVENT_SHAPE = (
    '{"event_type":"","description":"","severity":"LOW|MEDIUM|HIGH|CRITICAL",'
    '"certainty":"suspected|possible|confirmed_by_visual_evidence|inconclusive",'
    '"confidence":0.0,"evidence":[""]}'
)
FRAME_SHAPE = (
    '{"scene_description":"max 40 words",'
    '"people":[{"appearance":"","clothing":"","position":"","posture":"","activity":""}],'
    '"objects":[{"name":"","position":""}],'
    '"actions":[{"actor":"","action":""}],"interactions":[""],'
    '"setting":"indoor|outdoor|unknown","scene_type":"","lighting":"","conditions":"",'
    f'"events":[{EVENT_SHAPE}],'
    '"risk_level":"NONE|LOW|MEDIUM|HIGH|CRITICAL","safety_note":"one sentence","confidence":0.0}'
)
TEMPORAL_SHAPE = (
    '{"events":[' + EVENT_SHAPE[:-1]
    + ',"start_timestamp":0.0,"end_timestamp":0.0,"ongoing":false}]}'
)


def expand_observation(raw: dict[str, Any]) -> FrameObservation:
    confidence = raw.get("confidence", 0.5)
    events = raw.get("events") or []
    level = str(raw.get("risk_level") or "NONE").upper()
    note = raw.get("safety_note") or "No risk observed"
    return FrameObservation.model_validate({
        "scene_description": raw.get("scene_description"),
        "people": [
            {
                "person_reference": f"Person {i}",
                "appearance_description": p.get("appearance", ""),
                "clothing_description": p.get("clothing", ""),
                "position": p.get("position", ""),
                "posture": p.get("posture", ""),
                "observable_activity": p.get("activity", ""),
            }
            for i, p in enumerate(raw.get("people") or [], 1)
        ],
        "objects": [
            {
                "object_name": o.get("name"), "category": o.get("name"),
                "confidence": confidence, "position": o.get("position", ""), "description": "",
            }
            for o in raw.get("objects") or []
        ],
        "actions": raw.get("actions") or [],
        "interactions": [
            {"participants": [], "description": text} for text in raw.get("interactions") or []
        ],
        "environment": {
            "setting": raw.get("setting") or "unknown",
            "scene_type": raw.get("scene_type", ""),
            "lighting": raw.get("lighting", ""),
            "visibility": raw.get("conditions", ""),
            "conditions": raw.get("conditions", ""),
        },
        "events": events,
        "safety_assessment": {
            "risk_detected": level != "NONE",
            "risk_categories": [e.get("event_type", "other") for e in events],
            "risk_level": level,
            "explanation": note,
            "requires_alert": level in ("HIGH", "CRITICAL"),
        },
        "confidence": confidence,
    })


def retry_delay(exc: Exception) -> float:
    """Seconds to wait: what Groq asks for on a 429, not a fixed guess."""
    if getattr(exc, "status_code", None) != 429:
        return 3.0
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return float(headers["retry-after"]) + 0.5
    except (KeyError, ValueError):
        return 30.0


class GroqService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._limit = asyncio.Semaphore(settings.groq_concurrency)

    async def _ask(
        self, name: str, system: str, content: Any, shape: str,
        parse: Callable[[dict[str, Any]], T],
    ) -> T:
        key = self.settings.groq_api_key.get_secret_value()
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")
        model = ChatGroq(
            model=self.settings.groq_vision_model,
            api_key=key,
            temperature=0,
            max_tokens=self.settings.groq_max_tokens,
            reasoning_effort="none",
            max_retries=0,  # retries are handled below, so waits aren't doubled
        ).bind(response_format={"type": "json_object"})
        messages = [
            SystemMessage(content=(
                f"{system}\nBe brief: short phrases, at most 5 people, 8 objects and 5 actions. "
                "Use empty lists when there is nothing to report.\n"
                f"Reply with one JSON object filled in like this:\n{shape}"
            )),
            HumanMessage(content=content),
        ]
        for attempt in range(1, 6):
            async with self._limit:
                try:
                    reply = await model.ainvoke(messages)
                    return parse(json.loads(reply.content))
                except Exception as exc:
                    if attempt == 5:
                        raise RuntimeError(f"Groq {name} failed: {exc}") from exc
                    log.warning("Groq %s attempt %s failed: %s", name, attempt, exc)
                    # Waiting inside the limit stops other frames hitting the same 429.
                    await asyncio.sleep(retry_delay(exc))
        raise AssertionError("unreachable")

    def _system(self, template: str) -> str:
        rules = f"Site rules: {self.settings.site_rules}" if self.settings.site_rules else ""
        return template.format(event_types=", ".join(self.settings.event_types), site_rules=rules)

    async def analyze_frame(self, image: Path, context: str) -> FrameObservation:
        content = [{"type": "text", "text": context}, image_part(image)]
        return await self._ask(
            "FrameObservation", self._system(prompts.FRAME_SYSTEM), content,
            FRAME_SHAPE, expand_observation,
        )

    async def analyze_sequence(
        self, frames: list[tuple[float, Path]], context: str
    ) -> TemporalAssessment:
        if len(frames) > 2:  # two images fit the free tokens-per-minute limit
            frames = [frames[0], frames[-1]]
        content: list[Any] = [{"type": "text", "text": context}]
        for timestamp, path in frames:
            content += [{"type": "text", "text": f"Frame at {timestamp:.2f}s:"}, image_part(path)]
        return await self._ask(
            "TemporalAssessment", self._system(prompts.TEMPORAL_SYSTEM), content,
            TEMPORAL_SHAPE, TemporalAssessment.model_validate,
        )
