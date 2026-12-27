"""Test doubles stand in only for paid external services (Gemini, Pinecone) and, for speed,
YOLO. Set TEST_DATABASE_URL to run integration tests against PostgreSQL (tables are dropped)."""

import asyncio
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import Settings
from app.container import build_container
from app.core.database import Base
from app.main import create_app
from app.schemas.analysis import FrameObservation, TemporalAssessment
from app.schemas.chat import GroundedAnswer
from app.services.object_detector import DetectedObject
from app.services.pinecone_service import Match, Vector


def observation(fire: bool = False) -> FrameObservation:
    events = [{
        "event_type": "fire", "description": "Flames near a car", "severity": "CRITICAL",
        "certainty": "confirmed_by_visual_evidence", "confidence": 0.95, "evidence": ["flames"],
    }] if fire else []
    return FrameObservation.model_validate({
        "scene_description": "A parking area with one person", "people": [], "objects": [],
        "actions": [], "interactions": [],
        "environment": {"setting": "outdoor", "scene_type": "parking area", "lighting": "day",
                        "visibility": "good", "conditions": "dry"},
        "events": events,
        "safety_assessment": {
            "risk_detected": fire, "risk_categories": ["fire"] if fire else [],
            "risk_level": "CRITICAL" if fire else "NONE",
            "explanation": "Flames visible" if fire else "No risk observed",
            "requires_alert": fire,
        },
        "confidence": 0.9,
    })


class FakeLLM:
    def __init__(self) -> None:
        self.fire = True
        self.sequence_misses = False
        self.frame_calls = 0
        self.sequence_calls = 0
        self.fail_frame_call: int | None = None
        self.cited: list[int] | None = None
        self.evidence = ""

    async def analyze_frame(self, image: Path, context: str) -> FrameObservation:
        self.frame_calls += 1
        if self.frame_calls == self.fail_frame_call:
            raise RuntimeError("temporary outage")
        return observation(self.fire)

    async def analyze_sequence(self, frames, context) -> TemporalAssessment:
        self.sequence_calls += 1
        return TemporalAssessment.model_validate({"events": [{
            "event_type": "fire", "description": "Fire persists across frames",
            "severity": "CRITICAL", "certainty": "confirmed_by_visual_evidence",
            "confidence": 0.93, "evidence": ["flames in consecutive frames"],
            "start_timestamp": frames[0][0], "end_timestamp": frames[-1][0], "ongoing": True,
        }]} if self.fire and not self.sequence_misses else {"events": []})

    async def answer(self, question: str, history: str, evidence: str, frames) -> GroundedAnswer:
        self.evidence = evidence
        first = int(evidence.split("[Frame ")[1].split(" @")[0])
        return GroundedAnswer(
            found=True, answer="Flames were observed near a car.",
            cited_frame_numbers=self.cited if self.cited is not None else [first],
            confidence=0.8,
        )


class FakeEmbedder:
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, float(len(t) % 7)] for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [1.0, 1.0]


class InMemoryStore:
    def __init__(self) -> None:
        self.vectors: dict[str, Vector] = {}

    async def upsert(self, vectors: list[Vector]) -> None:
        self.vectors.update({v.id: v for v in vectors})

    async def query(self, vector, media_id, top_k, start=None, end=None) -> list[Match]:
        def cosine(a, b):
            return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))

        found = [
            Match(cosine(vector, v.values), v.metadata) for v in self.vectors.values()
            if v.metadata["media_id"] == media_id
        ]
        return sorted(found, key=lambda m: -m.score)[:top_k]


class FakeDetector:
    def detect(self, image: Path) -> list[DetectedObject]:
        return [DetectedObject("person", 0.9, {"x1": 0.1, "y1": 0.1, "x2": 0.4, "y2": 0.9})]


def make_video(path: Path, seconds: int = 8, fps: int = 10) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for i in range(seconds * fps):
        frame = np.full((120, 160, 3), (i * 3) % 255, np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    url = os.environ.get("TEST_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    return Settings(
        _env_file=None, database_url=url, upload_directory=tmp_path / "uploads",
        frame_directory=tmp_path / "frames", max_upload_mb=5,
    )


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore()


@pytest.fixture
def client(settings, llm, store):
    async def reset() -> None:
        engine = create_async_engine(settings.database_url)
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.drop_all)
            await connection.run_sync(Base.metadata.create_all)
        await engine.dispose()

    asyncio.run(reset())  # before startup, which queries for unfinished jobs
    container = build_container(settings, FakeDetector(), llm, FakeEmbedder(), store)
    with TestClient(create_app(container)) as test_client:
        test_client.container = container
        yield test_client
