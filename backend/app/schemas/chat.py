from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    media_id: UUID
    session_id: UUID
    query: str = Field(min_length=1, max_length=2000)


class FrameRef(BaseModel):
    frame_id: UUID
    frame_number: int
    timestamp_seconds: float
    scene_description: str


class ChatResponse(BaseModel):
    answer: str
    relevant_frames: list[FrameRef]
    timestamps: list[float]
    confidence: float
    sources: list[str]


class HistoryRequest(BaseModel):
    session_id: UUID
    media_id: UUID | None = None


class HistoryItem(BaseModel):
    user_query: str
    assistant_response: str
    sources: list[FrameRef]
    created_at: datetime


class GroundedAnswer(BaseModel):
    """LLM output: an answer tied to numbered frames."""

    found: bool = Field(description="False if the evidence does not answer the question")
    answer: str
    cited_frame_numbers: list[int]
    confidence: float = Field(ge=0, le=1)
