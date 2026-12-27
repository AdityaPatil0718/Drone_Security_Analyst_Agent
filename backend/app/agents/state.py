import operator
import uuid
from typing import Annotated, TypedDict

from app.schemas.chat import FrameRef, GroundedAnswer
from app.services.alert_service import Candidate
from app.services.pinecone_service import Vector


class MediaState(TypedDict, total=False):
    media_id: uuid.UUID
    candidates: list[Candidate]
    skip_events: bool
    errors: Annotated[list[str], operator.add]  # merged from the parallel frame branches


class FrameState(TypedDict, total=False):
    media_id: uuid.UUID
    frame_id: uuid.UUID
    vectors: list[Vector]
    analysis_ids: list[uuid.UUID]
    event_ids: list[uuid.UUID]


class ChatState(TypedDict, total=False):
    query: str
    media_id: uuid.UUID
    history: str
    messages: Annotated[list[dict[str, str]], operator.add]  # session memory
    search_query: str
    start_seconds: float | None
    end_seconds: float | None
    images: list[tuple[int, str]]  # (frame number, path) shown to the model
    frames: list[FrameRef]  # retrieved descriptions and timestamps
    event_lines: list[str]  # event metadata
    evidence: str
    draft: GroundedAnswer
    answer: str
    cited: list[FrameRef]
    confidence: float
