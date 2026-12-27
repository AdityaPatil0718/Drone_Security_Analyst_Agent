"""Workflow B: retrieval-grounded Q&A over one media item."""

import asyncio
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import joinedload, selectinload

from app.agents import prompts
from app.agents.state import ChatState
from app.config import Settings
from app.models import Conversation, Event, Frame, FrameAnalysisRow, Media
from app.schemas.chat import ChatRequest, ChatResponse, FrameRef
from app.services.embedding_service import Embedder
from app.services.gemini_service import AnswerModel
from app.services.pinecone_service import VectorStore

MAX_CONTEXT_FRAMES = 40
MAX_LOOK_FRAMES = 8  # images sent with each question

log = logging.getLogger(__name__)


class MediaNotReady(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def sample_evenly(items: list[Any], limit: int) -> list[Any]:
    if len(items) <= limit:
        return items
    step = (len(items) - 1) / (limit - 1)
    return [items[round(i * step)] for i in range(limit)]


_TIME = r"(\d+:\d{2}|\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?)?"


def time_window(question: str) -> tuple[float | None, float | None]:
    """The time range a question mentions, without spending a model request on it."""
    def seconds(value: str, unit: str | None) -> float:
        if ":" in value:
            minutes, rest = value.split(":")
            return int(minutes) * 60 + float(rest)
        return float(value) * (60 if unit and unit.startswith("m") else 1)

    text = question.lower()
    pair = re.search(rf"\b(?:between|from)\s+{_TIME}\s*(?:and|to|-)\s*{_TIME}", text)
    if pair:
        a, unit_a, b, unit_b = pair.groups()
        if unit_a or unit_b or ":" in a + b:
            low, high = sorted((seconds(a, unit_a or unit_b), seconds(b, unit_b or unit_a)))
            return low, high
    one = re.search(rf"\b(first|after|since|before|at|around)\s+{_TIME}", text)
    if one:
        word, value, unit = one.groups()
        if unit or ":" in value:  # "at 2 people" is not a time
            t = seconds(value, unit)
            if word in ("first", "before"):
                return 0.0, t
            if word in ("after", "since"):
                return t, None
            return max(t - 5, 0.0), t + 5
    return None, None


def is_broad(question: str) -> bool:
    return bool(re.search(
        r"summar|describe|overview|how many|count|any|ever|happen", question.lower()
    ))


def describe_frame(frame: Frame) -> str:
    a = frame.analysis
    counts: dict[str, int] = {}
    for d in frame.detections:
        counts[d.class_name] = counts.get(d.class_name, 0) + 1
    people = "; ".join(
        f"{p['person_reference']}: {p['clothing_description']}, {p['appearance_description']}, "
        f"{p['posture']}, {p['observable_activity']}, {p['position']}"
        for p in a.people_json
    )
    objects = ", ".join(f"{o['object_name']} ({o['position']})" for o in a.objects_json)
    actions = "; ".join(
        [f"{x['actor']} {x['action']}" for x in a.actions_json]
        + [x["description"] for x in a.interactions_json]
    )
    env = a.environment_json
    return (
        f"[Frame {frame.frame_number} @ {frame.timestamp_seconds:.2f}s]\n"
        f"Scene: {a.scene_description}\nPeople: {people or 'none described'}\n"
        f"Objects: {objects or 'none described'}\nActions: {actions or 'none described'}\n"
        f"Surroundings: {env['setting']}, {env['scene_type']}, {env['lighting']}, "
        f"{env['conditions']}\nSafety: {a.safety_assessment_json['explanation']}\n"
        f"Detector counts: {counts or 'none'}"
    )


class ChatGraph:
    def __init__(
        self,
        settings: Settings,
        sessions: async_sessionmaker[AsyncSession],
        llm: AnswerModel,
        embedder: Embedder,
        store: VectorStore,
    ) -> None:
        self.settings = settings
        self.sessions = sessions
        self.llm = llm
        self.embedder = embedder
        self.store = store
        self.builder = self._build()
        self.use_checkpointer(InMemorySaver())

    def use_checkpointer(self, saver: Any) -> None:
        self.graph = self.builder.compile(checkpointer=saver)

    def _build(self) -> Any:
        graph = StateGraph(ChatState)
        nodes = [
            self.recall_memory_node,
            self.query_understanding_node,
            self.retrieval_node,
            self.context_relevance_node,
            self.answer_generation_node,
            self.response_validation_node,
            self.remember_node,
        ]
        previous = START
        for node in nodes:
            graph.add_node(node.__name__, node)
            graph.add_edge(previous, node.__name__)
            previous = node.__name__
        graph.add_edge(previous, END)
        return graph

    async def _check_media(self, media_id: uuid.UUID) -> None:
        async with self.sessions() as session:
            media = await session.get(Media, media_id)
            if media is None:
                raise MediaNotReady("Media not found", 404)
            if media.processing_status == "completed":
                return
            # While processing, one described frame is enough to start answering.
            if media.processing_status == "processing" and await session.scalar(
                select(FrameAnalysisRow.id).join(Frame)
                .where(Frame.media_id == media_id)
                .limit(1)
            ):
                return
        raise MediaNotReady(f"Media is still {media.processing_status}", 409)

    async def recall_memory_node(self, state: ChatState) -> dict[str, Any]:
        recent = state.get("messages", [])[-10:]  # last 5 turns
        history = "\n".join(f"{m['role']}: {m['content']}" for m in recent)
        previous = next((m["content"] for m in reversed(recent) if m["role"] == "User"), "")
        # A follow-up such as "what colour is it?" needs the previous question to search well.
        return {
            "history": history, "draft": None,  # never reuse the previous turn's draft
            "search_query": f"{previous}\n{state['query']}".strip(),
        }

    async def remember_node(self, state: ChatState) -> dict[str, Any]:
        """Save the turn and drop bulky per-question data before checkpointing."""
        return {
            "messages": [
                {"role": "User", "content": state["query"]},
                {"role": "Assistant", "content": state["answer"]},
            ],
            "cited": [f.model_dump(mode="json") for f in state["cited"]],
            "draft": None, "images": [], "frames": [], "event_lines": [], "evidence": "",
        }

    async def query_understanding_node(self, state: ChatState) -> dict[str, Any]:
        start, end = time_window(state["query"])
        return {"start_seconds": start, "end_seconds": end}

    async def _search(self, state: ChatState) -> list[Any] | None:
        """Best matching frames, or None if the search is unavailable."""
        try:
            vector = await self.embedder.embed_query(state["search_query"])
            return await self.store.query(
                vector, str(state["media_id"]), self.settings.retrieval_top_k,
                state["start_seconds"], state["end_seconds"],
            )
        except Exception:
            log.warning("Vector search failed; using the stored frames", exc_info=True)
            return None

    async def _records(self, media_id: uuid.UUID) -> tuple[list[Frame], list[Event]]:
        async with self.sessions() as session:
            frames = list((await session.scalars(
                select(Frame)
                .where(Frame.media_id == media_id)
                .order_by(Frame.frame_number)
                .options(selectinload(Frame.detections), joinedload(Frame.analysis))
            )).all())
            events = list((await session.scalars(
                select(Event).where(Event.media_id == media_id)
                .order_by(Event.start_timestamp)
            )).all())
        return frames, events

    async def retrieval_node(self, state: ChatState) -> dict[str, Any]:
        """PostgreSQL is the source of truth; Pinecone only ranks which frames to look at.

        Both are read at the same time."""
        matches, (frames, events) = await asyncio.gather(
            self._search(state), self._records(state["media_id"])
        )
        total = len(frames)
        frames = [f for f in frames if f.analysis]  # others are still being processed
        partial = len(frames) < total

        ranked = [
            m.metadata["frame_id"]
            for m in sorted(matches or [], key=lambda m: -m.score)
            if m.score >= self.settings.retrieval_min_score
        ]
        low = state["start_seconds"] or 0.0
        high = state["end_seconds"] if state["end_seconds"] is not None else float("inf")
        timed = state["start_seconds"] is not None or state["end_seconds"] is not None

        if len(frames) <= MAX_CONTEXT_FRAMES:
            chosen = frames  # short media: the model sees every record
        elif timed:
            chosen = sample_evenly(
                [f for f in frames if low <= f.timestamp_seconds <= high], MAX_CONTEXT_FRAMES
            )
            events = [e for e in events if e.start_timestamp <= high and e.end_timestamp >= low]
        elif is_broad(state["query"]):
            chosen = sample_evenly(frames, MAX_CONTEXT_FRAMES)
            extra = set(ranked) | {str(e.frame_id) for e in events}
            ids = {f.id for f in chosen}
            chosen += [f for f in frames if str(f.id) in extra and f.id not in ids]
        else:
            chosen = [f for f in frames if str(f.id) in set(ranked)]
            # New vectors take a few seconds to be searchable, and search can fail.
            if not chosen and (partial or matches is None):
                chosen = sample_evenly(frames, MAX_CONTEXT_FRAMES)
        chosen = sorted(chosen, key=lambda f: f.frame_number)

        # Pictures: best matches first, then an even spread of the rest.
        in_scope = {str(f.id): f for f in chosen}
        if timed:
            in_range = {k: f for k, f in in_scope.items() if low <= f.timestamp_seconds <= high}
            in_scope = in_range or in_scope
        ids = list(dict.fromkeys(i for i in ranked if i in in_scope))[:MAX_LOOK_FRAMES]
        if len(ids) < MAX_LOOK_FRAMES:
            rest = [i for i in in_scope if i not in ids]
            ids += sample_evenly(rest, max(MAX_LOOK_FRAMES - len(ids), 2))
        looked = sorted((in_scope[i] for i in ids[:MAX_LOOK_FRAMES]), key=lambda f: f.frame_number)
        images = [(f.frame_number, f.image_path) for f in looked]

        numbers = {f.id: f.frame_number for f in frames}
        events = [e for e in events if e.frame_id in numbers]
        event_lines = [
            f"Potential {e.event_type} ({e.severity}, {e.status}, confidence {e.confidence:.2f}) "
            f"{e.start_timestamp:.2f}-{e.end_timestamp:.2f}s, frame {numbers[e.frame_id]}: "
            f"{e.description}"
            for e in events
        ]
        refs = [
            FrameRef(
                frame_id=f.id, frame_number=f.frame_number,
                timestamp_seconds=f.timestamp_seconds,
                scene_description=f.analysis.scene_description,
            )
            for f in chosen
        ]
        evidence = "\n\n".join(describe_frame(f) for f in chosen)
        if partial and evidence:
            evidence = (
                f"Processing is still in progress: {len(frames)} of {total} frames are "
                f"described and safety events are not reviewed yet.\n\n{evidence}"
            )
        return {
            "frames": refs, "event_lines": event_lines, "evidence": evidence, "images": images,
        }

    async def context_relevance_node(self, state: ChatState) -> dict[str, Any]:
        """Relevance is enforced by the score threshold above; here we assemble or reject."""
        if not state["frames"]:
            return {"evidence": ""}
        events = "\n".join(state["event_lines"]) or "No safety events are recorded so far."
        return {"evidence": f"{state['evidence']}\n\nDetected events:\n{events}"}

    async def answer_generation_node(self, state: ChatState) -> dict[str, Any]:
        if not state["evidence"]:
            return {}
        images = [(n, Path(p)) for n, p in state["images"] if Path(p).exists()]
        return {"draft": await self.llm.answer(
            state["query"], state["history"], state["evidence"], images
        )}

    async def response_validation_node(self, state: ChatState) -> dict[str, Any]:
        draft = state.get("draft")
        if draft is None or not draft.found:
            return {"answer": prompts.NOT_FOUND, "cited": [], "confidence": 0.0}
        wanted = set(draft.cited_frame_numbers)
        cited = [f for f in state["frames"] if f.frame_number in wanted]
        if not cited:  # an answer with no verifiable citation is not shown
            return {"answer": prompts.NOT_FOUND, "cited": [], "confidence": 0.0}
        return {"answer": draft.answer, "cited": cited, "confidence": draft.confidence}

    async def _save_turn(self, request: ChatRequest, answer: str, cited: list[FrameRef]) -> None:
        async with self.sessions() as session, session.begin():
            session.add(Conversation(
                session_id=request.session_id, media_id=request.media_id,
                user_query=request.query, assistant_response=answer,
                sources_json=[f.model_dump(mode="json") for f in cited],
            ))

    async def ask(
        self, request: ChatRequest, background: BackgroundTasks | None = None
    ) -> ChatResponse:
        await self._check_media(request.media_id)
        thread = f"{request.session_id}:{request.media_id}"
        state = await self.graph.ainvoke(
            {"query": request.query, "media_id": request.media_id},
            {"configurable": {"thread_id": thread}},
            durability="exit",  # one checkpoint per question
        )
        cited = [FrameRef.model_validate(f) for f in state["cited"]]
        if background:  # saved after the reply has been sent
            background.add_task(self._save_turn, request, state["answer"], cited)
        else:
            await self._save_turn(request, state["answer"], cited)
        return ChatResponse(
            answer=state["answer"],
            relevant_frames=cited,
            timestamps=[f.timestamp_seconds for f in cited],
            confidence=state["confidence"],
            sources=[f"frame {f.frame_number} @ {f.timestamp_seconds:.2f}s" for f in cited],
        )
