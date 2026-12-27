"""Workflow A. Frames are processed in parallel, each through its own
detect -> describe -> embed -> index graph, so Q&A can start after the first one.

Each node persists its work and skips what is finished, so a failed or interrupted job
resumes without repeating model calls or duplicating rows."""

import asyncio
import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, Send
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import joinedload, selectinload
from sqlalchemy.orm.attributes import set_committed_value

from app.agents.state import FrameState, MediaState
from app.config import Settings
from app.models import Detection, Event, Frame, FrameAnalysisRow, Media
from app.schemas.analysis import FrameAnalysis, FrameObservation
from app.services.alert_service import AlertService, Candidate, merge_candidates
from app.services.embedding_service import Embedder
from app.services.frame_extractor import extract_frames, frame_difference
from app.services.gemini_service import VisionLanguageModel
from app.services.media_service import check_integrity, make_playback_copy
from app.services.object_detector import ObjectDetector
from app.services.pinecone_service import Vector, VectorStore

log = logging.getLogger(__name__)


def people_close(detections: list[Detection]) -> bool:
    """Two people whose boxes (slightly padded) overlap: worth a temporal look."""
    boxes = [d.bounding_box for d in detections if d.class_name == "person"]
    pad = 0.02
    return any(
        a["x1"] - pad < b["x2"] and b["x1"] - pad < a["x2"]
        and a["y1"] < b["y2"] and b["y1"] < a["y2"]
        for i, a in enumerate(boxes) for b in boxes[i + 1 :]
    )


def temporal_windows(flagged: list[int], total: int, size: int) -> list[list[int]]:
    """Frame-index windows around flagged frames (+/-1 neighbour), overlapping by one."""
    wanted = sorted({j for i in flagged for j in (i - 1, i, i + 1) if 0 <= j < total})
    runs: list[list[int]] = []
    for i in wanted:
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    windows = []
    for run in runs:
        start = 0
        while True:
            windows.append(run[start : start + size])
            if start + size >= len(run):
                break
            start += size - 1
    return windows


def index_texts(a: FrameAnalysisRow) -> dict[str, str]:
    texts = {
        "scene": a.scene_description,
        "people": "\n".join(
            f"{p['person_reference']}: {p['appearance_description']}; wearing "
            f"{p['clothing_description']}; {p['posture']}, {p['position']}; "
            f"{p['observable_activity']}"
            for p in a.people_json
        ),
        "objects": "\n".join(
            f"{o['object_name']} ({o['position']}): {o['description']}" for o in a.objects_json
        ),
        "actions": "\n".join(
            [f"{x['actor']}: {x['action']}" for x in a.actions_json]
            + [x["description"] for x in a.interactions_json]
        ),
        "safety": a.safety_assessment_json["explanation"],
    }
    return {k: v for k, v in texts.items() if v.strip()}


class MediaGraph:
    def __init__(
        self,
        settings: Settings,
        sessions: async_sessionmaker[AsyncSession],
        detector: ObjectDetector,
        llm: VisionLanguageModel,
        embedder: Embedder,
        store: VectorStore,
        alerts: AlertService,
    ) -> None:
        self.settings = settings
        self.sessions = sessions
        self.detector = detector
        self.llm = llm
        self.embedder = embedder
        self.store = store
        self.alerts = alerts
        self.graph = self._build()

    def _build_frame_graph(self) -> Any:
        """The pipeline one frame goes through, independently of the other frames."""
        graph = StateGraph(FrameState)
        previous = START
        for node, retry in (
            (self.object_detection_node, False),
            (self.visual_analysis_node, False),  # the model service does its own retries
            (self.embedding_generation_node, True),
            (self.pinecone_indexing_node, True),
        ):
            name = node.__name__
            graph.add_node(name, node, retry_policy=RetryPolicy(max_attempts=3) if retry else None)
            graph.add_edge(previous, name)
            previous = name
        graph.add_edge(previous, END)
        return graph.compile()

    def _build(self) -> Any:
        self.frame_graph = self._build_frame_graph()
        graph = StateGraph(MediaState)

        def add(node: Callable, progress: float | None = None, retry: bool = False) -> None:
            name = node.__name__
            graph.add_node(
                name,
                node if progress is None else self._tracked(node, name, progress),
                retry_policy=RetryPolicy(max_attempts=3) if retry else None,
            )

        add(self.media_validation_node, 0.0)
        add(self.frame_extraction_node, 0.05)
        add(self.batch_analysis_node, 0.1)
        add(self.process_frame)  # one copy per frame, all at once
        add(self.playback_copy_node)
        add(self.frames_done_node, 0.8)
        add(self.temporal_event_analysis_node, 0.82)
        add(self.database_storage_node, 0.9)
        add(self.alert_evaluation_node, 0.92)
        add(self.final_indexing_node, 0.95, retry=True)

        graph.add_edge(START, "media_validation_node")
        graph.add_edge("media_validation_node", "frame_extraction_node")
        graph.add_edge("frame_extraction_node", "batch_analysis_node")
        graph.add_conditional_edges(
            "batch_analysis_node", self.fan_out, ["process_frame", "playback_copy_node"]
        )
        graph.add_edge("process_frame", "frames_done_node")
        graph.add_edge("playback_copy_node", "frames_done_node")
        order = [
            "frames_done_node", "temporal_event_analysis_node", "database_storage_node",
            "alert_evaluation_node", "final_indexing_node", END,
        ]
        for source, target in zip(order, order[1:]):
            graph.add_edge(source, target)
        return graph.compile()

    def _tracked(self, node: Callable, name: str, progress: float) -> Callable:
        async def run(state: MediaState) -> dict[str, Any]:
            await self._update(state["media_id"], processing_stage=name, progress=progress)
            return await node(state)

        return run

    async def _update(self, media_id: uuid.UUID, **values: Any) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(update(Media).where(Media.id == media_id).values(**values))

    async def _media(self, media_id: uuid.UUID) -> Media:
        async with self.sessions() as session:
            return await session.get_one(Media, media_id)

    async def _frames(self, media_id: uuid.UUID) -> list[Frame]:
        async with self.sessions() as session:
            query = (
                select(Frame)
                .where(Frame.media_id == media_id)
                .order_by(Frame.frame_number)
                .options(selectinload(Frame.detections), joinedload(Frame.analysis))
            )
            return list((await session.scalars(query)).all())

    async def _frame(self, frame_id: uuid.UUID) -> Frame:
        async with self.sessions() as session:
            return await session.get_one(
                Frame, frame_id,
                options=[selectinload(Frame.detections), selectinload(Frame.analysis)],
            )

    async def _unique_frames(self, frames: list[Frame]) -> tuple[list[Frame], dict[Frame, Frame]]:
        """Split into frames to analyse and near-duplicates mapped to the frame they copy."""
        threshold = self.settings.duplicate_frame_threshold
        unique: list[Frame] = []
        duplicates: dict[Frame, Frame] = {}
        for frame in frames:
            if unique and threshold > 0:
                difference = await asyncio.to_thread(
                    frame_difference, Path(unique[-1].image_path), Path(frame.image_path)
                )
                if difference < threshold:
                    duplicates[frame] = unique[-1]
                    continue
            unique.append(frame)
        return unique, duplicates

    async def run(self, media_id: uuid.UUID) -> None:
        await self._update(media_id, processing_status="processing", error_message=None)
        try:
            await self.graph.ainvoke({"media_id": media_id})
        except Exception as exc:
            log.exception("Processing failed", extra={"media_id": media_id})
            # Events already stored must still alert, e.g. when Pinecone is down.
            try:
                await self.alerts.evaluate(media_id)
            except Exception:
                log.exception("Alert evaluation failed", extra={"media_id": media_id})
            await self._update(
                media_id, processing_status="failed", error_message=str(exc)[:1000]
            )
            return
        await self._update(
            media_id, processing_status="completed", processing_stage=None, progress=1.0
        )

    async def media_validation_node(self, state: MediaState) -> dict[str, Any]:
        media = await self._media(state["media_id"])
        path = Path(media.storage_path)
        duration = await asyncio.to_thread(check_integrity, path, media.media_type)
        await self._update(media.id, duration=duration)
        return {}

    async def frame_extraction_node(self, state: MediaState) -> dict[str, Any]:
        media = await self._media(state["media_id"])
        if await self._frames(media.id):
            return {}
        source = Path(media.storage_path)
        interval = (
            self.settings.monitoring_interval_seconds
            if media.monitoring
            else self.settings.frame_extraction_interval_seconds
        )
        extracted = await asyncio.to_thread(
            extract_frames, source, media.media_type,
            self.settings.frame_directory / str(media.id), interval,
            self.settings.max_frames_per_video,
        )
        async with self.sessions() as session, session.begin():
            session.add_all(
                Frame(
                    media_id=media.id,
                    frame_number=f.frame_number,
                    timestamp_seconds=f.timestamp_seconds,
                    image_path=str(f.path),
                )
                for f in extracted
            )
        return {}

    async def fan_out(self, state: MediaState) -> list[Send]:
        """One Send per frame: LangGraph runs them concurrently."""
        media_id = state["media_id"]
        unique, _ = await self._unique_frames(await self._frames(media_id))
        await self._update(media_id, processing_stage="process_frames", progress=0.1)
        sends = [
            Send("process_frame", {"media_id": media_id, "frame_id": f.id})
            for f in unique
            if not (f.analysis and f.analysis.indexed)  # nothing left to do for these
        ]
        return [*sends, Send("playback_copy_node", {"media_id": media_id})]

    async def process_frame(self, state: FrameState) -> dict[str, Any]:
        # An error here must not cancel the other frames, so it is collected instead.
        try:
            await self.frame_graph.ainvoke(state)
        except Exception as exc:
            log.warning("Frame %s failed: %s", state["frame_id"], exc)
            return {"errors": [str(exc)]}
        await self._report_progress(state["media_id"])
        return {}

    async def _report_progress(self, media_id: uuid.UUID) -> None:
        in_media = Frame.media_id == media_id
        async with self.sessions() as session, session.begin():
            total, done = (await session.execute(
                select(func.count(Frame.id), func.count(FrameAnalysisRow.id))
                .select_from(Frame).outerjoin(FrameAnalysisRow).where(in_media)
            )).one()
            await session.execute(update(Media).where(Media.id == media_id).values(
                progress=round(0.1 + 0.7 * done / max(total, 1), 3)
            ))

    async def playback_copy_node(self, state: MediaState) -> dict[str, Any]:
        """Transcoding can take minutes, so it runs beside the frames, not before them."""
        media = await self._media(state["media_id"])
        source = Path(media.storage_path)
        if media.media_type == "video" and not source.with_name(
            source.stem + ".playback.mp4"
        ).exists():
            await asyncio.to_thread(make_playback_copy, source)
        return {}

    async def object_detection_node(self, state: FrameState) -> dict[str, Any]:
        frame = await self._frame(state["frame_id"])
        if frame.detected:
            return {}
        found = await asyncio.to_thread(self.detector.detect, Path(frame.image_path))
        async with self.sessions() as session, session.begin():
            row = await session.get_one(Frame, frame.id)
            row.detected = True
            session.add_all(
                Detection(
                    frame_id=frame.id,
                    class_name=d.class_name,
                    confidence=d.confidence,
                    bounding_box=d.bounding_box,
                )
                for d in found
            )
        return {}

    async def _save_analysis(self, frame: Frame, data: dict[str, Any]) -> None:
        async with self.sessions() as session, session.begin():
            session.add(FrameAnalysisRow(frame_id=frame.id, **data))

    def _context(self, media: Media, frame: Frame) -> str:
        detections = "; ".join(
            f"{d.class_name} {d.confidence:.2f} at "
            f"[{', '.join(f'{v:.2f}' for v in d.bounding_box.values())}]"
            for d in frame.detections
        )
        return (
            f"Media type: {media.media_type}. Timestamp: {frame.timestamp_seconds:.2f}s.\n"
            f"YOLO detections (normalised x1,y1,x2,y2): {detections or 'none'}"
        )

    async def _analyze(self, media: Media, frame: Frame) -> None:
        observation = await self.llm.analyze_frame(
            Path(frame.image_path), self._context(media, frame)
        )
        await self._store_observation(media, frame, observation)

    def _analysis_row(
        self, media: Media, frame: Frame, observation: FrameObservation
    ) -> FrameAnalysisRow:
        analysis = FrameAnalysis(
            **observation.model_dump(),
            media_id=media.id,
            frame_id=frame.id,
            timestamp_seconds=frame.timestamp_seconds,
        ).model_dump()
        return FrameAnalysisRow(
            frame_id=frame.id,
            scene_description=analysis["scene_description"],
            confidence=analysis["confidence"],
            indexed=False,
            **{
                f"{key}_json": analysis[key]
                for key in ("people", "objects", "actions", "interactions",
                            "environment", "events", "safety_assessment")
            },
        )

    async def _store_observation(
        self, media: Media, frame: Frame, observation: FrameObservation
    ) -> None:
        async with self.sessions() as session, session.begin():
            session.add(self._analysis_row(media, frame, observation))

    async def visual_analysis_node(self, state: FrameState) -> dict[str, Any]:
        frame = await self._frame(state["frame_id"])
        if frame.analysis is None:
            await self._analyze(await self._media(state["media_id"]), frame)
        return {}

    async def batch_analysis_node(self, state: MediaState) -> dict[str, Any]:
        """Describe many frames per model request, to stay inside the request quota.

        Batches run side by side (GEMINI_CONCURRENCY limits the model requests), and each
        is written to the database in bulk, so it is answerable as soon as it returns."""
        size = self.settings.vision_batch_size
        if size < 2 or not hasattr(self.llm, "analyze_frames"):
            return {}
        media = await self._media(state["media_id"])
        unique, _ = await self._unique_frames(await self._frames(media.id))
        todo = [f for f in unique if f.analysis is None]
        results = await asyncio.gather(
            *(self._batch(media, todo[i : i + size]) for i in range(0, len(todo), size)),
            return_exceptions=True,  # let the other batches finish and be saved
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return {}

    async def _detect_many(self, frames: list[Frame]) -> None:
        """Detections are hints for the description."""
        todo = [f for f in frames if not f.detected]
        if not todo:
            return
        found = await asyncio.to_thread(
            lambda: [self.detector.detect(Path(f.image_path)) for f in todo]
        )
        rows = {
            f.id: [
                Detection(
                    frame_id=f.id, class_name=d.class_name,
                    confidence=d.confidence, bounding_box=d.bounding_box,
                )
                for d in detections
            ]
            for f, detections in zip(todo, found, strict=True)
        }
        async with self.sessions() as session, session.begin():
            session.add_all(row for group in rows.values() for row in group)
            await session.execute(
                update(Frame).where(Frame.id.in_(rows)).values(detected=True)
            )
        for f in todo:
            set_committed_value(f, "detections", rows[f.id])

    async def _batch(self, media: Media, frames: list[Frame]) -> None:
        await self._detect_many(frames)
        observations = await self.llm.analyze_frames(
            [(Path(f.image_path), self._context(media, f)) for f in frames]
        )
        rows = [
            self._analysis_row(media, f, o) for f, o in zip(frames, observations, strict=True)
        ]
        async with self.sessions() as session, session.begin():
            session.add_all(rows)
        for f, row in zip(frames, rows, strict=True):
            set_committed_value(f, "analysis", row)
        await self._report_progress(media.id)
        try:  # searchable straight away
            docs, analysis_ids, _ = self._documents(media.id, frames, [])
            await self.pinecone_indexing_node({
                "vectors": await self._embed(docs),
                "analysis_ids": analysis_ids, "event_ids": [],
            })
        except Exception as exc:  # the per-frame branches try these again
            log.warning("Batch indexing failed: %s", exc)

    async def frames_done_node(self, state: MediaState) -> dict[str, Any]:
        """Join point: copy analyses to near-duplicates, then require every frame to have one."""
        media_id = state["media_id"]
        frames = await self._frames(media_id)
        _, duplicates = await self._unique_frames(frames)
        done = {f.id: f.analysis for f in frames}
        columns = [
            c.key for c in FrameAnalysisRow.__table__.columns
            if c.key not in ("id", "frame_id", "indexed", "created_at")
        ]
        for frame, source in duplicates.items():
            if done[frame.id] is None and done[source.id] is not None:
                await self._save_analysis(
                    frame, {c: getattr(done[source.id], c) for c in columns}
                )
        if duplicates:
            frames = await self._frames(media_id)
        missing = [f for f in frames if f.analysis is None]
        if missing:
            errors = state.get("errors") or ["unknown error"]
            raise RuntimeError(f"{len(missing)} frames have no analysis: {errors[0]}")
        return {}

    def _event_type(self, value: str) -> str:
        value = value.strip().lower().replace(" ", "_")
        return value if value in self.settings.event_types else "other"

    async def temporal_event_analysis_node(self, state: MediaState) -> dict[str, Any]:
        media = await self._media(state["media_id"])
        if media.events_analyzed:
            return {"skip_events": True}
        frames = await self._frames(media.id)
        flagged = [
            i for i, f in enumerate(frames)
            if f.analysis.events_json
            or f.analysis.safety_assessment_json["risk_detected"]
            or people_close(f.detections)
        ]
        candidates: list[Candidate] = []
        chunks = [
            [frames[i] for i in window]
            for window in temporal_windows(
                flagged, len(frames), self.settings.temporal_window_frames
            )
        ]

        async def review(chunk: list[Frame]) -> Any:
            if len(chunk) == 1:
                return None
            context = "Per-frame observations:\n" + "\n".join(
                f"{f.timestamp_seconds:.2f}s: {f.analysis.scene_description}" for f in chunk
            )
            return await self.llm.analyze_sequence(
                [(f.timestamp_seconds, Path(f.image_path)) for f in chunk], context
            )

        results = await asyncio.gather(*(review(c) for c in chunks))
        for chunk, result in zip(chunks, results, strict=True):
            if len(chunk) == 1:  # no sequence available (e.g. a still image)
                for e in chunk[0].analysis.events_json:
                    certainty = e["certainty"]
                    if certainty == "confirmed_by_visual_evidence":
                        certainty = "suspected"
                    t = chunk[0].timestamp_seconds
                    candidates.append(Candidate(
                        self._event_type(e["event_type"]), e["description"], e["severity"],
                        certainty, e["confidence"], tuple(e["evidence"]), t, t,
                    ))
                continue
            low, high = chunk[0].timestamp_seconds, chunk[-1].timestamp_seconds
            # Never let the sequence review silently drop a plainly visible fire or smoke.
            reported = {self._event_type(e.event_type) for e in result.events}
            for f in chunk:
                for e in f.analysis.events_json:
                    kind = self._event_type(e["event_type"])
                    if (
                        kind in ("fire", "smoke") and kind not in reported
                        and e["certainty"] == "confirmed_by_visual_evidence"
                    ):
                        candidates.append(Candidate(
                            kind, e["description"], e["severity"], "suspected",
                            e["confidence"], tuple(e["evidence"]),
                            f.timestamp_seconds, f.timestamp_seconds,
                        ))
            for e in result.events:
                start = min(max(e.start_timestamp, low), high)
                candidates.append(Candidate(
                    self._event_type(e.event_type), e.description, e.severity, e.certainty,
                    e.confidence, tuple(e.evidence), start,
                    min(max(e.end_timestamp, start), high),
                ))
        return {
            "candidates": merge_candidates(candidates, self.settings.event_merge_gap_seconds)
        }

    async def database_storage_node(self, state: MediaState) -> dict[str, Any]:
        if state.get("skip_events"):
            return {}
        frames = await self._frames(state["media_id"])
        async with self.sessions() as session, session.begin():
            for c in state.get("candidates", []):
                nearest = min(frames, key=lambda f: abs(f.timestamp_seconds - c.start))
                session.add(Event(
                    media_id=state["media_id"], frame_id=nearest.id, event_type=c.event_type,
                    description=c.description, severity=c.severity, status=c.certainty,
                    confidence=c.confidence, start_timestamp=c.start, end_timestamp=c.end,
                    evidence=list(c.evidence),
                ))
            media = await session.get_one(Media, state["media_id"])
            media.events_analyzed = True
        return {}

    async def _pending_documents(
        self, media_id: uuid.UUID, frame_id: uuid.UUID | None = None
    ) -> tuple[list[tuple[str, str, dict[str, Any]]], list[uuid.UUID], list[uuid.UUID]]:
        """What is not indexed yet: one frame, or (frame_id=None) all frames and events."""
        if frame_id is None:
            frames = await self._frames(media_id)
            async with self.sessions() as session:
                events = list((await session.scalars(
                    select(Event).where(Event.media_id == media_id, Event.indexed.is_(False))
                )).all())
        else:
            frames, events = [await self._frame(frame_id)], []
        return self._documents(media_id, frames, events)

    def _documents(
        self, media_id: uuid.UUID, frames: list[Frame], events: list[Event]
    ) -> tuple[list[tuple[str, str, dict[str, Any]]], list[uuid.UUID], list[uuid.UUID]]:
        docs: list[tuple[str, str, dict[str, Any]]] = []
        pending = [f for f in frames if f.analysis and not f.analysis.indexed]
        for f in pending:
            safety = f.analysis.safety_assessment_json
            texts = index_texts(f.analysis)
            if texts and getattr(self.embedder, "merge_texts", False):
                texts = {"frame": "\n".join(f"{k}: {v}" for k, v in texts.items())}
            for content_type, text in texts.items():
                docs.append((f"{f.id}:{content_type}", text, {
                    "media_id": str(media_id), "frame_id": str(f.id),
                    "timestamp_seconds": f.timestamp_seconds, "content_type": content_type,
                    "event_type": "none", "severity": safety["risk_level"],
                }))
        for e in events:
            docs.append((f"event:{e.id}", f"{e.event_type}: {e.description}", {
                "media_id": str(media_id), "frame_id": str(e.frame_id),
                "timestamp_seconds": e.start_timestamp, "content_type": "event",
                "event_type": e.event_type, "severity": e.severity,
            }))
        return docs, [f.analysis.id for f in pending], [e.id for e in events]

    async def _embed(self, docs: list[tuple[str, str, dict[str, Any]]]) -> list[Vector]:
        vectors: list[Vector] = []
        for i in range(0, len(docs), 100):
            batch = docs[i : i + 100]
            values = await self.embedder.embed_documents([text for _, text, _ in batch])
            vectors.extend(
                Vector(doc_id, v, meta)
                for (doc_id, _, meta), v in zip(batch, values, strict=True)
            )
        return vectors

    async def embedding_generation_node(self, state: FrameState) -> dict[str, Any]:
        docs, analysis_ids, event_ids = await self._pending_documents(
            state["media_id"], state.get("frame_id")
        )
        return {
            "vectors": await self._embed(docs),
            "analysis_ids": analysis_ids, "event_ids": event_ids,
        }

    async def pinecone_indexing_node(self, state: FrameState) -> dict[str, Any]:
        # Vector ids are deterministic, so repeating an upsert cannot create duplicates.
        if state["vectors"]:
            await self.store.upsert(state["vectors"])
        async with self.sessions() as session, session.begin():
            for model, key in ((FrameAnalysisRow, "analysis_ids"), (Event, "event_ids")):
                if state[key]:
                    await session.execute(
                        update(model).where(model.id.in_(state[key])).values(indexed=True)
                    )
        return {}

    async def final_indexing_node(self, state: MediaState) -> dict[str, Any]:
        """Index events, plus anything a frame branch could not index."""
        media: FrameState = {"media_id": state["media_id"]}
        vectors = await self.embedding_generation_node(media)
        return await self.pinecone_indexing_node({**media, **vectors})

    async def alert_evaluation_node(self, state: MediaState) -> dict[str, Any]:
        await self.alerts.evaluate(state["media_id"])
        return {}
