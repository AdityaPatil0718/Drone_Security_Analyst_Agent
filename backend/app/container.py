"""Composition root: the only place concrete implementations are chosen."""

from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.agents.chat_graph import ChatGraph
from app.agents.media_graph import MediaGraph
from app.config import Settings
from app.core.database import create_database
from app.services.alert_service import AlertService, ConnectionManager
from app.services.embedding_service import Embedder, GeminiEmbedder, LocalEmbedder
from app.services.gemini_service import AnswerModel, GeminiService, VisionLanguageModel
from app.services.media_service import MediaStorage
from app.services.object_detector import ObjectDetector, YoloDetector
from app.services.pinecone_service import PineconeStore, VectorStore
from app.workers.media_worker import MediaWorker


@dataclass
class Container:
    settings: Settings
    engine: AsyncEngine
    sessions: async_sessionmaker[AsyncSession]
    storage: MediaStorage
    connections: ConnectionManager
    worker: MediaWorker
    chat: ChatGraph
    warmups: list[Callable[[], None]]  # slow model loads, run once at startup


def build_container(
    settings: Settings,
    detector: ObjectDetector | None = None,
    llm: VisionLanguageModel | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    answer_llm: AnswerModel | None = None,
) -> Container:
    engine, sessions = create_database(settings.database_url)
    detector = detector or YoloDetector(
        settings.yolo_model_path, settings.detection_confidence_threshold,
        settings.detection_image_size,
    )
    # An injected llm (tests) both describes and answers.
    answer_llm = answer_llm or llm or GeminiService(
        settings, settings.chat_model, settings.chat_timeout_seconds
    )
    llm = llm or GeminiService(settings, settings.google_vision_model)
    embedder = embedder or (
        LocalEmbedder() if settings.embedding_provider == "local" else GeminiEmbedder(settings)
    )
    store = store or PineconeStore(settings)
    connections = ConnectionManager()
    alerts = AlertService(sessions, settings, connections)
    media_graph = MediaGraph(settings, sessions, detector, llm, embedder, store, alerts)
    return Container(
        settings=settings,
        engine=engine,
        sessions=sessions,
        storage=MediaStorage(settings),
        connections=connections,
        worker=MediaWorker(media_graph, sessions),
        chat=ChatGraph(settings, sessions, answer_llm, embedder, store),
        warmups=[m.warmup for m in (detector, embedder) if hasattr(m, "warmup")],
    )
