"""Text embeddings: a free local model, or the Gemini API."""

import asyncio
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from app.config import Settings

log = logging.getLogger(__name__)


class Embedder(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedder:
    """Runs on this machine: no quota and no cost."""

    def __init__(self) -> None:
        self._model: Any = None
        self._lock = threading.Lock()  # frames are embedded in parallel

    def _encode(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                name = "BAAI/bge-base-en-v1.5"  # 768 dimensions
                try:  # already downloaded: skip the online checks
                    self._model = SentenceTransformer(name, local_files_only=True)
                except OSError:
                    self._model = SentenceTransformer(name)
            return self._model.encode(texts, normalize_embeddings=True).tolist()

    def warmup(self) -> None:
        self._encode(["warmup"])

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, texts)

    async def embed_query(self, text: str) -> list[float]:
        prefix = "Represent this sentence for searching relevant passages: "
        return (await self.embed_documents([prefix + text]))[0]


class GeminiEmbedder:
    merge_texts = True  # every text counts against the quota, so send one per frame

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Any = None
        self._sent: deque[tuple[float, int]] = deque()  # (time, texts) in the last minute
        self._lock = asyncio.Lock()

    def _model(self) -> Any:
        if self._client is None:
            key = self.settings.google_api_key.get_secret_value()
            if not key:
                raise RuntimeError("GOOGLE_API_KEY is not set")
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            options: dict[str, Any] = {}
            if self.settings.google_base_url:
                options["base_url"] = self.settings.google_base_url
            self._client = GoogleGenerativeAIEmbeddings(
                model=self.settings.google_embedding_model,
                google_api_key=key,
                **options,
            )
        return self._client

    async def _reserve(self, count: int) -> None:
        """Wait until `count` more texts fit inside the per-minute quota."""
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._sent and now - self._sent[0][0] >= 60:
                    self._sent.popleft()
                used = sum(n for _, n in self._sent)
                if used + count <= self.settings.embed_requests_per_minute:
                    self._sent.append((now, count))
                    return
                wait = 60 - (now - self._sent[0][0])
                log.info("Embedding quota reached, waiting %.0fs", wait)
                await asyncio.sleep(wait)

    async def _call(self, count: int, request: Callable[[], Awaitable[Any]]) -> Any:
        for attempt in range(1, 6):
            await self._reserve(count)
            try:
                return await request()
            except Exception as exc:
                message = str(exc)
                limited = "429" in message or "RESOURCE_EXHAUSTED" in message
                # A used-up daily quota will not clear by waiting a few seconds.
                if not limited or "PerDay" in message or attempt == 5:
                    raise
                asked = re.search(r"retry in ([0-9.]+)s", message)
                await asyncio.sleep(float(asked.group(1)) + 1 if asked else 30)
        raise AssertionError("unreachable")

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._model()
        size = min(100, self.settings.embed_requests_per_minute)
        vectors: list[list[float]] = []
        for i in range(0, len(texts), size):
            batch = texts[i : i + size]
            vectors += await self._call(len(batch), lambda: model.aembed_documents(
                batch,
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=self.settings.embedding_dimension,
            ))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        model = self._model()
        return await self._call(1, lambda: model.aembed_query(
            text,
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=self.settings.embedding_dimension,
        ))
