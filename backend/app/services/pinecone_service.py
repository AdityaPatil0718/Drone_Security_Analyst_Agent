import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import Settings


@dataclass(frozen=True)
class Vector:
    id: str
    values: list[float]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class Match:
    score: float
    metadata: dict[str, Any]


class VectorStore(Protocol):
    async def upsert(self, vectors: list[Vector]) -> None: ...
    async def query(
        self, vector: list[float], media_id: str, top_k: int,
        start: float | None = None, end: float | None = None,
    ) -> list[Match]: ...


def build_filter(media_id: str, start: float | None, end: float | None) -> dict[str, Any]:
    result: dict[str, Any] = {"media_id": {"$eq": media_id}}
    bounds = {k: v for k, v in (("$gte", start), ("$lte", end)) if v is not None}
    if bounds:
        result["timestamp_seconds"] = bounds
    return result


class PineconeStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._index: Any = None
        self._lock = asyncio.Lock()

    def _connect(self) -> Any:
        key = self.settings.pinecone_api_key.get_secret_value()
        if not key:
            raise RuntimeError("PINECONE_API_KEY is not set")
        from pinecone import Pinecone, ServerlessSpec

        client = Pinecone(api_key=key)
        if self.settings.pinecone_host:
            return client.Index(host=self.settings.pinecone_host)
        name = self.settings.pinecone_index_name
        if not client.has_index(name):
            client.create_index(
                name=name,
                dimension=self.settings.embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=self.settings.pinecone_cloud, region=self.settings.pinecone_region
                ),
            )
        return client.Index(name=name)

    async def _get(self) -> Any:
        async with self._lock:
            if self._index is None:
                self._index = await asyncio.to_thread(self._connect)
        return self._index

    async def upsert(self, vectors: list[Vector]) -> None:
        index = await self._get()
        for i in range(0, len(vectors), 100):
            batch = [
                {"id": v.id, "values": v.values, "metadata": v.metadata}
                for v in vectors[i : i + 100]
            ]
            await asyncio.to_thread(index.upsert, vectors=batch, show_progress=False)

    async def query(
        self, vector: list[float], media_id: str, top_k: int,
        start: float | None = None, end: float | None = None,
    ) -> list[Match]:
        index = await self._get()
        response = await asyncio.to_thread(
            index.query,
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            filter=build_filter(media_id, start, end),
        )
        return [Match(float(m.score), dict(m.metadata or {})) for m in response.matches]
