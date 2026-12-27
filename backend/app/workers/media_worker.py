"""In-process job queue. Unfinished jobs are re-queued on startup."""

import asyncio
import logging
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.media_graph import MediaGraph
from app.models import Media

log = logging.getLogger(__name__)


class MediaWorker:
    def __init__(self, graph: MediaGraph, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.graph = graph
        self.sessions = sessions
        self.queue: asyncio.Queue[uuid.UUID] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        async with self.sessions() as session:
            unfinished = await session.scalars(
                select(Media.id).where(Media.processing_status.in_(["pending", "processing"]))
            )
            for media_id in unfinished:
                self.queue.put_nowait(media_id)
        self._task = asyncio.create_task(self._consume())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    def submit(self, media_id: uuid.UUID) -> None:
        self.queue.put_nowait(media_id)

    async def _consume(self) -> None:
        while True:
            media_id = await self.queue.get()
            try:
                await self.graph.run(media_id)
            except Exception:
                log.exception("Worker error", extra={"media_id": media_id})
            finally:
                self.queue.task_done()
