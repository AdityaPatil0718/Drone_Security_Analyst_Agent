import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.v1 import alerts, chat, events, media
from app.config import get_settings
from app.container import Container, build_container
from app.core.checkpointer import open_checkpointer
from app.core.logging import configure_logging
from app.core.security import require_api_key
from dotenv import load_dotenv

def create_app(container: Container | None = None) -> FastAPI:
    if container is None:  # real runs, not tests
        load_dotenv(".env")
    configure_logging()
    container = container or build_container(get_settings())

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with open_checkpointer(container.settings.database_url) as saver:
            container.chat.use_checkpointer(saver)
            await asyncio.gather(*(asyncio.to_thread(w) for w in container.warmups))
            await container.worker.start()
            try:
                yield
            finally:
                await container.worker.stop()
                await container.engine.dispose()

    app = FastAPI(title="Video Intelligence API", version="1.0.0", lifespan=lifespan)
    app.state.container = container
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in container.settings.cors_origins.split(",")],
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type", "X-API-Key"],
    )
    for module in (media, chat, alerts, events):
        app.include_router(
            module.router, prefix="/api/v1", dependencies=[Depends(require_api_key)]
        )
    app.include_router(alerts.ws_router, prefix="/api/v1")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    ui = Path(__file__).resolve().parents[2] / "frontend"
    if ui.is_dir():  # the API still runs without the frontend folder
        app.mount("/", StaticFiles(directory=ui, html=True), name="ui")  # keep last
    return app
