import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from app.api.deps import SessionDep
from app.core.security import key_matches
from app.models import Alert, Event
from app.schemas.alert import AlertResponse

router = APIRouter(prefix="/alerts", tags=["alerts"])
ws_router = APIRouter()


async def find_alert(session: SessionDep, alert_id: uuid.UUID) -> Alert:
    alert = await session.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(404, "Alert not found")
    return alert


@router.get("/", response_model=list[AlertResponse])
async def list_alerts(
    session: SessionDep, status: str | None = None, media_id: uuid.UUID | None = None,
    limit: int = Query(100, ge=1, le=500),
) -> list[AlertResponse]:
    statement = select(Alert).join(Alert.event).order_by(Alert.created_at.desc()).limit(limit)
    if status:
        statement = statement.where(Alert.status == status)
    if media_id:
        statement = statement.where(Event.media_id == media_id)
    return [AlertResponse.from_row(a) for a in await session.scalars(statement)]


@router.get("/{alert_id}", response_model=AlertResponse)
async def get_alert(alert_id: uuid.UUID, session: SessionDep) -> AlertResponse:
    return AlertResponse.from_row(await find_alert(session, alert_id))


@router.patch("/{alert_id}/acknowledge", response_model=AlertResponse)
async def acknowledge(alert_id: uuid.UUID, session: SessionDep) -> AlertResponse:
    alert = await find_alert(session, alert_id)
    if alert.status != "acknowledged":
        alert.status = "acknowledged"
        alert.acknowledged_at = datetime.now(timezone.utc)
        await session.commit()
    return AlertResponse.from_row(alert)


@ws_router.websocket("/ws/alerts")
async def alert_socket(socket: WebSocket) -> None:
    container = socket.app.state.container
    if not key_matches(container.settings, socket.query_params.get("api_key")):
        await socket.close(code=1008)
        return
    origin = socket.headers.get("origin")
    allowed = [o.strip() for o in container.settings.cors_origins.split(",")]
    if origin and origin not in allowed:
        await socket.close(code=1008)
        return
    await socket.accept()
    container.connections.connections.add(socket)
    try:
        while True:
            await socket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        container.connections.connections.discard(socket)
