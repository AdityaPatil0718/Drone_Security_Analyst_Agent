import uuid

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from app.api.deps import SessionDep
from app.models import Event
from app.schemas.alert import EventResponse

router = APIRouter(prefix="/events", tags=["events"])


@router.get("/", response_model=list[EventResponse])
async def list_events(
    session: SessionDep, media_id: uuid.UUID | None = None, limit: int = Query(200, ge=1, le=500)
) -> list[EventResponse]:
    statement = select(Event).order_by(Event.created_at.desc(), Event.start_timestamp).limit(limit)
    if media_id:
        statement = statement.where(Event.media_id == media_id)
    return [EventResponse.from_row(e) for e in await session.scalars(statement)]


@router.get("/{event_id}", response_model=EventResponse)
async def get_event(event_id: uuid.UUID, session: SessionDep) -> EventResponse:
    event = await session.get(Event, event_id)
    if event is None:
        raise HTTPException(404, "Event not found")
    return EventResponse.from_row(event)
