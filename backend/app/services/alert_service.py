"""Event merging, alert criteria, alert persistence and WebSocket fan-out."""

import logging
import uuid
from dataclasses import dataclass, replace

from fastapi import WebSocket
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.models import Alert, Event
from app.schemas.alert import AlertResponse
from app.schemas.analysis import SEVERITY_RANK

log = logging.getLogger(__name__)
CERTAINTY_RANK = {
    "inconclusive": 0, "possible": 1, "suspected": 2, "confirmed_by_visual_evidence": 3,
}


@dataclass(frozen=True)
class Candidate:
    event_type: str
    description: str
    severity: str
    certainty: str
    confidence: float
    evidence: tuple[str, ...]
    start: float
    end: float


def merge_candidates(candidates: list[Candidate], gap: float) -> list[Candidate]:
    """Collapse detections of one continuous event (same type, separated by <= gap)."""
    merged: list[Candidate] = []
    for c in sorted(candidates, key=lambda x: (x.event_type, x.start)):
        last = merged[-1] if merged else None
        if last and last.event_type == c.event_type and c.start - last.end <= gap:
            best = max(last, c, key=lambda x: (SEVERITY_RANK[x.severity], x.confidence))
            merged[-1] = replace(
                best,
                start=last.start,
                end=max(last.end, c.end),
                confidence=max(last.confidence, c.confidence),
                certainty=max(last.certainty, c.certainty, key=CERTAINTY_RANK.__getitem__),
                evidence=tuple(dict.fromkeys(last.evidence + c.evidence)),
            )
        else:
            merged.append(c)
    return sorted(merged, key=lambda x: x.start)


def requires_alert(event: Event, settings: Settings) -> bool:
    return (
        event.status != "inconclusive"
        and event.confidence >= settings.alert_confidence_threshold
        and SEVERITY_RANK[event.severity] >= SEVERITY_RANK[settings.alert_min_severity.upper()]
    )


class ConnectionManager:
    def __init__(self) -> None:
        self.connections: set[WebSocket] = set()

    async def broadcast(self, message: str) -> None:
        for socket in list(self.connections):
            try:
                await socket.send_text(message)
            except Exception:
                self.connections.discard(socket)


class AlertService:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        settings: Settings,
        connections: ConnectionManager,
    ) -> None:
        self.sessions = sessions
        self.settings = settings
        self.connections = connections

    async def evaluate(self, media_id: uuid.UUID) -> list[AlertResponse]:
        """Create any missing alerts for this media's events, then push them."""
        async with self.sessions() as session, session.begin():
            events = (
                await session.scalars(
                    select(Event)
                    .where(Event.media_id == media_id)
                    .where(~select(Alert.id).where(Alert.event_id == Event.id).exists())
                )
            ).all()
            created = []
            for event in events:
                if not requires_alert(event, self.settings):
                    continue
                label = event.event_type.replace("_", " ")
                alert = Alert(
                    event=event,
                    alert_title=f"Potential {label} detected",
                    alert_message=f"{event.description} (Needs human verification.)",
                    severity=event.severity,
                )
                session.add(alert)
                created.append(alert)
            await session.flush()
            for alert in created:
                await session.refresh(alert, ["created_at"])
            responses = [AlertResponse.from_row(a) for a in created]
        for response in responses:  # only after commit
            await self.connections.broadcast(response.model_dump_json())
        return responses
