from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from app.models import Alert, Event


class AlertResponse(BaseModel):
    alert_id: UUID
    event_type: str
    title: str
    description: str
    severity: str
    confidence: float
    media_id: UUID
    timestamp_seconds: float
    frame_id: UUID
    status: str
    created_at: datetime
    acknowledged_at: datetime | None

    @classmethod
    def from_row(cls, a: Alert) -> "AlertResponse":
        e = a.event
        return cls(
            alert_id=a.id,
            event_type=e.event_type,
            title=a.alert_title,
            description=a.alert_message,
            severity=a.severity,
            confidence=e.confidence,
            media_id=e.media_id,
            timestamp_seconds=e.start_timestamp,
            frame_id=e.frame_id,
            status=a.status,
            created_at=a.created_at,
            acknowledged_at=a.acknowledged_at,
        )


class EventResponse(BaseModel):
    event_id: UUID
    media_id: UUID
    frame_id: UUID
    event_type: str
    description: str
    severity: str
    confidence: float
    start_timestamp: float
    end_timestamp: float
    evidence: list[str]
    certainty: str

    @classmethod
    def from_row(cls, e: Event) -> "EventResponse":
        return cls(
            event_id=e.id,
            certainty=e.status,
            **{f: getattr(e, f) for f in cls.model_fields if f not in ("event_id", "certainty")},
        )
