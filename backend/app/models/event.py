import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, JsonType
from app.models.base import created, pk


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (
        UniqueConstraint("media_id", "event_type", "start_timestamp"),
        CheckConstraint("severity in ('LOW','MEDIUM','HIGH','CRITICAL')", name="severity"),
    )

    id: Mapped[uuid.UUID] = pk()
    media_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("media.id", ondelete="CASCADE"), index=True
    )
    frame_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("frames.id", ondelete="CASCADE"))
    event_type: Mapped[str] = mapped_column(String(60), index=True)
    description: Mapped[str] = mapped_column(Text)
    severity: Mapped[str] = mapped_column(String(10))
    confidence: Mapped[float]
    start_timestamp: Mapped[float]
    end_timestamp: Mapped[float]
    evidence: Mapped[list[str]] = mapped_column(JsonType)
    status: Mapped[str] = mapped_column(String(40))  # certainty label
    indexed: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = created()
