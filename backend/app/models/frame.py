import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base, JsonType
from app.models.base import created, pk


class Frame(Base):
    __tablename__ = "frames"
    __table_args__ = (
        UniqueConstraint("media_id", "frame_number"),
        Index("ix_frames_media_time", "media_id", "timestamp_seconds"),
    )

    id: Mapped[uuid.UUID] = pk()
    media_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("media.id", ondelete="CASCADE"))
    frame_number: Mapped[int]
    timestamp_seconds: Mapped[float]
    image_path: Mapped[str] = mapped_column(Text)
    detected: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = created()

    detections: Mapped[list["Detection"]] = relationship(cascade="all, delete-orphan")
    analysis: Mapped["FrameAnalysisRow | None"] = relationship(cascade="all, delete-orphan")


class FrameAnalysisRow(Base):
    __tablename__ = "frame_analyses"

    id: Mapped[uuid.UUID] = pk()
    frame_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("frames.id", ondelete="CASCADE"), unique=True
    )
    scene_description: Mapped[str] = mapped_column(Text)
    people_json: Mapped[list[Any]] = mapped_column(JsonType)
    objects_json: Mapped[list[Any]] = mapped_column(JsonType)
    actions_json: Mapped[list[Any]] = mapped_column(JsonType)
    interactions_json: Mapped[list[Any]] = mapped_column(JsonType)
    environment_json: Mapped[dict[str, Any]] = mapped_column(JsonType)
    events_json: Mapped[list[Any]] = mapped_column(JsonType)
    safety_assessment_json: Mapped[dict[str, Any]] = mapped_column(JsonType)
    confidence: Mapped[float]
    indexed: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = created()


class Detection(Base):
    __tablename__ = "detections"
    __table_args__ = (CheckConstraint("confidence between 0 and 1", name="confidence"),)

    id: Mapped[uuid.UUID] = pk()
    frame_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("frames.id", ondelete="CASCADE"), index=True
    )
    class_name: Mapped[str] = mapped_column(String(80), index=True)
    confidence: Mapped[float]
    bounding_box: Mapped[dict[str, float]] = mapped_column(JsonType)  # x1,y1,x2,y2 in 0..1
    created_at: Mapped[datetime] = created()
