import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.models.base import created, pk


class Media(Base):
    __tablename__ = "media"
    __table_args__ = (
        CheckConstraint("media_type in ('image','video')", name="media_type"),
        CheckConstraint(
            "processing_status in ('pending','processing','completed','failed')", name="status"
        ),
    )

    id: Mapped[uuid.UUID] = pk()
    filename: Mapped[str] = mapped_column(String(255))
    media_type: Mapped[str] = mapped_column(String(10))
    storage_path: Mapped[str] = mapped_column(Text)
    duration: Mapped[float | None]
    uploaded_at: Mapped[datetime] = created()
    processing_status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    processing_stage: Mapped[str | None] = mapped_column(String(60))
    progress: Mapped[float] = mapped_column(default=0.0)
    error_message: Mapped[str | None] = mapped_column(Text)
    monitoring: Mapped[bool] = mapped_column(default=False)
    events_analyzed: Mapped[bool] = mapped_column(default=False)
