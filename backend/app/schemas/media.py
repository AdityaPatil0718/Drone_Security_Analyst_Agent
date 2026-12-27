from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class MediaResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    media_type: str
    duration: float | None
    uploaded_at: datetime
    processing_status: str
    processing_stage: str | None
    progress: float
    error_message: str | None
    monitoring: bool


class StatusResponse(BaseModel):
    media_id: UUID
    processing_status: str
    processing_stage: str | None
    progress: float
    error_message: str | None
    frames_indexed: int = 0
    frames_total: int = 0
    ready_to_answer: bool = False


class DetectionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    class_name: str
    confidence: float
    bounding_box: dict[str, float]


class FrameResponse(BaseModel):
    frame_id: UUID
    frame_number: int
    timestamp_seconds: float
    detections: list[DetectionResponse]


class DashboardStats(BaseModel):
    total_media: int
    processed_videos: int
    processed_images: int
    in_progress: int
    failed: int
    total_events: int
    active_alerts: int
