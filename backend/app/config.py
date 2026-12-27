"""Application settings, loaded from the environment / .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: SecretStr = SecretStr("")
    google_vision_model: str = "gemini-3.5-flash-lite"  # describes frames
    google_model: str = "gemini-3.8-flash"  # answers questions
    google_embedding_model: str = "gemini-embedding-001"
    google_base_url: str | None = None
    gemini_timeout_seconds: int = Field(60, ge=10)  # video processing
    # Questions: one fast request per question. GOOGLE_MODEL is the fallback.
    chat_model: str = "gemini-3.5-flash-lite"
    chat_timeout_seconds: int = Field(15, ge=10)
    # How long an overloaded model is skipped before it is tried again.
    overload_cooldown_seconds: int = Field(300, ge=0)
    # "local" runs BAAI/bge on this machine with no quota; "gemini" uses the API.
    embedding_provider: Literal["local", "gemini"] = "local"
    # Free tier allows 100 a minute and every text counts as one request.
    embed_requests_per_minute: int = Field(90, ge=1)
    embedding_dimension: int = 768
    gemini_concurrency: int = Field(2, ge=1)
    gemini_max_attempts: int = Field(3, ge=1)
    # Frames described per Gemini request. 1 sends one request per frame.
    vision_batch_size: int = Field(8, ge=1)
    # Frames stitched into one grid image for Gemini. 1 sends every frame separately.
    frames_per_image: int = Field(8, ge=1, le=12)
    sheet_tile_width: int = Field(640, ge=320)  # width of each frame inside the grid
    sheet_columns: int = Field(4, ge=1)
    # Part of each frame to put in the grid, as "x1,y1,x2,y2" fractions. Empty = whole frame.
    # Whatever lies outside is never seen by Gemini, so only set it for a fixed camera.
    sheet_crop: str = ""

    pinecone_api_key: SecretStr = SecretStr("")
    pinecone_index_name: str = "video-intelligence-local"
    pinecone_host: str | None = None
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    database_url: str = "postgresql+asyncpg://user:password@localhost:5432/video_intelligence"

    yolo_model_path: str = "yolo11n.pt"
    upload_directory: Path = Path("storage/uploads")
    frame_directory: Path = Path("storage/frames")
    max_upload_mb: int = 500

    frame_extraction_interval_seconds: float = Field(2.0, gt=0)
    monitoring_interval_seconds: float = Field(0.5, gt=0)
    max_frames_per_video: int = Field(8, ge=1)
    # 0 disables. Above 0, a frame this similar to the last analysed one reuses its analysis.
    duplicate_frame_threshold: float = 0.0
    detection_confidence_threshold: float = 0.35
    detection_image_size: int = Field(1280, ge=320)  # larger finds small, distant people

    alert_confidence_threshold: float = 0.75
    alert_min_severity: str = "MEDIUM"
    event_merge_gap_seconds: float = 6.0
    temporal_window_frames: int = Field(12, ge=2)
    safety_event_types: str = (
        "fighting,fire,smoke,vehicle_crash,fall,unauthorized_access,"
        "suspicious_activity,abnormal_behavior"
    )
    # Free-text site rules, e.g. "Nobody may enter the loading bay after 20:00".
    site_rules: str = ""

    retrieval_top_k: int = 12
    retrieval_min_score: float = 0.3

    api_key: SecretStr = SecretStr("")  # empty disables authentication
    cors_origins: str = "http://localhost:5173"

    @property
    def crop_box(self) -> tuple[float, float, float, float]:
        if not self.sheet_crop.strip():
            return (0.0, 0.0, 1.0, 1.0)
        x1, y1, x2, y2 = (float(v) for v in self.sheet_crop.split(","))
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("SHEET_CROP must be x1,y1,x2,y2 between 0 and 1")
        return (x1, y1, x2, y2)

    @property
    def event_types(self) -> list[str]:
        return [t.strip() for t in self.safety_event_types.split(",") if t.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
