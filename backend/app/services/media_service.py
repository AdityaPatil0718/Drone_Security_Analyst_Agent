"""Upload validation and storage. Client filenames are never used as paths."""

import asyncio
import logging
import re
import shutil
import subprocess
import uuid
from pathlib import Path

import cv2
from fastapi import UploadFile
from PIL import Image

from app.config import Settings

log = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CHUNK = 1024 * 1024


class UploadError(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def safe_display_name(name: str) -> str:
    name = re.sub(r"[^\w.\- ()]", "_", Path(name.replace("\\", "/")).name)
    return name[-200:] or "upload"


def check_integrity(path: Path, media_type: str) -> float | None:
    """Decode the file to prove it is real media. Returns video duration in seconds."""
    if media_type == "image":
        try:
            with Image.open(path) as img:
                if img.format not in {"JPEG", "PNG"}:
                    raise UploadError("File content is not a JPEG or PNG image")
                img.verify()
            if cv2.imread(str(path)) is None:
                raise UploadError("Image could not be decoded")
        except UploadError:
            raise
        except Exception as exc:
            raise UploadError("Image is corrupt or unsupported") from exc
        return None
    capture = cv2.VideoCapture(str(path))
    try:
        ok, _ = capture.read()
        if not ok:
            raise UploadError("Video is corrupt or uses an unsupported codec")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        return float(count / fps) if fps > 0 and count > 0 else None
    finally:
        capture.release()


def make_playback_copy(path: Path) -> None:
    """Best-effort H.264 copy so browsers can play AVI/MKV/MOV/MPEG-4 uploads."""
    if not shutil.which("ffmpeg"):
        return
    target = path.with_name(path.stem + ".playback.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-c:v", "libx264", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
           "-c:a", "aac", "-movflags", "+faststart", str(target)]
    try:
        subprocess.run(cmd, check=True, timeout=1800, capture_output=True)
    except (subprocess.SubprocessError, OSError):
        log.warning("Playback transcode failed", exc_info=True)
        target.unlink(missing_ok=True)


class MediaStorage:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def save(self, upload: UploadFile) -> tuple[uuid.UUID, str, Path, float | None]:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            media_type = "video"
        elif suffix in IMAGE_EXTENSIONS:
            media_type = "image"
        else:
            raise UploadError("Allowed types: MP4, AVI, MOV, MKV, JPG, JPEG, PNG", 415)

        media_id = uuid.uuid4()
        directory = self.settings.upload_directory
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{media_id}{suffix}"
        limit = self.settings.max_upload_mb * CHUNK
        size = 0
        try:
            with path.open("wb") as out:
                while chunk := await upload.read(CHUNK):
                    size += len(chunk)
                    if size > limit:
                        raise UploadError(f"File exceeds {self.settings.max_upload_mb} MB", 413)
                    await asyncio.to_thread(out.write, chunk)
            if size == 0:
                raise UploadError("File is empty")
            duration = await asyncio.to_thread(check_integrity, path, media_type)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return media_id, media_type, path, duration
