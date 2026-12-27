import uuid
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.api.deps import ContainerDep, SessionDep
from app.models import Alert, Event, Frame, FrameAnalysisRow, Media
from app.schemas.analysis import FrameAnalysis
from app.schemas.media import (
    DashboardStats,
    DetectionResponse,
    FrameResponse,
    MediaResponse,
    StatusResponse,
)
from app.services.media_service import UploadError, safe_display_name

router = APIRouter(tags=["media"])
# A video player requests the file many times; a stored path never changes.
_paths: dict[uuid.UUID, Path] = {}


async def find_media(session: SessionDep, media_id: uuid.UUID) -> Media:
    media = await session.get(Media, media_id)
    if media is None:
        raise HTTPException(404, "Media not found")
    return media


@router.post("/media/upload", response_model=MediaResponse, status_code=202)
async def upload(
    file: UploadFile, container: ContainerDep, session: SessionDep, monitoring: bool = Form(False)
) -> Media:
    try:
        media_id, media_type, path, duration = await container.storage.save(file)
    except UploadError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    media = Media(
        id=media_id, filename=safe_display_name(file.filename or "upload"),
        media_type=media_type, storage_path=str(path), duration=duration, monitoring=monitoring,
    )
    session.add(media)
    try:
        await session.commit()
    except Exception:
        path.unlink(missing_ok=True)
        raise
    await session.refresh(media)
    container.worker.submit(media.id)
    return media


@router.get("/media/", response_model=list[MediaResponse])
async def list_media(
    session: SessionDep, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)
) -> list[Media]:
    query = select(Media).order_by(Media.uploaded_at.desc()).limit(limit).offset(offset)
    return list((await session.scalars(query)).all())


@router.get("/stats", response_model=DashboardStats)
async def stats(session: SessionDep) -> DashboardStats:
    rows = (await session.execute(
        select(Media.media_type, Media.processing_status, func.count())
        .group_by(Media.media_type, Media.processing_status)
    )).all()

    def total(kind: str | None = None, statuses: tuple[str, ...] | None = None) -> int:
        return sum(
            n for k, s, n in rows
            if (kind is None or k == kind) and (statuses is None or s in statuses)
        )

    return DashboardStats(
        total_media=total(),
        processed_videos=total("video", ("completed",)),
        processed_images=total("image", ("completed",)),
        in_progress=total(statuses=("pending", "processing")),
        failed=total(statuses=("failed",)),
        total_events=await session.scalar(select(func.count()).select_from(Event)) or 0,
        active_alerts=await session.scalar(
            select(func.count()).select_from(Alert).where(Alert.status == "active")
        ) or 0,
    )


@router.get("/media/{media_id}", response_model=MediaResponse)
async def get_media(media_id: uuid.UUID, session: SessionDep) -> Media:
    return await find_media(session, media_id)


@router.get("/media/{media_id}/status", response_model=StatusResponse)
async def get_status(media_id: uuid.UUID, session: SessionDep) -> StatusResponse:
    m = await find_media(session, media_id)
    total = await session.scalar(
        select(func.count()).select_from(Frame).where(Frame.media_id == media_id)
    ) or 0
    described, indexed = (await session.execute(
        select(func.count(), func.count().filter(FrameAnalysisRow.indexed.is_(True)))
        .select_from(FrameAnalysisRow).join(Frame).where(Frame.media_id == media_id)
    )).one()
    return StatusResponse(
        frames_indexed=indexed, frames_total=total,
        ready_to_answer=m.processing_status == "completed"
        or (m.processing_status == "processing" and described > 0),
        media_id=m.id, processing_status=m.processing_status,
        processing_stage=m.processing_stage, progress=m.progress, error_message=m.error_message,
    )


@router.post("/media/{media_id}/retry", response_model=MediaResponse, status_code=202)
async def retry(media_id: uuid.UUID, container: ContainerDep, session: SessionDep) -> Media:
    media = await find_media(session, media_id)
    if media.processing_status != "failed":
        raise HTTPException(409, "Only failed media can be retried")
    media.processing_status = "pending"
    media.error_message = None
    await session.commit()
    container.worker.submit(media.id)
    return media


@router.get("/media/{media_id}/frames", response_model=list[FrameResponse])
async def get_frames(media_id: uuid.UUID, session: SessionDep) -> list[FrameResponse]:
    await find_media(session, media_id)
    frames = await session.scalars(
        select(Frame).where(Frame.media_id == media_id).order_by(Frame.frame_number)
        .options(selectinload(Frame.detections))
    )
    return [
        FrameResponse(
            frame_id=f.id, frame_number=f.frame_number, timestamp_seconds=f.timestamp_seconds,
            detections=[DetectionResponse.model_validate(d) for d in f.detections],
        )
        for f in frames
    ]


@router.get("/media/{media_id}/analysis", response_model=list[FrameAnalysis])
async def get_analysis(media_id: uuid.UUID, session: SessionDep) -> list[FrameAnalysis]:
    await find_media(session, media_id)
    frames = await session.scalars(
        select(Frame).where(Frame.media_id == media_id).order_by(Frame.frame_number)
        .options(selectinload(Frame.analysis))
    )
    keys = ("people", "objects", "actions", "interactions", "environment", "events",
            "safety_assessment")
    return [
        FrameAnalysis(
            media_id=media_id, frame_id=f.id, timestamp_seconds=f.timestamp_seconds,
            scene_description=f.analysis.scene_description, confidence=f.analysis.confidence,
            **{k: getattr(f.analysis, f"{k}_json") for k in keys},
        )
        for f in frames if f.analysis
    ]


@router.get("/media/{media_id}/file")
async def get_file(media_id: uuid.UUID, session: SessionDep) -> FileResponse:
    path = _paths.get(media_id)
    if path is None:
        path = _paths[media_id] = Path((await find_media(session, media_id)).storage_path)
    playback = path.with_name(path.stem + ".playback.mp4")
    if playback.exists():
        return FileResponse(playback, media_type="video/mp4")
    if not path.exists():
        raise HTTPException(404, "File missing from storage")
    return FileResponse(path, headers={"X-Content-Type-Options": "nosniff"})


@router.get("/frames/{frame_id}/image")
async def get_frame_image(frame_id: uuid.UUID, session: SessionDep) -> FileResponse:
    frame = await session.get(Frame, frame_id)
    if frame is None or not Path(frame.image_path).exists():
        raise HTTPException(404, "Frame not found")
    return FileResponse(frame.image_path, media_type="image/jpeg")
