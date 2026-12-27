from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class ExtractedFrame:
    frame_number: int
    timestamp_seconds: float
    path: Path


def _write(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise RuntimeError(f"Could not write frame {path}")


def extract_frames(
    source: Path, media_type: str, out_dir: Path, interval: float, max_frames: int
) -> list[ExtractedFrame]:
    """Sample one frame per `interval` seconds, keeping original video timestamps.

    Long videos get a wider interval so the whole clip is covered within max_frames.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if media_type == "image":
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError("Image could not be decoded")
        path = out_dir / "000000.jpg"
        _write(path, image)
        return [ExtractedFrame(0, 0.0, path)]

    capture = cv2.VideoCapture(str(source))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if 0 < fps < 1000 else 25.0
        total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if total > 0:
            interval = max(interval, (total / fps) / max_frames)
        frames: list[ExtractedFrame] = []
        index, next_time = 0, 0.0
        while len(frames) < max_frames and capture.grab():
            position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            timestamp = position if position > 0 or index == 0 else index / fps
            if timestamp + 1e-3 >= next_time:
                ok, image = capture.retrieve()
                if ok:
                    path = out_dir / f"{index:06d}.jpg"
                    _write(path, image)
                    frames.append(ExtractedFrame(index, round(timestamp, 3), path))
                    while next_time <= timestamp + 1e-3:
                        next_time += interval
            index += 1
        if not frames:
            raise ValueError("No frames could be read from the video")
        return frames
    finally:
        capture.release()


def frame_difference(a: Path, b: Path) -> float:
    """Mean absolute grey-level difference (0..1) of two frames."""
    small = [
        cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (64, 64)).astype(np.float32)
        for p in (a, b)
    ]
    return float(np.abs(small[0] - small[1]).mean() / 255.0)
