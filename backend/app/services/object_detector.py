import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class DetectedObject:
    class_name: str
    confidence: float
    bounding_box: dict[str, float]  # normalised x1,y1,x2,y2


class ObjectDetector(Protocol):
    def detect(self, image: Path) -> list[DetectedObject]: ...


class YoloDetector:
    def __init__(self, model_path: str, confidence: float, image_size: int = 1280) -> None:
        self.image_size = image_size
        self.model_path = model_path
        self.confidence = confidence
        self._model: Any = None
        self._lock = threading.Lock()  # Ultralytics models are not thread-safe

    def _load(self) -> Any:
        """Call with the lock held."""
        if self._model is None:
            from ultralytics import YOLO

            # An exported OpenVINO folder works here too; it needs the task spelled out.
            self._model = YOLO(self.model_path, task="detect")
        return self._model

    def warmup(self) -> None:
        """Load the model and run one blank frame, so the first upload doesn't pay for it."""
        import numpy as np

        with self._lock:
            self._load().predict(
                np.zeros((640, 640, 3), np.uint8), imgsz=self.image_size, verbose=False
            )

    def detect(self, image: Path) -> list[DetectedObject]:
        with self._lock:
            result = self._load().predict(
                str(image), conf=self.confidence, imgsz=self.image_size, verbose=False
            )[0]
        return [
            DetectedObject(
                class_name=result.names[int(box.cls)],
                confidence=round(float(box.conf), 4),
                bounding_box=dict(zip(("x1", "y1", "x2", "y2"), map(float, box.xyxyn[0].tolist()), strict=True)),
            )
            for box in result.boxes
        ]
