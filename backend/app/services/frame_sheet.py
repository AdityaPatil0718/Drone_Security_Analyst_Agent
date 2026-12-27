"""Stitch several video frames into one labelled grid image for the vision model."""

import math
from pathlib import Path

import cv2
import numpy as np

Crop = tuple[float, float, float, float]  # x1, y1, x2, y2 as fractions of the frame
FULL_FRAME: Crop = (0.0, 0.0, 1.0, 1.0)


def make_sheet(
    frames: list[tuple[str, Path]], tile_width: int,
    columns: int = 4, slots: int = 8, crop: Crop = FULL_FRAME,
) -> bytes:
    """JPEG grid of (label, image) pairs, read left to right and then top to bottom.

    Unused places are black, so every grid of one video has the same size."""
    x1, y1, x2, y2 = crop
    tiles: list[np.ndarray] = []
    height = 0
    for label, path in frames:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read frame {path}")
        h, w = image.shape[:2]
        image = image[round(y1 * h) : round(y2 * h), round(x1 * w) : round(x2 * w)]
        height = height or round(image.shape[0] * tile_width / image.shape[1])
        tile = cv2.resize(image, (tile_width, height))
        cv2.putText(tile, label, (5, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2)
        tiles.append(tile)
    places = columns * math.ceil(max(slots, len(tiles)) / columns)
    tiles += [np.zeros_like(tiles[0])] * (places - len(tiles))
    grid = np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, places, columns)])
    ok, data = cv2.imencode(".jpg", grid)
    if not ok:
        raise RuntimeError("Could not encode the frame grid")
    return data.tobytes()
