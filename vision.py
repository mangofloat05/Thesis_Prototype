from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class ROI:
    x: int
    y: int
    w: int
    h: int


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode an image from raw bytes into a BGR numpy array."""
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image bytes.")
    return image


def normalize_roi(image: np.ndarray, roi: ROI | Iterable[int] | None) -> ROI | None:
    if roi is None:
        return None

    if not isinstance(roi, ROI):
        roi = ROI(*roi)

    height, width = image.shape[:2]
    x = max(0, min(roi.x, width - 1))
    y = max(0, min(roi.y, height - 1))
    w = max(1, min(roi.w, width - x))
    h = max(1, min(roi.h, height - y))
    return ROI(x, y, w, h)


def compute_mean_gray(image: np.ndarray, roi: ROI | Iterable[int] | None = None) -> float:
    """Compute mean gray value for the whole image or a ROI."""
    roi = normalize_roi(image, roi)
    if roi is not None:
        image = image[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def select_roi_interactive(image: np.ndarray, window_name: str = "Select ROI") -> ROI:
    """OpenCV UI helper to select a ROI. Returns ROI in pixel coords."""
    x, y, w, h = cv2.selectROI(window_name, image, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(window_name)
    return ROI(int(x), int(y), int(w), int(h))
