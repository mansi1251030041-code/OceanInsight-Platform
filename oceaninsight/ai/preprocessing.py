"""Image preprocessing for microscope frames.

Every step here is a deterministic classical operation (OpenCV).  Nothing in
this module makes biological claims; it only prepares pixels for detection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class PreprocessResult:
    image: np.ndarray            # BGR, possibly downscaled for inference
    gray: np.ndarray             # grayscale of `image`
    enhanced: np.ndarray         # illumination-normalised, objects bright on dark
    scale: float                 # inference_px = original_px * scale
    polarity: str                # "brightfield" | "darkfield"
    original_shape: tuple[int, int]
    stats: dict = field(default_factory=dict)


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as 8-bit BGR.  Handles 16-bit TIFFs and grayscale files."""
    data = np.fromfile(str(path), dtype=np.uint8)  # robust to unicode paths on Windows
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Image could not be decoded")
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def resize_for_inference(img: np.ndarray, max_side: int = 1600) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img, 1.0
    scale = max_side / float(longest)
    resized = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return resized, scale


def detect_polarity(gray: np.ndarray) -> str:
    """Brightfield images have a bright background; darkfield a dark one."""
    return "brightfield" if float(np.median(gray)) > 110 else "darkfield"


def normalise_illumination(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven illumination (vignetting, gradient) with a large-kernel background estimate."""
    k = max(31, (min(gray.shape) // 8) | 1)
    background = cv2.GaussianBlur(gray, (k, k), 0)
    flat = cv2.addWeighted(gray, 1.0, background, -1.0, 128)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(flat)


def preprocess(img_bgr: np.ndarray, max_side: int = 1600) -> PreprocessResult:
    original_shape = img_bgr.shape[:2]
    small, scale = resize_for_inference(img_bgr, max_side)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    polarity = detect_polarity(gray)
    work = 255 - gray if polarity == "brightfield" else gray  # objects bright on dark
    enhanced = normalise_illumination(work)
    stats = {
        "mean_intensity": float(gray.mean()),
        "std_intensity": float(gray.std()),
        "inference_size": [int(small.shape[1]), int(small.shape[0])],
        "focus_measure": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }
    return PreprocessResult(
        image=small, gray=gray, enhanced=enhanced, scale=scale,
        polarity=polarity, original_shape=original_shape, stats=stats,
    )
