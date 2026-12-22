"""File-system layout for uploads, crops, analysed images and reports."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from backend.config import get_settings

SUBDIRS = ("originals", "analyzed", "crops")


def ensure_dirs() -> None:
    s = get_settings()
    for sub in SUBDIRS:
        (s.upload_path / sub).mkdir(parents=True, exist_ok=True)
    s.report_path.mkdir(parents=True, exist_ok=True)
    s.data_path.mkdir(parents=True, exist_ok=True)
    s.models_path.mkdir(parents=True, exist_ok=True)


def to_relative(p: Path) -> str:
    root = get_settings().root
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def to_absolute(rel: str) -> Path:
    return get_settings().path(rel)


def url_for(rel_path: str | None) -> str | None:
    """Map a stored path to the URL the API serves it under.

    Stored paths are project-relative when the storage directory lives inside
    the project (the default) and absolute otherwise, so the mapping is done by
    resolving against the configured upload directory rather than by matching
    string prefixes.
    """
    if not rel_path:
        return None
    s = get_settings()
    absolute = to_absolute(rel_path.replace("\\", "/"))
    try:
        inside = absolute.resolve().relative_to(s.upload_path.resolve())
    except (ValueError, OSError):
        rel = rel_path.replace("\\", "/")
        return rel if rel.startswith("/") else "/" + rel
    return "/uploads/" + inside.as_posix()


def save_bytes(rel_dir: str, filename: str, data: bytes) -> str:
    s = get_settings()
    path = s.upload_path / rel_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return to_relative(path)


def save_image(rel_dir: str, filename: str, image: np.ndarray) -> str:
    s = get_settings()
    path = s.upload_path / rel_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, image, [cv2.IMWRITE_JPEG_QUALITY, 90] if ext in (".jpg", ".jpeg") else [])
    if not ok:
        raise RuntimeError("Could not encode image")
    buf.tofile(str(path))  # unicode-path safe on Windows
    return to_relative(path)
