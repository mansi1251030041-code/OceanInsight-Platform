"""Upload validation: extension, size, decodability, dimensions, safe names."""
from __future__ import annotations

import hashlib
import io
import re
import uuid
from dataclasses import dataclass

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from backend.config import get_settings

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class ValidatedUpload:
    data: bytes
    extension: str
    original_name: str
    safe_stem: str
    width: int
    height: int
    sha256: str


def safe_filename(name: str, max_len: int = 80) -> str:
    stem = (name or "upload").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = stem.rsplit(".", 1)[0] if "." in stem else stem
    stem = _SAFE_NAME.sub("_", stem).strip("._") or "upload"
    return stem[:max_len]


def effective_min_image_side() -> int:
    """Smallest accepted image side.

    ``OI_MIN_IMAGE_SIDE`` (64 px by default), except that a registered classifier
    trained on small single-organism images lowers it to the smallest size it was
    trained on.  Flow-cytometer images are often only 20-60 px high; without this
    the model could not be given the images it was trained for.  Without a
    registered classifier nothing changes.
    """
    from backend import state  # late import: validation is imported before the model manager exists in tests

    configured = int(get_settings().min_image_side)
    model_floor = state.model_manager.min_image_side
    return min(configured, model_floor) if model_floor else configured


async def validate_image_upload(upload: UploadFile) -> ValidatedUpload:
    s = get_settings()
    name = upload.filename or "upload"
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in s.allowed_extension_set:
        raise HTTPException(status_code=415, detail={
            "code": "unsupported_type",
            "message": f"File type '.{ext or '?'}' is not supported. Allowed: {', '.join(sorted(s.allowed_extension_set))}.",
        })
    max_bytes = s.max_upload_mb * 1024 * 1024
    data = await upload.read(max_bytes + 1)
    if not data:
        raise HTTPException(status_code=400, detail={"code": "empty_file", "message": "The uploaded file is empty."})
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail={
            "code": "file_too_large", "message": f"File exceeds the {s.max_upload_mb} MB limit."})
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()  # header/structure check
        img = Image.open(io.BytesIO(data))
        img.load()      # full decode catches truncated/corrupted data
        width, height = img.size
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(status_code=400, detail={
            "code": "corrupted_image", "message": f"The file could not be decoded as an image ({type(exc).__name__})."}) from exc
    min_side = effective_min_image_side()
    if min(width, height) < min_side or max(width, height) > s.max_image_side:
        raise HTTPException(status_code=400, detail={
            "code": "bad_dimensions",
            "message": f"Image must be between {min_side}px and {s.max_image_side}px on each side (got {width}x{height})."})
    return ValidatedUpload(
        data=data, extension="jpg" if ext == "jpeg" else ext, original_name=name[:255],
        safe_stem=f"{safe_filename(name)}_{uuid.uuid4().hex[:10]}", width=width, height=height,
        sha256=hashlib.sha256(data).hexdigest(),
    )
