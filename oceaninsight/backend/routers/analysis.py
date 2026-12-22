"""Upload → analysis endpoints and per-sample progress."""
from __future__ import annotations

import re
import json
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.config import get_settings

from backend.database import get_db
from backend.models import Sample
from backend.services import analysis_service
from backend.services.analysis_service import stage_log_of
from backend.services.serializers import sample_detail, sample_summary
from backend.services.validation import validate_image_upload

router = APIRouter(prefix="/api/analysis", tags=["analysis"])

_BATCH_RE = re.compile(r"^[A-Za-z0-9_-]{4,32}$")
_FRAME_MODES = ("auto", "single", "field")


def _clean_frame_mode(v: str | None) -> str:
    v = (v or "").strip().lower() or "auto"
    if v not in _FRAME_MODES:
        raise HTTPException(status_code=422, detail={
            "code": "invalid_frame_mode",
            "message": "frame_mode must be 'auto', 'single' (the image shows one organism) or 'field' (several organisms)."})
    return v


def _clean_batch_id(v: str | None) -> str | None:
    v = (v or "").strip()
    if not v:
        return None
    if not _BATCH_RE.match(v):
        raise HTTPException(status_code=422, detail={"code": "invalid_batch_id",
                                                     "message": "batch_id must be 4-32 letters, digits, '-' or '_'."})
    return v


def _num(v: str | None, lo: float | None = None, hi: float | None = None, name: str = "value") -> float | None:
    if v is None or str(v).strip() == "":
        return None
    try:
        f = float(v)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_number", "message": f"{name} must be a number."}) from exc
    if lo is not None and f < lo or hi is not None and f > hi:
        raise HTTPException(status_code=422, detail={"code": "out_of_range", "message": f"{name} must be between {lo} and {hi}."})
    return f


@router.post("/upload", status_code=202)
async def upload_and_analyse(
    background: BackgroundTasks,
    db: Annotated[Session, Depends(get_db)],
    file: UploadFile = File(...),
    location: str | None = Form(None),
    latitude: str | None = Form(None),
    longitude: str | None = Form(None),
    sample_type: str | None = Form(None),
    image_source: str | None = Form(None),
    collected_at: str | None = Form(None),
    analyst: str | None = Form(None),
    notes: str | None = Form(None),
    threshold: str | None = Form(None),
    temperature_c: str | None = Form(None),
    ph: str | None = Form(None),
    salinity_ppt: str | None = Form(None),
    dissolved_oxygen_mgl: str | None = Form(None),
    turbidity_ntu: str | None = Form(None),
    depth_m: str | None = Form(None),
    batch_id: str | None = Form(None),
    frame_mode: str | None = Form(None),
):
    """Validate the image, create the sample and start the analysis in the background.

    Poll ``GET /api/analysis/{sample_id}/progress`` until ``status`` is ``completed``.

    ``frame_mode`` is used when a trained classifier is registered: ``single`` reads
    the whole image as one organism, ``field`` locates organisms first, ``auto``
    (default) decides from the image size.
    """
    upload = await validate_image_upload(file)
    meta = {
        "batch_id": _clean_batch_id(batch_id),
        "frame_mode": _clean_frame_mode(frame_mode),
        "location": (location or "").strip()[:160] or None,
        "latitude": _num(latitude, -90, 90, "latitude"), "longitude": _num(longitude, -180, 180, "longitude"),
        "sample_type": (sample_type or "").strip()[:64] or None,
        "image_source": (image_source or "").strip()[:64] or None,
        "collected_at": collected_at, "analyst": (analyst or "").strip()[:128] or None,
        "notes": (notes or "").strip()[:2000] or None,
        "threshold": _num(threshold, 0.05, 0.99, "threshold"),
        "temperature_c": _num(temperature_c, -5, 60, "temperature_c"), "ph": _num(ph, 0, 14, "ph"),
        "salinity_ppt": _num(salinity_ppt, 0, 300, "salinity_ppt"),
        "dissolved_oxygen_mgl": _num(dissolved_oxygen_mgl, 0, 50, "dissolved_oxygen_mgl"),
        "turbidity_ntu": _num(turbidity_ntu, 0, 10000, "turbidity_ntu"), "depth_m": _num(depth_m, 0, 12000, "depth_m"),
    }
    sample = analysis_service.create_sample(db, upload, meta)
    if get_settings().environment == "production-vercel-demo":
        # Complete work during this invocation. A serverless instance may stop
        # after sending its response, so don't depend on background processing.
        sample_pk = sample.id
        db.rollback()  # release any read transaction before the worker writes
        await run_in_threadpool(analysis_service.run_analysis, sample_pk)
        db.refresh(sample)
    else:
        background.add_task(analysis_service.run_analysis, sample.id)
    payload = {"sample_id": sample.sample_id, "status": sample.status, "stages": stage_log_of(sample),
               "progress_url": f"/api/analysis/{sample.sample_id}/progress",
               "result_url": f"/api/samples/{sample.sample_id}"}
    if sample.status == "completed":
        payload["result"] = sample_detail(db, sample)
    elif sample.status == "failed":
        payload["error_message"] = sample.error_message
    return payload


@router.get("/{sample_id}/progress")
def progress(sample_id: str, db: Annotated[Session, Depends(get_db)]):
    s = db.query(Sample).filter(Sample.sample_id == sample_id).first()
    if not s:
        raise HTTPException(404, detail={"code": "not_found", "message": "Sample not found."})
    payload = {"sample_id": s.sample_id, "status": s.status, "current_stage": s.processing_stage,
               "stages": stage_log_of(s), "error_message": s.error_message, "processing_time_ms": s.processing_time_ms}
    if s.status == "completed":
        payload["result"] = sample_detail(db, s)
    else:
        payload["summary"] = sample_summary(s)
    return payload


@router.get("/batch/{batch_id}")
def batch_status(batch_id: str, db: Annotated[Session, Depends(get_db)]):
    """Aggregate status of every sample uploaded with the same batch_id."""
    rows = db.query(Sample).filter(Sample.batch_id == batch_id).order_by(Sample.created_at.asc()).all()
    if not rows:
        raise HTTPException(404, detail={"code": "not_found", "message": "No samples with this batch_id."})
    from backend.services import serializers
    completed = [s for s in rows if s.status == "completed"]
    boundary: dict[str, int] = {}
    for s_ in completed:
        for k, v in (json.loads(s_.boundary_summary_json) if s_.boundary_summary_json else {}).items():
            boundary[k] = boundary.get(k, 0) + int(v)
    return {
        "batch_id": batch_id,
        "images": len(rows),
        "processed": len(completed),
        "processing": sum(1 for s in rows if s.status in ("queued", "processing")),
        "failed": sum(1 for s in rows if s.status == "failed"),
        "total_organisms": sum(s.total_count for s in completed),
        "identified": sum(s.identified_count for s in completed),
        "unknown": sum(s.unknown_count for s in completed),
        "requires_review": sum(s.flagged_count for s in completed),
        "boundary": boundary,
        "mean_confidence": (round(sum((s.mean_confidence or 0) * s.total_count for s in completed)
                                  / max(1, sum(s.total_count for s in completed)), 4) if completed else None),
        "samples": [serializers.sample_summary(s) | {"error_message": s.error_message} for s in rows],
        "done": all(s.status in ("completed", "failed") for s in rows),
    }
