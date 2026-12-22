"""Health, status, model transparency and runtime settings."""
from __future__ import annotations

import datetime as dt
import platform
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend import state
from backend.config import get_settings
from backend.database import check_connection, get_db
from backend.models import Detection, Sample, UnknownObservation
from backend.services.seed import class_rows, ensure_organisms
from backend.services.validation import effective_min_image_side

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/health")
def health():
    ok, msg = check_connection()
    return {"status": "ok" if ok else "degraded", "database": msg, "model_mode": state.model_manager.mode,
            "time": dt.datetime.now(dt.timezone.utc).isoformat()}


@router.get("/status")
def status(db: Annotated[Session, Depends(get_db)]):
    s = get_settings()
    ok, msg = check_connection()
    uptime = (dt.datetime.now(dt.timezone.utc) - state.STARTED_AT).total_seconds()
    return {
        "app": {"name": s.app_name, "version": s.app_version, "environment": s.environment,
                "python": platform.python_version(), "os": platform.system(), "uptime_s": int(uptime)},
        "database": {"ok": ok, "message": msg, "engine": "sqlite" if s.is_sqlite else "mysql"},
        "model": state.model_manager.status(),
        "counts": {
            "samples": db.query(func.count(Sample.id)).scalar() or 0,
            "detections": db.query(func.count(Detection.id)).scalar() or 0,
            "unknown_observations": db.query(func.count(UnknownObservation.id)).scalar() or 0,
            "processing": db.query(func.count(Sample.id)).filter(Sample.status.in_(["queued", "processing"])).scalar() or 0,
        },
        "limits": {"max_upload_mb": s.max_upload_mb, "allowed_extensions": sorted(s.allowed_extension_set),
                   "min_image_side": effective_min_image_side(), "max_image_side": s.max_image_side,
                   "max_detections": s.max_detections},
        "classes": [{"name": r["name"], "group": r["group"], "color": r["color"], "known": r["known"],
                     "platform_group": r["platform_group"], "source": r["source"]} for r in class_rows()],
        "settings": state.get_runtime_settings(),
        "time": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


@router.get("/model")
def model():
    return state.model_manager.status()


@router.post("/model/reload")
def reload_model(db: Annotated[Session, Depends(get_db)]):
    state.model_manager.load()
    ensure_organisms(db)          # reference rows for the classes of a newly registered model
    db.commit()
    return state.model_manager.status()


class SettingsPatch(BaseModel):
    confidence_threshold: float | None = Field(None, ge=0.05, le=0.99)
    similarity_threshold: float | None = Field(None, ge=0.5, le=0.999)
    similarity_top_k: int | None = Field(None, ge=1, le=25)
    demo_classifier: str | None = Field(None, pattern="^(morphology|unknown_only)$")
    default_location: str | None = Field(None, max_length=160)
    default_sample_type: str | None = Field(None, max_length=64)
    analyst_name: str | None = Field(None, max_length=128)
    known_similarity: float | None = Field(None, ge=0.5, le=0.99)
    uncertain_similarity: float | None = Field(None, ge=0.3, le=0.98)
    unknown_similarity: float | None = Field(None, ge=0.5, le=0.99)
    density: float | None = Field(None, ge=0.1, le=0.95)
    margin: float | None = Field(None, ge=0.0, le=0.9)
    min_reference: int | None = Field(None, ge=1, le=500)


@router.get("/settings")
def get_settings_endpoint():
    return state.get_runtime_settings()


@router.put("/settings")
def put_settings(patch: SettingsPatch):
    return state.update_runtime_settings(patch.model_dump(exclude_none=True))
