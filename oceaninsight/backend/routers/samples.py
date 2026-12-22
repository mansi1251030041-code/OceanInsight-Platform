"""Sample history / database endpoints."""
from __future__ import annotations

import datetime as dt
import shutil
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models import Detection, Review, Sample, UnknownObservation
from backend.services import storage
from backend.services.serializers import (
    comparison,
    detection_dict,
    sample_detail,
    sample_summary,
    unknown_observation_dict,
)

router = APIRouter(prefix="/api", tags=["samples"])


def _parse_date(v: str | None, end: bool = False) -> dt.datetime | None:
    if not v:
        return None
    try:
        d = dt.datetime.fromisoformat(v)
    except ValueError as exc:
        raise HTTPException(422, detail={"code": "invalid_date", "message": "Dates must be ISO 8601 (YYYY-MM-DD)."}) from exc
    if end and len(v) == 10:
        d = d + dt.timedelta(days=1) - dt.timedelta(microseconds=1)
    return d


@router.get("/samples")
def list_samples(
    db: Annotated[Session, Depends(get_db)],
    q: str | None = Query(None, description="Sample ID / location substring"),
    organism: str | None = Query(None, description="Only samples containing this label"),
    known: str | None = Query(None, pattern="^(known|unknown|all)$"),
    location: str | None = None,
    status: str | None = Query(None, pattern="^(queued|processing|completed|failed)$"),
    date_from: str | None = None,
    date_to: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=200),
    sort: str = Query("newest", pattern="^(newest|oldest|most_unknown|most_total)$"),
):
    query = db.query(Sample)
    if q:
        like = f"%{q.strip()}%"
        query = query.filter(or_(Sample.sample_id.ilike(like), Sample.location_name.ilike(like), Sample.notes.ilike(like)))
    if location:
        query = query.filter(Sample.location_name == location)
    if status:
        query = query.filter(Sample.status == status)
    if organism:
        query = query.filter(Sample.detections.any(Detection.label == organism))
    if known == "unknown":
        query = query.filter(Sample.unknown_count > 0)
    elif known == "known":
        query = query.filter(Sample.identified_count > 0)
    d_from, d_to = _parse_date(date_from), _parse_date(date_to, end=True)
    if d_from:
        query = query.filter(Sample.created_at >= d_from)
    if d_to:
        query = query.filter(Sample.created_at <= d_to)
    total = query.count()
    order = {"newest": Sample.created_at.desc(), "oldest": Sample.created_at.asc(),
             "most_unknown": Sample.unknown_count.desc(), "most_total": Sample.total_count.desc()}[sort]
    rows = query.order_by(order).offset((page - 1) * page_size).limit(page_size).all()
    return {"items": [sample_summary(s) for s in rows], "total": total, "page": page, "page_size": page_size,
            "pages": max(1, (total + page_size - 1) // page_size)}


@router.get("/samples/{sample_id}")
def get_sample(sample_id: str, db: Annotated[Session, Depends(get_db)]):
    s = db.query(Sample).filter(Sample.sample_id == sample_id).first()
    if not s:
        raise HTTPException(404, detail={"code": "not_found", "message": "Sample not found."})
    data = sample_detail(db, s)
    data["comparison"] = comparison(db, s) if s.status == "completed" else None
    return data


@router.delete("/samples/{sample_id}")
def delete_sample(sample_id: str, db: Annotated[Session, Depends(get_db)]):
    s = db.query(Sample).filter(Sample.sample_id == sample_id).first()
    if not s:
        raise HTTPException(404, detail={"code": "not_found", "message": "Sample not found."})
    if s.status in ("queued", "processing"):
        raise HTTPException(409, detail={"code": "busy", "message": "Sample is still being processed."})
    # The reviews table is the append-only audit trail of human decisions and the
    # verified detections are the reference library. Deleting the sample would
    # cascade through both, so a sample that carries human verification is kept.
    n_reviews = db.query(Review).filter(Review.sample_pk == s.id).count()
    if n_reviews:
        raise HTTPException(409, detail={
            "code": "has_verification_history",
            "message": f"Sample {s.sample_id} carries {n_reviews} human review record(s). Deleting it would erase "
                       "verification history and reference material, so it is kept."})
    paths = [i.file_path for i in s.images] + [r.file_path for r in s.reports]
    crop_dir = get_settings().upload_path / "crops" / s.sample_id
    db.delete(s)
    db.commit()
    from backend.services import discovery_service
    discovery_service.invalidate()
    for p in paths:
        try:
            storage.to_absolute(p).unlink(missing_ok=True)
        except OSError:
            pass
    shutil.rmtree(crop_dir, ignore_errors=True)
    return {"deleted": sample_id}


@router.get("/samples/{sample_id}/detections")
def sample_detections(sample_id: str, db: Annotated[Session, Depends(get_db)],
                      min_confidence: float = Query(0.0, ge=0.0, le=1.0)):
    s = db.query(Sample).filter(Sample.sample_id == sample_id).first()
    if not s:
        raise HTTPException(404, detail={"code": "not_found", "message": "Sample not found."})
    dets = [detection_dict(d) for d in sorted(s.detections, key=lambda d: d.index_in_sample) if d.confidence >= min_confidence]
    return {"sample_id": s.sample_id, "detections": dets, "count": len(dets)}


@router.get("/gallery")
def gallery(db: Annotated[Session, Depends(get_db)], limit: int = Query(40, ge=1, le=400),
            unknown_only: bool = False, label: str | None = None, sample_id: str | None = None):
    q = db.query(Detection).join(Sample, Sample.id == Detection.sample_pk).filter(Sample.status == "completed")
    if unknown_only:
        q = q.filter(Detection.is_unknown.is_(True))
    if label:
        q = q.filter(Detection.label == label)
    if sample_id:
        q = q.filter(Sample.sample_id == sample_id)
    rows = q.order_by(Detection.created_at.desc(), Detection.confidence.desc()).limit(limit).all()
    return {"items": [{**detection_dict(d), "sample_id": d.sample.sample_id, "created_at": d.created_at.isoformat()}
                      for d in rows]}


@router.get("/unknowns")
def list_unknowns(db: Annotated[Session, Depends(get_db)], limit: int = Query(50, ge=1, le=500),
                  recurring_only: bool = False):
    q = db.query(UnknownObservation)
    if recurring_only:
        q = q.filter(UnknownObservation.match_count >= 1)
    rows = q.order_by(UnknownObservation.observed_at.desc()).limit(limit).all()
    return {"items": [unknown_observation_dict(o, include_matches=False) | {"matches": []} for o in rows]}


@router.get("/unknowns/{observation_id}")
def get_unknown(observation_id: int, db: Annotated[Session, Depends(get_db)]):
    o = db.get(UnknownObservation, observation_id)
    if not o:
        raise HTTPException(404, detail={"code": "not_found", "message": "Observation not found."})
    return unknown_observation_dict(o)


@router.get("/locations")
def locations(db: Annotated[Session, Depends(get_db)]):
    rows = db.query(Sample.location_name).filter(Sample.location_name.isnot(None)).distinct().all()
    return {"items": sorted(r[0] for r in rows)}
