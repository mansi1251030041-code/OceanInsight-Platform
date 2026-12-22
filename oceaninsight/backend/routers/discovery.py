"""Discovery map, human verification (Research Lab) and the "what changed" summary."""
from __future__ import annotations

import csv
import datetime as dt
import logging
import io
import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ai.classifier import KNOWN_CLASSES
from backend.services import analysis_service
from backend import state
from backend.database import get_db
from backend.models import Detection, Review, Sample, VerificationState
from backend.services import discovery_service
from backend.services.serializers import detection_dict, sample_summary
from backend.services.storage import url_for

log = logging.getLogger("oceaninsight.review")
router = APIRouter(prefix="/api", tags=["discovery"])


# ----------------------------------------------------------------- discovery
@router.get("/discovery/map")
def discovery_map(db: Annotated[Session, Depends(get_db)], feature_version: str | None = None):
    fv = feature_version or state.model_manager.embedder.version
    return discovery_service.build_map(db, fv)


@router.get("/discovery/clusters")
def discovery_clusters(db: Annotated[Session, Depends(get_db)], feature_version: str | None = None):
    fv = feature_version or state.model_manager.embedder.version
    payload = discovery_service.build_map(db, fv)
    return {"available": payload.get("available", False), "clusters": payload.get("clusters", []),
            "message": payload.get("message"), "feature_version": fv}


@router.get("/discovery/observation/{detection_id}")
def discovery_observation(detection_id: int, db: Annotated[Session, Depends(get_db)]):
    det = db.get(Detection, detection_id)
    if not det:
        raise HTTPException(404, detail={"code": "not_found", "message": "Observation not found."})
    extra = discovery_service.observation_detail(db, detection_id) or {}
    s = det.sample
    return {
        **detection_dict(det),
        "sample": sample_summary(s),
        "trace": trace_for(det),
        "neighbours": extra.get("neighbours", []),
        "cluster": extra.get("cluster"),
        "reviews": [review_dict(r) for r in sorted(det.reviews, key=lambda r: r.created_at)],
    }


def trace_for(det: Detection) -> dict:
    """Provenance a researcher can audit for one detection."""
    s = det.sample
    original = next((i for i in s.images if i.kind == "original"), None)
    return {
        "detection_id": det.id, "sample_id": s.sample_id,
        "analysis_run": f"{s.sample_id}@{s.created_at.isoformat(timespec='seconds')}",
        "analysed_at": s.created_at.isoformat(), "collected_at": s.collected_at.isoformat() if s.collected_at else None,
        "location": s.location_name, "instrument": s.image_source,
        "source_image": url_for(original.file_path) if original else None,
        "source_filename": original.original_filename if original else None,
        "source_sha256": original.checksum_sha256 if original else None,
        "model_mode": s.model_mode, "model_name": s.model_name, "model_version": s.model_version,
        "dataset_version": s.dataset_version, "classification_source": det.classification_source,
        "embedding_model": det.feature_version, "embedding_dim": det.embedding_dim,
        "confidence_threshold": s.confidence_threshold, "similarity_threshold": s.similarity_threshold,
        "verification_state": det.verification_state, "verified_label": det.verified_label,
        "verified_by": det.verified_by,
    }


# ------------------------------------------------------------------- reviews
def review_dict(r: Review) -> dict:
    return {"id": r.id, "detection_id": r.detection_id, "action": r.action, "label": r.label,
            "resulting_state": r.resulting_state, "reviewer_role": r.reviewer_role,
            "previous_label": r.previous_label, "previous_confidence": r.previous_confidence,
            "previous_status": r.previous_status, "previous_state": r.previous_state,
            "model_version": r.model_version, "feature_version": r.feature_version,
            "reviewer": r.reviewer, "note": r.note, "created_at": r.created_at.isoformat()}


@router.get("/reviews/queue")
def review_queue(db: Annotated[Session, Depends(get_db)], limit: int = Query(40, ge=1, le=200),
                 status: str | None = Query(None, pattern="^[A-Z_]{4,24}$"),
                 priority: str | None = Query(None, pattern="^(high|novelty|low_confidence|potential_ood|recurring|low_quality|unresolved)$"),
                 sample_id: str | None = None):
    q = (db.query(Detection).join(Sample, Sample.id == Detection.sample_pk)
         .filter(Sample.status == "completed", Sample.duplicate_of.is_(None),
                 Detection.verification_state.notin_(VerificationState.SETTLED))
         .filter((Detection.requires_review.is_(True)) | (Detection.is_unknown.is_(True))
                 | (Detection.boundary_status.in_(NEEDS_REVIEW_STATUSES))))
    if status:
        q = q.filter(Detection.boundary_status == status)
    if sample_id:
        q = q.filter(Sample.sample_id == sample_id)
    if priority:
        q = q.filter(Detection.boundary_status.in_(PRIORITY_FILTERS[priority]))
    total = q.count()
    # acquisition ordering: the observations the model had least evidence for come first
    # "NULLS LAST" is not MySQL syntax; ordering by IS NULL first is portable
    # (false sorts before true on SQLite, MySQL and MariaDB alike)
    rows = q.order_by(Detection.novelty_score.is_(None), Detection.novelty_score.desc(),
                      Detection.confidence.asc()).limit(limit).all()
    items = []
    for d in rows:
        item = detection_dict(d)
        item["sample_id"] = d.sample.sample_id
        item["sample_location"] = d.sample.location_name
        item["observed_at"] = (d.sample.collected_at or d.sample.created_at).isoformat()
        item["model_version"] = d.sample.model_version
        item["priority"] = priority_of(d)
        items.append(item)
    verified = db.query(Detection).filter(Detection.verification_state.in_(VerificationState.REFERENCE_STATES)).count()
    rejected = db.query(Detection).filter(Detection.verification_state == VerificationState.REJECTED).count()
    return {"items": items, "total": total, "verified_total": verified, "rejected_total": rejected,
            "reviewed_total": verified + rejected,
            "priorities": {k: db.query(Detection).filter(
                Detection.verification_state.notin_(VerificationState.SETTLED),
                Detection.boundary_status.in_(v)).count() for k, v in PRIORITY_FILTERS.items()}}


NEEDS_REVIEW_STATUSES = ["UNCERTAIN", "VISUAL_NOVELTY", "RECURRING_NOVELTY", "POTENTIAL_OOD",
                         "KNOWN_LOW_CONFIDENCE", "INSUFFICIENT_QUALITY", "UNRESOLVED"]
PRIORITY_FILTERS = {
    "high": ["POTENTIAL_OOD", "RECURRING_NOVELTY"],
    "potential_ood": ["POTENTIAL_OOD"],
    "recurring": ["RECURRING_NOVELTY"],
    "novelty": ["VISUAL_NOVELTY"],
    "low_confidence": ["KNOWN_LOW_CONFIDENCE", "UNCERTAIN"],
    "low_quality": ["INSUFFICIENT_QUALITY"],
    # nothing can be measured until a verified reference library exists: these
    # are the observations whose review actually builds it, so they matter most
    # on a fresh installation
    "unresolved": ["UNRESOLVED"],
}


def priority_of(d: Detection) -> str:
    for name, statuses in PRIORITY_FILTERS.items():
        if name != "high" and d.boundary_status in statuses:
            return name
    return "unresolved" if d.boundary_status == "UNRESOLVED" else "low_confidence"


class ReviewIn(BaseModel):
    detection_id: int
    action: str = Field(pattern="^(confirm|reject|relabel|uncertain|escalate|skip)$")
    label: str | None = Field(None, max_length=64)
    reviewer: str = Field(..., min_length=1, max_length=128)
    reviewer_role: str = Field("reviewer", pattern="^(reviewer|expert)$")
    note: str | None = Field(None, max_length=2000)


def _apply_action(det: Detection, body: ReviewIn) -> tuple[str, str | None]:
    """The verification state machine. Returns (new_state, label).

    ``confirm``/``relabel`` by a reviewer reach HUMAN_VERIFIED; by an expert,
    EXPERT_VERIFIED. Both are reference-eligible. ``reject`` marks the detection
    as not a usable organism observation (artifact, debris, mis-detection) and
    removes it from both the reference library and the observation pool.
    ``uncertain`` and ``escalate`` keep it out of the reference library.
    """
    role_state = (VerificationState.EXPERT_VERIFIED if body.reviewer_role == "expert"
                  else VerificationState.HUMAN_VERIFIED)
    if body.action in ("confirm", "relabel"):
        label = (body.label or det.label).strip()
        if not label or label == "Unknown":
            raise HTTPException(422, detail={"code": "invalid_label",
                                             "message": "A class label is required; use 'uncertain' to leave it unidentified."})
        known = set(KNOWN_CLASSES) | set(state.model_manager.classes)
        if label not in known:
            raise HTTPException(422, detail={"code": "invalid_label",
                                             "message": f"Unknown class '{label}'. Known classes: {sorted(known)}."})
        return role_state, label
    if body.action == "reject":
        return VerificationState.REJECTED, None
    if body.action == "uncertain":
        return VerificationState.REVIEW_PENDING, None
    if body.action == "escalate":
        if body.reviewer_role == "expert":
            raise HTTPException(422, detail={"code": "already_expert",
                                             "message": "An expert review cannot be escalated further."})
        return VerificationState.REVIEW_PENDING, None
    return det.verification_state, det.verified_label  # skip: unchanged


@router.post("/reviews", status_code=201)
def submit_review(body: ReviewIn, db: Annotated[Session, Depends(get_db)]):
    det = db.get(Detection, body.detection_id)
    if not det:
        raise HTTPException(404, detail={"code": "not_found", "message": "Detection not found."})
    previous_state = det.verification_state
    new_state, label = _apply_action(det, body)
    if body.action != "skip":
        det.verification_state = new_state
        det.verified_label = label
        if new_state in VerificationState.REFERENCE_STATES:
            det.verified_by, det.verified_at = body.reviewer.strip(), dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        else:
            det.verified_by = det.verified_at = None
    review = Review(detection_id=det.id, sample_pk=det.sample_pk, action=body.action, label=label,
                    resulting_state=det.verification_state, reviewer_role=body.reviewer_role,
                    previous_label=det.label, previous_confidence=det.confidence,
                    previous_status=det.boundary_status, previous_state=previous_state,
                    model_version=det.sample.model_version, feature_version=det.feature_version,
                    reviewer=body.reviewer.strip(), note=(body.note or "").strip() or None)
    db.add(review)
    db.commit()
    discovery_service.invalidate()  # the reference library changed
    log.info("review action=%s detection=%s %s->%s by %s (%s)", body.action, det.id,
             previous_state, det.verification_state, body.reviewer.strip(), body.reviewer_role)
    return {"review": review_dict(review), "detection": detection_dict(det),
            "reference_library_size": analysis_service.reference_library_size(db, det.feature_version or "")}


@router.get("/reviews")
def list_reviews(db: Annotated[Session, Depends(get_db)], limit: int = Query(100, ge=1, le=500)):
    rows = db.query(Review).order_by(Review.created_at.desc()).limit(limit).all()
    out = []
    for r in rows:
        d = review_dict(r)
        d["sample_id"] = r.detection.sample.sample_id if r.detection and r.detection.sample else None
        d["crop_url"] = url_for(r.detection.crop_path) if r.detection else None
        out.append(d)
    counts = {}
    for action, n in db.query(Review.action, __import__("sqlalchemy").func.count(Review.id)).group_by(Review.action).all():
        counts[action] = int(n)
    return {"items": out, "counts": counts}


@router.get("/reviews/export")
def export_verified(db: Annotated[Session, Depends(get_db)], fmt: str = Query("json", pattern="^(json|csv)$")):
    """The VERIFIED DATASET: every human-verified detection with its crop and
    provenance, ready to become future training data. Nothing is retrained
    automatically — see docs/ACTIVE_LEARNING.md."""
    rows = (db.query(Detection)
            .filter(Detection.verification_state.in_(
                list(VerificationState.REFERENCE_STATES) + [VerificationState.REJECTED]))
            .order_by(Detection.id.asc()).all())
    records = []
    for d in rows:
        s = d.sample
        latest = max(d.reviews, key=lambda r: r.created_at) if d.reviews else None
        records.append({
            "detection_id": d.id, "sample_id": s.sample_id, "crop_path": d.crop_path,
            "verified_label": d.verified_label, "verification_state": d.verification_state,
            "reference_eligible": d.verification_state in VerificationState.REFERENCE_STATES,
            "ai_label": d.label, "ai_confidence": d.confidence,
            "boundary_status": d.boundary_status, "reviewer": latest.reviewer if latest else None,
            "reviewed_at": latest.created_at.isoformat() if latest else None,
            "model_version": s.model_version, "feature_version": d.feature_version,
            "location": s.location_name, "observed_at": (s.collected_at or s.created_at).isoformat(),
            "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2,
        })
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M")
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(records[0].keys()) if records else ["detection_id"])
        w.writeheader()
        w.writerows(records)
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="verified_dataset_{stamp}.csv"'})
    body = json.dumps({"exported_at": dt.datetime.now(dt.timezone.utc).isoformat(), "count": len(records),
                       "records": records}, indent=2)
    return StreamingResponse(iter([body]), media_type="application/json",
                             headers={"Content-Disposition": f'attachment; filename="verified_dataset_{stamp}.json"'})


# --------------------------------------------------------------- what changed
@router.get("/analytics/what-changed")
def what_changed(db: Annotated[Session, Depends(get_db)], sample_id: str | None = None):
    """Evidence-backed statements about how the latest (or given) sample differs
    from the previous one at the same location (or the previous one overall)."""
    from backend.services.serializers import comparison, previous_sample

    q = db.query(Sample).filter(Sample.status == "completed")
    s = q.filter(Sample.sample_id == sample_id).first() if sample_id else q.order_by(Sample.created_at.desc()).first()
    if not s:
        return {"available": False, "items": [], "message": "No completed samples yet."}
    prev = previous_sample(db, s)
    if not prev:
        return {"available": False, "sample_id": s.sample_id, "items": [],
                "message": "A second sample is needed before changes can be reported."}
    cmp_ = comparison(db, s) or {"rows": []}
    items: list[dict] = []
    base_ev = {"samples": [prev.sample_id, s.sample_id], "when": [prev.created_at.isoformat(), s.created_at.isoformat()],
               "where": [prev.location_name, s.location_name], "model": [prev.model_version, s.model_version]}

    for r in cmp_["rows"]:
        if r["change"] == 0:
            continue
        kind = "new_observation" if r["new_observation"] else ("count_up" if r["change"] > 0 else "count_down")
        arrow = "+" if r["new_observation"] else ("↑" if r["change"] > 0 else "↓")
        pct = f" ({r['change_pct']:+.0f}%)" if r["change_pct"] is not None else ""
        items.append({"kind": kind, "arrow": arrow, "organism": r["organism"], "color": r["color"],
                      "text": (f"{r['organism']} observed for the first time at this location ({r['current']})"
                               if r["new_observation"] else
                               f"{r['organism']} observations {r['previous']} → {r['current']}{pct}"),
                      "evidence": {**base_ev, "values": [r["previous"], r["current"]],
                                   "detection_ids": [d.id for d in s.detections if d.label == r["organism"]][:50]}})

    recurring = [o for o in s.unknown_observations if o.match_count >= 1]
    if recurring:
        items.append({"kind": "recurring_unknown", "arrow": "↻",
                      "text": f"{len(recurring)} unknown observation(s) show high visual similarity with earlier unknowns",
                      "evidence": {**base_ev, "observation_ids": [o.id for o in recurring],
                                   "detection_ids": [o.detection_id for o in recurring],
                                   "best_similarity": max((o.best_similarity or 0) for o in recurring)}})

    clusters = discovery_service.sample_clusters(db, s)
    new_clusters = [c for c in clusters if c["kind"] == "novelty"]
    for c in new_clusters:
        mine = set(c["member_ids"]) & {d.id for d in s.detections}
        older = c["size"] - len(mine)
        items.append({"kind": "novelty_cluster", "arrow": "◆", "cluster": c["code"],
                      "text": (f"Novelty cluster {c['code']}: {len(mine)} observation(s) in this sample join "
                               f"{older} earlier one(s) — recurring visual pattern" if older else
                               f"Novelty cluster {c['code']} first appears in this sample ({len(mine)} observations)"),
                      "evidence": {**base_ev, "detection_ids": sorted(mine)[:50], "cluster": c}})

    ds = json.loads(s.domain_shift_json) if s.domain_shift_json else None
    if ds and ds.get("band") in ("MEDIUM", "HIGH"):
        items.append({"kind": "domain_shift", "arrow": "⚠", "band": ds["band"],
                      "text": f"{ds['band'].capitalize()} domain-shift indicator against the {ds['reference']} reference "
                              f"({ds['largest_deviation']['statistic'].replace('_', ' ')} z = {ds['largest_deviation']['z']:+.1f})",
                      "evidence": {**base_ev, "domain_shift": ds}})

    if s.mean_confidence is not None and prev.mean_confidence is not None:
        delta = s.mean_confidence - prev.mean_confidence
        if abs(delta) >= 0.05:
            items.append({"kind": "confidence_change", "arrow": "↑" if delta > 0 else "↓",
                          "text": f"Mean confidence {prev.mean_confidence * 100:.0f}% → {s.mean_confidence * 100:.0f}%",
                          "evidence": {**base_ev, "values": [prev.mean_confidence, s.mean_confidence]}})

    q_now = json.loads(s.image_quality_json) if s.image_quality_json else None
    q_prev = json.loads(prev.image_quality_json) if prev.image_quality_json else None
    if q_now and q_prev and q_now["grade"] != q_prev["grade"]:
        items.append({"kind": "quality_change", "arrow": "◐",
                      "text": f"Image quality {q_prev['grade']} → {q_now['grade']}",
                      "evidence": {**base_ev, "quality": [q_prev, q_now]}})

    return {"available": True, "sample_id": s.sample_id, "previous_sample_id": prev.sample_id,
            "same_location": prev.location_name == s.location_name, "items": items,
            "note": "Statements describe observed composition differences between two analysed frames. "
                    "They are not ecological conclusions."}
