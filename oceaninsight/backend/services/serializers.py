"""Serialisation helpers shared by the API routers and the report generator."""
from __future__ import annotations

import json

from sqlalchemy.orm import Session

from ai import novelty
from backend.models import Detection, HistoricalMatch, Sample, UnknownObservation, VerificationState
from backend.services import similarity_service
from backend.services.analysis_service import stage_log_of
from backend.services.seed import class_order, color_for, group_of
from backend.services.storage import url_for


def _iso(v):
    return v.isoformat() if v else None


def _knowledge(d: Detection) -> dict | None:
    """The stored knowledge-boundary record, with view names brought up to date.

    The reason text is written at analysis time. Records made before v1.2.0
    point the reader to the "Research Lab", which is now the Review view.
    """
    if not d.novelty_json:
        return None
    k = json.loads(d.novelty_json)
    if isinstance(k.get("reason"), str):
        k["reason"] = k["reason"].replace("in the Research Lab", "in Review")
    return k


def detection_dict(d: Detection) -> dict:
    return {
        "id": d.id, "index": d.index_in_sample, "label": d.label, "morphotype": d.morphotype,
        "group": group_of(d.label),      # platform class the label belongs to (Diatom, Cyanobacteria, ...)
        "color": color_for(d.label), "confidence": round(d.confidence, 4), "confidence_pct": round(d.confidence * 100, 1),
        "objectness": round(d.objectness, 4) if d.objectness is not None else None,
        "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2, "area_px": d.area_px,
        "is_unknown": bool(d.is_unknown), "requires_review": bool(d.requires_review),
        "review_reasons": [r for r in (d.review_reasons or "").split("; ") if r],
        "classification_source": d.classification_source,
        "class_scores": json.loads(d.class_scores_json or "{}"),
        "shape_features": json.loads(d.shape_features_json or "{}"),
        "crop_url": url_for(d.crop_path),
        "unknown_observation_id": d.unknown_observation.id if d.unknown_observation else None,
        "boundary_status": d.boundary_status or "UNRESOLVED",
        "novelty": d.novelty_score,
        "novelty_pct": round(d.novelty_score * 100, 1) if d.novelty_score is not None else None,
        "knowledge": _knowledge(d),
        "feature_version": d.feature_version,
        "verification_state": d.verification_state or "UNVERIFIED",
        "verified": (d.verification_state or "UNVERIFIED") in VerificationState.REFERENCE_STATES,
        "verified_label": d.verified_label, "verified_by": d.verified_by,
        "verified_at": _iso(d.verified_at),
        "display_label": (d.verified_label
                          if (d.verification_state in VerificationState.REFERENCE_STATES and d.verified_label)
                          else d.label),
        "status_label": novelty.STATUS_LABELS.get(d.boundary_status or "UNRESOLVED", d.boundary_status),
    }


def unknown_observation_dict(obs: UnknownObservation, include_matches: bool = True) -> dict:
    det = obs.detection
    matches = sorted(obs.matches, key=lambda m: m.rank) if include_matches else []
    above = [m for m in matches if m.above_threshold]
    dates = sorted(m.matched_observation.observed_at for m in above if m.matched_observation)
    return {
        "id": obs.id, "detection_id": obs.detection_id, "sample_id": obs.sample.sample_id if obs.sample else None,
        "observed_at": _iso(obs.observed_at), "location": obs.location_name,
        "latitude": obs.latitude, "longitude": obs.longitude,
        "crop_url": url_for(obs.crop_path), "feature_version": obs.feature_version, "embedding_dim": obs.embedding_dim,
        "confidence": round(det.confidence, 4) if det else None,
        "confidence_pct": round(det.confidence * 100, 1) if det else None,
        "best_similarity": obs.best_similarity,
        "best_similarity_pct": round(obs.best_similarity * 100, 1) if obs.best_similarity is not None else None,
        "match_count": obs.match_count, "recurrence_status": obs.recurrence_status,
        "first_observed": _iso(dates[0]) if dates else None, "last_observed": _iso(dates[-1]) if dates else None,
        "locations": sorted({m.matched_observation.location_name for m in above
                             if m.matched_observation and m.matched_observation.location_name}),
        "matches": [similarity_service.serialise_match(m, url_for) for m in matches],
        "wording": ("High visual similarity with previous observation(s)" if above else
                    "No historical observation above the similarity threshold"),
        "note": "Visual similarity is not proof of biological identity.",
    }


def sample_summary(s: Sample) -> dict:
    return {
        "sample_id": s.sample_id, "created_at": _iso(s.created_at), "collected_at": _iso(s.collected_at),
        "location": s.location_name, "sample_type": s.sample_type, "status": s.status,
        "processing_stage": s.processing_stage, "model_mode": s.model_mode,
        "total": s.total_count, "identified": s.identified_count, "unknown": s.unknown_count, "flagged": s.flagged_count,
        "mean_confidence": s.mean_confidence, "confidence_threshold": s.confidence_threshold,
        "processing_time_ms": s.processing_time_ms,
        "thumbnail_url": next((url_for(i.file_path) for i in s.images if i.kind == "analyzed"), None)
                         or next((url_for(i.file_path) for i in s.images if i.kind == "original"), None),
        "batch_id": s.batch_id,
        "duplicate_of": s.duplicate_of,
        "quality_grade": (json.loads(s.image_quality_json).get("grade") if s.image_quality_json else None),
        "domain_band": (json.loads(s.domain_shift_json).get("band") if s.domain_shift_json else None),
        "boundary": json.loads(s.boundary_summary_json) if s.boundary_summary_json else {},
    }


def organism_table(detections: list[Detection]) -> list[dict]:
    rows: dict[str, dict] = {}
    for d in detections:
        r = rows.setdefault(d.label, {"organism": d.label, "color": color_for(d.label), "count": 0, "conf_sum": 0.0,
                                      "is_unknown": bool(d.is_unknown)})
        r["count"] += 1
        r["conf_sum"] += d.confidence
    total = sum(r["count"] for r in rows.values()) or 1
    out = []
    order = class_order()
    for name in sorted(rows, key=lambda n: (order.index(n) if n in order else 999, n)):
        r = rows[name]
        out.append({"organism": name, "group": group_of(name), "color": r["color"], "count": r["count"],
                    "percentage": round(100.0 * r["count"] / total, 1),
                    "avg_confidence": round(r["conf_sum"] / r["count"], 4), "is_unknown": r["is_unknown"]})
    return out


def sample_detail(db: Session, s: Sample) -> dict:
    dets = sorted(s.detections, key=lambda d: d.index_in_sample)
    unknowns = [unknown_observation_dict(o) for o in sorted(s.unknown_observations, key=lambda o: o.id)]
    original = next((i for i in s.images if i.kind == "original"), None)
    analyzed = next((i for i in s.images if i.kind == "analyzed"), None)
    assessment = json.loads(s.assessment_json) if s.assessment_json else None
    return {
        **sample_summary(s),
        "latitude": s.latitude, "longitude": s.longitude, "image_source": s.image_source, "notes": s.notes,
        # "single": the whole image was read as one organism; "field": organisms were located first
        "frame_mode": s.frame_mode,
        "analyst": s.created_by.full_name if s.created_by else None,
        "error_message": s.error_message,
        "model": {"mode": s.model_mode, "name": s.model_name, "version": s.model_version,
                  "dataset_version": s.dataset_version, "classification_source": s.classification_source,
                  "feature_version": s.feature_version, "similarity_threshold": s.similarity_threshold},
        "stages": stage_log_of(s),
        "images": {
            "original_url": url_for(original.file_path) if original else None,
            "analyzed_url": url_for(analyzed.file_path) if analyzed else None,
            "width": original.width if original else None, "height": original.height if original else None,
            "original_filename": original.original_filename if original else None,
            "checksum_sha256": original.checksum_sha256 if original else None,
        },
        "environmental": s.environmental_data.as_dict() if s.environmental_data else None,
        "counts": {"total": s.total_count, "identified": s.identified_count, "unknown": s.unknown_count,
                   "flagged": s.flagged_count, "mean_confidence": s.mean_confidence},
        "organism_table": organism_table(dets),
        "detections": [detection_dict(d) for d in dets],
        "unknown_observations": unknowns,
        "assessment": assessment,
        "image_quality": json.loads(s.image_quality_json) if s.image_quality_json else None,
        "domain_shift": json.loads(s.domain_shift_json) if s.domain_shift_json else None,
        "boundary": json.loads(s.boundary_summary_json) if s.boundary_summary_json else {},
        "verified_count": sum(1 for d in dets if (d.verification_state or "UNVERIFIED") in VerificationState.REFERENCE_STATES),
        "rejected_count": sum(1 for d in dets if d.verification_state == VerificationState.REJECTED),
        "trace": {
            "analysis_run": f"{s.sample_id}@{s.created_at.isoformat(timespec='seconds')}",
            "analysed_at": _iso(s.created_at), "source_sha256": original.checksum_sha256 if original else None,
            "engine": s.model_name, "model_version": s.model_version, "dataset_version": s.dataset_version,
            "embedding_model": s.feature_version, "classification_source": s.classification_source,
            "stages": stage_log_of(s),
        },
        "reports": [{"report_id": r.report_id, "generated_at": _iso(r.generated_at),
                     "download_url": f"/api/reports/{r.report_id}/download"} for r in s.reports],
    }


def previous_sample(db: Session, s: Sample) -> Sample | None:
    """The most recent completed sample before this one (same location preferred)."""
    q = db.query(Sample).filter(Sample.status == "completed", Sample.id != s.id, Sample.created_at <= s.created_at)
    if s.location_name:
        prev = q.filter(Sample.location_name == s.location_name).order_by(Sample.created_at.desc()).first()
        if prev:
            return prev
    return q.order_by(Sample.created_at.desc()).first()


def comparison(db: Session, s: Sample) -> dict | None:
    prev = previous_sample(db, s)
    if not prev:
        return None
    cur = {r["organism"]: r["count"] for r in organism_table(s.detections)}
    old = {r["organism"]: r["count"] for r in organism_table(prev.detections)}
    rows = []
    for name in sorted(set(cur) | set(old)):
        a, b = old.get(name, 0), cur.get(name, 0)
        change = b - a
        pct = round(100.0 * change / a, 1) if a else None
        rows.append({"organism": name, "color": color_for(name), "previous": a, "current": b, "change": change,
                     "change_pct": pct, "trend": "up" if change > 0 else "down" if change < 0 else "flat",
                     "new_observation": a == 0 and b > 0})
    return {"previous_sample_id": prev.sample_id, "previous_date": _iso(prev.created_at),
            "previous_location": prev.location_name, "same_location": prev.location_name == s.location_name,
            "rows": rows}


def match_history_rows(db: Session, limit: int = 200) -> list[HistoricalMatch]:
    return (db.query(HistoricalMatch).filter(HistoricalMatch.above_threshold.is_(True))
            .order_by(HistoricalMatch.created_at.desc()).limit(limit).all())
