"""Database-backed analytics.  Every series is computed from stored samples and
detections; nothing is hard-coded.  Empty databases return empty series."""
from __future__ import annotations

import datetime as dt

from sqlalchemy import func
from sqlalchemy.orm import Session

from backend import state
from backend.models import Detection, HistoricalMatch, Sample, UnknownObservation
from backend.services.seed import class_order, color_for, group_of

#: built-in classes; use ``class_order()`` for the live list, which adds the classes of a registered model
CLASS_ORDER = ["Diatom", "Copepod", "Dinoflagellate", "Cyanobacteria", "Other", "Unknown"]


def _completed(db: Session, location: str | None = None, date_from: dt.datetime | None = None,
               date_to: dt.datetime | None = None):
    q = db.query(Sample).filter(Sample.status == "completed")
    if location:
        q = q.filter(Sample.location_name == location)
    if date_from:
        q = q.filter(Sample.created_at >= date_from)
    if date_to:
        q = q.filter(Sample.created_at <= date_to)
    return q


def overview(db: Session) -> dict:
    total_samples = db.query(func.count(Sample.id)).scalar() or 0
    completed = db.query(func.count(Sample.id)).filter(Sample.status == "completed").scalar() or 0
    dets = db.query(func.count(Detection.id)).scalar() or 0
    unknown = db.query(func.count(Detection.id)).filter(Detection.is_unknown.is_(True)).scalar() or 0
    flagged = db.query(func.count(Detection.id)).filter(Detection.requires_review.is_(True)).scalar() or 0
    mean_conf = db.query(func.avg(Detection.confidence)).scalar()
    recurring = (db.query(func.count(UnknownObservation.id))
                 .filter(UnknownObservation.match_count >= 1).scalar() or 0)
    locations = [r[0] for r in db.query(Sample.location_name).filter(Sample.location_name.isnot(None)).distinct().all()]
    last = db.query(Sample).filter(Sample.status == "completed").order_by(Sample.created_at.desc()).first()
    return {
        "samples": total_samples, "completed_samples": completed, "detections": dets,
        "identified": dets - unknown, "unknown": unknown, "flagged": flagged,
        "mean_confidence": round(float(mean_conf), 4) if mean_conf is not None else None,
        "unknown_with_history_matches": recurring, "locations": sorted(locations),
        "last_sample": {"sample_id": last.sample_id, "created_at": last.created_at.isoformat()} if last else None,
        "model_mode": state.model_manager.mode,
    }


def distribution(db: Session, location: str | None = None) -> dict:
    q = (db.query(Detection.label, func.count(Detection.id))
         .join(Sample, Sample.id == Detection.sample_pk).filter(Sample.status == "completed"))
    if location:
        q = q.filter(Sample.location_name == location)
    rows = dict(q.group_by(Detection.label).all())
    order = class_order()
    labels = [c for c in order if c in rows] + sorted(set(rows) - set(order))
    return {"labels": labels, "values": [int(rows[l]) for l in labels], "colors": [color_for(l) for l in labels],
            "total": int(sum(rows.values()))}


def timeseries(db: Session, location: str | None = None, limit: int = 60) -> dict:
    samples = _completed(db, location).order_by(Sample.created_at.desc()).limit(limit).all()[::-1]
    order = class_order()
    per_class: dict[str, list[int]] = {c: [] for c in order}
    for s in samples:
        counts: dict[str, int] = {}
        for d in s.detections:
            counts[d.label] = counts.get(d.label, 0) + 1
        for c in order:
            per_class[c].append(counts.get(c, 0))
    return {
        "labels": [s.created_at.isoformat() for s in samples],
        "sample_ids": [s.sample_id for s in samples],
        "total": [s.total_count for s in samples],
        "unknown": [s.unknown_count for s in samples],
        "identified": [s.identified_count for s in samples],
        "series": [{"label": c, "color": color_for(c), "values": per_class[c]} for c in order
                   if any(per_class[c])],
    }


def confidence_histogram(db: Session, bins: int = 10) -> dict:
    vals = [r[0] for r in db.query(Detection.confidence).all()]
    edges = [i / bins for i in range(bins + 1)]
    counts = [0] * bins
    for v in vals:
        idx = min(bins - 1, max(0, int(v * bins)))
        counts[idx] += 1
    labels = [f"{int(edges[i] * 100)}–{int(edges[i + 1] * 100)}%" for i in range(bins)]
    return {"labels": labels, "values": counts, "n": len(vals)}


def recurring_unknowns(db: Session, limit: int = 60) -> dict:
    """Per sample: unknown observations, and how many had a historical match above threshold."""
    samples = _completed(db).order_by(Sample.created_at.desc()).limit(limit).all()[::-1]
    out_labels, unknown_counts, matched_counts = [], [], []
    for s in samples:
        obs = s.unknown_observations
        out_labels.append(s.created_at.isoformat())
        unknown_counts.append(len(obs))
        matched_counts.append(sum(1 for o in obs if o.match_count >= 1))
    top = (db.query(UnknownObservation).filter(UnknownObservation.match_count >= 1)
           .order_by(UnknownObservation.match_count.desc(), UnknownObservation.best_similarity.desc()).limit(8).all())
    return {
        "labels": out_labels, "sample_ids": [s.sample_id for s in samples],
        "unknown": unknown_counts, "with_history_match": matched_counts,
        "top_recurring": [{
            "observation_id": o.id, "sample_id": o.sample.sample_id if o.sample else None,
            "observed_at": o.observed_at.isoformat(), "location": o.location_name,
            "match_count": o.match_count, "best_similarity": o.best_similarity, "status": o.recurrence_status,
        } for o in top],
    }


def compare_samples(db: Session, a: Sample, b: Sample) -> dict:
    def counts(s: Sample) -> dict[str, int]:
        c: dict[str, int] = {}
        for d in s.detections:
            c[d.label] = c.get(d.label, 0) + 1
        return c
    ca, cb = counts(a), counts(b)
    labels = [c for c in class_order() if c in ca or c in cb]
    return {
        "labels": labels, "colors": [color_for(l) for l in labels],
        "a": {"sample_id": a.sample_id, "created_at": a.created_at.isoformat(), "location": a.location_name,
              "values": [ca.get(l, 0) for l in labels], "total": a.total_count},
        "b": {"sample_id": b.sample_id, "created_at": b.created_at.isoformat(), "location": b.location_name,
              "values": [cb.get(l, 0) for l in labels], "total": b.total_count},
    }


def alerts(db: Session, limit_samples: int = 5) -> list[dict]:
    """Alerts derived from the most recent completed samples and system state."""
    out: list[dict] = []
    if state.model_manager.mode == "DEMO":
        out.append({"level": "warning", "code": "demo_mode", "title": "Demo mode active",
                    "text": "No trained marine model is loaded. Labels are provisional heuristic suggestions."})
    recent = db.query(Sample).filter(Sample.status == "completed").order_by(Sample.created_at.desc()).limit(limit_samples).all()
    for s in recent:
        if s.unknown_count:
            recurring = [o for o in s.unknown_observations if o.match_count >= 1]
            out.append({"level": "info", "code": "unknown_detected", "sample_id": s.sample_id,
                        "title": f"{s.unknown_count} unknown organism(s) in {s.sample_id}",
                        "text": (f"{len(recurring)} show high visual similarity with earlier observations. "
                                 if recurring else "") + "Review recommended."})
        cyano = sum(1 for d in s.detections if group_of(d.label) == "Cyanobacteria")
        if cyano:
            out.append({"level": "warning", "code": "verify_cyanobacteria", "sample_id": s.sample_id,
                        "title": (f"Cyanobacteria labelled in {s.sample_id}" if s.model_mode == "ACTIVE"
                                  else f"Cyanobacteria-like morphotypes in {s.sample_id}"),
                        "text": f"{cyano} detection(s). Laboratory verification recommended before any bloom assessment."})
        if s.total_count and s.unknown_count / s.total_count >= 0.5:
            out.append({"level": "warning", "code": "high_unknown_fraction", "sample_id": s.sample_id,
                        "title": f"High unknown fraction in {s.sample_id}",
                        "text": f"{round(100 * s.unknown_count / s.total_count)}% of detections unidentified."})
    failed = db.query(Sample).filter(Sample.status == "failed").order_by(Sample.created_at.desc()).limit(2).all()
    for s in failed:
        out.append({"level": "danger", "code": "analysis_failed", "sample_id": s.sample_id,
                    "title": f"Analysis failed for {s.sample_id}", "text": s.error_message or "Unknown error."})
    matches = (db.query(HistoricalMatch).filter(HistoricalMatch.above_threshold.is_(True))
               .order_by(HistoricalMatch.created_at.desc()).limit(1).all())
    if matches:
        m = matches[0]
        out.append({"level": "info", "code": "recurring_unknown",
                    "sample_id": m.query_observation.sample.sample_id if m.query_observation and m.query_observation.sample else None,
                    "title": "Recurring unknown morphotype",
                    "text": f"Latest match similarity {round(m.similarity * 100, 1)}% with observation from "
                            f"{m.matched_observation.observed_at:%d %b %Y}." if m.matched_observation else ""})
    return out[:12]
