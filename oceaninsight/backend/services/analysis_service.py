"""Analysis orchestration: creates the sample, runs the pipeline in the
background, tracks unknowns, searches history and stores everything."""
from __future__ import annotations

import datetime as dt
import json
import logging
import time

from sqlalchemy.orm import Session

from ai.inference import STAGES
from ai import domain as domain_shift
from ai import novelty
from backend import state
from backend.config import get_settings
from backend.database import SessionLocal
from backend.models import (
    VerificationState,
    Detection,
    EnvironmentalData,
    Image,
    Organism,
    Sample,
    UnknownObservation,
    User,
)
from backend.services import similarity_service, storage
from backend.services.assessment import assess
from backend.services.ids import new_sample_id
from backend.services.seed import ensure_organisms
from backend.services.validation import ValidatedUpload

log = logging.getLogger("oceaninsight.analysis")


def _initial_stage_log() -> list[dict]:
    return [{"stage": s, "status": "pending", "ms": None} for s in STAGES]


def create_sample(db: Session, upload: ValidatedUpload, meta: dict) -> Sample:
    """Persist the upload and a queued sample row; returns the sample."""
    s = get_settings()
    runtime = state.get_runtime_settings()
    for _ in range(5):
        sid = new_sample_id()
        if not db.query(Sample.id).filter(Sample.sample_id == sid).first():
            break
    else:  # pragma: no cover
        raise RuntimeError("Could not allocate a unique sample ID")

    analyst = (meta.get("analyst") or runtime.get("analyst_name") or "").strip()
    user = None
    if analyst:
        uname = analyst.lower().replace(" ", "_")[:64]
        user = db.query(User).filter(User.username == uname).first()
        if not user:
            user = User(username=uname, full_name=analyst[:128], role="researcher")
            db.add(user)
    else:
        user = db.query(User).filter(User.username == "researcher").first()

    threshold = float(meta.get("threshold") or runtime["confidence_threshold"])
    threshold = max(0.05, min(0.99, threshold))
    collected_at = meta.get("collected_at")
    if isinstance(collected_at, str) and collected_at:
        try:
            collected_at = dt.datetime.fromisoformat(collected_at.replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            collected_at = None
    elif not isinstance(collected_at, dt.datetime):
        collected_at = None

    sample = Sample(
        sample_id=sid, collected_at=collected_at,
        location_name=(meta.get("location") or runtime.get("default_location") or None),
        latitude=meta.get("latitude"), longitude=meta.get("longitude"),
        sample_type=meta.get("sample_type") or runtime.get("default_sample_type") or None,
        image_source=meta.get("image_source") or "Digital microscope",
        notes=meta.get("notes") or None, status="queued", processing_stage="validation",
        stage_log=json.dumps(_initial_stage_log()),
        model_mode=state.model_manager.mode, model_name=state.model_manager.model_name,
        model_version=state.model_manager.model_version, dataset_version=state.model_manager.dataset_version,
        classification_source=state.model_manager.classifier.source,
        feature_version=state.model_manager.embedder.version,
        confidence_threshold=threshold, similarity_threshold=float(runtime["similarity_threshold"]),
        created_by=user, batch_id=(meta.get("batch_id") or None),
        frame_mode=(meta.get("frame_mode") or "auto"),
    )
    db.add(sample)
    db.flush()

    rel = storage.save_bytes("originals", f"{upload.safe_stem}.{upload.extension}", upload.data)
    db.add(Image(sample_pk=sample.id, kind="original", file_path=rel, original_filename=upload.original_name,
                 width=upload.width, height=upload.height, file_size=len(upload.data), checksum_sha256=upload.sha256))

    env_fields = ("temperature_c", "ph", "salinity_ppt", "dissolved_oxygen_mgl", "turbidity_ntu", "depth_m")
    env_values = {k: meta.get(k) for k in env_fields if meta.get(k) is not None}
    if env_values:
        db.add(EnvironmentalData(sample_pk=sample.id, **env_values))

    # validation already succeeded when we reach this point
    _set_stage(sample, "validation", "done", 0.0)
    db.commit()
    db.refresh(sample)
    return sample


def same_image_sample_pks(db: Session, sample: Sample) -> list[int]:
    """Primary keys of OTHER samples whose original image has the same SHA-256.

    The same image analysed twice is one observation. If duplicates were allowed
    to match each other, every unknown in a re-uploaded frame would be reported
    as a "recurring" pattern with similarity 1.0 - a false recurrence."""
    original = next((i for i in sample.images if i.kind == "original"), None)
    if not original or not original.checksum_sha256:
        return []
    rows = (db.query(Image.sample_pk)
            .filter(Image.kind == "original", Image.checksum_sha256 == original.checksum_sha256,
                    Image.sample_pk != sample.id).distinct().all())
    return [int(r[0]) for r in rows]


def _set_stage(sample: Sample, stage: str, status: str, ms: float | None) -> None:
    try:
        log_ = json.loads(sample.stage_log or "[]")
    except json.JSONDecodeError:
        log_ = _initial_stage_log()
    found = False
    for entry in log_:
        if entry["stage"] == stage:
            entry["status"] = status
            if ms is not None:
                entry["ms"] = round(ms, 1)
            found = True
    if not found:
        log_.append({"stage": stage, "status": status, "ms": round(ms, 1) if ms is not None else None})
    sample.stage_log = json.dumps(log_)
    sample.processing_stage = stage


def run_analysis(sample_pk: int) -> None:
    """Background task: run the pipeline for a queued sample."""
    s = get_settings()
    runtime = state.get_runtime_settings()
    db = SessionLocal()
    t0 = time.perf_counter()
    try:
        sample = db.get(Sample, sample_pk)
        if not sample:
            return
        original = next((i for i in sample.images if i.kind == "original"), None)
        if not original:
            raise RuntimeError("Original image record missing")
        sample.status = "processing"
        duplicate_pks = same_image_sample_pks(db, sample)
        if duplicate_pks:
            first = (db.query(Sample).filter(Sample.id.in_(duplicate_pks), Sample.duplicate_of.is_(None))
                     .order_by(Sample.created_at.asc(), Sample.id.asc()).first()
                     or db.query(Sample).filter(Sample.id.in_(duplicate_pks)).order_by(Sample.id.asc()).first())
            sample.duplicate_of = first.sample_id if first else None
        excluded_pks = [sample.id, *duplicate_pks]
        db.commit()

        def progress(stage: str, status: str, ms: float | None) -> None:
            _set_stage(sample, stage, status, ms)
            db.commit()

        result = state.pipeline.run(str(storage.to_absolute(original.file_path)), sample.confidence_threshold, progress,
                                    frame_mode=sample.frame_mode or "auto")
        sample.frame_mode = result.extra.get("frame_mode") or "field"
        sample.confidence_threshold = result.threshold      # the one applied: a classifier may set a higher minimum

        # --- store analysed image ------------------------------------------
        analyzed_rel = storage.save_image("analyzed", f"{sample.sample_id}_analyzed.jpg", result.analyzed_image)
        h, w = result.analyzed_image.shape[:2]
        analyzed_img = Image(sample_pk=sample.id, kind="analyzed", file_path=analyzed_rel, width=w, height=h,
                             file_size=storage.to_absolute(analyzed_rel).stat().st_size)
        db.add(analyzed_img)
        db.flush()

        organisms = ensure_organisms(db, {d.label for d in result.detections})
        det_rows: list[tuple[Detection, object]] = []
        for d in result.detections:
            crop_rel = None
            if d.crop is not None and d.crop.size > 0:
                crop_rel = storage.save_image(f"crops/{sample.sample_id}", f"det_{d.index:03d}.png", d.crop)
            row = Detection(
                sample_pk=sample.id, image_id=analyzed_img.id, organism_id=organisms.get(d.label, organisms.get("Other")).id,
                index_in_sample=d.index, label=d.label, morphotype=d.morphotype, confidence=d.confidence,
                objectness=d.objectness, x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                area_px=float((d.x2 - d.x1) * (d.y2 - d.y1)), is_unknown=d.is_unknown,
                requires_review=d.requires_review, review_reasons="; ".join(d.review_reasons) or None,
                classification_source=d.classification_source, class_scores_json=json.dumps(d.class_scores),
                shape_features_json=json.dumps(d.shape_features), crop_path=crop_rel,
                embedding_json=(json.dumps([round(float(x), 6) for x in d.embedding]) if d.embedding is not None else None),
                feature_version=result.feature_version if d.embedding is not None else None,
                embedding_dim=int(len(d.embedding)) if d.embedding is not None else None,
            )
            db.add(row)
            det_rows.append((row, d))
        db.flush()

        # --- historical matching for unknowns --------------------------------
        t_hm = time.perf_counter()
        progress("historical_matching", "running", None)
        threshold = float(sample.similarity_threshold or runtime["similarity_threshold"])
        top_k = int(runtime["similarity_top_k"])
        new_observations: list[UnknownObservation] = []
        for row, d in det_rows:
            if not d.is_unknown or d.embedding is None:
                continue
            obs = UnknownObservation(
                detection_id=row.id, sample_pk=sample.id,
                observed_at=sample.collected_at or sample.created_at or dt.datetime.utcnow(),
                location_name=sample.location_name, latitude=sample.latitude, longitude=sample.longitude,
                crop_path=row.crop_path, embedding_json=json.dumps([round(float(x), 6) for x in d.embedding]),
                feature_version=result.feature_version, embedding_dim=int(len(d.embedding)),
            )
            db.add(obs)
            db.flush()
            candidates = similarity_service.find_matches(db, d.embedding, result.feature_version,
                                                         exclude_sample_pk=excluded_pks, top_k=top_k)
            similarity_service.record_matches(db, obs, candidates, threshold)
            new_observations.append(obs)
        progress("historical_matching", "done", (time.perf_counter() - t_hm) * 1000.0)

        # --- knowledge boundary: measure every detection against the reference index
        quality = result.extra.get("quality") or {}
        index = boundary_index(db, result.feature_version, exclude_sample_pk=excluded_pks)
        thresholds = {k: runtime[k] for k in novelty.DEFAULT_THRESHOLDS if k in runtime}
        boundary_counts: dict[str, int] = {}
        for row, d in det_rows:
            signals = novelty.compute_signals(d.embedding, d.class_scores, d.confidence, index)
            decision = novelty.decide(signals, d.is_unknown, sample.confidence_threshold, quality.get("grade"), thresholds)
            row.novelty_json = json.dumps({"signals": signals, **decision})
            row.boundary_status = decision["status"]
            row.novelty_score = decision["novelty"]
            boundary_counts[decision["status"]] = boundary_counts.get(decision["status"], 0) + 1
        sample.boundary_summary_json = json.dumps(boundary_counts)

        # --- image quality + domain compatibility ------------------------------
        sample.image_quality_json = json.dumps(quality) if quality else None
        stats = result.extra.get("image_stats")
        if stats:
            sample.image_stats_json = json.dumps(stats)
            reference = [json.loads(r[0]) for r in db.query(Sample.image_stats_json)
                         .filter(Sample.status == "completed", Sample.id != sample.id,
                                 Sample.image_stats_json.isnot(None))
                         .order_by(Sample.created_at.desc()).limit(200).all()]
            sample.domain_shift_json = json.dumps(
                domain_shift.compare(stats, reference, state.model_manager.training_image_stats))

        # --- assessment + counters ------------------------------------------
        t_st = time.perf_counter()
        progress("storage", "running", None)
        env = sample.environmental_data.as_dict() if sample.environmental_data else None
        sample.assessment_json = json.dumps(assess(result.counts, result.mode, env))
        sample.total_count = result.counts["total"]
        sample.identified_count = result.counts["identified"]
        sample.unknown_count = result.counts["unknown"]
        sample.flagged_count = result.counts["flagged"]
        sample.mean_confidence = result.counts["mean_confidence"]
        sample.model_mode = result.mode
        sample.model_name, sample.model_version = result.model_name, result.model_version
        sample.dataset_version, sample.feature_version = result.dataset_version, result.feature_version
        sample.classification_source = result.classification_source
        sample.status = "completed"
        sample.processing_time_ms = int((time.perf_counter() - t0) * 1000.0)
        _set_stage(sample, "storage", "done", (time.perf_counter() - t_st) * 1000.0)
        sample.processing_stage = "completed"
        db.commit()
        from backend.services import discovery_service
        discovery_service.invalidate()
        log.info("Sample %s completed: %s", sample.sample_id, result.counts)
    except Exception as exc:  # noqa: BLE001
        log.exception("Analysis failed for sample pk=%s", sample_pk)
        db.rollback()
        sample = db.get(Sample, sample_pk)
        if sample:
            sample.status = "failed"
            sample.error_message = f"{type(exc).__name__}: {exc}"[:2000]
            current = sample.processing_stage or "detection"
            _set_stage(sample, current if current in STAGES else "detection", "failed", None)
            sample.processing_time_ms = int((time.perf_counter() - t0) * 1000.0)
            db.commit()
    finally:
        db.close()


def recover_interrupted(db: Session) -> int:
    """Mark samples left 'queued' or 'processing' by a previous run as failed.

    Analyses run as in-process background tasks. If the server stops while one is
    running, nothing will ever finish it: the sample would show a spinner forever
    and could not be deleted (the API refuses to delete a busy sample). Called once
    at start-up, before any new upload can be accepted."""
    rows = db.query(Sample).filter(Sample.status.in_(["queued", "processing"])).all()
    for sample in rows:
        current = sample.processing_stage if sample.processing_stage in STAGES else "detection"
        _set_stage(sample, current, "failed", None)
        sample.status = "failed"
        sample.error_message = ("Analysis was interrupted because the server stopped before it finished. "
                                "Upload the image again to analyse it.")
    if rows:
        db.commit()
        log.warning("Marked %d interrupted sample(s) as failed", len(rows))
    return len(rows)


def stage_log_of(sample: Sample) -> list[dict]:
    try:
        return json.loads(sample.stage_log or "[]")
    except json.JSONDecodeError:
        return _initial_stage_log()


def boundary_index(db: Session, feature_version: str, exclude_sample_pk=None) -> novelty.ReferenceIndex:
    """Build the knowledge-boundary index.

    CRITICAL: the reference pool contains ONLY detections whose
    ``verification_state`` is in ``VerificationState.REFERENCE_STATES``. Every
    other embedded detection goes into the observation pool, which can supply
    density and recurrence signals but never identity evidence. Rejected
    detections are excluded from both pools — a human has said they are not
    organisms, so they should not shape the feature space at all.
    """
    q = (db.query(Detection.id, Detection.label, Detection.is_unknown, Detection.embedding_json,
                  Detection.verification_state, Detection.verified_label)
         .filter(Detection.feature_version == feature_version, Detection.embedding_json.isnot(None),
                 Detection.verification_state != VerificationState.REJECTED))
    excluded = similarity_service._as_pk_list(exclude_sample_pk)
    if excluded:
        q = q.filter(Detection.sample_pk.notin_(excluded))
    # duplicates of an image are one observation: keep only the first copy in the
    # pools, otherwise a re-upload would raise density and recurrence for others
    q = q.join(Sample, Sample.id == Detection.sample_pk).filter(Sample.duplicate_of.is_(None))
    rows = []
    for det_id, label, is_unknown, emb, vstate, verified in q.all():
        # a verified label supersedes the AI label for reference purposes
        if vstate in VerificationState.REFERENCE_STATES and verified:
            label, is_unknown = verified, False
        rows.append({"id": det_id, "label": label, "is_unknown": bool(is_unknown),
                     "embedding": json.loads(emb), "verification_state": vstate})
    return novelty.ReferenceIndex.build(feature_version, rows)


def reference_library_size(db: Session, feature_version: str) -> int:
    """Number of observations eligible as reference material.

    Mirrors the promotion rule in ``boundary_index``: a detection the AI marked
    Unknown but a human confirmed with a class label IS reference material — the
    human's verdict supersedes the model's, which is the whole point of review.
    """
    return (db.query(Detection)
            .filter(Detection.feature_version == feature_version,
                    Detection.embedding_json.isnot(None),
                    Detection.verified_label.isnot(None),
                    Detection.verification_state.in_(VerificationState.REFERENCE_STATES))
            .count())
