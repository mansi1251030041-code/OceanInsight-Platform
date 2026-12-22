"""Regression tests for the defects found in the December 2026 audit.

Every test here failed on the code as delivered (oceaninsight_4_1.zip) and
passes after the fix named in docs/AUDIT_4_PRODUCTION_READINESS.md.
Synthetic images are used for engineering checks only; nothing here is a
scientific accuracy measurement.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from sqlalchemy import inspect, text

from ai.detector import ClassicalDetector
from ai.preprocessing import preprocess
from ai.quality import assess_quality
from data.synthetic import make_frame
from tests.conftest import encode, upload, wait_completed


def _bg(w=900, h=700, v=215):
    return np.full((h, w, 3), v, np.uint8)


def _discs(centres, r=40):
    img = _bg()
    for c in centres:
        cv2.circle(img, c, r, (70, 90, 60), -1, cv2.LINE_AA)
    return img


def _count(img):
    return len(ClassicalDetector().detect(preprocess(img)))


# ------------------------------------------------------------- A-01 phantom detections
def test_background_between_two_objects_is_not_counted():
    # delivered code: 3 detections (the empty gap was boxed with contrast 0.0)
    assert _count(_discs([(380, 350), (520, 350)])) == 2


@pytest.mark.parametrize("seed,n", [(4, 14), (11, 14), (23, 14), (4, 30), (11, 30)])
def test_count_never_exceeds_what_was_drawn(seed, n):
    # delivered code: 38 detections on a 14-object frame, 53 on a 30-object frame.
    # make_frame also draws 1.5*n faint debris specks; allow a few of the larger ones.
    det = ClassicalDetector()
    found = det.detect(preprocess(make_frame(900, 700, seed=seed, n_objects=n)))
    assert len(found) <= n + 3, (len(found), det.last_stats)
    assert all(max(d.shape_features["contrast"], d.shape_features["texture_excess"]) >= det.min_evidence for d in found)


@pytest.mark.parametrize("sigma", [4, 12, 20])
def test_noisy_empty_frame_produces_no_detections(sigma):
    # delivered code: 96-132 detections on an empty frame with sigma-12 noise
    noisy = _bg().astype(np.float32) + np.random.default_rng(1).normal(0, sigma, (700, 900, 3))
    assert _count(np.clip(noisy, 0, 255).astype(np.uint8)) == 0


def test_translucent_outlined_cell_is_still_detected():
    # the evidence gate must not remove organisms whose interior matches the background
    img = _bg()
    cv2.ellipse(img, (450, 350), (70, 25), 20, 0, 360, (120, 120, 120), 2, cv2.LINE_AA)
    for k in range(-50, 51, 20):
        cv2.line(img, (450 + k, 335), (450 + k, 365), (150, 150, 150), 1, cv2.LINE_AA)
    assert _count(img) == 1


# Overlap separation is NOT implemented. These document the measured behaviour so
# that the day a watershed / instance-segmentation step lands, they start passing
# and strict xfail forces the marker to be removed.
@pytest.mark.xfail(strict=True, reason="overlap/touching-object separation is not implemented")
def test_two_touching_objects_are_counted_as_two():
    assert _count(_discs([(410, 350), (490, 350)])) == 2


@pytest.mark.xfail(strict=True, reason="overlap/touching-object separation is not implemented")
def test_five_clumped_objects_are_counted_as_five():
    assert _count(_discs([(420, 330), (480, 330), (450, 380), (400, 390), (500, 390)])) == 5


# ------------------------------------------------------------- A-02 quality measure
def test_sensor_noise_does_not_pass_as_sharpness():
    # delivered code: a sigma-4 blurred frame with sigma-10 noise scored sharpness 1.0
    frame = make_frame(900, 700, seed=5, n_objects=14)
    blurred = cv2.GaussianBlur(frame, (0, 0), 4)
    noisy = blurred.astype(np.float32) + np.random.default_rng(3).normal(0, 10, blurred.shape)
    q = assess_quality(np.clip(noisy, 0, 255).astype(np.uint8))
    assert q["scores"]["sharpness"] < 0.3 and q["grade"] == "POOR", q


def test_quality_does_not_depend_on_how_many_organisms_are_present():
    # delivered code: the same optics graded POOR with 5 objects and MARGINAL with 40
    sparse = assess_quality(make_frame(900, 700, seed=9, n_objects=1))
    dense = assess_quality(make_frame(900, 700, seed=9, n_objects=40))
    assert sparse["grade"] != "POOR", sparse
    assert abs(sparse["scores"]["sharpness"] - dense["scores"]["sharpness"]) < 0.2
    assert abs(sparse["scores"]["contrast"] - dense["scores"]["contrast"]) < 0.2


def test_blur_lowers_sharpness_monotonically():
    frame = make_frame(900, 700, seed=5, n_objects=14)
    scores = [assess_quality(frame if s == 0 else cv2.GaussianBlur(frame, (0, 0), s))["raw"]["edge_acutance"]
              for s in (0, 1.5, 2.5, 4, 6)]
    assert scores == sorted(scores, reverse=True), scores


def test_empty_frame_says_there_is_nothing_to_assess():
    noisy = _bg().astype(np.float32) + np.random.default_rng(2).normal(0, 12, (700, 900, 3))
    q = assess_quality(np.clip(noisy, 0, 255).astype(np.uint8))
    assert q["grade"] == "POOR" and any("no measurable content" in i for i in q["issues"]), q


# ------------------------------------------------------------- A-03 duplicate uploads
def test_duplicate_image_is_not_a_recurrence(client):
    # delivered code: re-uploading a file marked 19 of 19 unknowns as recurring
    data = encode(make_frame(900, 700, seed=77, n_objects=12))
    first = wait_completed(client, upload(client, data, "field.png", location="Dup Station", threshold=0.99).json()["sample_id"])
    second = wait_completed(client, upload(client, data, "field_copy.png", location="Dup Station", threshold=0.99).json()["sample_id"])
    assert first["duplicate_of"] is None
    assert second["duplicate_of"] == first["sample_id"]
    assert second["unknown_observations"], "expected unknowns at a 0.99 threshold"
    for u in second["unknown_observations"]:
        assert all(m["sample_id"] != first["sample_id"] for m in u["matches"])
    # and the copy adds no points to the discovery map
    ids = {p["sample_id"] for p in client.get("/api/discovery/map").json()["points"]}
    assert second["sample_id"] not in ids and first["sample_id"] in ids


# ------------------------------------------------------------- A-04 audit trail on delete
def test_reviewed_sample_is_kept_and_history_survives(client):
    # delivered code: DELETE returned 200 and the review rows were cascaded away
    data = encode(make_frame(900, 700, seed=78, n_objects=10))
    result = wait_completed(client, upload(client, data, "audit.png", location="Audit Station").json()["sample_id"])
    det = result["detections"][0]
    r = client.post("/api/reviews", json={"detection_id": det["id"], "action": "reject", "reviewer": "Auditor",
                                          "note": "regression test"})
    assert r.status_code == 201, r.text
    before = len(client.get("/api/reviews?limit=500").json()["items"])
    r = client.delete(f"/api/samples/{result['sample_id']}")
    assert r.status_code == 409 and r.json()["error"]["code"] == "has_verification_history", r.text
    assert len(client.get("/api/reviews?limit=500").json()["items"]) == before
    assert client.get(f"/api/samples/{result['sample_id']}").status_code == 200


# ------------------------------------------------------------- A-05 / A-06 API hygiene
def test_model_status_does_not_reveal_host_paths(client):
    body = client.get("/api/system/model").json()
    assert "/" not in body["models_dir"] and "\\" not in body["models_dir"], body["models_dir"]
    assert "/" not in client.get("/api/system/status").json()["model"]["models_dir"]


@pytest.mark.parametrize("limit", [-5, 0, 501])
def test_report_list_limit_is_validated(client, limit):
    assert client.get(f"/api/reports?limit={limit}").status_code == 422


# ------------------------------------------------------------- A-07 additive migration
def test_additive_migration_restores_column_and_index_without_losing_rows(client):
    from backend.database import _add_missing_columns, engine

    with engine.begin() as conn:
        before = conn.execute(text("SELECT COUNT(*) FROM samples")).scalar()
        if engine.dialect.name == "sqlite":
            conn.execute(text("DROP INDEX IF EXISTS ix_samples_duplicate_of"))
        else:  # MySQL / MariaDB
            conn.execute(text("DROP INDEX ix_samples_duplicate_of ON samples"))
        conn.execute(text("ALTER TABLE samples DROP COLUMN duplicate_of"))   # simulate an older database
    # a real upgrade starts a new process on the old file; pooled SQLite connections
    # opened before the DROP keep a stale schema, so start from fresh connections
    engine.dispose()
    assert "duplicate_of" not in {c["name"] for c in inspect(engine).get_columns("samples")}
    _add_missing_columns()
    insp = inspect(engine)
    assert "duplicate_of" in {c["name"] for c in insp.get_columns("samples")}
    assert "ix_samples_duplicate_of" in {i["name"] for i in insp.get_indexes("samples")}
    with engine.begin() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM samples")).scalar() == before and before > 0


# ------------------------------------------------------------- A-09 interrupted analyses
def test_samples_interrupted_by_a_restart_are_failed_not_stuck(client):
    # delivered code: such a sample stayed "processing" forever and DELETE returned 409
    from backend.database import SessionLocal
    from backend.models import Sample
    from backend.services.analysis_service import recover_interrupted

    with SessionLocal() as db:
        db.add(Sample(sample_id="OI-STUCK-0001", status="processing", processing_stage="detection"))
        db.commit()
        assert recover_interrupted(db) == 1
        assert recover_interrupted(db) == 0          # idempotent
    body = client.get("/api/samples/OI-STUCK-0001").json()
    assert body["status"] == "failed" and "interrupted" in body["error_message"]
    assert client.delete("/api/samples/OI-STUCK-0001").status_code == 200
