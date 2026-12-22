"""Unit tests for the intelligence layers: quality, knowledge boundary, domain shift, discovery."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai import domain, novelty  # noqa: E402
from ai.quality import assess_quality  # noqa: E402
from backend.services import discovery_service as disc  # noqa: E402
from data.synthetic import make_frame  # noqa: E402


# ------------------------------------------------------------------ quality
def test_quality_scores_are_measured_from_the_image():
    img = make_frame(width=800, height=600, seed=5, n_objects=12)
    q = assess_quality(img)
    assert set(q["scores"]) == {"sharpness", "contrast", "illumination", "noise", "resolution"}
    assert all(0.0 <= v <= 1.0 for v in q["scores"].values())
    assert q["grade"] in ("ACCEPTABLE", "MARGINAL", "POOR")
    assert q["raw"]["width"] == 800 and q["raw"]["height"] == 600


def test_blur_lowers_the_sharpness_score():
    img = make_frame(width=800, height=600, seed=5, n_objects=12)
    sharp = assess_quality(img)["scores"]["sharpness"]
    blurred = assess_quality(cv2.GaussianBlur(img, (0, 0), 6))["scores"]["sharpness"]
    assert blurred < sharp
    assert "out of focus" in " ".join(assess_quality(cv2.GaussianBlur(img, (0, 0), 9))["issues"]) or blurred < 0.3


def test_flat_grey_frame_is_poor_quality():
    flat = np.full((600, 800, 3), 128, np.uint8)
    q = assess_quality(flat)
    assert q["grade"] == "POOR"
    assert q["scores"]["contrast"] < 0.2
    assert q["issues"]


def test_low_resolution_is_flagged():
    small = make_frame(width=320, height=240, seed=3, n_objects=4)
    q = assess_quality(small)
    assert q["scores"]["resolution"] == 0.0
    assert any("resolution" in i for i in q["issues"])


# --------------------------------------------------------- knowledge boundary
def _index(rows):
    """rows: (id, label, is_unknown, embedding) -> VERIFIED reference material."""
    return novelty.ReferenceIndex.build("hc-v1", [
        {"id": r[0], "label": r[1], "is_unknown": r[2], "embedding": r[3],
         "verification_state": "HUMAN_VERIFIED"} for r in rows])


def _unverified_index(rows):
    """Same embeddings, but as unverified AI predictions."""
    return novelty.ReferenceIndex.build("hc-v1", [
        {"id": r[0], "label": r[1], "is_unknown": r[2], "embedding": r[3],
         "verification_state": "UNVERIFIED"} for r in rows])


def _vec(seed, dim=32):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_no_reference_data_yields_unresolved_not_a_guess():
    sig = novelty.compute_signals(_vec(1), {"Diatom": 0.9}, 0.9, _index([]))
    assert sig["reference_similarity"] is None and sig["reference_count"] == 0
    d = novelty.decide(sig, is_unknown=True, threshold=0.5, quality_grade="ACCEPTABLE")
    assert d["status"] == "UNRESOLVED"
    assert d["decision"] == "ABSTAIN"
    assert "reference" in d["reason"].lower()
    assert d["novelty"] is None  # never invented without evidence


def test_near_a_known_cluster_is_known():
    base = _vec(7)
    rows = [(i, "Diatom", False, list(base + 0.02 * _vec(100 + i))) for i in range(8)]
    sig = novelty.compute_signals(base, {"Diatom": 0.9, "Copepod": 0.05}, 0.9, _index(rows))
    assert sig["reference_similarity"] > 0.9 and sig["reference_label"] == "Diatom"
    d = novelty.decide(sig, is_unknown=False, threshold=0.5, quality_grade="ACCEPTABLE")
    assert d["status"] == "KNOWN" and d["decision"] == "CLASSIFY"


def test_isolated_observation_is_potential_ood():
    rows = [(i, "Diatom", False, list(_vec(7) + 0.02 * _vec(200 + i))) for i in range(8)]
    far = _vec(999)
    sig = novelty.compute_signals(far, {"Diatom": 0.3, "Copepod": 0.28}, 0.3, _index(rows))
    d = novelty.decide(sig, is_unknown=True, threshold=0.5, quality_grade="ACCEPTABLE")
    assert d["status"] == "POTENTIAL_OOD"
    assert d["novelty"] is not None and d["novelty"] > 0.5


def test_recurring_unknown_is_novel_not_ood():
    known = [{"id": i, "label": "Diatom", "is_unknown": False,
              "embedding": list(_vec(7) + 0.02 * _vec(300 + i)), "verification_state": "HUMAN_VERIFIED"}
             for i in range(6)]
    pattern = _vec(555)
    unknown = [{"id": 100 + i, "label": "Unknown", "is_unknown": True,
                "embedding": list(pattern + 0.01 * _vec(400 + i)), "verification_state": "UNVERIFIED"}
               for i in range(4)]
    sig = novelty.compute_signals(pattern, {"Diatom": 0.2}, 0.2,
                                  novelty.ReferenceIndex.build("hc-v1", known + unknown))
    assert sig["recurrence_similarity"] > 0.9
    d = novelty.decide(sig, is_unknown=True, threshold=0.5, quality_grade="ACCEPTABLE")
    assert d["status"] == "RECURRING_NOVELTY"


def test_low_confidence_alone_does_not_claim_ood():
    """Distance signals must agree; a low score near known material stays UNCERTAIN."""
    base = _vec(7)
    rows = [(i, "Diatom", False, list(base + 0.35 * _vec(500 + i))) for i in range(8)]
    probe = base + 0.36 * _vec(600)
    sig = novelty.compute_signals(probe / np.linalg.norm(probe), {"Diatom": 0.31, "Copepod": 0.29}, 0.31, _index(rows))
    d = novelty.decide(sig, is_unknown=True, threshold=0.5, quality_grade="ACCEPTABLE")
    # a weak score near verified material must never become an OOD claim: it is
    # either UNCERTAIN or, if it sits inside the known region, KNOWN_LOW_CONFIDENCE
    assert d["status"] != "POTENTIAL_OOD"
    assert d["status"] in ("UNCERTAIN", "KNOWN_LOW_CONFIDENCE", "VISUAL_NOVELTY")
    if sig["reference_similarity"] >= novelty.DEFAULT_THRESHOLDS["known_similarity"]:
        assert d["status"] == "KNOWN_LOW_CONFIDENCE"
    elif sig["reference_similarity"] >= novelty.DEFAULT_THRESHOLDS["uncertain_similarity"]:
        assert d["status"] == "UNCERTAIN"


def test_explanation_lists_real_failing_checks():
    sig = novelty.compute_signals(_vec(3), {"Diatom": 0.4, "Copepod": 0.39}, 0.4,
                                  _index([(i, "Diatom", False, list(_vec(7))) for i in range(8)]))
    d = novelty.decide(sig, is_unknown=True, threshold=0.6, quality_grade="MARGINAL")
    ids = {c["id"] for c in d["checks"]}
    assert ids == {"image_quality", "confidence", "margin", "reference", "reference_similarity", "prototype", "density"}
    assert any(not c["passed"] for c in d["checks"])
    assert d["reason"]
    for c in d["checks"]:
        assert c["detail"]  # every check reports the measured value, never a placeholder


def test_thresholds_are_reported_with_the_decision():
    d = novelty.decide(novelty.compute_signals(None, {}, 0.5, None), True, 0.5, None)
    assert set(d["thresholds"]) >= {"known_similarity", "density", "margin", "min_reference"}


# ----------------------------------------------------------------- domain
def test_image_statistics_shape():
    s = domain.image_statistics(make_frame(width=600, height=400, seed=2, n_objects=6))
    assert set(s) == set(domain.STATS)
    assert all(isinstance(v, float) for v in s.values())


def test_domain_needs_a_reference_before_reporting():
    s = domain.image_statistics(make_frame(width=600, height=400, seed=2, n_objects=6))
    out = domain.compare(s, [], None)
    assert out["status"] == "NO_REFERENCE" and out["band"] is None
    assert "at least" in out["recommendation"]


def test_similar_images_report_low_shift():
    stats = [domain.image_statistics(make_frame(width=800, height=600, seed=s, n_objects=10)) for s in range(1, 7)]
    out = domain.compare(stats[-1], stats[:-1], None)
    assert out["status"] == "OK"
    assert out["band"] == "LOW"
    assert out["compatibility"] > 0.5


def test_darkened_image_raises_the_shift_band():
    stats = [domain.image_statistics(make_frame(width=800, height=600, seed=s, n_objects=10)) for s in range(1, 7)]
    dark = make_frame(width=800, height=600, seed=9, n_objects=10)
    dark = (dark.astype(np.float32) * 0.25).astype(np.uint8)
    out = domain.compare(domain.image_statistics(dark), stats, None)
    assert out["band"] in ("MEDIUM", "HIGH")
    assert out["recommendation"]
    assert out["largest_deviation"]["statistic"] in domain.STATS


def test_training_stats_take_priority_over_history():
    stats = [domain.image_statistics(make_frame(width=800, height=600, seed=s, n_objects=8)) for s in range(1, 5)]
    training = {k: {"mean": float(np.mean([s[k] for s in stats])), "std": 1.0} for k in domain.STATS}
    training["n_images"] = 500
    out = domain.compare(stats[0], stats, training)
    assert out["reference"] == "training" and out["reference_count"] == 500


# --------------------------------------------------------------- discovery
def test_pca_projection_is_two_dimensional_and_reports_variance():
    mat = np.vstack([_vec(i, 24) for i in range(20)])
    coords, ratios = disc.pca_2d(mat)
    assert coords.shape == (20, 2)
    assert len(ratios) == 2 and all(0.0 <= r <= 1.0 for r in ratios)


def test_dbscan_finds_separated_groups_and_marks_noise():
    a = np.vstack([_vec(1, 16) + 0.01 * _vec(50 + i, 16) for i in range(6)])
    b = np.vstack([_vec(2, 16) + 0.01 * _vec(60 + i, 16) for i in range(6)])
    outlier = _vec(999, 16)[None, :]
    mat = disc._normalise(np.vstack([a, b, outlier]).astype(np.float32))
    dist = np.clip(1.0 - mat @ mat.T, 0, 2)
    np.fill_diagonal(dist, 0.0)
    labels = disc.dbscan(dist, eps=0.15, min_samples=3)
    assert len(set(int(x) for x in labels if x >= 0)) == 2
    assert labels[-1] == -1  # the isolated point is noise, not forced into a cluster


def test_map_is_unavailable_below_the_minimum():
    payload = disc._compute([], "hc-v1")
    assert payload["available"] is False
    assert payload["points"] == [] and payload["clusters"] == []
    assert "at least" in payload["message"]


def test_novelty_cluster_is_labelled_by_unknown_fraction():
    pattern = _vec(77, 20)
    rows = []
    for i in range(6):
        rows.append({"id": i, "sample_id": f"OI-{i}", "label": "Unknown", "ai_label": "Unknown", "is_unknown": True,
                     "confidence": 0.3, "status": "NOVEL", "novelty": 0.7, "verification_state": "UNVERIFIED", "verified": False,
                     "crop_url": None, "observed_at": "2026-09-01T00:00:00", "location": "X", "model_version": "v",
                     "model_mode": "DEMO", "embedding": list(pattern + 0.01 * _vec(700 + i, 20)), "requires_review": True})
    known = _vec(11, 20)
    for i in range(6):
        rows.append({"id": 100 + i, "sample_id": f"OI-{i}", "label": "Diatom", "ai_label": "Diatom", "is_unknown": False,
                     "confidence": 0.9, "status": "KNOWN", "novelty": 0.1, "verification_state": "UNVERIFIED", "verified": False,
                     "crop_url": None, "observed_at": "2026-09-01T00:00:00", "location": "X", "model_version": "v",
                     "model_mode": "DEMO", "embedding": list(known + 0.01 * _vec(800 + i, 20)), "requires_review": False})
    payload = disc._compute(rows, "hc-v1")
    assert payload["available"] is True
    kinds = {c["kind"] for c in payload["clusters"]}
    assert "novelty" in kinds
    novel = next(c for c in payload["clusters"] if c["kind"] == "novelty")
    assert novel["code"].startswith("N-")
    assert novel["unknown_fraction"] >= 0.6
    assert "not a species" in novel["wording"].lower()
    assert novel["status"] == "REQUIRES EXPERT REVIEW"
    # coordinates are normalised into the unit box for the canvas
    assert all(0.0 <= p["x"] <= 1.0 and 0.0 <= p["y"] <= 1.0 for p in payload["points"])


def test_clusters_never_claim_a_species():
    pattern = _vec(31, 18)
    rows = [{"id": i, "sample_id": "OI-1", "label": "Unknown", "ai_label": "Unknown", "is_unknown": True,
             "confidence": 0.2, "status": "NOVEL", "novelty": 0.8, "verification_state": "UNVERIFIED", "verified": False, "crop_url": None,
             "observed_at": "2026-09-01T00:00:00", "location": None, "model_version": "v", "model_mode": "DEMO",
             "embedding": list(pattern + 0.01 * _vec(900 + i, 18)), "requires_review": True} for i in range(8)]
    payload = disc._compute(rows, "hc-v1")
    text = " ".join(c["wording"] + c["status"] for c in payload["clusters"]).lower()
    assert "species" not in text or "not a species" in text
    assert "new organism" not in text


@pytest.mark.parametrize("n", [0, 1, 3])
def test_small_collections_do_not_pretend_to_cluster(n):
    rows = [{"id": i, "sample_id": "OI-1", "label": "Diatom", "ai_label": "Diatom", "is_unknown": False,
             "confidence": 0.9, "status": "KNOWN", "novelty": None, "verification_state": "UNVERIFIED", "verified": False, "crop_url": None,
             "observed_at": "2026-09-01T00:00:00", "location": None, "model_version": "v", "model_mode": "DEMO",
             "embedding": list(_vec(i, 12)), "requires_review": False} for i in range(n)]
    payload = disc._compute(rows, "hc-v1")
    assert payload["available"] is False


# --------------------------------------------- reference contamination rule
def test_unverified_predictions_are_not_reference_material():
    """The core scientific guarantee: a confident AI prediction that nobody has
    verified must not act as ground truth for the knowledge boundary."""
    base = _vec(7)
    rows = [(i, "Diatom", False, list(base + 0.01 * _vec(100 + i))) for i in range(10)]
    verified = _index(rows)
    unverified = _unverified_index(rows)

    sig_v = novelty.compute_signals(base, {"Diatom": 0.95}, 0.95, verified)
    sig_u = novelty.compute_signals(base, {"Diatom": 0.95}, 0.95, unverified)

    assert sig_v["reference_count"] == 10 and sig_v["reference_similarity"] > 0.9
    # identical embeddings, identical confidence — but nothing is verified
    assert sig_u["reference_count"] == 0
    assert sig_u["reference_similarity"] is None
    assert sig_u["prototype_similarity"] is None

    assert novelty.decide(sig_v, False, 0.5, "ACCEPTABLE")["status"] == "KNOWN"
    d_u = novelty.decide(sig_u, False, 0.5, "ACCEPTABLE")
    assert d_u["status"] == "UNRESOLVED"
    assert d_u["identifying"] is False
    assert "verified reference library" in d_u["reason"].lower()


def test_unverified_observations_still_supply_density_and_recurrence():
    """They are not identity evidence, but they are real facts about the collection."""
    rows = [(i, "Unknown", True, list(_vec(42) + 0.01 * _vec(200 + i))) for i in range(6)]
    idx = _unverified_index(rows)
    sig = novelty.compute_signals(_vec(42), {"Unknown": 0.2}, 0.2, idx)
    assert sig["reference_similarity"] is None      # no identity claim
    assert sig["observation_count"] == 6
    assert sig["neighbour_density"] is not None     # but density is measurable
    assert sig["recurrence_similarity"] > 0.9       # and recurrence is a fact


def test_status_vocabulary_is_complete_and_non_identifying_marked():
    for status, label in novelty.STATUS_LABELS.items():
        assert label and novelty.STATUS_DESCRIPTIONS[status]
    assert set(novelty.NON_IDENTIFYING) <= set(novelty.STATUS_LABELS)
    assert "KNOWN" not in novelty.NON_IDENTIFYING
    assert "KNOWN_LOW_CONFIDENCE" not in novelty.NON_IDENTIFYING


def test_poor_quality_blocks_inference_entirely():
    base = _vec(7)
    rows = [(i, "Diatom", False, list(base + 0.01 * _vec(100 + i))) for i in range(10)]
    sig = novelty.compute_signals(base, {"Diatom": 0.98}, 0.98, _index(rows))
    d = novelty.decide(sig, False, 0.5, "POOR")
    assert d["status"] == "INSUFFICIENT_QUALITY"
    assert d["decision"] == "ABSTAIN" and d["identifying"] is False


def test_known_but_low_confidence_is_its_own_status():
    base = _vec(7)
    rows = [(i, "Diatom", False, list(base + 0.01 * _vec(100 + i))) for i in range(10)]
    sig = novelty.compute_signals(base, {"Diatom": 0.40, "Copepod": 0.38}, 0.40, _index(rows))
    d = novelty.decide(sig, False, 0.5, "ACCEPTABLE")
    assert d["status"] == "KNOWN_LOW_CONFIDENCE"
    assert d["decision"] == "CLASSIFY_LOW_CONFIDENCE"


def test_prototype_distance_is_scaled_by_class_spread():
    base = _vec(7)
    rows = [(i, "Diatom", False, list(base + 0.01 * _vec(100 + i))) for i in range(10)]
    idx = _index(rows)
    assert "Diatom" in idx.prototypes
    near = novelty.compute_signals(base, {"Diatom": 0.9}, 0.9, idx)
    far = novelty.compute_signals(_vec(4321), {"Diatom": 0.9}, 0.9, idx)
    assert near["mahalanobis"] < far["mahalanobis"]


def test_reference_policy_is_stated_with_every_decision():
    d = novelty.decide(novelty.compute_signals(None, {}, 0.5, None), True, 0.5, None)
    assert "unverified model predictions never act as reference" in d["reference_policy"].lower()
