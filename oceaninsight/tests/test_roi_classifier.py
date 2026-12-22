"""The trained-classifier path: preprocessing, the ONNX runtime, registration rules,
whole-image mode, and the API with a classifier registered.

No trained model is needed here.  ``tests/fixtures/tiny_classifier.onnx`` is a
300-byte stand-in that maps the average brightness of the image to three classes,
so its answers are predictable.  The real, shipped model is checked separately in
``test_shipped_model.py``.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ai.detector import ClassicalDetector, FrameAwareDetector, frame_has_content
from ai.inference import InferencePipeline
from ai.model_manager import CLASSIFICATION_TASK, ModelManager
from ai.preprocessing import preprocess
from ai.roi_classifier import DEFAULT_PREPROCESSING, RoiClassifier, border_median, softmax, standardise
from backend.config import get_settings
from data.synthetic import make_frame
from tests.conftest import encode, upload, wait_completed
from tests.test_frontend import _pdf_text

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_classifier.onnx"
CLASSES = ["Alpha_light", "Beta_mixed", "Gamma_dark"]
CLASS_INFO = {
    "Alpha_light": {"group": "Diatom", "color": "#3ddc84", "description": "fixture class"},
    "Beta_mixed": {"group": "Cyanobacteria", "color": "#ff8a3d", "description": "fixture class"},
    "Gamma_dark": {"group": "Other", "color": "#4fc3f7", "description": "fixture class"},
}


def roi(dark_fraction: float, h: int = 60, w: int = 120, background: int = 186) -> np.ndarray:
    """A single-organism image: grey background, one dark block in the middle."""
    img = np.full((h, w), background, np.uint8)
    n = max(2, int(w * dark_fraction))
    img[10:h - 10, (w - n) // 2:(w + n) // 2] = 20
    return img


def write_model(folder: Path, **changes) -> dict:
    """Register the stand-in network in ``folder``. The metrics are fixture values, not measurements."""
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / FIXTURE.name
    shutil.copy2(FIXTURE, weights)
    manifest = {
        "task": CLASSIFICATION_TASK, "model_name": "tiny-test-classifier", "model_version": "0.0.1",
        "weights_file": weights.name, "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "classes": CLASSES, "class_info": CLASS_INFO,
        "preprocessing": {**DEFAULT_PREPROCESSING, "input_size": 32, "min_image_side": 12},
        "temperature": 1.0,
        "dataset": {"name": "TEST FIXTURE - not a dataset", "version": "fixture"},
        "metrics": {"accuracy": 0.5, "macro_f1": 0.5, "test_images": 4, "split": "test",
                    "per_class": {c: {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 1} for c in CLASSES}},
        "limitations": ["TEST FIXTURE - not a trained model"],
    }
    manifest.update(changes)
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------ preprocessing
def test_standardise_keeps_the_shape_and_fixes_the_background():
    img = roi(0.5, h=40, w=200, background=150)
    out = standardise(img, 64)
    assert out.shape == (64, 64) and out.dtype == np.uint8
    assert abs(border_median(out) - 186) <= 1                      # padding and background are one level
    dark = out < 100
    rows, cols = np.nonzero(dark.any(axis=1))[0], np.nonzero(dark.any(axis=0))[0]
    height, width = rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1
    assert 4.0 < width / height < 6.0                               # the block was 100 x 20: still five to one


def test_standardise_does_not_depend_on_lamp_brightness():
    a = standardise(roi(0.3, background=200), 48)
    b = standardise(np.clip(roi(0.3, background=200).astype(np.float32) * 0.8, 0, 255).astype(np.uint8), 48)
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 2.0


def test_standardise_inverts_a_dark_field():
    bright_on_dark = 255 - roi(0.3)                                 # background 69, block 235
    out = standardise(bright_on_dark, 48)
    assert abs(border_median(out) - 186) <= 1
    assert out[24, 24] < 100                                        # the organism ends up darker than its surroundings


def test_softmax_temperature_changes_confidence_not_the_answer():
    logits = np.array([[2.0, 1.0, 0.0]], np.float32)
    sharp, soft = softmax(logits, 0.5), softmax(logits, 2.0)
    assert sharp.argmax() == soft.argmax() == 0 and sharp[0, 0] > soft[0, 0]
    assert abs(float(sharp.sum()) - 1.0) < 1e-5


# ------------------------------------------------------------------ runtime
def test_classifier_runs_with_opencv_alone():
    clf = RoiClassifier(FIXTURE, CLASSES, {"input_size": 32})
    assert clf.backend_name == "opencv-dnn"
    p = clf.predict_proba([roi(0.02), roi(0.9)])
    assert p.shape == (2, 3) and np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
    light = clf.classify(roi(0.02), {})
    assert light.label == "Alpha_light" and light.source == "cnn_classifier" and 0.8 < light.confidence <= 1.0
    assert set(light.scores) == set(CLASSES)
    assert clf.classify(roi(0.9), {}).label == "Beta_mixed"
    assert clf.classify(np.zeros((0, 0, 3), np.uint8), {}).label == "Unknown"
    # however sure the network is, the app never reports certainty
    sure = RoiClassifier(FIXTURE, CLASSES, {"input_size": 32}, temperature=0.01).classify(roi(0.02), {})
    assert sure.label == "Alpha_light" and sure.confidence == 0.999 and max(sure.scores.values()) == 0.999
    # a colour crop gives the same answer as its grey version
    colour = np.dstack([roi(0.02)] * 3)
    assert np.allclose(clf.predict_proba([colour]), clf.predict_proba([roi(0.02)]), atol=1e-6)


def test_classifier_rejects_a_wrong_class_list():
    with pytest.raises(ValueError, match="outputs"):
        RoiClassifier(FIXTURE, ["only", "two"], {"input_size": 32})
    with pytest.raises(ValueError, match="Unknown"):
        RoiClassifier(FIXTURE, ["a", "b", "Unknown"], {"input_size": 32})
    with pytest.raises(ValueError, match="preprocessing"):
        RoiClassifier(FIXTURE, CLASSES, {"input_size": 32, "version": "roi-v0"})


# ------------------------------------------------------------------ registration
def test_manager_registers_a_classifier(tmp_path):
    write_model(tmp_path)
    mm = ModelManager(tmp_path)
    mm.load()
    assert mm.mode == "ACTIVE" and mm.is_classifier and mm.load_error is None, mm.reason
    assert mm.classifier.source == "cnn_classifier" and mm.detector.supports_frame_mode
    assert mm.classes == CLASSES and mm.min_image_side == 12
    assert mm.group_of("Beta_mixed") == "Cyanobacteria" and mm.group_of("Diatom") == "Diatom"
    assert mm.group_of("never heard of it") == "Other"
    status = mm.status()
    assert status["task"] == CLASSIFICATION_TASK and status["metrics"]["accuracy"] == 0.5
    assert status["frame_modes"]["single_max_short_side"] == 320 and status["runtime"] == "opencv-dnn"
    assert "forced into one of them" in status["transparency"]


def test_manager_refuses_a_classifier_without_a_measured_accuracy(tmp_path):
    write_model(tmp_path, metrics={"accuracy": None, "test_images": 0})
    mm = ModelManager(tmp_path)
    mm.load()
    assert mm.mode == "DEMO" and "no measured accuracy" in mm.reason
    assert mm.metrics() is None and mm.class_info == {}


def test_manager_refuses_weights_the_manifest_was_not_measured_on(tmp_path):
    write_model(tmp_path, weights_sha256="0" * 64)
    mm = ModelManager(tmp_path)
    mm.load()
    assert mm.mode == "DEMO" and "SHA-256" in mm.reason
    write_model(tmp_path, weights_sha256=None)
    mm.load()
    assert mm.mode == "DEMO" and "weights_sha256" in mm.reason


def test_manager_refuses_unknown_as_a_class(tmp_path):
    write_model(tmp_path, classes=["Alpha_light", "Beta_mixed", "Unknown"])
    mm = ModelManager(tmp_path)
    mm.load()
    assert mm.mode == "DEMO" and "Unknown" in mm.reason


def test_an_onnx_file_without_a_manifest_is_not_a_model(tmp_path):
    shutil.copy2(FIXTURE, tmp_path / FIXTURE.name)
    mm = ModelManager(tmp_path)
    mm.load()
    assert mm.mode == "DEMO" and "manifest" in mm.reason.lower()


def test_reload_returns_to_the_classical_engine_when_the_model_is_removed(tmp_path):
    write_model(tmp_path)
    mm = ModelManager(tmp_path)
    mm.load()
    assert mm.mode == "ACTIVE"
    (tmp_path / "manifest.json").unlink()
    (tmp_path / FIXTURE.name).unlink()
    mm.load()
    assert mm.mode == "DEMO" and mm.manifest is None and mm.classes[0] == "Diatom" and not mm.is_classifier


# ------------------------------------------------------------------ whole-image mode
def test_small_image_is_read_as_one_organism():
    det = FrameAwareDetector(ClassicalDetector())
    frame = np.dstack([roi(0.4)] * 3)
    pre = preprocess(frame)
    assert det.resolve_mode(pre, "auto") == "single"
    out = det.detect(pre)
    assert len(out) == 1
    d = out[0]
    assert (d.x1, d.y1, d.x2, d.y2) == (0, 0, 120, 60) and d.source == "whole_image" and 0 < d.objectness <= 1


def test_large_frame_is_searched_for_objects():
    det = FrameAwareDetector(ClassicalDetector())
    pre = preprocess(make_frame(width=800, height=600, seed=5, n_objects=10))
    assert det.resolve_mode(pre, "auto") == "field"
    assert len(det.detect(pre)) == len(ClassicalDetector().detect(pre)) >= 4
    assert det.resolve_mode(pre, "single") == "single"
    whole = det.detect(pre, frame_mode="single")
    assert len(whole) == 1 and (whole[0].x2, whole[0].y2) == (800, 600)


def test_empty_frame_gives_no_detection_in_whole_image_mode():
    blank = np.full((60, 120, 3), 186, np.uint8)
    assert frame_has_content(blank[:, :, 0])[0] is False
    assert FrameAwareDetector().detect(preprocess(blank), frame_mode="single") == []


def test_a_classifier_can_set_its_own_minimum_confidence(tmp_path):
    """Below ``manifest.min_confidence`` the label is Unknown even when the requested threshold is lower."""
    write_model(tmp_path / "plain")
    write_model(tmp_path / "strict", min_confidence=0.97)
    path = tmp_path / "one.png"
    path.write_bytes(encode(roi(0.02)))
    results = {}
    for name in ("plain", "strict"):
        mm = ModelManager(tmp_path / name)
        mm.load()
        assert mm.is_classifier, mm.reason
        results[name] = (mm, InferencePipeline(mm).run(str(path), threshold=0.5))
    plain, strict = results["plain"][1], results["strict"][1]
    conf = plain.detections[0].confidence
    assert 0.5 < conf < 0.97, conf                                      # the stand-in is not that sure of this image
    assert plain.detections[0].label == "Alpha_light" and plain.threshold == 0.5
    assert results["plain"][0].min_confidence is None and results["strict"][0].min_confidence == 0.97
    assert strict.threshold == 0.97 and strict.detections[0].label == "Unknown" and strict.detections[0].is_unknown
    assert strict.detections[0].confidence == conf                      # the number itself is not changed
    assert "below confidence threshold" in strict.detections[0].review_reasons
    # a higher threshold asked for by the user still applies
    assert InferencePipeline(results["strict"][0]).run(str(path), threshold=0.99).threshold == 0.99


def test_frame_size_is_not_rated_for_a_single_organism():
    """A flow-cytometer image is small because the organism is small: that is not a quality defect."""
    from ai.quality import assess_quality

    img = np.dstack([roi(0.3)] * 3)
    as_field, as_one = assess_quality(img), assess_quality(img, resolution_applies=False)
    assert as_field["scores"]["resolution"] == 0.0 and any("low resolution" in i for i in as_field["issues"])
    assert as_one["scores"]["resolution"] is None and not any("resolution" in i for i in as_one["issues"])
    assert "resolution" in as_one["not_rated"] and "not_rated" not in as_field
    assert as_one["overall"] > as_field["overall"]                       # the zero no longer drags the rating down
    assert as_one["raw"] == as_field["raw"]                               # the measurements themselves are the same


def test_pipeline_labels_the_whole_image(tmp_path):
    write_model(tmp_path / "models")
    mm = ModelManager(tmp_path / "models")
    mm.load()
    pipe = InferencePipeline(mm)
    path = tmp_path / "roi.png"
    path.write_bytes(encode(roi(0.02)))
    res = pipe.run(str(path), threshold=0.5)
    assert res.mode == "ACTIVE" and res.extra["frame_mode"] == "single" and res.classification_source == "cnn_classifier"
    assert len(res.detections) == 1
    d = res.detections[0]
    assert d.label == "Alpha_light" and not d.is_unknown and d.embedding is not None
    assert res.counts["by_class"] == {"Alpha_light": 1} and res.counts["by_group"] == {"Diatom": 1}
    assert res.extra["quality"]["scores"]["resolution"] is None and "not_rated" in res.extra["quality"]
    # the organism is not covered: the analysed image is enlarged and the label sits in a band above it
    assert res.analyzed_image.shape[0] > 60 * 3 and res.analyzed_image.shape[1] >= 360
    # below the threshold the platform says Unknown, as with every other engine
    strict = pipe.run(str(path), threshold=0.95)
    assert strict.detections[0].label == "Unknown" and strict.detections[0].is_unknown
    assert strict.counts["by_group"] == {"Unknown": 1}
    # a cyanobacteria-group class keeps the laboratory-verification flag
    path.write_bytes(encode(roi(0.9)))
    cyano = pipe.run(str(path), threshold=0.5).detections[0]
    assert cyano.label == "Beta_mixed" and "laboratory verification recommended" in cyano.review_reasons


# ------------------------------------------------------------------ API with a classifier registered
@pytest.fixture()
def classifier(client):
    """Registers the stand-in classifier in the running app, and removes it again."""
    models = get_settings().models_path
    write_model(models)
    try:
        status = client.post("/api/system/model/reload").json()
        assert status["mode"] == "ACTIVE", status
        yield status
    finally:
        for name in ("manifest.json", FIXTURE.name):
            (models / name).unlink(missing_ok=True)
        assert client.post("/api/system/model/reload").json()["mode"] == "DEMO"


def test_api_classifies_a_single_organism_image(client, classifier):
    r = upload(client, encode(roi(0.02)), "roi.png", location="Flow cytometer")
    assert r.status_code == 202, r.text
    res = wait_completed(client, r.json()["sample_id"])
    assert res["model_mode"] == "ACTIVE" and res["frame_mode"] == "single"
    assert res["model"]["classification_source"] == "cnn_classifier" and res["model"]["name"] == "tiny-test-classifier"
    assert res["counts"]["total"] == 1 and len(res["detections"]) == 1
    d = res["detections"][0]
    assert d["label"] == "Alpha_light" and d["group"] == "Diatom" and d["color"] == "#3ddc84"
    assert (d["x1"], d["y1"], d["x2"], d["y2"]) == (0, 0, 120, 60) and 0.8 < d["confidence"] <= 1.0
    assert set(d["class_scores"]) == set(CLASSES) and d["crop_url"]
    row = res["organism_table"][0]
    assert row["organism"] == "Alpha_light" and row["group"] == "Diatom" and row["count"] == 1


def test_api_threshold_turns_a_weak_label_into_unknown(client, classifier):
    res = wait_completed(client, upload(client, encode(roi(0.03)), "weak.png", threshold=0.95).json()["sample_id"])
    assert res["detections"][0]["label"] == "Unknown" and res["counts"]["unknown"] == 1


def test_api_rules_written_for_platform_classes_still_fire(client, classifier):
    res = wait_completed(client, upload(client, encode(roi(0.9)), "cyano.png").json()["sample_id"])
    d = res["detections"][0]
    assert d["label"] == "Beta_mixed" and d["group"] == "Cyanobacteria" and d["requires_review"]
    assert any(o["id"] == "cyanobacteria_present" for o in res["assessment"]["observations"])
    alerts = client.get("/api/analytics/alerts").json()["items"]
    assert any(a["code"] == "verify_cyanobacteria" and a["sample_id"] == res["sample_id"] for a in alerts)
    assert not any(a["code"] == "demo_mode" for a in alerts)


def test_api_stores_the_threshold_that_was_applied(client):
    """With a model minimum of 0.97 a sample analysed at the default 0.5 is stored with 0.97, and its label is Unknown."""
    models = get_settings().models_path
    write_model(models, min_confidence=0.97)
    try:
        status = client.post("/api/system/model/reload").json()
        assert status["mode"] == "ACTIVE" and status["min_confidence"] == 0.97
        res = wait_completed(client, upload(client, encode(roi(0.02)), "floor.png").json()["sample_id"])
        assert res["confidence_threshold"] == 0.97 and res["detections"][0]["label"] == "Unknown"
        assert res["counts"]["unknown"] == 1 and res["counts"]["identified"] == 0
    finally:
        for name in ("manifest.json", FIXTURE.name):
            (models / name).unlink(missing_ok=True)
        assert client.post("/api/system/model/reload").json()["mode"] == "DEMO"


def test_api_frame_mode_can_be_stated(client, classifier, synthetic_png):
    field = wait_completed(client, upload(client, synthetic_png, "field.png").json()["sample_id"])
    assert field["frame_mode"] == "field" and field["counts"]["total"] >= 4          # 900 x 700: objects are located first
    assert {d["label"] for d in field["detections"]} <= set(CLASSES) | {"Unknown"}
    forced = wait_completed(client, upload(client, synthetic_png, "field_as_one.png", frame_mode="single").json()["sample_id"])
    assert forced["frame_mode"] == "single" and forced["counts"]["total"] == 1
    small = wait_completed(client, upload(client, encode(roi(0.3)), "roi_as_field.png", frame_mode="field").json()["sample_id"])
    assert small["frame_mode"] == "field"
    bad = upload(client, encode(roi(0.3)), "x.png", frame_mode="sideways")
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_frame_mode"


def test_api_accepts_the_small_images_the_classifier_was_trained_on(client, classifier):
    thin = roi(0.3, h=14, w=90)
    thin[:] = 186; thin[4:10, 30:60] = 20
    assert client.get("/api/system/status").json()["limits"]["min_image_side"] == 12
    assert upload(client, encode(thin), "thin.png").status_code == 202
    too_small = upload(client, encode(np.full((10, 90), 186, np.uint8)), "tiny.png")
    assert too_small.status_code == 400 and too_small.json()["error"]["code"] == "bad_dimensions"


def test_api_lists_the_model_classes_and_accepts_them_in_review(client, classifier):
    status = client.get("/api/system/status").json()
    assert status["model"]["task"] == CLASSIFICATION_TASK and status["model"]["metrics"]["test_images"] == 4
    names = [c["name"] for c in status["classes"]]
    assert names.index("Cyanobacteria") < names.index("Alpha_light") < names.index("Other") < names.index("Unknown")
    alpha = next(c for c in status["classes"] if c["name"] == "Alpha_light")
    assert alpha == {"name": "Alpha_light", "group": "Diatom", "color": "#3ddc84", "known": True,
                     "platform_group": "Diatom", "source": "model"}
    res = wait_completed(client, upload(client, encode(roi(0.05)), "review.png").json()["sample_id"])
    det = res["detections"][0]
    r = client.post("/api/reviews", json={"detection_id": det["id"], "action": "relabel", "label": "Gamma_dark",
                                                    "reviewer": "Test Reviewer"})
    assert r.status_code == 201, r.text
    again = client.get(f"/api/samples/{res['sample_id']}").json()["detections"][0]
    assert again["label"] == det["label"] and again["verified_label"] == "Gamma_dark" and again["display_label"] == "Gamma_dark"
    dist = client.get("/api/analytics/distribution").json()
    assert "Alpha_light" in dist["labels"] and dist["colors"][dist["labels"].index("Alpha_light")] == "#3ddc84"


def test_report_names_the_classifier_and_its_limits(client, classifier):
    sid = upload(client, encode(roi(0.02)), "report.png").json()["sample_id"]
    wait_completed(client, sid)
    r = client.post(f"/api/reports/{sid}")
    assert r.status_code == 201, r.text
    text = _pdf_text(client.get(r.json()["download_url"]).content)
    assert "trained classifier tiny-test-classifier" in text
    assert "cannot answer 'none of these'" in text
    assert "whole image read as one organism" in text
    assert "Evaluation metrics, measured on 4 held-out 'test' images" in text
    assert "no trained marine model registered" not in text


@pytest.fixture()
def classical_sample(client, synthetic_png) -> str:
    """A sample analysed by the classical engine. List it before ``classifier`` so it is made first."""
    assert client.get("/api/system/status").json()["model"]["mode"] == "DEMO"
    res = wait_completed(client, upload(client, synthetic_png, "before_the_model.png").json()["sample_id"])
    assert res["model_mode"] == "DEMO"
    return res["sample_id"]


def test_report_does_not_print_metrics_of_another_model(client, classical_sample, classifier):
    """A sample analysed by the classical engine must not be given the classifier's figures."""
    assert client.get("/api/system/status").json()["model"]["mode"] == "ACTIVE"
    r = client.post(f"/api/reports/{classical_sample}")
    assert r.status_code == 201, r.text
    text = _pdf_text(client.get(r.json()["download_url"]).content)
    assert "No evaluation metrics" in text and "held-out" not in text


def test_engine_returns_to_classical_and_says_so(client):
    """The fixture above removed the model again: the app is back on the classical engine."""
    status = client.get("/api/system/status").json()
    assert status["model"]["mode"] == "DEMO" and status["model"]["metrics"] is None and status["model"]["task"] is None
    # ... and the upload limit is the configured one again: the small image the classifier took is refused
    assert status["limits"]["min_image_side"] == 64
    assert upload(client, encode(roi(0.3, h=40, w=90)), "small.png").status_code == 400
    assert not any(c["source"] == "model" for c in status["classes"])
    res = wait_completed(client, upload(client, encode(np.dstack([roi(0.4, h=200, w=300)] * 3)), "classical.png").json()["sample_id"])
    assert res["model_mode"] == "DEMO" and res["frame_mode"] == "field"
    # the classical engine rates the frame size as before
    assert res["image_quality"]["scores"]["resolution"] == 0.0 and "not_rated" not in res["image_quality"]


def test_a_confidence_is_never_rounded_up_to_100(client):
    from ai.annotate import whole_percent

    assert [whole_percent(v) for v in (0.5, 0.994, 0.995, 0.9999, 1.0)] == [50, 99, 99, 99, 100]
    api_js = client.get("/static/js/api.js").text
    assert "Math.min(99, Math.round(" in api_js
    assert "fmt.conf(" in client.get("/static/js/app.js").text and "fmt.conf(" in client.get("/static/js/viewer.js").text


def test_interface_has_the_classifier_wording(client):
    html, js = client.get("/app").text, client.get("/static/js/app.js").text
    assert 'id="frame-mode-field"' in html and 'name="frame_mode"' in html
    assert 'id="s-conf-model-note"' in html and "does not name a class below" in js and "Minimum confidence" in js and 'id="measured-shown"' in js
    for text in ("From the trained classifier", "It knows only its own classes", "Image read as", "What these figures do not cover"):
        assert text in js, text
    assert "setClasses" in client.get("/static/js/api.js").text
