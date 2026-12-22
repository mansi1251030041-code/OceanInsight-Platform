"""Unit tests for the AI modules (no database)."""
from __future__ import annotations

import numpy as np

from ai.classifier import MorphologyHeuristicClassifier, UnknownOnlyClassifier
from ai.detector import ClassicalDetector
from ai.feature_extractor import HandcraftedEmbedder, cosine_similarity
from ai.model_manager import ModelManager
from ai.preprocessing import preprocess
from data.synthetic import make_frame


def test_classical_detector_finds_objects():
    frame = make_frame(width=800, height=600, seed=5, n_objects=10)
    pre = preprocess(frame)
    assert pre.polarity == "brightfield"
    dets = ClassicalDetector().detect(pre)
    assert 4 <= len(dets) <= 40
    for d in dets:
        assert d.x2 > d.x1 and d.y2 > d.y1 and 0 <= d.objectness <= 1
        assert "aspect_ratio" in d.shape_features


def test_blank_frame_yields_no_detections():
    blank = np.full((400, 400, 3), 210, np.uint8)
    dets = ClassicalDetector().detect(preprocess(blank))
    assert len(dets) == 0


def test_heuristic_classifier_is_capped_and_labelled():
    clf = MorphologyHeuristicClassifier()
    r = clf.classify(None, {"aspect_ratio": 10.0, "solidity": 0.8, "circularity": 0.1, "relative_area": 0.001, "contrast": 50})
    assert r.label == "Cyanobacteria" and r.source == "demo_heuristic" and r.confidence <= 0.72
    r2 = clf.classify(None, {"aspect_ratio": 1.0, "solidity": 0.97, "circularity": 0.9, "relative_area": 0.001, "contrast": 50})
    assert r2.label == "Diatom" and r2.morphotype == "centric"


def test_unknown_only_classifier():
    r = UnknownOnlyClassifier().classify(None, {"aspect_ratio": 3})
    assert r.label == "Unknown" and r.confidence == 0.0


def test_embedder_similarity_properties():
    emb = HandcraftedEmbedder()
    frame = make_frame(width=600, height=500, seed=9, n_objects=6)
    dets = ClassicalDetector().detect(preprocess(frame))
    assert len(dets) >= 2
    crops = [frame[d.y1:d.y2, d.x1:d.x2] for d in dets[:2]]
    a, b = emb.embed(crops[0]), emb.embed(crops[1])
    assert a.shape == (emb.dim,) and abs(np.linalg.norm(a) - 1.0) < 1e-4
    assert cosine_similarity(a, a) > 0.999
    # a rotated copy of the same crop stays highly similar (orientation normalisation)
    rot = np.ascontiguousarray(np.rot90(crops[0]))
    assert cosine_similarity(a, emb.embed(rot)) > 0.8
    assert cosine_similarity(a, b) < 0.999


def test_model_manager_refuses_weights_without_manifest(tmp_path):
    (tmp_path / "yolov8n.pt").write_bytes(b"not really weights")
    mm = ModelManager(tmp_path)
    mm.load()
    assert mm.mode == "DEMO" and "manifest" in mm.reason.lower()
    assert mm.metrics() is None


def test_model_manager_rejects_wrong_task(tmp_path):
    (tmp_path / "manifest.json").write_text('{"task": "coco_detection", "weights_file": "x.pt", "classes": ["a"]}')
    (tmp_path / "x.pt").write_bytes(b"x")
    mm = ModelManager(tmp_path)
    mm.load()
    assert mm.mode == "DEMO" and "task" in mm.reason
