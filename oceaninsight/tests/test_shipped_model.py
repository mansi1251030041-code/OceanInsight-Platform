"""Checks on the trained model that ships in ``ai/models``.

They do not re-measure the model (that needs the dataset: ``ai/training/evaluate_classifier.py``).
They check that the registered files belong together, that the published figures
follow from the published confusion matrix, that the documentation quotes exactly
those figures, and that the model answers the bundled example images in this
environment.  Skipped when no model is registered.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ai.domain import STATS
from ai.inference import InferencePipeline
from ai.model_manager import CLASSIFICATION_TASK, ModelManager

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "ai" / "models"
EXAMPLES = ROOT / "docs" / "examples" / "phyto"

pytestmark = pytest.mark.skipif(not (MODELS / "manifest.json").exists(), reason="no model is registered in ai/models")


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def manager() -> ModelManager:
    mm = ModelManager(MODELS)
    mm.load()
    return mm


def test_the_registry_accepts_the_shipped_model(manager, manifest):
    assert manager.mode == "ACTIVE" and manager.is_classifier, f"{manager.reason} {manager.load_error or ''}"
    assert manager.classes == manifest["classes"] and "Unknown" not in manager.classes
    assert manager.classifier.backend_name == "opencv-dnn"          # runs with the core requirements alone
    assert manager.metrics()["test_images"] == manifest["metrics"]["test_images"]


def test_the_weights_are_the_file_that_was_measured(manifest):
    weights = MODELS / manifest["weights_file"]
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == manifest["weights_sha256"]


def test_published_figures_follow_from_the_confusion_matrix(manifest):
    """Accuracy, recall, precision and F1 are recomputed here from the stored matrix."""
    mt = manifest["metrics"]
    classes = manifest["classes"]
    assert mt["split"] == "test" and mt["confusion_matrix"]["labels"] == classes
    cm = np.array(mt["confusion_matrix"]["rows_true_columns_predicted"], dtype=float)
    assert cm.shape == (len(classes), len(classes))
    support, predicted, hit = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
    assert int(cm.sum()) == mt["test_images"] and int(cm.sum() - hit.sum()) == mt["test_errors"]
    assert abs(hit.sum() / cm.sum() - mt["accuracy"]) < 1e-5
    recall, precision = hit / support, hit / np.maximum(predicted, 1)
    f1 = 2 * precision * recall / (precision + recall)
    assert abs(recall.mean() - mt["balanced_accuracy"]) < 1e-5
    assert abs(precision.mean() - mt["macro_precision"]) < 1e-5 and abs(f1.mean() - mt["macro_f1"]) < 1e-5
    for i, c in enumerate(classes):
        row = mt["per_class"][c]
        assert row["support"] == int(support[i])
        assert abs(row["recall"] - recall[i]) < 1e-5 and abs(row["precision"] - precision[i]) < 1e-5


def test_the_test_split_was_larger_than_a_token_sample(manifest):
    ds = manifest["dataset"]["images"]
    assert manifest["metrics"]["test_images"] == ds["test"] >= 1000
    assert ds["train"] + ds["validation"] + ds["test"] == ds["total"]
    assert all(v["support"] >= 50 for v in manifest["metrics"]["per_class"].values())


def test_the_minimum_confidence_is_recorded_with_what_it_does(manifest, manager):
    mt = manifest["metrics"]
    rec = mt["min_confidence"]
    assert rec["value"] == manifest["min_confidence"] == manager.min_confidence and rec["fitted_on"] == "validation split"
    test = rec["test"]
    assert test["given_a_class"] + test["shown_as_unknown"] == test["images"] == mt["test_images"]
    assert test["wrong_labels_shown"] + test["wrong_labels_withheld"] == mt["test_errors"]
    assert abs(test["accuracy_of_those"] - (1 - test["wrong_labels_shown"] / test["given_a_class"])) < 1e-4
    assert rec["validation"]["given_a_class"] >= 0.985 * rec["validation"]["images"]      # about 1% of validation is declined, not more


def test_checks_inside_the_app_are_recorded(manifest):
    """The checks beyond the test split: field mode, non-plankton frames, the domain-shift indicator, how the app reads the images."""
    mt = manifest["metrics"]
    field, outside, domain = mt["field_mode_check"], mt["outside_the_classes_probe"], mt["domain_indicator_check"]
    assert field["organisms"] >= 100 and 0 <= field["one_box_with_the_right_class"] <= field["located_by_the_classical_detector"] <= field["organisms"]
    assert outside["objects"] >= 30 and outside["given_a_class_at_threshold_0.9"] <= outside["given_a_class_at_threshold_0.5"] <= outside["objects"]
    assert outside["given_a_class_by_the_app"] <= outside["given_a_class_at_threshold_0.5"]
    assert sum(b["images"] for b in domain["bands"].values()) == mt["test_images"]
    assert sum(b["errors"] for b in domain["bands"].values()) == mt["test_errors"]
    assert sum(g["images"] for g in domain["quality_grades"].values()) == mt["test_images"]
    stress = mt["stress_test"]
    assert stress["split"] == "validation" and stress["rows"][0]["change"] == "unchanged" and len(stress["rows"]) >= 8
    assert manifest["preprocessing"]["field_crop_margin"]["x"] > 0 and manifest["preprocessing"]["field_crop_margin"]["y"] > 0
    reading = mt["app_reading_check"]
    assert (reading["read_whole_as_one_organism"] + reading["read_whole_but_no_content_found"]
            + reading["searched_for_several_objects"]) == reading["test_images"] == mt["test_images"]


def test_manifest_carries_what_the_app_reads(manifest):
    assert manifest["task"] == CLASSIFICATION_TASK
    assert set(manifest["class_info"]) == set(manifest["classes"])
    assert {v["group"] for v in manifest["class_info"].values()} <= {"Diatom", "Copepod", "Dinoflagellate", "Cyanobacteria", "Other"}
    assert all(k in manifest["image_stats"] for k in STATS) and manifest["image_stats"]["n_images"] >= 1000
    pre = manifest["preprocessing"]
    assert pre["version"] == "roi-v1" and pre["input_size"] >= 64 and pre["min_image_side"] >= 1
    assert manifest["temperature"] > 0 and manifest["limitations"]
    assert len(str(manifest["dataset"]["version"])) <= 48 and len(manifest["model_name"]) <= 96     # database column widths
    check = manifest["export_check"]
    assert check["same_prediction_as_pytorch"] == check["images"]


def test_example_images_get_the_class_of_their_file_name(manager, manifest):
    """Eleven images are not an accuracy measurement. This shows the shipped files work here."""
    images = sorted(EXAMPLES.glob("*.png"))
    assert {p.stem for p in images} == set(manifest["classes"]), (
        "docs/examples/phyto must hold one <class>.png per class of the registered model")
    pipe = InferencePipeline(manager)
    for path in images:
        res = pipe.run(str(path), threshold=0.5)
        assert res.extra["frame_mode"] == "single" and len(res.detections) == 1, path.name
        d = res.detections[0]
        assert d.label == path.stem and (manifest.get("min_confidence") or 0.5) <= d.confidence <= 0.999, (path.name, d.label, d.confidence)
        assert res.threshold == max(0.5, manifest.get("min_confidence") or 0.0)
        assert abs(sum(d.class_scores.values()) - 1.0) < 0.02


def test_documents_quote_the_measured_figures(manifest):
    mt = manifest["metrics"]
    accuracy, macro_f1 = f"{mt['accuracy'] * 100:.2f}%", f"{mt['macro_f1'] * 100:.2f}%"
    images = f"{mt['test_images']:,}"
    for name in ("README.md", "CHANGELOG.md", "ai/models/MODEL_CARD.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert accuracy in text and macro_f1 in text and images in text, (
            f"{name} does not quote the registered model's figures (accuracy {accuracy}, macro-F1 {macro_f1}, "
            f"{images} test images). After registering another model, update the document.")
        assert "{{" not in text, f"{name} still has an unfilled placeholder"


def test_the_evidence_is_in_the_package(manifest):
    evidence = MODELS / "evaluation"
    for name in ("evaluation.json", "confusion_matrix.png", "confusion_matrix.csv", "per_class_metrics.csv",
                 "training_curves.png", "history.csv", "reliability.png", "test_predictions.csv", "dataset_audit.json"):
        assert (evidence / name).exists(), name
    rows = (evidence / "test_predictions.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) - 1 == manifest["metrics"]["test_images"]
    wrong = sum(1 for r in rows[1:] if r.endswith(",0"))
    assert wrong == manifest["metrics"]["test_errors"]
