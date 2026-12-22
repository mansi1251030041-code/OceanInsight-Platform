"""Model lifecycle and transparency.

The platform is in one of two modes:

* ``ACTIVE`` – ``ai/models/manifest.json`` exists, points at a weights file that
  exists, and the model loads.  Two kinds of model can be registered:

  ``task = "marine_microorganism_detection"``
      an Ultralytics YOLO detector that finds and labels objects itself;
  ``task = "marine_microorganism_classification"``
      an image classifier (``ai/roi_classifier.py``).  Objects are still located
      by classical image processing; the classifier names each one.  It is only
      accepted with a measured test accuracy and an intact weights file.

  Metrics shown in the UI are read from the manifest, which the evaluation
  script (``ai/training/evaluate.py`` or ``evaluate_classifier.py``) writes from
  a real run on held-out images.  They are never invented here.
* ``DEMO`` – anything else.  The classical detector localises objects and the
  transparent morphology heuristic (or unknown-only mode) provides provisional
  labels.  The UI names the active engine rather than showing a warning banner:
  every feature works, but no accuracy figure is displayed because none has been
  measured, and reports state that heuristic labels are provisional engineering
  outputs rather than validated taxonomic predictions.

A weights file WITHOUT a manifest is deliberately ignored: a generic
pretrained YOLO checkpoint is not a marine microorganism model.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from ai.classifier import (
    KNOWN_CLASSES,
    BaseClassifier,
    MorphologyHeuristicClassifier,
    PassthroughClassifier,
    UnknownOnlyClassifier,
)
from ai.detector import BaseDetector, ClassicalDetector, FrameAwareDetector, YoloDetector
from ai.feature_extractor import BaseEmbedder, build_embedder
from ai.roi_classifier import RoiClassifier

log = logging.getLogger("oceaninsight.ai.models")

DETECTION_TASK = "marine_microorganism_detection"
CLASSIFICATION_TASK = "marine_microorganism_classification"
SUPPORTED_TASKS = (DETECTION_TASK, CLASSIFICATION_TASK)
REQUIRED_TASK = DETECTION_TASK   # kept for code that imported the old name
DEMO_BANNER = "Classical detection + morphology heuristic — no trained marine model registered"
ACTIVE_BANNER = "Trained marine model active"


class ModelManager:
    def __init__(self, models_dir: Path, demo_classifier: str = "morphology", embedding_backend: str = "handcrafted",
                 classifier_backend: str = "auto", single_max_short_side: int = 320):
        self.models_dir = Path(models_dir)
        self.demo_classifier = demo_classifier
        self.embedding_backend = embedding_backend
        self.classifier_backend = classifier_backend
        self.single_max_short_side = int(single_max_short_side)
        self.mode = "DEMO"
        self.reason = "No trained marine microorganism model registered."
        self.manifest: dict | None = None
        self.load_error: str | None = None
        self.detector: BaseDetector = ClassicalDetector()
        self.classifier: BaseClassifier = self._demo_classifier()
        self.embedder: BaseEmbedder = build_embedder(embedding_backend)
        self.classes: list[str] = list(KNOWN_CLASSES)

    # ------------------------------------------------------------------
    def _demo_classifier(self) -> BaseClassifier:
        if self.demo_classifier.lower() == "unknown_only":
            return UnknownOnlyClassifier()
        return MorphologyHeuristicClassifier()

    def load(self) -> None:
        """Attempt to load a registered model. Safe to call repeatedly."""
        self.mode, self.load_error, self.manifest = "DEMO", None, None
        self.detector, self.classifier = ClassicalDetector(), self._demo_classifier()
        self.classes = list(KNOWN_CLASSES)
        manifest_path = self.models_dir / "manifest.json"
        if not manifest_path.exists():
            weights = [w for pattern in ("*.pt", "*.onnx") for w in self.models_dir.glob(pattern)]
            if weights:
                self.reason = (f"Found {len(weights)} weight file(s) but no manifest.json declaring marine "
                               "training. Refusing to treat them as a marine microorganism model.")
            else:
                self.reason = "No trained marine microorganism model registered (ai/models/manifest.json missing)."
            log.info("Model manager: %s", self.reason)
            return
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            self.reason, self.load_error = "manifest.json could not be parsed.", str(exc)
            return
        self.manifest = manifest
        task = manifest.get("task")
        if task not in SUPPORTED_TASKS:
            self.reason = (f"manifest.task must be '{DETECTION_TASK}' or '{CLASSIFICATION_TASK}' "
                           f"(got {task!r}).")
            return
        weights = self.models_dir / str(manifest.get("weights_file", ""))
        if not weights.exists():
            self.reason = f"Weights file '{weights.name}' referenced by manifest not found."
            return
        classes = manifest.get("classes") or []
        if not classes:
            self.reason = "manifest.classes is empty."
            return
        try:
            if task == CLASSIFICATION_TASK:
                problem = self._classifier_manifest_problem(manifest, weights)
                if problem:
                    self.reason = problem
                    return
                classifier: BaseClassifier = RoiClassifier(
                    weights, classes, preprocessing=manifest.get("preprocessing"),
                    temperature=float(manifest.get("temperature") or 1.0),
                    version=str(manifest.get("model_version", "unknown")), backend=self.classifier_backend,
                    min_confidence=manifest.get("min_confidence"))
                detector: BaseDetector = FrameAwareDetector(ClassicalDetector(), self.single_max_short_side)
            else:
                detector = YoloDetector(str(weights), classes, version=str(manifest.get("model_version", "unknown")))
                classifier = PassthroughClassifier()
            # both parts exist: only now does the engine change
            self.detector, self.classifier = detector, classifier
            self.classes = list(classes)
            self.mode = "ACTIVE"
            self.reason = f"Loaded {manifest.get('model_name', weights.name)} v{manifest.get('model_version', '?')}."
            log.info("Model manager: %s", self.reason)
        except ImportError as exc:
            self.reason, self.load_error = (
                "onnxruntime is not installed. Set OI_CLASSIFIER_BACKEND=auto to run the classifier with OpenCV, "
                "which needs nothing extra."
                if task == CLASSIFICATION_TASK else
                "ultralytics is not installed (pip install -r requirements-ai.txt)."), str(exc)
        except Exception as exc:  # noqa: BLE001
            self.reason, self.load_error = "Model failed to load.", f"{type(exc).__name__}: {exc}"
            log.exception("Model load failed")

    @staticmethod
    def _classifier_manifest_problem(manifest: dict, weights: Path) -> str | None:
        """Why this classifier must not be registered, or ``None``.

        A classifier is accepted only with a measured result on held-out images
        and with the exact weights file that result belongs to.
        """
        metrics = manifest.get("metrics") or {}
        if metrics.get("accuracy") is None or not metrics.get("test_images"):
            return ("manifest.metrics has no measured accuracy. Run ai/training/evaluate_classifier.py: "
                    "a classifier without a test result is not registered.")
        expected = manifest.get("weights_sha256")
        if not expected:
            return "manifest.weights_sha256 is missing, so the metrics cannot be tied to the weights file."
        h = hashlib.sha256()
        with open(weights, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != str(expected).lower():
            return (f"Weights file '{weights.name}' is not the file the manifest was measured on "
                    "(SHA-256 differs). Evaluate and register it again.")
        if "Unknown" in (manifest.get("classes") or []):
            return "'Unknown' must not be a trained class."
        return None

    # ------------------------------------------------------------------
    @property
    def is_active(self) -> bool:
        return self.mode == "ACTIVE"

    @property
    def task(self) -> str | None:
        return (self.manifest or {}).get("task") if self.is_active else None

    @property
    def is_classifier(self) -> bool:
        return self.task == CLASSIFICATION_TASK

    @property
    def class_info(self) -> dict[str, dict]:
        """Group, colour and description of the registered model's classes ({} without one)."""
        if not (self.is_active and self.manifest):
            return {}
        info = self.manifest.get("class_info") or {}
        return {c: dict(info.get(c) or {}) for c in self.classes}

    def group_of(self, label: str | None) -> str | None:
        """The platform class a label belongs to.

        Built-in classes are their own group.  A trained class names its group in
        ``manifest.class_info`` (for example ``Skeletonema_marinoi`` -> ``Diatom``), which
        keeps every rule written for the built-in classes working for trained ones.
        """
        if not label:
            return None
        for c in (*KNOWN_CLASSES, "Unknown"):
            if c.lower() == label.lower():
                return c
        group = (self.class_info.get(label) or {}).get("group")
        return str(group) if group else "Other"

    @property
    def min_confidence(self) -> float | None:
        """Confidence below which the registered classifier does not commit to a class (None: no such floor)."""
        v = getattr(self.classifier, "min_confidence", None) if self.is_classifier else None
        return float(v) if v else None

    @property
    def min_image_side(self) -> int | None:
        """Smallest image side the registered classifier was trained to accept."""
        if self.is_classifier and self.manifest:
            v = (self.manifest.get("preprocessing") or {}).get("min_image_side")
            return int(v) if v else None
        return None

    @property
    def engine_label(self) -> str:
        """Short, honest description of what produced the labels."""
        if self.is_active and self.manifest:
            label = f"{self.manifest.get('model_name', 'marine model')} v{self.manifest.get('model_version', '?')}"
            return f"classical detection + {label}" if self.is_classifier else label
        if self.demo_classifier.lower() == "unknown_only":
            return "classical detection, no labelling"
        return "classical detection + morphology heuristic"

    @property
    def training_image_stats(self) -> dict | None:
        """Per-statistic mean/std of the training images, if the manifest carries them."""
        if self.is_active and self.manifest:
            return self.manifest.get("image_stats")
        return None

    @property
    def banner(self) -> str:
        return ACTIVE_BANNER if self.is_active else DEMO_BANNER

    @property
    def model_name(self) -> str:
        if self.is_active and self.manifest:
            return str(self.manifest.get("model_name", "marine-yolo"))
        return f"demo:{self.detector.name}+{self.classifier.name}"

    @property
    def model_version(self) -> str:
        if self.is_active and self.manifest:
            return str(self.manifest.get("model_version", "unknown"))
        return f"{self.detector.version}/{self.classifier.version}"

    @property
    def dataset_version(self) -> str | None:
        if self.is_active and self.manifest:
            ds = self.manifest.get("dataset") or {}
            return str(ds.get("version")) if ds.get("version") else None
        return None

    def metrics(self) -> dict | None:
        if self.is_active and self.manifest:
            return self.manifest.get("metrics")
        return None

    def status(self) -> dict:
        return {
            "mode": self.mode,
            "task": self.task,
            "banner": self.banner,
            "reason": self.reason,
            "load_error": self.load_error,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "dataset_version": self.dataset_version,
            "detector": {"name": self.detector.name, "version": self.detector.version,
                         "provides_labels": self.detector.provides_labels},
            "classifier": {"name": self.classifier.name, "version": self.classifier.version,
                           "source": self.classifier.source},
            "embedder": {"name": self.embedder.name, "version": self.embedder.version, "dim": self.embedder.dim},
            "classes": self.classes,
            "class_info": self.class_info,
            "frame_modes": ({"default": "auto", "single_max_short_side": self.single_max_short_side}
                            if getattr(self.detector, "supports_frame_mode", False) else None),
            "min_image_side": self.min_image_side,
            "min_confidence": self.min_confidence,
            "runtime": getattr(self.classifier, "backend_name", None),
            "metrics": self.metrics(),
            "manifest": self.manifest,
            # directory NAME only: the API must not reveal absolute paths of the host
            "models_dir": self.models_dir.name,
            "demo_classifier": self.demo_classifier,
            "engine_label": self.engine_label,
            "has_training_image_stats": bool(self.training_image_stats),
            "transparency": (
                "Objects are located by classical image processing and labelled by a trained classifier "
                "registered in manifest.json. The classifier knows only the classes listed here; "
                "an organism of any other kind is forced into one of them unless its confidence is low."
                if self.is_classifier else
                "Labels come from a trained marine model registered in manifest.json."
                if self.is_active else
                "Labels are provisional morphology-heuristic suggestions (or UNKNOWN). "
                "They are not AI predictions and must not be used for scientific conclusions."
            ),
        }
