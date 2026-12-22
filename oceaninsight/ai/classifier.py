"""Classification.

* ``PassthroughClassifier`` – used with a trained YOLO model; labels and
  confidences come from the model.
* ``UnknownOnlyClassifier`` – demo mode variant that refuses to guess: every
  detection becomes UNKNOWN (``OI_DEMO_CLASSIFIER=unknown_only``).
* ``MorphologyHeuristicClassifier`` – demo mode default.  A small, fully
  transparent rule set that suggests a morphotype from shape descriptors
  (aspect ratio, circularity, solidity, relative size).  Confidence is capped
  at 0.72 and every output is tagged ``source="demo_heuristic"`` so the UI,
  database and reports can label it as such.

  The heuristic ranges are illustrative engineering defaults, NOT validated
  taxonomic criteria.  They exist so the end-to-end workflow (known/unknown
  decision, counting, unknown tracking) can be exercised without a trained
  model.  Replace with a trained model for any scientific use.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

KNOWN_CLASSES = ["Diatom", "Copepod", "Dinoflagellate", "Cyanobacteria", "Other"]
UNKNOWN_LABEL = "Unknown"


@dataclass
class ClassificationResult:
    label: str
    confidence: float
    source: str
    morphotype: str | None = None
    scores: dict = field(default_factory=dict)


class BaseClassifier:
    name = "base"
    version = "0"
    source = "none"

    def classify(self, crop_bgr: np.ndarray | None, shape_features: dict,
                 label: str | None = None, confidence: float | None = None) -> ClassificationResult:
        raise NotImplementedError


class PassthroughClassifier(BaseClassifier):
    name = "passthrough"
    version = "1.0"
    source = "yolo"

    def classify(self, crop_bgr, shape_features, label=None, confidence=None):
        return ClassificationResult(label=label or UNKNOWN_LABEL, confidence=float(confidence or 0.0),
                                    source=self.source, scores={label or UNKNOWN_LABEL: float(confidence or 0.0)})


class UnknownOnlyClassifier(BaseClassifier):
    name = "unknown-only"
    version = "1.0"
    source = "demo_unknown_only"

    def classify(self, crop_bgr, shape_features, label=None, confidence=None):
        return ClassificationResult(label=UNKNOWN_LABEL, confidence=0.0, source=self.source, scores={})


def _membership(x: float, lo: float, hi: float, soft: float) -> float:
    """Trapezoidal membership: 1 inside [lo, hi], linear fall-off over `soft`."""
    if lo <= x <= hi:
        return 1.0
    if x < lo:
        return max(0.0, 1.0 - (lo - x) / soft) if soft > 0 else 0.0
    return max(0.0, 1.0 - (x - hi) / soft) if soft > 0 else 0.0


# (class, morphotype, {feature: (lo, hi, soft)})
_PROTOTYPES: list[tuple[str, str, dict[str, tuple[float, float, float]]]] = [
    ("Cyanobacteria", "filamentous", {
        "aspect_ratio": (4.0, 60.0, 1.5), "solidity": (0.30, 1.0, 0.15), "circularity": (0.0, 0.35, 0.15)}),
    ("Diatom", "pennate", {
        "aspect_ratio": (1.8, 4.5, 0.6), "solidity": (0.78, 1.0, 0.12), "circularity": (0.25, 0.85, 0.15)}),
    ("Diatom", "centric", {
        "aspect_ratio": (1.0, 1.35, 0.25), "circularity": (0.72, 1.0, 0.15), "solidity": (0.88, 1.0, 0.10)}),
    ("Dinoflagellate", "thecate", {
        "aspect_ratio": (1.1, 1.9, 0.35), "solidity": (0.55, 0.86, 0.10), "circularity": (0.30, 0.72, 0.15)}),
    ("Copepod", "crustacean", {
        "aspect_ratio": (1.6, 3.4, 0.5), "solidity": (0.30, 0.72, 0.10), "circularity": (0.05, 0.45, 0.12),
        "relative_area": (0.004, 1.0, 0.003)}),
]

MAX_HEURISTIC_CONFIDENCE = 0.72


class MorphologyHeuristicClassifier(BaseClassifier):
    name = "morphology-heuristic"
    version = "1.0"
    source = "demo_heuristic"

    def classify(self, crop_bgr, shape_features, label=None, confidence=None):
        scores: dict[str, float] = {}
        best: tuple[float, str, str] = (0.0, "Other", "unresolved")
        second = 0.0
        for cls, morph, rules in _PROTOTYPES:
            vals = []
            for feat, (lo, hi, soft) in rules.items():
                x = float(shape_features.get(feat, 0.0))
                vals.append(_membership(x, lo, hi, soft))
            score = float(np.prod(vals) ** (1.0 / len(vals))) if vals else 0.0  # geometric mean
            key = f"{cls} ({morph})"
            scores[key] = round(score, 4)
            if score > best[0]:
                second = best[0]
                best = (score, cls, morph)
            elif score > second:
                second = score
        top, cls, morph = best
        if top <= 0.0:
            return ClassificationResult(label="Other", confidence=0.0, source=self.source,
                                        morphotype="unresolved", scores=scores)
        ambiguity = second / top if top > 0 else 1.0
        # blend in measured local contrast so confidence reflects image evidence, not only rule fit
        contrast = float(shape_features.get("contrast", 0.0))
        evidence = 0.7 + 0.3 * min(1.0, contrast / 60.0)
        conf = MAX_HEURISTIC_CONFIDENCE * top * (1.0 - 0.6 * ambiguity) * evidence
        return ClassificationResult(label=cls, confidence=round(float(max(conf, 0.0)), 4),
                                    source=self.source, morphotype=morph, scores=scores)
