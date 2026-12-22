"""Object detection.

Two implementations share one interface:

* ``ClassicalDetector`` – demo-mode detector. Real image processing
  (illumination normalisation, thresholding, morphology, contour analysis)
  that localises candidate organisms in the uploaded frame.  It assigns NO
  class labels; that is the classifier's job.
* ``YoloDetector`` – wraps an Ultralytics YOLO model that has been trained
  on marine microorganisms and registered in ``ai/models/manifest.json``.
  It returns class labels and confidences straight from the model.

* ``FrameAwareDetector`` – used with a trained *classifier*.  Decides whether
  the upload is one organism (one box around the whole image) or a field of
  several organisms (classical localisation), so the classifier is always shown
  an image of the kind it was trained on.

The pipeline decides which one to use through ``ai.model_manager``.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ai.preprocessing import PreprocessResult

log = logging.getLogger("oceaninsight.ai.detector")


@dataclass
class Detection:
    """A candidate object in ORIGINAL image coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    objectness: float                 # how object-like the region is (0..1)
    label: str | None = None          # set by YOLO, otherwise by the classifier
    confidence: float | None = None   # class confidence (0..1)
    class_scores: dict = field(default_factory=dict)
    shape_features: dict = field(default_factory=dict)
    source: str = "classical_cv"      # "classical_cv" | "yolo"

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def as_dict(self) -> dict:
        return {
            "x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2,
            "objectness": round(self.objectness, 4),
            "label": self.label, "confidence": self.confidence,
            "class_scores": self.class_scores, "shape_features": self.shape_features,
            "source": self.source,
        }


class BaseDetector:
    name = "base"
    version = "0"
    provides_labels = False

    def detect(self, pre: PreprocessResult, max_detections: int = 300) -> list[Detection]:
        raise NotImplementedError


# --------------------------------------------------------------------------
# Classical (demo-mode) detector
# --------------------------------------------------------------------------
def _iou(a: Detection, b: Detection) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union else 0.0


def shape_descriptors(contour: np.ndarray) -> dict:
    """Scale-free shape descriptors used by the heuristic classifier and the embedder."""
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    x, y, w, h = cv2.boundingRect(contour)
    (_cx, _cy), (rw, rh), angle = cv2.minAreaRect(contour) if len(contour) >= 5 else ((0, 0), (w, h), 0.0)
    major, minor = max(rw, rh), max(min(rw, rh), 1e-6)
    circularity = (4.0 * math.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0
    return {
        "area": area,
        "perimeter": perimeter,
        "aspect_ratio": float(major / minor),
        "circularity": float(min(circularity, 1.0)),
        "solidity": float(area / hull_area) if hull_area > 0 else 0.0,
        "extent": float(area / (w * h)) if w * h > 0 else 0.0,
        "orientation_deg": float(angle),
        "major_axis": float(major),
        "minor_axis": float(minor),
    }


class ClassicalDetector(BaseDetector):
    name = "classical-cv"
    version = "1.0"
    provides_labels = False

    #: A candidate must differ measurably from its surroundings in the ORIGINAL
    #: grey image. Illumination flattening and CLAHE amplify faint structure, so
    #: the thresholded mask also contains "halo" regions of plain background
    #: beside real objects, and noise blobs on empty frames. Those have no
    #: contrast and no texture in the original pixels and must not be counted.
    MIN_EVIDENCE = 6.0        # grey levels (0-255)
    NOISE_MULTIPLIER = 3.0    # ... or this many noise standard deviations, whichever is larger

    def __init__(self, min_area_frac: float = 0.00012, max_area_frac: float = 0.30, pad: int = 4,
                 min_evidence: float | None = None):
        self.min_area_frac = min_area_frac
        self.max_area_frac = max_area_frac
        self.pad = pad
        self.min_evidence = self.MIN_EVIDENCE if min_evidence is None else float(min_evidence)
        self.last_stats: dict = {}

    @staticmethod
    def _noise_sigma(gray: np.ndarray) -> float:
        """Robust estimate of pixel noise (median-residual MAD), in grey levels."""
        g = gray.astype(np.float32)
        residual = g - cv2.medianBlur(gray, 3).astype(np.float32)
        return float(np.median(np.abs(residual - np.median(residual))) * 1.4826)

    def _segment(self, enhanced: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
        _t, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        block = max(31, (min(enhanced.shape) // 12) | 1)
        adaptive = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, -6
        )
        mask = cv2.bitwise_and(otsu, adaptive)
        # Guard: if Otsu grabbed most of the frame (very noisy background) fall back to adaptive only
        if mask.mean() / 255.0 > 0.45:
            mask = adaptive
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5, iterations=2)
        # fill interior holes (cell walls are often the only dark part in brightfield)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        return filled

    def detect(self, pre: PreprocessResult, max_detections: int = 300) -> list[Detection]:
        enhanced = pre.enhanced
        h, w = enhanced.shape[:2]
        frame_area = float(h * w)
        min_area = max(36.0, self.min_area_frac * frame_area)
        max_area = self.max_area_frac * frame_area
        mask = self._segment(enhanced)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        hsv = cv2.cvtColor(pre.image, cv2.COLOR_BGR2HSV)
        candidates: list[Detection] = []
        inv = 1.0 / pre.scale
        noise_sigma = self._noise_sigma(pre.gray)
        evidence_floor = max(self.min_evidence, self.NOISE_MULTIPLIER * noise_sigma)
        rejected_no_evidence = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < 4 or bh < 4:
                continue
            feats = shape_descriptors(c)
            # local contrast: object interior vs surrounding ring
            obj_mask = np.zeros((bh, bw), np.uint8)
            cv2.drawContours(obj_mask, [c - [x, y]], -1, 255, thickness=cv2.FILLED)
            ring = cv2.dilate(obj_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) - obj_mask
            patch = pre.gray[y:y + bh, x:x + bw]
            inside = float(patch[obj_mask > 0].mean()) if (obj_mask > 0).any() else 0.0
            outside = float(patch[ring > 0].mean()) if (ring > 0).any() else inside
            contrast = abs(inside - outside)
            # texture excess: translucent organisms can match the background on
            # average while still carrying internal structure (cell walls, ribs)
            in_std = float(patch[obj_mask > 0].std()) if (obj_mask > 0).any() else 0.0
            out_std = float(patch[ring > 0].std()) if (ring > 0).any() else in_std
            texture = max(0.0, in_std - out_std)
            evidence = max(contrast, texture)
            if evidence < evidence_floor:
                rejected_no_evidence += 1
                continue
            hsv_patch = hsv[y:y + bh, x:x + bw][obj_mask > 0]
            feats.update({
                "contrast": float(contrast),
                "texture_excess": float(texture),
                "mean_hue": float(hsv_patch[:, 0].mean()) if len(hsv_patch) else 0.0,
                "mean_saturation": float(hsv_patch[:, 1].mean()) if len(hsv_patch) else 0.0,
                "mean_value": float(hsv_patch[:, 2].mean()) if len(hsv_patch) else 0.0,
                "relative_area": float(area / frame_area),
            })
            objectness = float(np.clip(0.30 + 0.70 * min(1.0, contrast / 55.0), 0.0, 1.0))
            objectness *= 0.6 + 0.4 * min(1.0, feats["solidity"] + 0.25)
            ox1 = int(max(0, (x - self.pad) * inv))
            oy1 = int(max(0, (y - self.pad) * inv))
            ox2 = int(min(pre.original_shape[1], (x + bw + self.pad) * inv))
            oy2 = int(min(pre.original_shape[0], (y + bh + self.pad) * inv))
            candidates.append(Detection(ox1, oy1, ox2, oy2, objectness=round(objectness, 4),
                                        shape_features=feats, source="classical_cv"))

        # greedy NMS on heavily overlapping boxes
        candidates.sort(key=lambda d: d.objectness, reverse=True)
        kept: list[Detection] = []
        for d in candidates:
            if all(_iou(d, k) < 0.55 for k in kept):
                kept.append(d)
            if len(kept) >= max_detections:
                break
        self.last_stats = {"contours": len(contours), "rejected_no_evidence": rejected_no_evidence,
                           "noise_sigma": round(noise_sigma, 3), "evidence_floor": round(evidence_floor, 3),
                           "detections": len(kept)}
        log.debug("ClassicalDetector: %s", self.last_stats)
        return kept


# --------------------------------------------------------------------------
# Whole-image mode for single-organism images (used with a trained classifier)
# --------------------------------------------------------------------------
FRAME_MODES = ("auto", "single", "field")

#: below this intensity range (grey levels) a frame holds no measurable content;
#: the same floor as ``ai.quality.MIN_CONTENT_RANGE``
MIN_CONTENT_RANGE = 10.0


def frame_has_content(gray: np.ndarray) -> tuple[bool, float]:
    """Is there anything in the frame apart from background and sensor noise?

    Same test as ``ai.quality.assess_quality``: the 0.1-99.9 percentile range of
    the lightly smoothed image must exceed 10 grey levels and three noise sigmas.
    """
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.0)
    lo, hi = np.percentile(smooth, [0.1, 99.9])
    content_range = float(hi - lo)
    noise = ClassicalDetector._noise_sigma(gray)
    return content_range >= max(MIN_CONTENT_RANGE, 3.0 * noise), content_range


class FrameAwareDetector(BaseDetector):
    """One box for a single-organism image, classical localisation for a field.

    A classifier trained on single-organism images (an imaging flow cytometer, or
    crops) has to be shown the image the way it was trained: whole.  Running the
    classical detector *inside* such an image cuts chains and colonies into
    pieces, and every piece would then be labelled and counted on its own.

        single   the image is one organism -> one detection covering all of it
        field    a microscope field with several organisms -> classical detection
        auto     ``single`` when the shorter side of the image is below
                 ``single_max_short_side`` pixels, otherwise ``field``

    The automatic rule is a size rule and nothing more, so it can be wrong; the
    upload form and the API (``frame_mode``) let the user state the mode instead.
    A frame with no measurable content yields no detection in either mode.
    """

    name = "classical-cv+whole-image"
    provides_labels = False
    supports_frame_mode = True

    def __init__(self, inner: ClassicalDetector | None = None, single_max_short_side: int = 320):
        self.inner = inner or ClassicalDetector()
        self.version = self.inner.version
        self.single_max_short_side = int(single_max_short_side)

    def resolve_mode(self, pre: PreprocessResult, requested: str | None = "auto") -> str:
        """The mode that will be applied: ``"single"`` or ``"field"``."""
        requested = (requested or "auto").lower()
        if requested in ("single", "field"):
            return requested
        h, w = pre.original_shape
        return "single" if min(h, w) < self.single_max_short_side else "field"

    def detect(self, pre: PreprocessResult, max_detections: int = 300, frame_mode: str | None = "auto") -> list[Detection]:
        if self.resolve_mode(pre, frame_mode) == "field":
            return self.inner.detect(pre, max_detections=max_detections)
        present, content_range = frame_has_content(pre.gray)
        if not present:
            return []
        h, w = pre.original_shape
        # shape of the largest object found inside, when the classical detector finds one;
        # stored for the record, the classifier itself looks at the whole image
        inside = self.inner.detect(pre, max_detections=max_detections)
        feats: dict = {}
        if inside:
            feats = dict(max(inside, key=lambda d: d.area).shape_features)
            objectness = max(d.objectness for d in inside)
        else:
            objectness = float(np.clip(0.30 + 0.70 * min(1.0, content_range / 55.0), 0.0, 1.0))
        feats["content_range"] = round(content_range, 2)
        feats["objects_inside"] = len(inside)
        return [Detection(0, 0, int(w), int(h), objectness=round(float(objectness), 4),
                          shape_features=feats, source="whole_image")]


# --------------------------------------------------------------------------
# YOLO detector (only used when a marine-trained model is registered)
# --------------------------------------------------------------------------
class YoloDetector(BaseDetector):
    name = "ultralytics-yolo"
    provides_labels = True

    def __init__(self, weights_path: str, class_names: list[str], version: str = "unknown", device: str = "cpu"):
        from ultralytics import YOLO  # imported lazily: optional heavy dependency

        self.model = YOLO(weights_path)
        self.class_names = class_names
        self.version = version
        self.device = device
        model_names = list(self.model.names.values()) if hasattr(self.model, "names") else []
        if model_names and [n.lower() for n in model_names] != [n.lower() for n in class_names]:
            raise ValueError(
                "Model class names do not match manifest classes "
                f"(model={model_names}, manifest={class_names})"
            )

    def detect(self, pre: PreprocessResult, max_detections: int = 300) -> list[Detection]:
        results = self.model.predict(pre.image, conf=0.05, verbose=False, device=self.device, max_det=max_detections)
        out: list[Detection] = []
        inv = 1.0 / pre.scale
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                cls_idx = int(box.cls[0]); conf = float(box.conf[0])
                label = self.class_names[cls_idx] if cls_idx < len(self.class_names) else "Other"
                out.append(Detection(
                    int(x1 * inv), int(y1 * inv), int(x2 * inv), int(y2 * inv),
                    objectness=conf, label=label, confidence=conf,
                    class_scores={label: conf}, source="yolo",
                ))
        return out
