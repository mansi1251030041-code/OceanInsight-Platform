"""The analysis pipeline (pure compute, no database access).

    image -> preprocessing -> detection -> classification -> confidence
          -> known/unknown decision -> counting -> feature extraction

Historical matching and storage are performed by the backend service, which
owns the database session.  ``progress`` callbacks let the service persist
stage state so the UI can show live progress.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from ai.annotate import draw_annotations, draw_single_organism
from ai.classifier import KNOWN_CLASSES, UNKNOWN_LABEL
from ai.model_manager import ModelManager
from ai.preprocessing import load_image, preprocess
from ai.quality import assess_quality
from ai.domain import image_statistics

ProgressCb = Callable[[str, str, float | None], None]  # (stage, status, ms)

STAGES = ["validation", "preprocessing", "detection", "classification",
          "unknown_analysis", "historical_matching", "storage"]


@dataclass
class PipelineDetection:
    index: int
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    confidence: float
    objectness: float
    is_unknown: bool
    requires_review: bool
    review_reasons: list[str]
    morphotype: str | None
    classification_source: str
    class_scores: dict
    shape_features: dict
    crop: np.ndarray | None = None
    embedding: np.ndarray | None = None

    def as_public_dict(self) -> dict:
        return {
            "index": self.index, "x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2,
            "label": self.label, "confidence": round(self.confidence, 4), "objectness": round(self.objectness, 4),
            "is_unknown": self.is_unknown, "requires_review": self.requires_review,
            "review_reasons": self.review_reasons, "morphotype": self.morphotype,
            "classification_source": self.classification_source,
        }


@dataclass
class PipelineResult:
    detections: list[PipelineDetection]
    analyzed_image: np.ndarray
    stages: list[dict]
    preprocessing: dict
    counts: dict
    mode: str
    model_name: str
    model_version: str
    dataset_version: str | None
    feature_version: str
    classification_source: str
    threshold: float
    total_ms: float
    original_shape: tuple[int, int]
    extra: dict = field(default_factory=dict)


class InferencePipeline:
    def __init__(self, manager: ModelManager, max_detections: int = 300, inference_max_side: int = 1600):
        self.manager = manager
        self.max_detections = max_detections
        self.inference_max_side = inference_max_side

    @staticmethod
    def _crop(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, pad: int = 6, pad_y: int | None = None) -> np.ndarray:
        h, w = img.shape[:2]
        py = pad if pad_y is None else pad_y
        return img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - pad):min(w, x2 + pad)].copy()

    def run(self, image_path: str, threshold: float, progress: ProgressCb | None = None,
            frame_mode: str | None = "auto") -> PipelineResult:
        """Analyse one image.

        ``frame_mode`` only matters when a trained classifier is registered:
        ``"single"`` treats the whole image as one organism, ``"field"`` locates
        organisms first, ``"auto"`` decides from the image size.  The mode that
        was applied is returned in ``result.extra["frame_mode"]``.

        A registered classifier can carry its own minimum confidence.  The
        threshold that is applied is then the larger of the two, and it is the
        one returned in ``result.threshold``.
        """
        t_start = time.perf_counter()
        threshold = max(float(threshold), float(getattr(self.manager.classifier, "min_confidence", 0.0) or 0.0))
        stages: list[dict] = []

        def stage(name: str):
            class _Ctx:
                def __enter__(self_inner):
                    self_inner.t = time.perf_counter()
                    if progress:
                        progress(name, "running", None)
                    return self_inner

                def __exit__(self_inner, exc_type, exc, tb):
                    ms = (time.perf_counter() - self_inner.t) * 1000.0
                    status = "failed" if exc_type else "done"
                    stages.append({"stage": name, "status": status, "ms": round(ms, 1)})
                    if progress:
                        progress(name, status, ms)
                    return False
            return _Ctx()

        # -- preprocessing ----------------------------------------------------
        with stage("preprocessing"):
            original = load_image(image_path)
            pre = preprocess(original, max_side=self.inference_max_side)
            quality = assess_quality(original)
            image_stats = image_statistics(original, quality)

        # -- detection ----------------------------------------------------------
        detector = self.manager.detector
        applied_mode = "field"
        with stage("detection"):
            if getattr(detector, "supports_frame_mode", False):
                applied_mode = detector.resolve_mode(pre, frame_mode)
                raw = detector.detect(pre, max_detections=self.max_detections, frame_mode=applied_mode)
            else:
                raw = detector.detect(pre, max_detections=self.max_detections)
            if applied_mode == "single":
                # frame size says nothing about quality when the whole image is one organism
                quality = assess_quality(original, resolution_applies=False)

        # -- classification + known/unknown decision ----------------------------
        known = {c.lower() for c in KNOWN_CLASSES} | {c.lower() for c in self.manager.classes}
        dets: list[PipelineDetection] = []
        with stage("classification"):
            for i, r in enumerate(raw):
                crop = self._crop(original, r.x1, r.y1, r.x2, r.y2)
                view = crop
                # A classifier trained on single-organism images sees an object from a field with the
                # same border of background its training images have (stored crop and embedding stay as before).
                margin = getattr(self.manager.classifier, "field_margin", None)
                if margin and r.source != "whole_image":
                    view = self._crop(original, r.x1, r.y1, r.x2, r.y2, pad=margin[0], pad_y=margin[1])
                cls = self.manager.classifier.classify(view, r.shape_features, label=r.label, confidence=r.confidence)
                label, conf = cls.label, float(cls.confidence)
                is_unknown = conf < threshold or label.lower() not in known or label == UNKNOWN_LABEL
                if is_unknown:
                    label = UNKNOWN_LABEL
                reasons: list[str] = []
                if is_unknown:
                    reasons.append("below confidence threshold")
                elif conf < threshold + 0.10:
                    reasons.append("borderline confidence")
                if self.manager.group_of(label) == "Cyanobacteria":
                    reasons.append("laboratory verification recommended")
                dets.append(PipelineDetection(
                    index=i, x1=r.x1, y1=r.y1, x2=r.x2, y2=r.y2, label=label, confidence=conf,
                    objectness=float(r.objectness), is_unknown=is_unknown,
                    requires_review=bool(reasons), review_reasons=reasons, morphotype=cls.morphotype,
                    classification_source=cls.source, class_scores=cls.scores,
                    shape_features={k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.shape_features.items()},
                    crop=crop,
                ))

        # -- unknown analysis: feature embeddings for every crop ----------------
        # Every detection is embedded (not only unknowns) so the discovery map
        # and the knowledge-boundary similarity signals can compare an unknown
        # against identified material.
        with stage("unknown_analysis"):
            for d in dets:
                if d.crop is not None and d.crop.size > 0:
                    d.embedding = self.manager.embedder.embed(d.crop)

        # -- counting ---------------------------------------------------------
        counts: dict[str, int] = {}
        groups: dict[str, int] = {}
        for d in dets:
            counts[d.label] = counts.get(d.label, 0) + 1
            g = self.manager.group_of(d.label) or d.label
            groups[g] = groups.get(g, 0) + 1
        total = len(dets)
        unknown = sum(1 for d in dets if d.is_unknown)
        flagged = sum(1 for d in dets if d.requires_review)
        identified = total - unknown
        summary = {
            "total": total, "identified": identified, "unknown": unknown, "flagged": flagged,
            "by_class": counts,
            "by_group": groups,     # trained classes folded into the platform classes (Diatom, Cyanobacteria, ...)
            "mean_confidence": round(float(np.mean([d.confidence for d in dets])), 4) if dets else None,
        }

        colours = {c: v["color"] for c, v in self.manager.class_info.items() if v.get("color")}
        what = "whole image read as one organism" if (applied_mode == "single" and dets) else f"{len(dets)} detections"
        footer = f"OceanInsight  |  {self.manager.engine_label}  |  {what}"
        if applied_mode == "single" and getattr(detector, "supports_frame_mode", False):
            analyzed = draw_single_organism(original, dets[0].as_public_dict() if dets else None, footer=footer, colors=colours)
        else:
            analyzed = draw_annotations(original, [d.as_public_dict() for d in dets], footer=footer, colors=colours)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return PipelineResult(
            detections=dets, analyzed_image=analyzed, stages=stages,
            preprocessing={"polarity": pre.polarity, "scale": round(pre.scale, 4), **pre.stats},
            counts=summary, mode=self.manager.mode, model_name=self.manager.model_name,
            model_version=self.manager.model_version, dataset_version=self.manager.dataset_version,
            feature_version=self.manager.embedder.version, classification_source=self.manager.classifier.source,
            threshold=threshold, total_ms=round(total_ms, 1), original_shape=original.shape[:2],
            extra={"quality": quality, "image_stats": image_stats, "frame_mode": applied_mode},
        )


def encode_png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()
