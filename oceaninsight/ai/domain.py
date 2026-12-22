"""Domain compatibility / domain-shift indicator.

Compares the image-level statistics of a new frame with a reference
distribution and reports how far it sits from it.  Two reference sources:

    training   ``manifest.json`` may carry ``image_stats`` (mean and std of each
               statistic over the training images; ``ai/training/evaluate_classifier.py``
               writes it for a classifier).  Only then is the comparison against
               the *training* domain.
    history    otherwise the reference is the previously analysed samples on
               this installation (needs at least ``MIN_REFERENCE`` of them).

Either way the output is a set of z-scores and a LOW / MEDIUM / HIGH band.
This is a distribution-distance heuristic, not a validated domain-adaptation
model, and the response says which reference was used.
"""
from __future__ import annotations

import cv2
import numpy as np

STATS = ["mean_intensity", "rms_contrast", "sharpness_log", "hue_mean", "saturation_mean", "resolution_log", "noise_mad"]
MIN_REFERENCE = 3


def image_statistics(img_bgr: np.ndarray, quality: dict | None = None) -> dict:
    """Compact statistics vector describing acquisition conditions."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 768.0 / max(h, w))
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    raw = (quality or {}).get("raw", {})
    lap = raw.get("laplacian_variance")
    if lap is None:
        lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    noise = raw.get("noise_mad")
    if noise is None:
        residual = gray - cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
        noise = float(np.median(np.abs(residual - np.median(residual))) * 1.4826)
    return {
        "mean_intensity": round(float(gray.mean()), 3),
        "rms_contrast": round(float(gray.std() / (gray.mean() + 1e-6)), 4),
        "sharpness_log": round(float(np.log1p(lap)), 4),
        "hue_mean": round(float(hsv[:, :, 0].mean()), 3),
        "saturation_mean": round(float(hsv[:, :, 1].mean()), 3),
        "resolution_log": round(float(np.log(max(h, w))), 4),
        "noise_mad": round(float(noise), 3),
    }


def compare(stats: dict, reference: list[dict] | None, training_stats: dict | None) -> dict:
    """Z-scores of ``stats`` against the reference; banded shift indicator."""
    if training_stats and all(k in training_stats for k in STATS):
        ref_mean = {k: float(training_stats[k]["mean"]) for k in STATS}
        ref_std = {k: float(training_stats[k]["std"]) for k in STATS}
        ref_type, n_ref = "training", int(training_stats.get("n_images", 0) or 0)
    elif reference and len(reference) >= MIN_REFERENCE:
        mat = np.asarray([[float(r.get(k, 0.0)) for k in STATS] for r in reference], dtype=np.float64)
        ref_mean = dict(zip(STATS, mat.mean(axis=0)))
        ref_std = dict(zip(STATS, mat.std(axis=0)))
        ref_type, n_ref = "history", int(len(reference))
    else:
        return {
            "status": "NO_REFERENCE", "band": None, "reference": "none",
            "reference_count": len(reference or []),
            "statistics": stats, "z_scores": {},
            "recommendation": f"Domain comparison needs at least {MIN_REFERENCE} previously analysed samples "
                              "(or training image statistics in the model manifest).",
            "method": "z-score distance of image statistics against a reference distribution",
        }
    z = {}
    for k in STATS:
        sd = max(ref_std[k], 1e-6)
        # a floor keeps tiny reference variance from exploding the score
        floor = {"mean_intensity": 6.0, "rms_contrast": 0.03, "sharpness_log": 0.35, "hue_mean": 6.0,
                 "saturation_mean": 8.0, "resolution_log": 0.15, "noise_mad": 1.0}[k]
        z[k] = round(float((stats[k] - ref_mean[k]) / max(sd, floor)), 3)
    mag = float(np.sqrt(np.mean([v * v for v in z.values()])))
    worst = max(z.items(), key=lambda kv: abs(kv[1]))
    band = "LOW" if mag < 1.0 else "MEDIUM" if mag < 2.0 else "HIGH"
    compat = float(np.clip(1.0 - mag / 3.0, 0.0, 1.0))
    names = {"mean_intensity": "brightness", "rms_contrast": "contrast", "sharpness_log": "sharpness",
             "hue_mean": "colour balance", "saturation_mean": "colour saturation",
             "resolution_log": "resolution", "noise_mad": "sensor noise"}
    if band == "LOW":
        rec = f"Acquisition conditions are consistent with the {ref_type} reference; results are comparable."
    else:
        direction = "higher" if worst[1] > 0 else "lower"
        rec = (f"{names[worst[0]].capitalize()} is markedly {direction} than the {ref_type} reference "
               f"(z = {worst[1]:+.1f}). Treat labels and counts with caution and, if possible, "
               f"match illumination, magnification and exposure to earlier samples before comparing them.")
    return {
        "status": "OK", "band": band, "compatibility": round(compat, 3), "magnitude": round(mag, 3),
        "reference": ref_type, "reference_count": n_ref,
        "statistics": stats, "z_scores": z, "largest_deviation": {"statistic": worst[0], "z": worst[1]},
        "recommendation": rec,
        "method": "RMS of per-statistic z-scores; LOW < 1.0 ≤ MEDIUM < 2.0 ≤ HIGH",
    }
