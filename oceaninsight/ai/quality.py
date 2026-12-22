"""Image quality intelligence.

Every value here is measured from the uploaded image with standard image
statistics.  Scores are mapped onto 0–1 with explicit, documented reference
ranges chosen for brightfield / darkfield microscopy frames.  They are
engineering quality indicators, not calibrated optical measurements.

    sharpness    edge acutance: strongest gradients divided by the intensity
                 range of the content, measured after a light denoise. This is
                 the inverse of the edge width in pixels, so it does not depend
                 on how many organisms are in the frame and is not inflated by
                 sensor noise (the variance of the Laplacian is both).
    contrast     robust intensity range of the content (0.1-99.9 percentile)
    illumination how close the mean intensity is to mid-range, and how uniform
                 the low-frequency background is across the frame
    noise        median absolute deviation of the high-frequency residual
    resolution   longest side in pixels against a 640 / 2048 px range
    clipping     fraction of pixels saturated at either extreme

The resolution measure asks whether a frame is large enough to find small objects
in.  It does not apply to an image that is read whole as one organism (a
flow-cytometer image is small because the organism is small), so for such an
image ``resolution_applies=False`` leaves it out of the scores, the issues and
the grade.
"""
from __future__ import annotations

import cv2
import numpy as np

REFERENCE = {
    # (poor, excellent) anchors for each raw measurement
    "sharpness": (0.08, 0.30),       # edge acutance = 1 / (2.5 x edge sigma in px): sigma 5 px -> 0.08, 1.3 px -> 0.30
    "contrast": (0.06, 0.40),        # content intensity range as a fraction of full scale
    "noise": (12.0, 2.0),            # residual MAD (lower is better)
    "resolution": (640.0, 2048.0),   # longest side, px
}


#: below this intensity range (grey levels) the frame has no measurable content,
#: so sharpness cannot be assessed at all
MIN_CONTENT_RANGE = 10.0


def _score(value: float, lo: float, hi: float) -> float:
    """Linear map of value onto 0..1 between the poor and excellent anchors."""
    if hi > lo:
        return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))
    return float(np.clip((lo - value) / (lo - hi), 0.0, 1.0))


def assess_quality(img_bgr: np.ndarray, resolution_applies: bool = True) -> dict:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1024.0 / max(h, w))
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())   # kept for the domain-shift statistics
    mean = float(gray.mean())
    rms_contrast = float(gray.std() / (mean + 1e-6))         # kept for the domain-shift statistics

    # noise: residual after a median filter, robust deviation
    residual = gray - cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    noise_mad = float(np.median(np.abs(residual - np.median(residual))) * 1.4826)

    # Content-normalised, noise-robust sharpness and contrast.
    #   smooth    light Gaussian denoise so sensor noise does not read as detail
    #   rng       0.1-99.9 percentile intensity range = how strongly content differs from background
    #   edge      mean of the strongest 0.1% of gradient magnitudes = slope of the sharpest edges
    #   acutance  edge / rng = 1 / edge width: independent of how MANY objects are present
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.0)
    lo_p, hi_p = np.percentile(smooth, [0.1, 99.9])
    content_range = float(hi_p - lo_p)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    mag = np.hypot(gx, gy).ravel()
    top = max(50, mag.size // 1000)
    edge_strength = float(np.partition(mag, -top)[-top:].mean())
    has_content = content_range >= max(MIN_CONTENT_RANGE, 3.0 * noise_mad)
    acutance = float(edge_strength / content_range) if has_content else 0.0
    range_frac = (content_range / 255.0) if has_content else 0.0

    # illumination: closeness to mid-range and background uniformity
    bg = cv2.GaussianBlur(gray, (0, 0), max(4.0, min(h, w) * scale / 12.0))
    uniformity = float(1.0 - np.clip(bg.std() / (bg.mean() + 1e-6), 0.0, 1.0))
    mid = float(1.0 - min(1.0, abs(mean - 128.0) / 128.0))
    illumination = 0.5 * mid + 0.5 * uniformity

    clip_low = float((gray <= 2).mean())
    clip_high = float((gray >= 253).mean())
    clipping = clip_low + clip_high

    scores = {
        "sharpness": _score(acutance, *REFERENCE["sharpness"]),
        "contrast": _score(range_frac, *REFERENCE["contrast"]),
        "illumination": float(np.clip(illumination, 0.0, 1.0)),
        "noise": _score(noise_mad, *REFERENCE["noise"]),
        "resolution": _score(float(max(h, w)), *REFERENCE["resolution"]) if resolution_applies else None,
    }
    overall = float(np.mean([v for v in scores.values() if v is not None]))

    issues: list[str] = []
    if not has_content:
        issues.append("no measurable content in the frame (empty field or lens covered)")
    elif scores["sharpness"] < 0.3:
        issues.append("image appears soft or out of focus")
    if scores["contrast"] < 0.3:
        issues.append("low contrast between organisms and background")
    if uniformity < 0.6:
        issues.append("uneven illumination across the field")
    if mean < 40:
        issues.append("frame is very dark")
    elif mean > 215:
        issues.append("frame is very bright")
    if scores["noise"] < 0.3:
        issues.append("high sensor noise")
    if clipping > 0.05:
        issues.append(f"{clipping * 100:.0f}% of pixels are clipped")
    if resolution_applies and max(h, w) < 640:
        issues.append("low resolution limits small-object detection")

    # Sharpness and contrast decide whether organisms are visible at all; a high
    # score on resolution or illumination cannot compensate for their absence, so
    # they gate the grade rather than being averaged into it.
    critical = min(scores["sharpness"], scores["contrast"])
    if critical < 0.15:
        grade = "POOR"
    elif overall >= 0.62 and critical >= 0.3:
        grade = "ACCEPTABLE"
    elif overall >= 0.4 and critical >= 0.2:
        grade = "MARGINAL"
    else:
        grade = "POOR"

    result = {
        "grade": grade,
        "overall": round(overall, 3),
        "scores": {k: (round(v, 3) if v is not None else None) for k, v in scores.items()},
        "raw": {
            "width": int(w), "height": int(h), "laplacian_variance": round(lap_var, 2),
            "edge_acutance": round(acutance, 4), "content_range": round(content_range, 1),
            "rms_contrast": round(rms_contrast, 4), "mean_intensity": round(mean, 1),
            "background_uniformity": round(uniformity, 3), "noise_mad": round(noise_mad, 2),
            "clipped_fraction": round(clipping, 4),
        },
        "issues": issues,
        "method": "Edge acutance (strongest gradients / content intensity range, after a sigma-1 denoise), "
                  "robust content range, low-frequency uniformity, median-residual MAD, pixel clipping; "
                  "linear scoring against fixed engineering reference ranges.",
    }
    if not resolution_applies:
        result["not_rated"] = {"resolution": "not rated: the image is read whole as one organism, so its size does not limit detection"}
    return result
