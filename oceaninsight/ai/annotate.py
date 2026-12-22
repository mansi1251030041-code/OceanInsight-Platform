"""Draw detection overlays on the original frame (server-side analysed image)."""
from __future__ import annotations

import cv2
import numpy as np

CLASS_COLORS_HEX = {
    "Diatom": "#3ddc84",
    "Copepod": "#4f8ef7",
    "Dinoflagellate": "#b06bff",
    "Cyanobacteria": "#ff8a3d",
    "Other": "#5ec8c0",
    "Unknown": "#ffd43b",
}


def whole_percent(confidence: float) -> int:
    """Confidence as a whole percentage. Anything short of exactly 1 is never rounded up to 100."""
    return 100 if confidence >= 1.0 else min(99, int(round(confidence * 100)))


def hex_to_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def draw_annotations(image_bgr: np.ndarray, detections: list[dict], footer: str | None = None,
                     colors: dict[str, str] | None = None) -> np.ndarray:
    """``colors`` adds the colours of a registered model's classes to the built-in ones."""
    palette = {**(colors or {}), **CLASS_COLORS_HEX}
    out = image_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.45, min(1.6, max(h, w) / 1400.0))
    thickness = max(1, int(round(2 * scale)))
    font, fscale = cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale
    for d in detections:
        label = d.get("label") or "Unknown"
        color = hex_to_bgr(palette.get(label, CLASS_COLORS_HEX["Other"]))
        x1, y1, x2, y2 = int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
        # corner accents
        c = max(4, int(min(x2 - x1, y2 - y1) * 0.18))
        for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(out, (px, py), (px + dx * c, py), color, thickness + 1, cv2.LINE_AA)
            cv2.line(out, (px, py), (px, py + dy * c), color, thickness + 1, cv2.LINE_AA)
        conf = d.get("confidence")
        text = f"{label} {whole_percent(conf)}%" if conf is not None else label
        (tw, th), base = cv2.getTextSize(text, font, fscale, 1)
        ty = y1 - 4 if y1 - th - 8 > 0 else y2 + th + 6
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 6, ty + base - 2), color, -1)
        cv2.putText(out, text, (x1 + 3, ty - 1), font, fscale, (10, 14, 30), 1, cv2.LINE_AA)
    # provenance strip: which engine produced the overlay
    if not footer:
        return out
    strip_h = max(18, int(22 * scale))
    strip = np.zeros((strip_h, w, 3), np.uint8); strip[:] = (20, 13, 7)
    cv2.putText(strip, footer, (8, int(strip_h * 0.7)), font, 0.42 * scale, (197, 230, 62), 1, cv2.LINE_AA)
    return np.vstack([out, strip])


def draw_single_organism(image_bgr: np.ndarray, detection: dict | None, footer: str | None = None,
                         colors: dict[str, str] | None = None, min_side: int = 420) -> np.ndarray:
    """Analysed image for a frame that was read as ONE organism.

    Single-organism images are often very small (a flow-cytometer image can be
    100 x 50 px).  A box and a text label drawn into such an image would cover the
    organism, so the label goes in a band above it and a small image is enlarged
    by a whole-number factor.  The pixels of the organism are not altered otherwise.
    """
    palette = {**(colors or {}), **CLASS_COLORS_HEX}
    h, w = image_bgr.shape[:2]
    k = max(1, int(np.ceil(min_side / float(max(h, w)))))
    body = cv2.resize(image_bgr, (w * k, h * k), interpolation=cv2.INTER_CUBIC) if k > 1 else image_bgr.copy()
    bw = max(body.shape[1], 360)
    if bw > body.shape[1]:                              # a very narrow image still needs room for the text
        pad = np.full((body.shape[0], bw, 3), 255, np.uint8)
        x0 = (bw - body.shape[1]) // 2
        pad[:, x0:x0 + body.shape[1]] = body
        body = pad
    font = cv2.FONT_HERSHEY_SIMPLEX
    label = (detection or {}).get("label") or "No organism found"
    conf = (detection or {}).get("confidence")
    color = hex_to_bgr(palette.get(label, CLASS_COLORS_HEX["Other"]))
    text = f"{label}  {whole_percent(conf)}%" if (detection and conf is not None) else label
    fscale = 0.5
    while fscale > 0.3 and cv2.getTextSize(text, font, fscale, 1)[0][0] > bw - 34:
        fscale -= 0.02
    band = np.zeros((28, bw, 3), np.uint8); band[:] = (20, 13, 7)
    cv2.rectangle(band, (8, 8), (20, 20), color, -1)
    cv2.putText(band, text, (28, 19), font, fscale, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.rectangle(body, (0, 0), (bw - 1, body.shape[0] - 1), color, 2)
    parts = [band, body]
    if footer:
        strip = np.zeros((20, bw, 3), np.uint8); strip[:] = (20, 13, 7)
        fs = 0.36
        while fs > 0.24 and cv2.getTextSize(footer, font, fs, 1)[0][0] > bw - 12:
            fs -= 0.02
        cv2.putText(strip, footer, (6, 14), font, fs, (197, 230, 62), 1, cv2.LINE_AA)
        parts.append(strip)
    return np.vstack(parts)

