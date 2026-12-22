"""Generate synthetic brightfield-style microscope frames.

These are NOT real microscope images and are labelled as synthetic wherever
they appear.  They exist so the pipeline can be exercised and tested without
a microscope: pale background, uneven illumination, a few blurred blobs, and
organism-like silhouettes (elongated pennate shapes, radial centric discs,
filament chains, appendaged bodies).

    python data/synthetic.py --out data/samples --count 3 --seed 7
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def _rotate_pts(pts: np.ndarray, angle: float, cx: float, cy: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    out = pts.copy().astype(np.float32)
    out[:, 0], out[:, 1] = (c * (pts[:, 0] - cx) - s * (pts[:, 1] - cy) + cx,
                            s * (pts[:, 0] - cx) + c * (pts[:, 1] - cy) + cy)
    return out


def draw_pennate(img, cx, cy, L, W, angle, color):
    n = 40
    t = np.linspace(0, 2 * math.pi, n)
    pts = np.stack([cx + (L / 2) * np.cos(t), cy + (W / 2) * np.sin(t) * (0.7 + 0.3 * np.abs(np.cos(t)))], 1)
    pts = _rotate_pts(pts, angle, cx, cy).astype(np.int32)
    cv2.fillPoly(img, [pts], color, lineType=cv2.LINE_AA)
    cv2.polylines(img, [pts], True, tuple(max(0, c - 60) for c in color), 2, cv2.LINE_AA)
    for k in np.linspace(-L * 0.4, L * 0.4, 9):  # striae
        p = _rotate_pts(np.array([[cx + k, cy - W * 0.3], [cx + k, cy + W * 0.3]]), angle, cx, cy).astype(np.int32)
        cv2.line(img, tuple(p[0]), tuple(p[1]), tuple(max(0, c - 45) for c in color), 1, cv2.LINE_AA)


def draw_centric(img, cx, cy, r, color):
    cv2.circle(img, (int(cx), int(cy)), int(r), color, -1, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cy)), int(r), tuple(max(0, c - 70) for c in color), 2, cv2.LINE_AA)
    for k in range(12):
        a = k * math.pi / 6
        cv2.line(img, (int(cx + r * 0.25 * math.cos(a)), int(cy + r * 0.25 * math.sin(a))),
                 (int(cx + r * 0.9 * math.cos(a)), int(cy + r * 0.9 * math.sin(a))),
                 tuple(max(0, c - 50) for c in color), 1, cv2.LINE_AA)


def draw_filament(img, cx, cy, length, cell, angle, color):
    n = max(3, int(length / cell))
    for i in range(n):
        d = (i - n / 2) * cell
        x, y = cx + d * math.cos(angle), cy + d * math.sin(angle)
        cv2.circle(img, (int(x), int(y)), int(cell * 0.55), color, -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), int(cell * 0.55), tuple(max(0, c - 60) for c in color), 1, cv2.LINE_AA)


def draw_appendaged(img, cx, cy, L, angle, color):
    body = np.array([[cx - L * 0.5, cy], [cx - L * 0.2, cy - L * 0.22], [cx + L * 0.35, cy - L * 0.12],
                     [cx + L * 0.5, cy], [cx + L * 0.35, cy + L * 0.12], [cx - L * 0.2, cy + L * 0.22]])
    pts = _rotate_pts(body, angle, cx, cy).astype(np.int32)
    cv2.fillPoly(img, [pts], color, lineType=cv2.LINE_AA)
    dark = tuple(max(0, c - 70) for c in color)
    for sgn in (-1, 1):  # antennae + legs
        ant = _rotate_pts(np.array([[cx - L * 0.5, cy], [cx - L * 0.95, cy + sgn * L * 0.35]]), angle, cx, cy).astype(np.int32)
        cv2.line(img, tuple(ant[0]), tuple(ant[1]), dark, 2, cv2.LINE_AA)
        for k in (-0.1, 0.1, 0.3):
            leg = _rotate_pts(np.array([[cx + k * L, cy + sgn * L * 0.15], [cx + k * L - L * 0.1, cy + sgn * L * 0.45]]),
                              angle, cx, cy).astype(np.int32)
            cv2.line(img, tuple(leg[0]), tuple(leg[1]), dark, 1, cv2.LINE_AA)


def make_frame(width: int = 1280, height: int = 960, seed: int = 0, n_objects: int = 22) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    vign = 1.0 - 0.18 * (((xx - width / 2) / (width / 2)) ** 2 + ((yy - height / 2) / (height / 2)) ** 2)
    base = (np.array([212, 218, 222], np.float32)[None, None, :] * vign[..., None]).astype(np.uint8)
    img = np.ascontiguousarray(base)
    # out-of-focus debris
    for _ in range(int(n_objects * 1.5)):
        x, y = rng.integers(0, width), rng.integers(0, height)
        cv2.circle(img, (int(x), int(y)), int(rng.integers(2, 6)), (170, 176, 180), -1, cv2.LINE_AA)
    palette = [(95, 120, 60), (80, 110, 70), (70, 100, 90), (120, 130, 60)]  # olive/green-brown (BGR)
    for _ in range(n_objects):
        kind = rng.choice(["pennate", "centric", "filament", "appendaged"], p=[0.4, 0.25, 0.2, 0.15])
        cx, cy = rng.uniform(60, width - 60), rng.uniform(60, height - 60)
        col = palette[rng.integers(len(palette))]
        ang = rng.uniform(0, math.pi)
        if kind == "pennate":
            draw_pennate(img, cx, cy, rng.uniform(70, 150), rng.uniform(18, 34), ang, col)
        elif kind == "centric":
            draw_centric(img, cx, cy, rng.uniform(22, 45), col)
        elif kind == "filament":
            draw_filament(img, cx, cy, rng.uniform(140, 260), rng.uniform(9, 14), ang, col)
        else:
            draw_appendaged(img, cx, cy, rng.uniform(90, 140), ang, col)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    noise = rng.normal(0, 4, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/samples")
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        p = out / f"synthetic_frame_{i + 1:02d}.png"
        cv2.imwrite(str(p), make_frame(seed=args.seed + i))
        print("wrote", p)


if __name__ == "__main__":
    main()
