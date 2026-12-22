"""Shared helpers for the classifier scripts: reading the split, the image cache, and metrics.

Nothing here needs PyTorch, so the metrics can be recomputed anywhere.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.roi_classifier import DEFAULT_PREPROCESSING, standardise  # noqa: E402


# ----------------------------------------------------------------------------- dataset
def load_manifest(dataset_dir: Path, parts: list[str] | None = None) -> tuple[list[dict], list[str]]:
    """Rows of ``dataset_manifest.csv`` (usable images only) with an absolute path, and the class list."""
    dataset_dir = Path(dataset_dir)
    manifest = dataset_dir / "dataset_manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"{manifest} not found. Run ai/training/prepare_dataset.py first.")
    if parts:
        roots = {Path(p).resolve().name: Path(p).resolve() for p in parts}
    else:
        roots = {p["name"]: Path(p["path"]) for p in json.loads((dataset_dir / "dataset_roots.json").read_text("utf-8"))["parts"]}
    rows = []
    with open(manifest, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] not in ("train", "val", "test"):
                continue
            if r["part"] not in roots:
                raise SystemExit(f"Part '{r['part']}' is in the manifest but no folder was given for it (use --parts).")
            r["abs_path"] = str(roots[r["part"]] / r["rel_path"])
            r["class_index"] = int(r["class_index"])
            rows.append(r)
    by_index = {r["class_index"]: r["class"] for r in rows}
    classes = [by_index[i] for i in sorted(by_index)]
    if sorted(by_index) != list(range(len(classes))):
        raise SystemExit("Class indices in the manifest are not contiguous.")
    missing = next((r["abs_path"] for r in rows if not os.path.exists(r["abs_path"])), None)
    if missing:
        raise SystemExit(f"Image not found: {missing}\nThe dataset moved since prepare_dataset.py ran: pass --parts.")
    return rows, classes


def read_gray(path: str) -> np.ndarray:
    """8-bit greyscale. ``np.fromfile`` keeps non-ASCII Windows paths working."""
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Image could not be decoded: {path}")
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    return img


def _prep(job) -> np.ndarray:
    path, size, bg, inv = job
    return standardise(read_gray(path), size, bg, inv)


def cached_images(rows: list[dict], size: int, cache_dir: Path, tag: str, pre: dict | None = None,
                  workers: int | None = None) -> np.ndarray:
    """``[N, size, size]`` uint8 array of the standardised images, built once and memory-mapped afterwards."""
    pre = {**DEFAULT_PREPROCESSING, **(pre or {})}
    key = hashlib.sha1(("|".join(r["sha256"] for r in rows) + f"|{size}|{pre['background_target']}|{pre['invert_below']}|{pre['version']}").encode()).hexdigest()[:16]
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{tag}_{size}px_{len(rows)}_{key}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    print(f"  building cache {path.name} ({len(rows):,} images at {size}px) ...", flush=True)
    tmp = path.with_suffix(".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(rows), size, size))
    jobs = [(r["abs_path"], size, int(pre["background_target"]), int(pre["invert_below"])) for r in rows]
    workers = workers or max(1, os.cpu_count() or 1)
    if workers > 1:
        with Pool(workers) as pool:
            for i, img in enumerate(pool.imap(_prep, jobs, chunksize=256)):
                arr[i] = img
    else:
        for i, job in enumerate(jobs):
            arr[i] = _prep(job)
    arr.flush(); del arr
    os.replace(tmp, path)
    return np.load(path, mmap_mode="r")


# ----------------------------------------------------------------------------- metrics
def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    """``cm[i, j]`` = number of images of true class ``i`` predicted as class ``j``."""
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return cm


def classification_metrics(cm: np.ndarray, classes: list[str]) -> dict:
    """Accuracy, balanced accuracy, macro / weighted precision, recall, F1, and per-class figures."""
    cm = np.asarray(cm, dtype=np.float64)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    total = support.sum()
    present = support > 0
    w = support / total if total else support
    return {
        "images": int(total),
        "accuracy": round(float(tp.sum() / total), 6) if total else None,
        "balanced_accuracy": round(float(recall[present].mean()), 6) if present.any() else None,
        "macro_precision": round(float(precision[present].mean()), 6),
        "macro_recall": round(float(recall[present].mean()), 6),
        "macro_f1": round(float(f1[present].mean()), 6),
        "weighted_precision": round(float((precision * w).sum()), 6),
        "weighted_recall": round(float((recall * w).sum()), 6),
        "weighted_f1": round(float((f1 * w).sum()), 6),
        "per_class": {c: {"precision": round(float(precision[i]), 6), "recall": round(float(recall[i]), 6),
                          "f1": round(float(f1[i]), 6), "support": int(support[i]),
                          "predicted": int(predicted[i]), "correct": int(tp[i])}
                      for i, c in enumerate(classes)},
    }


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood (cross-entropy without label smoothing)."""
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.log(p).mean())


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> tuple[float, list[dict]]:
    """ECE with equal-width bins, and the table behind a reliability diagram."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence >= lo) & (confidence <= hi)
        if not m.any():
            continue
        acc, conf, n = float(correct[m].mean()), float(confidence[m].mean()), int(m.sum())
        ece += abs(acc - conf) * n / len(confidence)
        table.append({"from": round(float(lo), 3), "to": round(float(hi), 3), "images": n,
                      "mean_confidence": round(conf, 4), "accuracy": round(acc, 4)})
    return round(float(ece), 5), table


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single temperature that minimises validation cross-entropy (golden-section search on log T)."""
    logits = logits.astype(np.float64)

    def loss(log_t: float) -> float:
        z = logits / np.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-logp[np.arange(len(y)), y].mean())

    a, b = np.log(0.05), np.log(20.0)
    g = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a); fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a); fd = loss(d)
    return round(float(np.exp((a + b) / 2.0)), 4)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
