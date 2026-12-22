"""Measure a trained classifier on the held-out TEST split, export it, and register it.

This is the only script that produces the figures shown for a classifier.  It
measures the *exported* network through ``ai.roi_classifier.RoiClassifier`` — the
same code, preprocessing and runtime the running app uses — starting from the
original image files, so what is reported is what the app will do.

    python ai/training/evaluate_classifier.py --dataset runs/phyto/dataset --run runs/phyto/train \
        --model-version 1.0.0 --class-info ai/training/class_info_phytoplankton.json --register

Steps:

1. export ``best.pt`` to ONNX and check that the export reproduces PyTorch;
2. fit ONE number, the softmax temperature, on the validation split (so that a
   confidence of 0.9 means "right about nine times in ten" as far as possible);
3. read the test split once and write accuracy, balanced accuracy, precision,
   recall and F1 (macro, weighted, per class), the confusion matrix, calibration,
   what each confidence threshold would turn into "Unknown", and timing;
4. with ``--register``: copy the ONNX file to ``ai/models`` and write
   ``manifest.json``.  Without it nothing in the app changes.

Everything is also written to ``<run>/evaluation``.

The export needs PyTorch; the measurement does not.  To measure in the exact
environment the app runs in (only ``requirements.txt`` plus matplotlib), run the
command once with ``--export-only`` where PyTorch is installed and then with
``--skip-export --register`` in the app's environment.  The test split is read
once, by the measuring run.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, classification_metrics, confusion_matrix, expected_calibration_error, file_sha256,  # noqa: E402
                    fit_temperature, load_manifest, nll, read_gray)

from ai.domain import STATS, image_statistics  # noqa: E402
from ai.model_manager import CLASSIFICATION_TASK  # noqa: E402
from ai.quality import assess_quality  # noqa: E402
from ai.roi_classifier import RoiClassifier, softmax, standardise, to_network_input  # noqa: E402

DEFAULT_PALETTE = ["#4fc3f7", "#3ddc84", "#b06bff", "#ff8a3d", "#ff6b81", "#96e072", "#7c5cff", "#ffb86b",
                   "#38b2ac", "#e8590c", "#c9742f", "#9ad0ec", "#d0a3ff", "#f4978e"]
PLATFORM_GROUPS = ("Diatom", "Copepod", "Dinoflagellate", "Cyanobacteria", "Other")
MIN_CONFIDENCE_QUANTILE = 0.01      # the least certain 1% of validation images are not given a class
LIMITATIONS = [
    "Measured on images from the same collection as the training images. The file names carry no sample or date, "
    "so the split is by image, not by water sample; accuracy on a new sample is expected to be lower.",
    "The classifier knows only the classes listed. It cannot answer 'none of these': any other organism, debris or a "
    "bubble receives the most similar trained class, sometimes with high confidence.",
    "All training images are greyscale single-organism images from one kind of instrument. Images from another "
    "microscope are a different domain and the figures do not apply to them.",
    "The classifier also goes by how large the organism is in the picture. It expects an image framed like its training "
    "images (the organism fills the picture apart from a narrow border) at the same magnification. A looser crop or another "
    "magnification is read as a smaller organism and changes the answers.",
    "A label is a visual classification, not a taxonomic determination. Bloom or toxicity statements need laboratory verification.",
]


# ----------------------------------------------------------------------------- export
def export_onnx(run: Path, out_path: Path) -> dict:
    try:
        import timm
        import torch
    except ImportError as exc:
        raise SystemExit(f"Exporting needs PyTorch and timm ({exc}): pip install -r requirements-ai.txt")
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    model = timm.create_model(ck["arch"], pretrained=False, num_classes=len(ck["classes"]), drop_rate=float(ck.get("drop_rate", 0.0)))
    model.load_state_dict(ck["model"])
    model.eval()
    size = int(ck["preprocessing"]["input_size"])
    dummy = torch.zeros(1, 3, size, size)
    kwargs = dict(input_names=["input"], output_names=["logits"], opset_version=13,
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(model, dummy, str(out_path), dynamo=False, **kwargs)
    except TypeError:                      # PyTorch without the 'dynamo' switch
        torch.onnx.export(model, dummy, str(out_path), **kwargs)
    try:
        import onnx
        onnx.checker.check_model(onnx.load(str(out_path)))
    except ImportError:
        pass
    return {"checkpoint": ck, "torch_model": model, "torch": torch.__version__, "timm": timm.__version__}


def torch_logits(model, prepared: np.ndarray, pre: dict, batch: int = 128) -> np.ndarray:
    import torch

    out = []
    with torch.inference_mode():
        for i in range(0, len(prepared), batch):
            out.append(model(torch.from_numpy(to_network_input(prepared[i:i + batch], pre["mean"], pre["std"]))).numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- helpers
def cv2_version() -> str:
    import cv2

    return cv2.__version__


def run_split(clf: RoiClassifier, rows: list[dict], label: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Logits and labels for a split, read from the ORIGINAL files, plus seconds per image."""
    logits = []
    t0 = time.perf_counter()
    for i in range(0, len(rows), 256):
        logits.append(clf.predict_logits([read_gray(r["abs_path"]) for r in rows[i:i + 256]]))
        if (i // 256) % 8 == 0:
            print(f"  {label}: {min(i + 256, len(rows)):,} / {len(rows):,}", flush=True)
    seconds = time.perf_counter() - t0
    return np.concatenate(logits), np.array([r["class_index"] for r in rows]), seconds / max(1, len(rows))


def threshold_table(conf: np.ndarray, correct: np.ndarray) -> list[dict]:
    rows = []
    for t in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
        keep = conf >= t
        rows.append({"threshold": t, "kept": int(keep.sum()), "kept_fraction": round(float(keep.mean()), 5),
                     "shown_as_unknown": int((~keep).sum()),
                     "accuracy_of_kept": round(float(correct[keep].mean()), 5) if keep.any() else None,
                     "errors_kept": int((~correct[keep]).sum()), "errors_turned_unknown": int((~correct[~keep]).sum()),
                     "correct_turned_unknown": int(correct[~keep].sum())})
    return rows


def image_stats_reference(rows: list[dict], n: int, seed: int) -> dict:
    """Mean and std of the acquisition statistics over a sample of TRAINING images.

    Written to the manifest so the domain-shift indicator compares a new upload with
    the images the model was trained on (docs/DOMAIN_SHIFT.md)."""
    import cv2

    rng = np.random.default_rng(seed)
    pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    values = {k: [] for k in STATS}
    for i in pick:
        bgr = cv2.cvtColor(read_gray(rows[int(i)]["abs_path"]), cv2.COLOR_GRAY2BGR)
        st = image_statistics(bgr, assess_quality(bgr))
        for k in STATS:
            values[k].append(st[k])
    out = {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} for k, v in values.items()}
    out["n_images"] = int(len(pick))
    out["source"] = "random sample of the training split"
    return out


def domain_indicator_check(test_rows: list[dict], classes: list[str], correct: np.ndarray, reference: dict) -> dict:
    """What the app's domain-shift indicator says about the dataset's own TEST images.

    The indicator compares whole-image statistics with the training reference.  In
    single-organism images some of those statistics follow the organism (a long
    filament is a large image, a big dark cell is a dark image), so some ordinary
    images are flagged.  This counts how many, and whether a flag goes with more
    classification errors."""
    import cv2
    from ai.domain import compare

    bands = {b: {"images": 0, "errors": 0} for b in ("LOW", "MEDIUM", "HIGH")}
    grades = {g: {"images": 0, "errors": 0} for g in ("ACCEPTABLE", "MARGINAL", "POOR")}
    flagged = {c: [0, 0] for c in classes}
    reason: dict[str, int] = {}
    for r, ok in zip(test_rows, correct):
        bgr = cv2.cvtColor(read_gray(r["abs_path"]), cv2.COLOR_GRAY2BGR)
        res = compare(image_statistics(bgr, assess_quality(bgr)), None, reference)
        grade = assess_quality(bgr, resolution_applies=False)["grade"]     # as the app rates an image read as one organism
        grades[grade]["images"] += 1
        grades[grade]["errors"] += int(not ok)
        bands[res["band"]]["images"] += 1
        bands[res["band"]]["errors"] += int(not ok)
        flagged[r["class"]][1] += 1
        if res["band"] != "LOW":
            flagged[r["class"]][0] += 1
            k = res["largest_deviation"]["statistic"]
            reason[k] = reason.get(k, 0) + 1
    for b in (*bands.values(), *grades.values()):
        b["accuracy"] = round(1.0 - b["errors"] / b["images"], 5) if b["images"] else None
    share = {c: round(f / max(1, n), 4) for c, (f, n) in flagged.items()}
    return {"what": "the app's domain-shift indicator applied to the test images, with the training images as reference",
            "bands": bands, "quality_grades": grades, "flagged_share_per_class": share,
            "largest_deviation_when_flagged": dict(sorted(reason.items(), key=lambda kv: -kv[1]))}


def app_reading_check(test_rows: list[dict], single_max_short_side: int = 320) -> dict:
    """How the app's detection stage reads each TEST image when the mode is left on 'decide from the image size'.

    The figures in this file are for a whole image read as one organism.  They describe the
    app only for images the app also reads that way, so this counts them."""
    import cv2
    from ai.detector import ClassicalDetector, FrameAwareDetector
    from ai.preprocessing import preprocess

    det = FrameAwareDetector(ClassicalDetector(), single_max_short_side)
    whole = searched = empty = 0
    for r in test_rows:
        pre = preprocess(cv2.cvtColor(read_gray(r["abs_path"]), cv2.COLOR_GRAY2BGR))
        mode = det.resolve_mode(pre, "auto")
        if mode != "single":
            searched += 1
        elif len(det.detect(pre, max_detections=300, frame_mode=mode)) == 1:
            whole += 1
        else:
            empty += 1
    return {"what": "the app's detection stage on every test image, frame mode 'auto'", "single_max_short_side": single_max_short_side,
            "read_whole_as_one_organism": whole, "read_whole_but_no_content_found": empty, "searched_for_several_objects": searched,
            "test_images": len(test_rows)}


def stress_test(clf: RoiClassifier, val_rows: list[dict], classes: list[str], per_class: int = 80, seed: int = 5) -> dict:
    """Accuracy on VALIDATION images altered by code: how much the answer depends on things
    that differ between sessions (lamp, focus, noise, file format, orientation, scale).

    The same number of images per class, so one figure is not dominated by the largest class.
    These are still images of this collection; another instrument is not simulated."""
    import cv2
    from ai.roi_classifier import border_median

    rng = np.random.default_rng(seed)
    pick = []
    for ci in range(len(classes)):
        members = [r for r in val_rows if r["class_index"] == ci]
        pick += [members[int(i)] for i in rng.choice(len(members), size=min(per_class, len(members)), replace=False)]
    images = [read_gray(r["abs_path"]) for r in pick]
    y = np.array([r["class_index"] for r in pick])
    noise_rng = np.random.default_rng(seed + 1)

    def scaled(im, f):
        return np.clip(im.astype(np.float32) * f, 0, 255).astype(np.uint8)

    def noisy(im, sigma):
        return np.clip(im.astype(np.float32) + noise_rng.normal(0.0, sigma, im.shape), 0, 255).astype(np.uint8)

    def jpeg(im, quality):
        return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_GRAYSCALE)

    def half(im):
        return cv2.resize(im, (max(8, im.shape[1] // 2), max(8, im.shape[0] // 2)), interpolation=cv2.INTER_AREA)

    def more_background(im, frac):
        py, px = int(round(im.shape[0] * frac)), int(round(im.shape[1] * frac))
        return cv2.copyMakeBorder(im, py, py, px, px, cv2.BORDER_CONSTANT, value=int(border_median(im)))

    variants = [
        ("unchanged", lambda im: im),
        ("darker lamp (every pixel x 0.7)", lambda im: scaled(im, 0.7)),
        ("brighter lamp (every pixel x 1.25)", lambda im: scaled(im, 1.25)),
        ("out of focus (Gaussian blur, sigma 1.5 px)", lambda im: cv2.GaussianBlur(im, (0, 0), 1.5)),
        ("sensor noise (sigma 8 grey levels)", lambda im: noisy(im, 8.0)),
        ("saved as JPEG, quality 50", lambda im: jpeg(im, 50)),
        ("turned by 90 degrees", lambda im: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)),
        ("half the resolution", half),
        ("organism at three-quarter size in the picture (background added all round)", lambda im: more_background(im, 1.0 / 6.0)),
        ("organism at half size in the picture (background added all round)", lambda im: more_background(im, 0.5)),
    ]
    base_pred, rows = None, []
    for name, fn in variants:
        pred = clf.predict_logits([fn(im) for im in images]).argmax(1)
        if base_pred is None:
            base_pred = pred
        rows.append({"change": name, "accuracy": round(float((pred == y).mean()), 5), "wrong": int((pred != y).sum()),
                     "answers_changed": int((pred != base_pred).sum())})
        print(f"  {name:66s} accuracy {100 * rows[-1]['accuracy']:6.2f}%   answers changed {rows[-1]['answers_changed']}", flush=True)
    return {"what": f"validation images altered by code, {per_class} per class (fewer if the class has fewer)", "images": len(pick),
            "split": "validation", "rows": rows}


def size_only_baseline(train_rows, test_rows) -> float | None:
    """How far image width and height alone get: the bar a real classifier has to clear."""
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        return None
    f = lambda rs: np.array([[float(r["width"]), float(r["height"])] for r in rs])  # noqa: E731
    y = lambda rs: np.array([r["class_index"] for r in rs])  # noqa: E731
    m = RandomForestClassifier(n_estimators=60, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(f(train_rows), y(train_rows))
    return round(float(m.score(f(test_rows), y(test_rows))), 5)


def training_border(rows: list[dict], n: int = 3000, seed: int = 11) -> dict:
    """Median background border, in pixels, around the organism in the TRAINING images.

    Objects cut out of a larger frame are given the same border before they are
    classified (``preprocessing.field_crop_margin``), so that they fill the picture
    the way a training image does."""
    import cv2
    from ai.roi_classifier import border_median

    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for i in rng.choice(len(rows), size=min(n, len(rows)), replace=False):
        g = read_gray(rows[int(i)]["abs_path"])
        mask = np.abs(cv2.GaussianBlur(g, (0, 0), 1.0).astype(np.int16) - border_median(g)) > 14
        yy, xx = np.nonzero(mask)
        if len(xx) < 20:
            continue
        xs.append((g.shape[1] - (xx.max() - xx.min() + 1)) / 2.0)
        ys.append((g.shape[0] - (yy.max() - yy.min() + 1)) / 2.0)
    return {"x": int(round(float(np.median(xs)))), "y": int(round(float(np.median(ys)))), "measured_on_training_images": len(xs)}


def composite_field(rows: list[dict], classes: list[str], seed: int, width: int = 1400, height: int = 1000, level: int = 186):
    """One organism of every class, taken from ``rows``, pasted on one plain canvas.

    This is NOT a microscope field: it is real single-organism images placed apart on an
    even background (each image's own background is scaled to the canvas level first).
    It is the only way to try the 'field' path when the dataset has no field images."""
    import cv2
    from ai.roi_classifier import border_median

    rng = np.random.default_rng(seed)
    canvas = np.full((height, width), level, np.float32)
    boxes, placed = [], []
    for ci, cls in enumerate(classes):
        cand = [r for r in rows if r["class_index"] == ci and int(r["width"]) <= 420]
        if not cand:
            continue
        r = cand[int(rng.integers(len(cand)))]
        g = read_gray(r["abs_path"]).astype(np.float32)
        g *= level / max(1, border_median(g.astype(np.uint8)))
        h, w = g.shape
        for _ in range(400):
            x, y = int(rng.integers(30, width - w - 30)), int(rng.integers(30, height - h - 30))
            if all(x + w + 40 < bx or bx + bw + 40 < x or y + h + 40 < by or by + bh + 40 < y for bx, by, bw, bh in boxes):
                canvas[y:y + h, x:x + w] = g
                boxes.append((x, y, w, h))
                placed.append({"class": cls, "x": x, "y": y, "w": w, "h": h})
                break
    return np.clip(cv2.GaussianBlur(canvas, (0, 0), 0.6), 0, 255).astype(np.uint8), placed


def app_checks(preview: Path, test_rows: list[dict], classes: list[str], out: Path, composites: int = 10) -> dict:
    """Run the app's own pipeline with the model exactly as it will be registered.

    1. the registry must accept the manifest (otherwise registering it would be pointless);
    2. the 'field' path on composites of test images: how many organisms come back as one box
       with the right class;
    3. generated drawings that are not plankton: how often the classifier still names a class.
    """
    import cv2
    from ai.inference import InferencePipeline
    from ai.model_manager import ModelManager
    from data.synthetic import make_frame

    mm = ModelManager(preview)
    mm.load()
    if not mm.is_classifier:
        raise SystemExit(f"The app would not accept this model: {mm.reason} {mm.load_error or ''}")
    pipe = InferencePipeline(mm)
    tmp = out / "_check.png"

    def run(img, mode):
        cv2.imwrite(str(tmp), img)
        return pipe.run(str(tmp), threshold=0.5, frame_mode=mode)

    total = located = one_right = any_right = boxes = 0
    for seed in range(1, composites + 1):
        img, placed = composite_field(test_rows, classes, seed)
        res = run(img, "field")
        boxes += len(res.detections)
        if seed == 1:
            cv2.imwrite(str(out / "field_composite_example.jpg"), res.analyzed_image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        for t in placed:
            hits = [d for d in res.detections if min(d.x2, t["x"] + t["w"]) > max(d.x1, t["x"]) and min(d.y2, t["y"] + t["h"]) > max(d.y1, t["y"])]
            total += 1
            located += bool(hits)
            one_right += len(hits) == 1 and hits[0].label == t["class"]
            any_right += any(d.label == t["class"] for d in hits)
    field = {"what": f"{composites} composites, each with one test-split organism of every class pasted on a plain background; not real microscope fields",
             "organisms": total, "located_by_the_classical_detector": located, "one_box_with_the_right_class": int(one_right),
             "some_box_with_the_right_class": int(any_right), "boxes_drawn": boxes, "confidence_threshold": round(float(res.threshold), 4)}

    from ai.domain import compare

    conf, frame_bands, labelled = [], [], 0
    for seed in (11, 23, 37, 41, 59):
        res = run(make_frame(width=900, height=700, seed=seed, n_objects=14), "field")
        conf += [d.confidence for d in res.detections]
        labelled += sum(1 for d in res.detections if not d.is_unknown)
        # what the domain-shift indicator says about a frame of another kind
        frame_bands.append(compare(res.extra["image_stats"], None, mm.training_image_stats)["band"])
    conf = np.array(conf)
    outside = {"what": "objects found in 5 generated drawings (data/synthetic.py); none of them is plankton, so every class label is wrong",
               "frames": len(frame_bands), "frames_flagged_high_by_the_domain_indicator": frame_bands.count("HIGH"),
               "domain_band_of_each_frame": frame_bands,
               "objects": int(len(conf)), "given_a_class_by_the_app": int(labelled), "threshold_applied_by_the_app": round(float(res.threshold), 4),
               "given_a_class_at_threshold_0.5": int((conf >= 0.5).sum()),
               "given_a_class_at_threshold_0.9": int((conf >= 0.9).sum()),
               "median_confidence": round(float(np.median(conf)), 4) if len(conf) else None}
    tmp.unlink(missing_ok=True)
    return {"field_mode_check": field, "outside_the_classes_probe": outside}


def load_class_info(path: str | None, classes: list[str]) -> dict:
    given = {}
    if path:
        given = {k: v for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items() if not k.startswith("_")}
        unknown = sorted(set(given) - set(classes))
        if unknown:
            raise SystemExit(f"--class-info names classes the model does not have: {unknown}")
    info = {}
    for i, c in enumerate(classes):
        v = dict(given.get(c) or {})
        group = v.get("group") or "Other"
        if group not in PLATFORM_GROUPS:
            raise SystemExit(f"class_info group for '{c}' must be one of {PLATFORM_GROUPS} (got {group!r})")
        info[c] = {"group": group, "color": v.get("color") or DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)],
                   "description": v.get("description") or ""}
    return info


# ----------------------------------------------------------------------------- model card
def model_card(m: dict) -> str:
    """A plain-language description of the registered model. Every figure is read from the manifest."""
    mt, ds, tr, cal = m["metrics"], m["dataset"], m["training"], m["metrics"]["calibration"]
    pct = lambda v: "n/a" if v is None else f"{100 * v:.2f}%"  # noqa: E731
    base = mt["baselines"]
    L = [f"# Model card: {m['model_name']} v{m['model_version']}", "",
         "Written by `ai/training/evaluate_classifier.py` from `manifest.json`. Nothing here is typed by hand, so the",
         "figures below are the figures the app shows.", "",
         "## What it is", "",
         f"- An image classifier for **single-organism phytoplankton images**. It answers: which of its {len(m['classes'])} classes does this image look most like?",
         f"- Network: {m['architecture']}, {(m.get('parameters') or 0) / 1e6:.1f} million parameters, "
         + ("trained from random weights." if tr["initialisation"] == "random"
            else f"started from ImageNet weights (`{tr['initialisation']}`) and fine-tuned."),
         f"- Input: greyscale, background brought to grey level {m['preprocessing']['background_target']}, padded to a square, resized to {m['preprocessing']['input_size']} x {m['preprocessing']['input_size']} px.",
         f"- File: `{m['weights_file']}` (ONNX), SHA-256 `{m['weights_sha256']}`. Run by OpenCV, which the app already installs.",
         "- It does **not** locate organisms. In the app, a small image is classified whole; in a large frame the classical detector finds objects and each one is classified.", "",
         "## Data", "",
         f"- Dataset: {ds.get('name') or 'not stated'}",
         f"- Source: {ds.get('source') or 'not stated'}",
         f"- Licence: {ds.get('licence') or 'not stated'}",
         f"- Citation: {ds.get('citation') or 'not stated'}",
         f"- Images: {ds['images']['total']:,} usable, split {ds['images']['train']:,} training / {ds['images']['validation']:,} validation / {ds['images']['test']:,} test "
         f"(stratified per class, seed {ds['split']['seed']}).",
         f"- Checks before training: {ds['checks']['corrupted_files']} corrupted files, {ds['checks']['duplicate_copies_removed']} duplicate copies, "
         f"{ds['checks']['near_duplicate_pairs']} near-duplicate pairs, {ds['checks']['label_conflicts']} images filed under two classes.",
         f"- Split unit: {ds['split']['split_unit']}.", "",
         "## Results on the test split", "",
         f"Measured on {mt['test_images']:,} test images that were not used for training or for choosing the checkpoint "
         f"({mt['measured_at']}, runtime {mt['runtime']}).", "",
         "| Measure | Value |", "|---|---|",
         f"| Accuracy | {pct(mt['accuracy'])} ({mt['test_errors']} of {mt['test_images']:,} wrong) |",
         f"| Balanced accuracy (mean recall per class) | {pct(mt['balanced_accuracy'])} |",
         f"| Precision, macro average | {pct(mt['macro_precision'])} |",
         f"| Recall, macro average | {pct(mt['macro_recall'])} |",
         f"| F1, macro average | {pct(mt['macro_f1'])} |",
         f"| Precision / recall / F1, weighted by class size | {pct(mt['weighted_precision'])} / {pct(mt['weighted_recall'])} / {pct(mt['weighted_f1'])} |",
         f"| Validation accuracy / macro-F1 (same exported network) | {pct(mt['validation']['accuracy'])} / {pct(mt['validation']['macro_f1'])} |",
         f"| Accuracy on a clean sample of the training split, best epoch | {pct(mt['training'].get('accuracy_on_clean_training_sample'))} |", "",
         *([f"In the app, with the mode left on 'decide from the image size', {mt['app_reading_check']['read_whole_as_one_organism']:,} of the "
            f"{mt['app_reading_check']['test_images']:,} test images are read whole as one organism, which is the reading these figures were "
            f"measured with ({mt['app_reading_check']['searched_for_several_objects']} would be searched for several objects, "
            f"{mt['app_reading_check']['read_whole_but_no_content_found']} would give no detection).", ""] if mt.get("app_reading_check") else []),
         "For comparison, on the same test images:", "",
         f"- always answering the largest class: {pct(base['always_the_largest_class'])};"]
    if base.get("random_forest_on_image_width_and_height_only") is not None:
        L.append(f"- a random forest that sees only the width and height of the image: {pct(base['random_forest_on_image_width_and_height_only'])}.")
    L += ["", "### Per class", "", "| Class | Group | Training images | Test images | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|"]
    for c in m["classes"]:
        v = mt["per_class"][c]
        n_train = ds["images_per_class_by_split"][c]["train"]
        L.append(f"| {c} | {m['class_info'][c]['group']} | {n_train:,} | {v['support']:,} | {pct(v['precision'])} | {pct(v['recall'])} | {pct(v['f1'])} |")
    L += ["", "### Most frequent confusions", "", "| True class | Predicted as | Images | Share of the true class |", "|---|---|---|---|"]
    for c in mt["largest_confusions"][:8]:
        L.append(f"| {c['true']} | {c['predicted']} | {c['images']} | {pct(c['share_of_true_class'])} |")
    L += ["", "## Confidence", "",
          f"The raw network is not calibrated, so one number (temperature {cal['temperature']}) was fitted on the validation split. "
          f"Expected calibration error on the test split: {cal['ece_raw_softmax']:.4f} before, {cal['ece_with_temperature']:.4f} after.", "",
          "What the app's confidence threshold does on the test images (a prediction below the threshold is shown as Unknown):", "",
          "| Threshold | Kept | Accuracy of the kept | Wrong labels kept | Right labels turned Unknown |", "|---|---|---|---|---|"]
    for t in mt["confidence_thresholds"]:
        L.append(f"| {t['threshold']:.2f} | {pct(t['kept_fraction'])} | {pct(t['accuracy_of_kept'])} | {t['errors_kept']} | {t['correct_turned_unknown']} |")
    mc = mt.get("min_confidence")
    if mc and mc["value"] > 0:
        tv, vv = mc["test"], mc["validation"]
        L += ["", f"**The model's own minimum confidence is {mc['value']:.2f}.** Below it the app shows `Unknown` instead of a class, even if "
              "the threshold in Settings is lower (a higher threshold in Settings still applies). "
              f"It is the {mc['rule']}. On the validation images this withheld {vv['wrong_labels_withheld']} wrong labels and {vv['right_labels_withheld']} right ones.", "",
              "What that means on the test images, as the app shows them:", "",
              f"- given a class: {tv['given_a_class']:,} of {tv['images']:,} ({pct(tv['given_a_class_fraction'])}); shown as `Unknown`: {tv['shown_as_unknown']}",
              f"- accuracy of the images given a class: {pct(tv['accuracy_of_those'])} ({tv['wrong_labels_shown']} wrong labels shown)",
              f"- withheld: {tv['wrong_labels_withheld']} labels that would have been wrong and {tv['right_labels_withheld']} that would have been right",
              "", "The accuracy at the top of this page counts every test image by its best guess, including the ones the app shows as `Unknown`."]
    fc, oc = mt.get("field_mode_check"), mt.get("outside_the_classes_probe")
    if fc:
        L += ["", "## Larger frames with several organisms (field mode)", "",
              "The figures above are for one organism per image. In a larger frame the classical detector has to find the "
              "organisms first, and that step is the weak one: it misses thin filaments and cuts chains into pieces.", "",
              f"Check: {fc['what']}.", "",
              f"- organisms placed: {fc['organisms']}",
              f"- located at all: {fc['located_by_the_classical_detector']}",
              f"- returned as exactly one box with the right class (minimum confidence {fc['confidence_threshold']:.2f}): {fc['one_box_with_the_right_class']}",
              f"- some box with the right class: {fc['some_box_with_the_right_class']}",
              f"- boxes drawn in total: {fc['boxes_drawn']}",
              "", "Each object is cut out with the background border the training images have "
              f"({m['preprocessing']['field_crop_margin']['x']} px left and right, {m['preprocessing']['field_crop_margin']['y']} px above and below), "
              "which assumes the same pixel scale as the training images."]
    if oc:
        L += ["", "## Things that are not one of the classes", "",
              f"Check: {oc['what']}.", "",
              f"- objects: {oc['objects']}",
              f"- still given a class by the app (minimum confidence {oc.get('threshold_applied_by_the_app', 0.5):.2f}): {oc.get('given_a_class_by_the_app', oc['given_a_class_at_threshold_0.5'])}",
              f"- with a confidence of at least 0.5: {oc['given_a_class_at_threshold_0.5']}; of at least 0.9: {oc['given_a_class_at_threshold_0.9']}",
              f"- frames the domain-shift indicator marked HIGH: {oc.get('frames_flagged_high_by_the_domain_indicator', '?')} of {oc.get('frames', '?')}",
              "", "A classifier of this kind always answers with one of its classes. The confidence threshold removes some of these, not all. "
              "The domain-shift indicator is the other warning the app gives for such an image."]
    stt = mt.get("stress_test")
    if stt:
        L += ["", "## Stress test: the same images, altered", "",
              f"{stt['images']:,} validation images ({stt['what'].split(', ', 1)[1]}), each altered by code and classified again. "
              "This shows how much the answer depends on conditions that differ from one session to the next. "
              "It does not simulate another instrument.", "",
              "| Change to the image | Accuracy | Answers that changed |", "|---|---|---|"]
        for r in stt["rows"]:
            L.append(f"| {r['change']} | {pct(r['accuracy'])} | {r['answers_changed'] if r['change'] != 'unchanged' else '-'} |")
        L += ["", "The last two rows are the ones to remember. The training images are cut closely round the organism, so how large "
              "it is in the picture tells the classifier how large it is in the water. An image with more background round the "
              "organism, or taken at another magnification, is read as a smaller organism."]
    dc = mt.get("domain_indicator_check")
    if dc:
        b = dc["bands"]
        top = [(c, v) for c, v in sorted(dc["flagged_share_per_class"].items(), key=lambda kv: -kv[1]) if v > 0][:3]
        names = {"mean_intensity": "brightness", "rms_contrast": "contrast", "sharpness_log": "sharpness", "hue_mean": "colour balance",
                 "saturation_mean": "colour saturation", "resolution_log": "image size", "noise_mad": "noise"}
        why = ", ".join(f"{names.get(k, k)} ({v})" for k, v in list(dc["largest_deviation_when_flagged"].items())[:3])
        L += ["", "## The domain-shift indicator on the dataset's own images", "",
              "The app compares every upload with the training images (brightness, contrast, sharpness, noise, colour, image size) "
              "and reports LOW, MEDIUM or HIGH. In single-organism images some of these follow the organism, not the instrument: "
              "a long filament is a large image and a big dark cell is a dark image. So some ordinary images are flagged. "
              "On the test images:", "",
              "| Band | Test images | Wrong labels | Accuracy |", "|---|---|---|---|"]
        for name in ("LOW", "MEDIUM", "HIGH"):
            L.append(f"| {name} | {b[name]['images']:,} | {b[name]['errors']} | {pct(b[name]['accuracy'])} |")
        L += ["", "- Most often flagged: " + (", ".join(f"{c} ({pct(v)} of its test images)" for c, v in top) or "no class") + ".",
              f"- What was furthest from the reference when an image was flagged: {why or 'nothing was flagged'}.",
              "- Read MEDIUM as 'unusual for this collection', not as 'wrong'. HIGH on an image of another kind (colour, another microscope) is the case the indicator is for."]
        if dc.get("quality_grades"):
            g = dc["quality_grades"]
            L += ["", "The image-quality grade the app gives the same test images (sharpness, contrast, illumination and noise; "
                  "the frame size is not rated for an image read as one organism):", "",
                  "| Grade | Test images | Wrong labels | Accuracy |", "|---|---|---|---|"]
            for name in ("ACCEPTABLE", "MARGINAL", "POOR"):
                L.append(f"| {name} | {g[name]['images']:,} | {g[name]['errors']} | {pct(g[name]['accuracy'])} |")
            L += ["", "An image graded POOR is shown with the status 'Insufficient image quality' in the app, whatever label it carries."]
    L += ["", "## Training", "",
          f"- Script `{tr['script']}`; {tr['epochs_run']} epochs, checkpoint of epoch {tr['best_epoch']} kept (chosen by {tr['selected_by']}).",
          f"- Settings: {json.dumps(tr['settings'])}.",
          f"- Time: {tr['minutes']} minutes on {(tr.get('environment') or {}).get('threads', '?')} CPU threads ({(tr.get('environment') or {}).get('device', 'cpu')}), "
          f"PyTorch {(tr.get('environment') or {}).get('torch', '?')}.",
          f"- Export check: the ONNX file gave the same class as PyTorch on {m['export_check'].get('same_prediction_as_pytorch', '?')} of "
          f"{m['export_check'].get('images', '?')} validation images (largest output difference {m['export_check'].get('max_abs_logit_difference_vs_pytorch', '?')})."]
    if m["export_check"].get("this_runtime"):
        L.append(f"- The same comparison in the runtime these figures were measured with ({m['export_check']['this_runtime']}): same class on "
                 f"{m['export_check'].get('same_prediction_as_pytorch_in_this_runtime', '?')} of {m['export_check'].get('images', '?')}.")
    L += ["", "## Speed", "",
          f"- {mt['inference_ms_per_image']} ms per image, one image at a time, preprocessing included ({mt['runtime']}, OpenCV {m['evaluated_on'].get('opencv', '?')}, "
          f"{m['evaluated_on'].get('machine', '')} CPU with {m['evaluated_on'].get('cpu_cores', '?')} cores, no GPU).", "",
          "## Limits", ""]
    L += [f"- {t}" for t in m["limitations"]]
    L += ["", "## Files in this folder", "",
          f"- `{m['weights_file']}`: the network.", "- `manifest.json`: everything above, machine-readable; the app reads its figures from here.",
          "- `evaluation/`: confusion matrix, per-class table, training curves, calibration plot, the most confident mistakes, the test predictions and the dataset audit.", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------- plots
def plot_confusion(cm: np.ndarray, classes: list[str], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(classes)
    row = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.62 * k + 4.6, 0.56 * k + 3.2))
    im = ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(k)); ax.set_yticks(range(k))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8); ax.set_yticklabels(classes, fontsize=8)
    for i in range(k):
        for j in range(k):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7.5,
                        color="white" if row[i, j] > 0.55 else "black")
    ax.set_xlabel("predicted class"); ax.set_ylabel("true class")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="share of the true class (row)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_per_class(metrics: dict, classes: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(8.5, 0.48 * len(classes) + 1.6))
    for off, key, shade in ((-0.26, "precision", "0.25"), (0.0, "recall", "0.55"), (0.26, "f1", "0.80")):
        ax.barh(y + off, [100 * metrics["per_class"][c][key] for c in classes], height=0.25, color=shade, edgecolor="black", linewidth=0.3, label=key)
    ax.set_yticks(y); ax.set_yticklabels([f"{c}  (n={metrics['per_class'][c]['support']})" for c in classes], fontsize=8)
    ax.invert_yaxis()
    lo = min(100 * metrics["per_class"][c][k] for c in classes for k in ("precision", "recall", "f1"))
    ax.set_xlim(max(0.0, np.floor(lo / 5.0) * 5.0 - 5.0), 100.5)
    ax.set_xlabel("%")
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=3); ax.grid(axis="x", alpha=0.3)
    ax.set_title("Test split: precision, recall and F1 per class", fontsize=10, pad=26)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_reliability(before: list[dict], after: list[dict], ece_b: float, ece_a: float, t: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.plot([0, 1], [0, 1], ":", color="0.5", label="perfect calibration")
    ax.plot([b["mean_confidence"] for b in before], [b["accuracy"] for b in before], "o--", color="0.55", label=f"raw softmax (ECE {ece_b:.3f})")
    ax.plot([b["mean_confidence"] for b in after], [b["accuracy"] for b in after], "s-", color="tab:blue", label=f"temperature {t:.2f} (ECE {ece_a:.3f})")
    ax.set_xlabel("confidence of the predicted class"); ax.set_ylabel("share of predictions that are correct")
    ax.set_title("Test split: is the confidence honest?", fontsize=10)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def error_sheet(rows: list[dict], y: np.ndarray, pred: np.ndarray, conf: np.ndarray, classes: list[str], path: Path, limit: int = 42) -> int:
    """The most confident mistakes, as the network saw them. Returns how many are shown."""
    import cv2

    wrong = np.nonzero(pred != y)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:limit]
    if len(wrong) == 0:
        return 0
    cell, cols = 250, 6            # wide enough for the longest class name in full
    n_rows = int(np.ceil(len(wrong) / cols))
    sheet = np.full((n_rows * (cell + 44), cols * cell, 3), 255, np.uint8)
    for n, i in enumerate(wrong):
        tile = cv2.cvtColor(standardise(read_gray(rows[int(i)]["abs_path"]), cell - 10), cv2.COLOR_GRAY2BGR)
        r, c = divmod(n, cols)
        y0, x0 = r * (cell + 44), c * cell
        sheet[y0 + 5:y0 + cell - 5, x0 + 5:x0 + cell - 5] = tile
        for k, (text, colour) in enumerate(((f"true: {classes[y[i]]}", (0, 110, 0)), (f"said: {classes[pred[i]]}", (0, 0, 190)),
                                            (f"confidence {min(float(conf[i]), 0.999):.3f}", (60, 60, 60)))):
            cv2.putText(sheet, text[:44], (x0 + 5, y0 + cell + 9 + 13 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.34, colour, 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return int(len(wrong))


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="folder written by prepare_dataset.py")
    ap.add_argument("--parts", nargs="*", help="dataset folders, if they moved since prepare_dataset.py ran")
    ap.add_argument("--run", required=True, help="folder written by train_classifier.py (holds best.pt)")
    ap.add_argument("--model-name", default=None, help="name shown in the app (default: oceaninsight-<arch>)")
    ap.add_argument("--model-version", required=True)
    ap.add_argument("--weights-name", default="phyto_classifier.onnx", help="file name of the exported network")
    ap.add_argument("--class-info", default=None, help="JSON with group / colour / description per class")
    ap.add_argument("--dataset-name", default=None)
    ap.add_argument("--dataset-version", default=None, help="short identifier, at most 48 characters")
    ap.add_argument("--dataset-source", default=None, help="where the images come from")
    ap.add_argument("--dataset-licence", default=None)
    ap.add_argument("--dataset-citation", default=None)
    ap.add_argument("--backend", default="opencv", choices=["opencv", "onnxruntime"],
                    help="runtime the figures are measured with; 'opencv' is what the app uses by default")
    ap.add_argument("--notes", default=None)
    ap.add_argument("--export-only", action="store_true",
                    help="export to ONNX, check the export against PyTorch, and stop: no split is measured")
    ap.add_argument("--skip-export", action="store_true",
                    help="measure the ONNX file already in <run>/evaluation (no PyTorch needed), e.g. inside the app's own environment")
    ap.add_argument("--register", action="store_true", help="copy the network to ai/models and write manifest.json")
    ap.add_argument("--models-dir", default=str(ROOT / "ai" / "models"))
    args = ap.parse_args()
    if args.export_only and (args.skip_export or args.register):
        raise SystemExit("--export-only cannot be combined with --skip-export or --register.")
    if args.dataset_version and len(args.dataset_version) > 48:
        raise SystemExit("--dataset-version must be at most 48 characters (it is stored with every sample).")

    run = Path(args.run)
    if not (run / "best.pt").exists():
        raise SystemExit(f"{run / 'best.pt'} not found. Train first: python ai/training/train_classifier.py ...")
    out = run / "evaluation"; out.mkdir(parents=True, exist_ok=True)
    rows, classes = load_manifest(Path(args.dataset), args.parts)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]

    # ---- 1. export ---------------------------------------------------------------
    onnx_path = out / args.weights_name
    export_file = out / "export.json"
    if args.skip_export:
        if not (onnx_path.exists() and export_file.exists()):
            raise SystemExit(f"--skip-export needs {onnx_path} and {export_file}: run once without it first.")
        exp = json.loads(export_file.read_text("utf-8"))
        if exp["onnx_sha256"] != file_sha256(onnx_path):
            raise SystemExit("The ONNX file is not the one that was exported (SHA-256 differs).")
    else:
        print("Exporting best.pt to ONNX ...")
        exported = export_onnx(run, onnx_path)
        ck = exported["checkpoint"]
        exp = {"arch": ck["arch"], "classes": list(ck["classes"]), "preprocessing": dict(ck["preprocessing"]),
               "torch": exported["torch"], "timm": exported["timm"], "onnx_sha256": file_sha256(onnx_path),
               "checkpoint_sha256": file_sha256(run / "best.pt")}
    if list(exp["classes"]) != classes:
        raise SystemExit("The checkpoint was trained on a different class list than this dataset manifest.")
    pre = dict(exp["preprocessing"])
    pre["min_image_side"] = int(min(min(int(r["width"]), int(r["height"])) for r in rows))
    pre["field_crop_margin"] = training_border(train_rows)
    k = len(classes)
    clf = RoiClassifier(onnx_path, classes, pre, temperature=1.0, version=args.model_version, backend=args.backend)

    # export check: the exported network against PyTorch, and the two runtimes against each other
    sample = val_rows[:: max(1, len(val_rows) // 400)][:400]      # validation images: the test split is read once, below
    got = clf.predict_logits([read_gray(r["abs_path"]) for r in sample])
    if args.skip_export:
        export_check = dict(exp.get("export_check") or {})
        ref_pred = np.array(exp.get("sample_predictions_pytorch") or [])
        if len(ref_pred) == len(sample):      # this runtime against the PyTorch predictions stored at export time
            export_check["this_runtime"] = f"{clf.backend_name}, OpenCV {cv2_version()}"
            export_check["same_prediction_as_pytorch_in_this_runtime"] = int((ref_pred == got.argmax(1)).sum())
    else:
        prepared = np.stack([clf.prepare(read_gray(r["abs_path"])) for r in sample])
        ref = torch_logits(exported["torch_model"], prepared, pre)
        export_check = {"images": len(sample), "runtime": f"{clf.backend_name}, OpenCV {cv2_version()}",
                        "max_abs_logit_difference_vs_pytorch": round(float(np.abs(ref - got).max()), 6),
                        "same_prediction_as_pytorch": int((ref.argmax(1) == got.argmax(1)).sum())}
        exp["sample_predictions_pytorch"] = [int(v) for v in ref.argmax(1)]
    other = "onnxruntime" if args.backend == "opencv" else "opencv"
    suffix = "_in_this_runtime" if args.skip_export else ""     # the record made at export time is kept as it is
    try:
        alt = RoiClassifier(onnx_path, classes, pre, backend=other)
        alt_logits = alt.predict_logits([read_gray(r["abs_path"]) for r in sample])
        export_check[f"max_abs_logit_difference_{other}_vs_{args.backend}{suffix}"] = round(float(np.abs(alt_logits - got).max()), 6)
        export_check[f"same_prediction_{other}_vs_{args.backend}{suffix}"] = int((alt_logits.argmax(1) == got.argmax(1)).sum())
    except Exception as exc:  # noqa: BLE001 - the other runtime is optional
        if f"same_prediction_{other}_vs_{args.backend}" not in export_check:
            export_check[other] = f"not checked ({type(exc).__name__})"
    print("  export check:", json.dumps(export_check))
    agree = export_check.get("same_prediction_as_pytorch_in_this_runtime", export_check.get("same_prediction_as_pytorch", 0))
    if agree < 0.99 * len(sample):
        raise SystemExit("The exported network does not reproduce PyTorch in this runtime. Not evaluating a broken export.")
    if not args.skip_export:
        exp["export_check"] = export_check
        export_file.write_text(json.dumps(exp, indent=2), encoding="utf-8")
    if args.export_only:
        print(f"\nExported and checked: {onnx_path}\nNothing was measured. Next: the same command with --skip-export "
              "(and --register) in the environment the app runs in, or without --export-only here.")
        return 0

    # ---- 2. temperature on the validation split -----------------------------------
    val_logits, y_val, _ = run_split(clf, val_rows, "validation")
    temperature = fit_temperature(val_logits, y_val)
    val_prob = softmax(val_logits, temperature)
    val_metrics = classification_metrics(confusion_matrix(y_val, val_prob.argmax(1), k), classes)
    # The model's own minimum confidence: the level below which the least certain 1% of the VALIDATION images
    # fall, rounded down to a whole percent.  Below it the app shows Unknown instead of a class.
    val_conf = val_prob.max(1).astype(np.float64)
    min_confidence = round(float(np.floor(float(np.quantile(val_conf, MIN_CONFIDENCE_QUANTILE)) * 100.0)) / 100.0, 2)
    val_kept = val_conf >= min_confidence
    val_right = val_prob.argmax(1) == y_val
    print("Stress test on altered validation images ...")
    stress = stress_test(clf, val_rows, classes)

    # ---- 3. the test split, once ----------------------------------------------------
    test_logits, y, sec_per_image = run_split(clf, test_rows, "test")
    raw = softmax(test_logits, 1.0)
    prob = softmax(test_logits, temperature)
    pred = prob.argmax(1)
    conf = prob.max(1)
    correct = pred == y
    cm = confusion_matrix(y, pred, k)
    metrics = classification_metrics(cm, classes)
    kept = conf >= min_confidence
    selective = {
        "value": min_confidence,
        "rule": f"calibrated confidence below which the least certain {MIN_CONFIDENCE_QUANTILE:.0%} of the validation images fall, rounded down to a whole percent",
        "fitted_on": "validation split",
        "validation": {"images": int(len(y_val)), "given_a_class": int(val_kept.sum()), "accuracy_of_those": round(float(val_right[val_kept].mean()), 5),
                       "wrong_labels_shown": int((~val_right[val_kept]).sum()), "wrong_labels_withheld": int((~val_right[~val_kept]).sum()),
                       "right_labels_withheld": int(val_right[~val_kept].sum())},
        "test": {"images": int(len(y)), "given_a_class": int(kept.sum()), "shown_as_unknown": int((~kept).sum()),
                 "given_a_class_fraction": round(float(kept.mean()), 5),
                 "accuracy_of_those": round(float(correct[kept].mean()), 5), "wrong_labels_shown": int((~correct[kept]).sum()),
                 "wrong_labels_withheld": int((~correct[~kept]).sum()), "right_labels_withheld": int(correct[~kept].sum())},
    }
    ece_raw, rel_raw = expected_calibration_error(raw.max(1), raw.argmax(1) == y)
    ece_cal, rel_cal = expected_calibration_error(conf, correct)
    # single-image latency, as the app calls it (one object at a time)
    probe = [read_gray(r["abs_path"]) for r in test_rows[:200]]
    t0 = time.perf_counter()
    for im in probe:
        clf.predict_proba([im])
    single_ms = (time.perf_counter() - t0) / len(probe) * 1000.0

    confusions = sorted(({"true": classes[i], "predicted": classes[j], "images": int(cm[i, j]),
                          "share_of_true_class": round(float(cm[i, j] / max(1, cm[i].sum())), 5)}
                         for i in range(k) for j in range(k) if i != j and cm[i, j]), key=lambda d: -d["images"])
    stats_reference = image_stats_reference(train_rows, 4000, 7)
    print("Domain-shift indicator on the test images ...")
    domain_check = domain_indicator_check(test_rows, classes, correct, stats_reference)
    print("  ", json.dumps(domain_check["bands"]))
    print("How the app reads the test images ...")
    reading = app_reading_check(test_rows)
    print("  ", json.dumps(reading))
    majority = int(np.bincount([r["class_index"] for r in train_rows], minlength=k).argmax())
    baselines = {"always_the_largest_class": round(float((y == majority).mean()), 5),
                 "random_forest_on_image_width_and_height_only": size_only_baseline(train_rows, test_rows)}
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    # ---- write the evaluation folder ------------------------------------------------
    with open(out / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(["true \\ predicted", *classes])
        for i, c in enumerate(classes):
            wr.writerow([c, *[int(v) for v in cm[i]]])
    with open(out / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(["class", "precision", "recall", "f1", "test_images", "predicted", "correct"])
        for c in classes:
            v = metrics["per_class"][c]
            wr.writerow([c, v["precision"], v["recall"], v["f1"], v["support"], v["predicted"], v["correct"]])
    with open(out / "test_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(["part", "rel_path", "true_class", "predicted_class", "confidence", "correct"])
        for r, p, c, ok in zip(test_rows, pred, conf, correct):
            wr.writerow([r["part"], r["rel_path"], r["class"], classes[int(p)], round(float(c), 4), int(ok)])
    plot_confusion(cm, classes, out / "confusion_matrix.png",
                   f"Test split, {metrics['images']:,} images: accuracy {100 * metrics['accuracy']:.2f}%, macro-F1 {100 * metrics['macro_f1']:.2f}%")
    plot_per_class(metrics, classes, out / "per_class_metrics.png")
    plot_reliability(rel_raw, rel_cal, ece_raw, ece_cal, temperature, out / "reliability.png")
    shown = error_sheet(test_rows, y, pred, conf, classes, out / "most_confident_errors.jpg")
    for name in ("training_curves.png", "history.csv", "history.json", "train_config.json"):
        if (run / name).exists():
            shutil.copy2(run / name, out / name)

    train_cfg = json.loads((run / "train_config.json").read_text("utf-8")) if (run / "train_config.json").exists() else {}
    history = json.loads((run / "history.json").read_text("utf-8")) if (run / "history.json").exists() else {}
    best_epoch = (history.get("best") or {}).get("epoch")
    best_row = next((h for h in history.get("history", []) if h["epoch"] == best_epoch), {})
    audit = json.loads((Path(args.dataset) / "dataset_audit.json").read_text("utf-8"))
    summary_metrics = {
        "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_precision": metrics["macro_precision"], "macro_recall": metrics["macro_recall"], "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"], "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "test_images": metrics["images"], "test_errors": int((~correct).sum()), "split": "test", "measured_at": now,
        "inference_ms_per_image": round(single_ms, 2), "batch_ms_per_image": round(sec_per_image * 1000.0, 2),
        "runtime": clf.backend_name,
        "per_class": {c: {kk: v[kk] for kk in ("precision", "recall", "f1", "support")} for c, v in metrics["per_class"].items()},
        "confusion_matrix": {"labels": classes, "rows_true_columns_predicted": cm.tolist()},
        "largest_confusions": confusions[:10],
        "calibration": {"temperature": temperature, "fitted_on": "validation split",
                        "ece_raw_softmax": ece_raw, "ece_with_temperature": ece_cal,
                        "nll_raw_softmax": round(nll(raw, y), 5), "nll_with_temperature": round(nll(prob, y), 5)},
        "confidence_thresholds": threshold_table(conf, correct),
        "min_confidence": selective,
        "baselines": baselines,
        "domain_indicator_check": domain_check,
        "app_reading_check": reading,
        "stress_test": stress,
        "validation": {"accuracy": val_metrics["accuracy"], "macro_f1": val_metrics["macro_f1"], "images": val_metrics["images"]},
        "training": {"accuracy_on_clean_training_sample": best_row.get("train_accuracy"),
                     "loss_on_clean_training_sample": best_row.get("train_loss"), "validation_loss": best_row.get("val_loss"),
                     "epoch": best_epoch},
    }
    model_name = args.model_name or f"oceaninsight-{exp['arch']}"
    manifest = {
        "task": CLASSIFICATION_TASK,
        "model_name": model_name,
        "model_version": args.model_version,
        "weights_file": args.weights_name,
        "weights_sha256": file_sha256(onnx_path),
        "framework": f"ONNX, exported from PyTorch {exp['torch']} / timm {exp['timm']}",
        "architecture": exp["arch"],
        "parameters": train_cfg.get("parameters"),
        "classes": classes,
        "class_info": load_class_info(args.class_info, classes),
        "preprocessing": pre,
        "temperature": temperature,
        "min_confidence": min_confidence,
        "dataset": {
            "name": args.dataset_name, "version": args.dataset_version, "source": args.dataset_source,
            "licence": args.dataset_licence, "citation": args.dataset_citation,
            "images": {"total": audit["usable_images"], "train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
            "images_per_class": {c: audit["per_class"][c]["usable"] for c in classes},
            "images_per_class_by_split": {
                c: {name: sum(1 for r in part if r["class_index"] == i)
                    for name, part in (("train", train_rows), ("validation", val_rows), ("test", test_rows))}
                for i, c in enumerate(classes)},
            "split": audit["split"],
            "checks": {"corrupted_files": len(audit["corrupted_files"]),
                       "duplicate_copies_removed": audit["duplicates"]["duplicate_copies_removed"],
                       "near_duplicate_pairs": audit["duplicates"]["near_duplicate_pairs"],
                       "label_conflicts": audit["duplicates"]["groups_with_conflicting_labels"]},
        },
        "metrics": summary_metrics,
        "image_stats": stats_reference,
        "training": {
            "script": "ai/training/train_classifier.py",
            "initialisation": (train_cfg.get("initialisation") or {}).get("pretrained_file") or "random",
            "initialisation_sha256": (train_cfg.get("initialisation") or {}).get("pretrained_sha256"),
            "epochs_run": train_cfg.get("epochs_run"), "best_epoch": best_epoch, "selected_by": "validation macro-F1",
            "minutes": train_cfg.get("total_training_minutes"),
            "settings": {kk: (train_cfg.get("args") or {}).get(kk) for kk in
                         ("img_size", "batch", "lr", "weight_decay", "label_smoothing", "drop_rate", "sampling", "augment", "seed")},
            "environment": train_cfg.get("environment"),
        },
        "export_check": export_check,
        "limitations": LIMITATIONS,
        "notes": args.notes,
        "registered_at": now,
        "evaluated_on": {"python": platform.python_version(), "os": platform.system(), "machine": platform.machine(),
                         "cpu_cores": os.cpu_count(), "opencv": cv2_version(), "numpy": np.__version__},
    }
    preview = out / "registry_preview"; preview.mkdir(exist_ok=True)
    shutil.copy2(onnx_path, preview / args.weights_name)
    (preview / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    print("Checking the model inside the app's own pipeline ...")
    checks = app_checks(preview, test_rows, classes, out)
    shutil.rmtree(preview, ignore_errors=True)
    summary_metrics.update(checks)
    print("  field path:", json.dumps(checks["field_mode_check"]))
    print("  not plankton:", json.dumps(checks["outside_the_classes_probe"]))
    evaluation = {**manifest, "metrics": {**summary_metrics, "reliability_raw": rel_raw, "reliability_with_temperature": rel_cal},
                  "most_confident_errors_shown": shown}
    (out / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    # ---- console ---------------------------------------------------------------------
    print(f"\nTEST SPLIT ({metrics['images']:,} images, never used for training or for choosing the checkpoint)")
    print(f"  accuracy            {100 * metrics['accuracy']:.2f}%   ({int((~correct).sum())} errors)")
    print(f"  balanced accuracy   {100 * metrics['balanced_accuracy']:.2f}%")
    print(f"  macro    P / R / F1 {100 * metrics['macro_precision']:.2f} / {100 * metrics['macro_recall']:.2f} / {100 * metrics['macro_f1']:.2f}")
    print(f"  weighted P / R / F1 {100 * metrics['weighted_precision']:.2f} / {100 * metrics['weighted_recall']:.2f} / {100 * metrics['weighted_f1']:.2f}")
    print(f"  baselines: largest class {100 * baselines['always_the_largest_class']:.1f}%"
          + (f", width+height only {100 * baselines['random_forest_on_image_width_and_height_only']:.1f}%"
             if baselines["random_forest_on_image_width_and_height_only"] is not None else ""))
    print(f"  temperature {temperature} (ECE {ece_raw:.4f} -> {ece_cal:.4f});  {single_ms:.1f} ms per image with {clf.backend_name}")
    print(f"  {'class':36s} {'prec':>7s} {'recall':>7s} {'F1':>7s} {'n':>6s}")
    for c in classes:
        v = metrics["per_class"][c]
        print(f"  {c:36s} {100 * v['precision']:7.2f} {100 * v['recall']:7.2f} {100 * v['f1']:7.2f} {v['support']:6d}")
    print(f"\nWritten to {out}")

    if not args.register:
        print("\n--register not given: the app is unchanged.")
        return 0
    models_dir = Path(args.models_dir); models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, models_dir / args.weights_name)
    (models_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (models_dir / "MODEL_CARD.md").write_text(model_card(manifest), encoding="utf-8")
    evidence = models_dir / "evaluation"; evidence.mkdir(exist_ok=True)
    for name in ("evaluation.json", "confusion_matrix.png", "confusion_matrix.csv", "per_class_metrics.png", "per_class_metrics.csv",
                 "reliability.png", "most_confident_errors.jpg", "test_predictions.csv", "training_curves.png", "history.csv",
                 "train_config.json"):
        if (out / name).exists():
            shutil.copy2(out / name, evidence / name)
    for name in ("dataset_audit.json", "class_distribution.png", "image_sizes.png"):
        if (Path(args.dataset) / name).exists():
            shutil.copy2(Path(args.dataset) / name, evidence / name)
    print(f"\nRegistered: {models_dir / args.weights_name}, manifest.json, MODEL_CARD.md and evaluation/")
    print("Restart the server, or POST /api/system/model/reload. The header chip then names the model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
