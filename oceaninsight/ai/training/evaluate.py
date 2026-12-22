"""Evaluate a trained model on a held-out split and register it.

This is the ONLY place in OceanInsight that produces model metrics.  Every
number written into ``ai/models/manifest.json`` comes from an Ultralytics
validation run on images you supply; nothing is estimated, rounded up from a
training log, or carried over from a paper.

    python ai/training/evaluate.py --weights ai/models/marine_yolo.pt \
        --data path/to/marine.yaml --split val --model-version 1.0.0

Writing the manifest is what switches the platform from the classical engine
to the trained model.  Until then the UI states plainly which engine is active
and shows no accuracy figures at all.  If you have no held-out split, do not write a manifest: a
model with unmeasured accuracy should not be presented as validated.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _f(value) -> float | None:
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="dataset YAML containing the evaluation split")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default=None)
    ap.add_argument("--model-name", default="marine-yolo")
    ap.add_argument("--model-version", required=True)
    ap.add_argument("--dataset-version", default=None)
    ap.add_argument("--dataset-name", default=None)
    ap.add_argument("--notes", default=None, help="anything a reader of the report should know")
    ap.add_argument("--dry-run", action="store_true", help="evaluate and print, but do not write the manifest")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics is not installed: pip install -r requirements-ai.txt")

    model = YOLO(str(weights))
    print(f"Evaluating {weights.name} on the '{args.split}' split of {args.data} …")
    results = model.val(data=args.data, split=args.split, imgsz=args.imgsz, device=args.device)

    box = results.box
    names = model.names
    if isinstance(names, dict):
        class_names = [names[k] for k in sorted(names)]
    else:
        class_names = list(names)

    precision, recall = _f(box.mp), _f(box.mr)
    f1 = _f(2 * precision * recall / (precision + recall)) if precision and recall else None

    per_class = {}
    try:
        for i, cls_idx in enumerate(box.ap_class_index):
            per_class[class_names[int(cls_idx)]] = {
                "precision": _f(box.p[i]), "recall": _f(box.r[i]),
                "mAP50": _f(box.ap50[i]), "mAP50_95": _f(box.ap[i]),
            }
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] per-class metrics unavailable: {exc}")

    speed = getattr(results, "speed", {}) or {}
    inference_ms = _f(speed.get("inference"))
    n_images = None
    try:
        n_images = int(getattr(results, "seen", None) or getattr(getattr(model, "validator", None), "seen", 0)) or None
    except Exception:  # noqa: BLE001
        pass

    metrics = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mAP50": _f(box.map50),
        "mAP50_95": _f(box.map),
        "inference_ms_per_image": inference_ms,
        "preprocess_ms_per_image": _f(speed.get("preprocess")),
        "postprocess_ms_per_image": _f(speed.get("postprocess")),
        "test_images": n_images,
        "split": args.split,
        "imgsz": args.imgsz,
        "measured_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "per_class": per_class,
    }

    manifest = {
        "task": "marine_microorganism_detection",
        "model_name": args.model_name,
        "model_version": args.model_version,
        "weights_file": weights.name,
        "framework": "ultralytics-yolo",
        "classes": class_names,
        "dataset": {"name": args.dataset_name, "version": args.dataset_version, "eval_yaml": str(args.data)},
        "metrics": metrics,
        "notes": args.notes,
        "registered_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }

    print("\n" + json.dumps(metrics, indent=2))

    if args.dry_run:
        print("\n--dry-run: manifest NOT written.")
        return 0

    out = ROOT / "ai" / "models" / "manifest.json"
    if weights.parent.resolve() != out.parent.resolve():
        raise SystemExit(f"Copy the weights into {out.parent} first — the manifest references them by file name.")
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nManifest written to {out}")
    print("Restart the server (or POST /api/system/model/reload) — the banner should read AI MODEL ACTIVE.")
    print("The metrics above are what the UI and every PDF report will show. They are never regenerated elsewhere.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
