"""Train a marine microorganism detection model (Ultralytics YOLO).

This script does NOT ship a trained model and it does not pretend to.  Training
needs a labelled marine microscopy dataset that you supply.

    pip install -r requirements-ai.txt
    python ai/training/train.py --data path/to/marine.yaml --epochs 100

The dataset YAML follows the standard Ultralytics layout::

    path: D:/datasets/marine
    train: images/train
    val: images/val
    names:
      0: Diatom
      1: Copepod
      2: Dinoflagellate
      3: Cyanobacteria
      4: Other

Class names should match ``ai/classifier.KNOWN_CLASSES`` so the platform can map
predictions onto its own classes.  ``Unknown`` is NOT a training class: it is the
decision the platform makes when confidence falls below the threshold.

After training, run ``ai/training/evaluate.py`` to measure the model on a held-out
split and write ``ai/models/manifest.json``.  The platform only switches out of
demo mode once that manifest exists — a checkpoint alone is never enough.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai.classifier import KNOWN_CLASSES  # noqa: E402


def check_dataset(data_yaml: Path) -> list[str]:
    """Read the dataset YAML and report its class names."""
    try:
        import yaml
    except ImportError:
        raise SystemExit("PyYAML is required: pip install -r requirements-ai.txt")
    if not data_yaml.exists():
        raise SystemExit(f"Dataset YAML not found: {data_yaml}")
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = cfg.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    if not names:
        raise SystemExit(f"{data_yaml} does not define any class names.")
    unexpected = [n for n in names if n not in KNOWN_CLASSES]
    if unexpected:
        print(f"[warn] Classes not known to the platform: {unexpected}")
        print(f"[warn] Platform classes: {list(KNOWN_CLASSES)}")
        print("[warn] Predictions for unknown class names will be stored under 'Other'.")
    if "Unknown" in names:
        print("[warn] 'Unknown' should not be a training class — it is a confidence decision, "
              "not an organism. Remove it from the dataset.")
    return list(names)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to the Ultralytics dataset YAML")
    ap.add_argument("--weights", default="yolov8n.pt", help="starting checkpoint (COCO-pretrained backbone)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=960, help="microscopy objects are small; 960+ usually helps")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None, help="'0' for the first GPU, 'cpu' to force CPU")
    ap.add_argument("--project", default=str(ROOT / "runs"))
    ap.add_argument("--name", default="marine")
    ap.add_argument("--model-version", default="0.1.0", help="version recorded in the manifest")
    ap.add_argument("--dataset-version", default=None, help="your dataset version / DOI")
    args = ap.parse_args()

    names = check_dataset(Path(args.data))
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics is not installed: pip install -r requirements-ai.txt")

    print(f"Training on {len(names)} classes: {names}")
    model = YOLO(args.weights)
    results = model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                          device=args.device, project=args.project, name=args.name, exist_ok=True)

    save_dir = Path(getattr(results, "save_dir", Path(args.project) / args.name))
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"Training finished but {best} was not produced.")

    models_dir = ROOT / "ai" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / "marine_yolo.pt"
    shutil.copy2(best, target)

    print(f"\nWeights copied to {target}")
    print("The platform is STILL in demo mode: a checkpoint without measured metrics is not a")
    print("registered model. Finish with:\n")
    print(f"  python ai/training/evaluate.py --weights ai/models/marine_yolo.pt --data {args.data} \\")
    print(f"      --model-version {args.model_version}"
          + (f" --dataset-version {args.dataset_version}" if args.dataset_version else ""))
    print(json.dumps({"weights": str(target), "classes": names}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
