"""Train an image classifier for single-organism images (transfer learning, CPU or GPU).

Input is the split written by ``prepare_dataset.py``.  Output is a checkpoint and
a training log; the platform does not use either until ``evaluate_classifier.py``
has measured the model on the test split and registered it.

    python ai/training/train_classifier.py --dataset runs/phyto/dataset --out runs/phyto/train \
        --arch resnet18 --pretrained pretrained/resnet18_a1_0-d63eafa0.pth --epochs 5

What it does:

* images are standardised exactly as the running app does it
  (``ai/roi_classifier.standardise``) and cached once as uint8 arrays;
* augmentation is done on whole batches: flips, rotation, zoom, shift,
  brightness, contrast, blur and noise.  An organism has no "up", so rotation and
  flips do not change its label;
* class imbalance: every epoch draws each class in proportion to the square root
  of its size (``--sampling sqrt``), so rare classes are seen more often than
  their share without discarding most of the common ones;
* over-fitting: augmentation, label smoothing, weight decay, dropout before the
  last layer, and the checkpoint is chosen by validation macro-F1, not by
  training loss;
* after every epoch it measures the validation split and a fixed clean sample of
  the training split, so the gap between the two is visible;
* ``last.pt`` is written after every epoch; ``--resume`` continues from it.

The test split is never read here.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, cached_images, classification_metrics, confusion_matrix, file_sha256,  # noqa: E402
                    load_manifest)

from ai.roi_classifier import DEFAULT_PREPROCESSING  # noqa: E402


def need_torch():
    try:
        import timm  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"Training needs PyTorch and timm ({exc}). Install them with: pip install -r requirements-ai.txt")


# ----------------------------------------------------------------------------- model
def build_model(arch: str, num_classes: int, drop_rate: float, pretrained: str | None):
    import timm
    import torch

    model = timm.create_model(arch, pretrained=False, num_classes=num_classes, drop_rate=drop_rate)
    info = {"arch": arch, "pretrained_file": None, "pretrained_sha256": None, "tensors_loaded": 0, "tensors_new": 0}
    if pretrained and pretrained.lower() != "none":
        path = Path(pretrained)
        if not path.exists():
            raise SystemExit(f"Pretrained weights not found: {path}\nSee docs/TRAINING.md for where to get them, or pass --pretrained none.")
        state = torch.load(path, map_location="cpu", weights_only=True)   # plain tensors only, no code is executed
        state = state.get("state_dict", state) if isinstance(state, dict) else state
        own = model.state_dict()
        usable = {k: v for k, v in state.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}
        new = [k for k in own if k not in usable and not k.endswith("num_batches_tracked")]
        model.load_state_dict(usable, strict=False)
        info.update(pretrained_file=path.name, pretrained_sha256=file_sha256(path), tensors_loaded=len(usable), tensors_new=len(new),
                    new_tensors=new)
        if len(usable) < 0.8 * len(own):
            raise SystemExit(f"Only {len(usable)} of {len(own)} tensors matched: {path.name} does not belong to '{arch}'.")
    return model, info


# ----------------------------------------------------------------------------- augmentation
class BatchAugment:
    """Geometric and photometric augmentation of a whole uint8 batch, on tensors."""

    def __init__(self, out_size: int, pre: dict, seed: int, strength: float = 1.0):
        import torch

        self.S = out_size
        self.bg = float(pre["background_target"]) / 255.0
        self.mean = torch.tensor(pre["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(pre["std"]).view(1, 3, 1, 1)
        self.g = torch.Generator().manual_seed(seed)
        self.k = strength
        self.blur = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]).div(16.0).view(1, 1, 3, 3)

    def _u(self, n: int, lo: float, hi: float):
        import torch
        return torch.rand(n, generator=self.g) * (hi - lo) + lo

    def __call__(self, batch_u8: np.ndarray):
        import torch
        import torch.nn.functional as F

        x = torch.from_numpy(np.ascontiguousarray(batch_u8)).unsqueeze(1).float().div_(255.0)
        n = x.shape[0]
        # ---- geometry: x_in = A @ x_out + t, in normalised coordinates -----------------
        full = torch.rand(n, generator=self.g) < 0.5                         # half the batch: any orientation
        angle = torch.where(full, self._u(n, 0.0, 2 * math.pi), self._u(n, -math.radians(15), math.radians(15)))
        zoom = self._u(n, 1.0 - 0.20 * self.k, 1.0 + 0.20 * self.k)          # > 1 magnifies the organism
        fx = torch.where(torch.rand(n, generator=self.g) < 0.5, -1.0, 1.0)
        fy = torch.where(torch.rand(n, generator=self.g) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(angle) / zoom, torch.sin(angle) / zoom
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0], theta[:, 0, 1] = cos * fx, -sin * fy
        theta[:, 1, 0], theta[:, 1, 1] = sin * fx, cos * fy
        theta[:, :, 2] = (torch.rand(n, 2, generator=self.g) * 2 - 1) * 0.16 * self.k   # shift up to 8% of the side
        grid = F.affine_grid(theta, (n, 1, self.S, self.S), align_corners=False)
        # anything sampled from outside the image is plain background, as in the deployed padding
        x = F.grid_sample(x - self.bg, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + self.bg
        # ---- photometry ------------------------------------------------------------------
        contrast = self._u(n, 1.0 - 0.20 * self.k, 1.0 + 0.25 * self.k).view(n, 1, 1, 1)
        gain = self._u(n, 1.0 - 0.15 * self.k, 1.0 + 0.15 * self.k).view(n, 1, 1, 1)
        x = (self.bg + contrast * (x - self.bg)) * gain
        soft = (torch.rand(n, generator=self.g) < 0.2 * self.k).view(n, 1, 1, 1)
        x = torch.where(soft, F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), self.blur), x)
        noisy = (torch.rand(n, generator=self.g) < 0.3 * self.k).view(n, 1, 1, 1)
        sigma = self._u(n, 0.0, 0.02).view(n, 1, 1, 1)
        x = x + noisy * sigma * torch.randn(x.shape, generator=self.g)
        x = x.clamp_(0.0, 1.0)
        return ((x.expand(-1, 3, -1, -1) - self.mean) / self.std).contiguous(memory_format=torch.channels_last)


def plain_batch(batch_u8: np.ndarray, pre: dict):
    """The deployed preprocessing, no augmentation: what validation, test and the app see."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(batch_u8)).unsqueeze(1).float().div_(255.0)
    mean = torch.tensor(pre["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(pre["std"]).view(1, 3, 1, 1)
    return ((x.expand(-1, 3, -1, -1) - mean) / std).contiguous(memory_format=torch.channels_last)


# ----------------------------------------------------------------------------- sampling
def epoch_indices(labels: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Which training images this epoch uses. The epoch always has ``len(labels)`` images.

    natural   every image once
    sqrt      class share proportional to sqrt(class size)
    balanced  every class the same share
    A class that needs more images than it has is repeated (and augmented differently each
    time); a class that needs fewer contributes a different random subset every epoch.
    """
    n = len(labels)
    if mode == "natural":
        return rng.permutation(n)
    counts = np.bincount(labels)
    weight = np.sqrt(counts) if mode == "sqrt" else np.ones_like(counts, dtype=np.float64)
    target = np.rint(n * weight / weight.sum()).astype(int)
    out = []
    for c, m in enumerate(target):
        members = np.nonzero(labels == c)[0]
        reps, rest = divmod(int(m), len(members))
        out.extend([members] * reps)
        out.append(rng.choice(members, size=rest, replace=False))
    idx = np.concatenate(out)
    rng.shuffle(idx)
    return idx


def stratified_subset(rows: list[dict], per_class: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    by: dict[int, list[dict]] = {}
    for r in rows:
        by.setdefault(r["class_index"], []).append(r)
    out = []
    for c in sorted(by):
        take = min(per_class, len(by[c]))
        out.extend(by[c][i] for i in sorted(rng.choice(len(by[c]), size=take, replace=False)))
    return out


# ----------------------------------------------------------------------------- evaluation
def evaluate(model, images: np.ndarray, labels: np.ndarray, pre: dict, classes: list[str], device, batch: int = 256) -> dict:
    import torch
    import torch.nn.functional as F

    model.eval()
    logits = []
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            logits.append(model(plain_batch(images[i:i + batch], pre).to(device)).float().cpu())
    logits = torch.cat(logits)
    y = torch.from_numpy(labels.astype(np.int64))
    loss = float(F.cross_entropy(logits, y))
    pred = logits.argmax(1).numpy()
    m = classification_metrics(confusion_matrix(labels, pred, len(classes)), classes)
    return {"loss": round(loss, 5), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "balanced_accuracy": m["balanced_accuracy"], "per_class": m["per_class"], "logits": logits.numpy()}


def plot_history(history: list[dict], path: Path, title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(ep, [h["train_loss_augmented"] for h in history], "o--", color="0.6", label="training (augmented batches, label smoothing)")
    ax[0].plot(ep, [h["train_loss"] for h in history], "s-", color="tab:blue", label="training (clean sample)")
    ax[0].plot(ep, [h["val_loss"] for h in history], "^-", color="tab:red", label="validation")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cross-entropy loss"); ax[0].set_title("Loss"); ax[0].set_yscale("log")
    ax[0].legend(fontsize=8, frameon=False); ax[0].grid(alpha=0.3, which="both")
    ax[1].plot(ep, [100 * h["train_accuracy_augmented"] for h in history], "o--", color="0.6", label="training (augmented batches)")
    ax[1].plot(ep, [100 * h["train_accuracy"] for h in history], "s-", color="tab:blue", label="training (clean sample)")
    ax[1].plot(ep, [100 * h["val_accuracy"] for h in history], "^-", color="tab:red", label="validation")
    ax[1].plot(ep, [100 * h["val_macro_f1"] for h in history], "d:", color="tab:green", label="validation macro-F1")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("%"); ax[1].set_title("Accuracy")
    ax[1].legend(fontsize=8, frameon=False, loc="lower right"); ax[1].grid(alpha=0.3)
    for a in ax:
        a.set_xticks(ep)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="folder written by prepare_dataset.py")
    ap.add_argument("--parts", nargs="*", help="dataset folders, if they moved since prepare_dataset.py ran")
    ap.add_argument("--out", required=True, help="folder for checkpoints and logs")
    ap.add_argument("--arch", default="resnet18", help="any timm model name")
    ap.add_argument("--pretrained", default=None, help="ImageNet weights file (.pth state dict), or 'none' to start from random weights")
    ap.add_argument("--img-size", type=int, default=160)
    ap.add_argument("--cache-size", type=int, default=None, help="side of the cached training images (default: 1.2 x img-size)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--drop-rate", type=float, default=0.2)
    ap.add_argument("--sampling", default="sqrt", choices=["natural", "sqrt", "balanced"])
    ap.add_argument("--augment", type=float, default=1.0, help="augmentation strength; 0 switches it off")
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of all steps used to ramp the learning rate up")
    ap.add_argument("--patience", type=int, default=4, help="stop when validation macro-F1 has not improved for this many epochs")
    ap.add_argument("--train-per-class", type=int, default=None, help="use at most this many training images per class (for quick comparisons)")
    ap.add_argument("--val-per-class", type=int, default=None, help="use at most this many validation images per class")
    ap.add_argument("--train-eval-size", type=int, default=3000, help="clean training images measured after every epoch")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all)")
    ap.add_argument("--device", default="cpu", help="'cpu', or 'cuda' if a GPU build of PyTorch is installed")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    args = ap.parse_args()

    need_torch()
    import timm
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(args.dataset)
    rows, classes = load_manifest(dataset_dir, args.parts)
    pre = {**DEFAULT_PREPROCESSING, "input_size": args.img_size}
    cache_dir = Path(args.cache_dir) if args.cache_dir else dataset_dir / "cache"
    cache_size = args.cache_size or int(round(args.img_size * 1.2 / 8) * 8)

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    if args.train_per_class:
        train_rows = stratified_subset(train_rows, args.train_per_class, args.seed)
    if args.val_per_class:
        val_rows = stratified_subset(val_rows, args.val_per_class, args.seed + 1)
    train_eval_rows = stratified_subset(train_rows, max(1, args.train_eval_size // len(classes)), args.seed + 2)
    print(f"{len(classes)} classes | training {len(train_rows):,} | validation {len(val_rows):,} | clean training sample {len(train_eval_rows):,}")

    tag = "" if not args.train_per_class else f"_sub{args.train_per_class}"
    x_train = np.array(cached_images(train_rows, cache_size, cache_dir, f"train{tag}", pre))   # into memory
    x_val = np.array(cached_images(val_rows, args.img_size, cache_dir, "val" if not args.val_per_class else f"val_sub{args.val_per_class}", pre))
    x_tev = np.array(cached_images(train_eval_rows, args.img_size, cache_dir, f"traineval{tag}", pre))
    y_train = np.array([r["class_index"] for r in train_rows])
    y_val = np.array([r["class_index"] for r in val_rows])
    y_tev = np.array([r["class_index"] for r in train_eval_rows])

    model, init = build_model(args.arch, len(classes), args.drop_rate, args.pretrained)
    model = model.to(device).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warm = max(1, int(args.warmup * total_steps))

    def lr_at(step: int) -> float:
        if step < warm:
            return args.lr * (step + 1) / warm
        t = (step - warm) / max(1, total_steps - warm)
        return args.lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * t)))

    history: list[dict] = []
    best = {"macro_f1": -1.0, "epoch": 0}
    start_epoch, bad_epochs = 1, 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        history, best, bad_epochs = ck["history"], ck["best"], ck["bad_epochs"]
        start_epoch = ck["epoch"] + 1
        print(f"Resuming after epoch {ck['epoch']} (best validation macro-F1 so far {best['macro_f1']:.4f} at epoch {best['epoch']})")

    config = {
        "script": "ai/training/train_classifier.py", "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "args": vars(args), "classes": classes, "preprocessing": pre, "cache_size": cache_size,
        "train_images": len(train_rows), "val_images": len(val_rows),
        "train_class_counts": {classes[i]: int(c) for i, c in enumerate(np.bincount(y_train, minlength=len(classes)))},
        "initialisation": init, "parameters": n_params,
        "optimizer": "AdamW", "schedule": f"linear warm-up over {warm} steps, then cosine decay to 1% of the peak learning rate",
        "steps_per_epoch": steps_per_epoch,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
                        "numpy": np.__version__, "device": str(device), "threads": torch.get_num_threads(),
                        "cpu": platform.processor() or platform.machine(), "os": platform.system()},
    }
    (out / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"{args.arch}: {n_params / 1e6:.2f} M parameters | {init['tensors_loaded']} tensors from {init['pretrained_file'] or 'random initialisation'}"
          f" | {steps_per_epoch} steps per epoch | {torch.get_num_threads()} threads on {device}")

    augment = BatchAugment(args.img_size, pre, args.seed, args.augment) if args.augment > 0 else None
    rng = np.random.default_rng(args.seed)
    for _ in range(start_epoch - 1):          # keep the sampling sequence identical when resuming
        epoch_indices(y_train, args.sampling, rng)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        idx = epoch_indices(y_train, args.sampling, rng)
        seen = correct = 0
        loss_sum = 0.0
        for b in range(steps_per_epoch):
            step = (epoch - 1) * steps_per_epoch + b
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            sel = np.sort(idx[b * args.batch:(b + 1) * args.batch])
            if len(sel) < 2:
                continue
            xb_u8 = x_train[sel]
            if augment is not None:
                xb = augment(xb_u8)
            else:
                import torch.nn.functional as F
                xb = plain_batch(xb_u8, pre)
                if cache_size != args.img_size:
                    xb = F.interpolate(xb, size=args.img_size, mode="area")
            yb = torch.from_numpy(y_train[sel]).long()
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(sel); seen += len(sel)
            correct += int((logits.argmax(1) == yb).sum())
            if (b + 1) % 50 == 0 or b + 1 == steps_per_epoch:
                el = time.perf_counter() - t0
                print(f"  epoch {epoch}/{args.epochs} step {b + 1}/{steps_per_epoch}  loss {loss_sum / seen:.4f}  acc {correct / seen:.4f}"
                      f"  {seen / el:.0f} img/s  lr {lr_at(step):.2e}  elapsed {el / 60:.1f} min", flush=True)
        train_seconds = time.perf_counter() - t0
        val = evaluate(model, x_val, y_val, pre, classes, device)
        tev = evaluate(model, x_tev, y_tev, pre, classes, device)
        row = {
            "epoch": epoch, "lr_end": round(lr_at(epoch * steps_per_epoch - 1), 8),
            "train_loss_augmented": round(loss_sum / max(1, seen), 5), "train_accuracy_augmented": round(correct / max(1, seen), 5),
            "train_loss": tev["loss"], "train_accuracy": tev["accuracy"],
            "val_loss": val["loss"], "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"],
            "val_balanced_accuracy": val["balanced_accuracy"],
            "train_seconds": round(train_seconds, 1), "epoch_seconds": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        improved = val["macro_f1"] > best["macro_f1"] + 1e-6
        state = {"model": model.state_dict(), "arch": args.arch, "classes": classes, "preprocessing": pre,
                 "drop_rate": args.drop_rate, "epoch": epoch}
        if improved:
            best = {"macro_f1": val["macro_f1"], "accuracy": val["accuracy"], "loss": val["loss"], "epoch": epoch}
            bad_epochs = 0
            torch.save(state, out / "best.pt")
            np.save(out / "best_val_logits.npy", val["logits"]); np.save(out / "val_labels.npy", y_val)
        else:
            bad_epochs += 1
        torch.save({**state, "optimizer": opt.state_dict(), "history": history, "best": best, "bad_epochs": bad_epochs}, out / "last.pt")
        with open(out / "history.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(history[0])); wr.writeheader(); wr.writerows(history)
        (out / "history.json").write_text(json.dumps({"history": history, "best": best, "selection": "highest validation macro-F1"}, indent=2), encoding="utf-8")
        plot_history(history, out / "training_curves.png",
                     f"{args.arch}, {args.img_size}px, {len(train_rows):,} training images, sampling={args.sampling}")
        print(f"epoch {epoch}: train(aug) loss {row['train_loss_augmented']:.4f} acc {row['train_accuracy_augmented']:.4f} | "
              f"train(clean) loss {row['train_loss']:.4f} acc {row['train_accuracy']:.4f} | "
              f"val loss {row['val_loss']:.4f} acc {row['val_accuracy']:.4f} macro-F1 {row['val_macro_f1']:.4f}"
              f"{'  <- best so far' if improved else ''} | {row['epoch_seconds'] / 60:.1f} min", flush=True)
        if bad_epochs >= args.patience:
            print(f"Stopping early: validation macro-F1 has not improved for {args.patience} epochs.")
            break

    config.update(finished_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), epochs_run=len(history), best=best,
                  total_training_minutes=round(sum(h["epoch_seconds"] for h in history) / 60.0, 1))
    (out / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nBest epoch {best['epoch']}: validation macro-F1 {best['macro_f1']:.4f}, accuracy {best.get('accuracy', float('nan')):.4f}")
    print(f"Checkpoint: {out / 'best.pt'}")
    print("The platform does not use this model yet. Measure it on the test split and register it:")
    print(f"  python ai/training/evaluate_classifier.py --dataset {args.dataset} --run {args.out} --model-version 1.0.0 --register")
    return 0


if __name__ == "__main__":
    sys.exit(main())
