"""Audit a folder-per-class image dataset and write leakage-free train / validation / test splits.

The dataset is one or more folders ("parts") that each contain one sub-folder per
class::

    Part1/Skeletonema_marinoi/*.png
    Part2/Heterocapsa_triquetra/*.png

All parts are treated as ONE dataset. Nothing in the original folders is
modified, moved, renamed or copied: the split is a list (``dataset_manifest.csv``)
that points at the original files.

    python ai/training/prepare_dataset.py --parts D:/data/Part1 D:/data/Part2 --out runs/phyto/dataset

What it checks, and writes to ``--out``:

    dataset_manifest.csv    one row per image file: class, size, hashes, duplicate group, split
    dataset_audit.json      classes, formats, dimensions, imbalance, corrupted files, duplicates
    dataset_roots.json      where the parts were found on THIS computer
    class_distribution.png  images per class and split
    image_sizes.png         width / height distribution

Leakage rules:

* a file that cannot be decoded is excluded;
* files with identical bytes or identical pixels are one image: one copy is kept;
* images with the same pixel dimensions and a mean absolute difference of at most
  ``--near-dup-mad`` grey levels are "near duplicates": they are kept, but always
  in the same split;
* identical pixels filed under two different classes are a labelling conflict and
  every copy is excluded;
* the split is stratified per class and decided by a hash of the image content and
  ``--seed``, so it is reproducible and does not depend on file order.

The file names in a folder-per-class dataset usually no longer say which water
sample, slide or date an image came from. When they do not, images of one sample
can fall on both sides of the split, and this script cannot prevent that. The
audit states it (``"split_unit"``) so the limit travels with the numbers.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
THUMB = 24  # side of the square thumbnail used to shortlist near-duplicate candidates
SCRIPT_VERSION = "1.0"


# ----------------------------------------------------------------------------- discovery
def discover(parts: list[Path]) -> list[dict]:
    """Every image file under the parts, with its class (= name of the folder that holds it)."""
    rows = []
    for pi, root in enumerate(parts):
        if not root.is_dir():
            raise SystemExit(f"Not a folder: {root}")
        for dirpath, _dirnames, filenames in os.walk(root):
            images = sorted(f for f in filenames if Path(f).suffix.lower() in IMAGE_EXTENSIONS)
            if not images:
                continue
            d = Path(dirpath)
            if d == root:
                raise SystemExit(f"{root} holds images directly. Expected one sub-folder per class.")
            for f in images:
                rows.append({"part_index": pi, "part": root.name, "class": d.name,
                             "rel_path": (d / f).relative_to(root).as_posix(), "abs_path": str(d / f)})
    return rows


# ----------------------------------------------------------------------------- per-image probe
def _to_gray(im: Image.Image) -> np.ndarray:
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(im, dtype=np.float32)
        lo, hi = float(a.min()), float(a.max())
        return ((a - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(a)).astype(np.uint8)
    return np.asarray(im.convert("L"), dtype=np.uint8)


def border_median(gray: np.ndarray) -> int:
    """Median of the outermost pixel frame: the background level of a single-object image."""
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return int(np.median(gray))
    frame = np.concatenate([gray[0, :], gray[-1, :], gray[1:-1, 0], gray[1:-1, -1]])
    return int(np.median(frame))


def square_thumbnail(gray: np.ndarray, side: int = THUMB) -> np.ndarray:
    """Pad to a square with the background level, then shrink. Keeps the aspect ratio."""
    h, w = gray.shape
    s = max(h, w)
    canvas = np.full((s, s), border_median(gray), np.uint8)
    y0, x0 = (s - h) // 2, (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = gray
    return np.asarray(Image.fromarray(canvas).resize((side, side), Image.BOX), dtype=np.uint8)


def probe(path: str) -> dict:
    out = {"ok": False}
    try:
        data = Path(path).read_bytes()
        out["bytes"] = len(data)
        out["sha256"] = hashlib.sha256(data).hexdigest()
        if not data:
            raise ValueError("empty file")
        Image.open(io.BytesIO(data)).verify()          # structure check
        im = Image.open(io.BytesIO(data))
        im.load()                                      # full decode: catches truncated data
        out.update(format=im.format, mode=im.mode, width=im.width, height=im.height)
        if im.width < 1 or im.height < 1:
            raise ValueError("zero-sized image")
        h = hashlib.sha1(f"{im.mode}|{im.width}x{im.height}|".encode())
        h.update(im.tobytes())
        out["pixel_hash"] = h.hexdigest()
        gray = _to_gray(im)
        if im.mode in ("RGB", "RGBA"):
            rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
            out["is_gray"] = bool((np.abs(rgb[..., 0] - rgb[..., 1]).max() <= 1) and (np.abs(rgb[..., 1] - rgb[..., 2]).max() <= 1))
        else:
            out["is_gray"] = im.mode in ("L", "1", "I;16", "I;16B", "I;16L", "I", "F", "LA")
        out.update(mean=round(float(gray.mean()), 2), std=round(float(gray.std()), 2),
                   background=border_median(gray), thumb=square_thumbnail(gray).tobytes(), ok=True)
    except Exception as exc:  # noqa: BLE001 - any failure means "this file is not a usable image"
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


# ----------------------------------------------------------------------------- duplicates
class DisjointSet:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _load_gray(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return _to_gray(im)


def near_duplicate_pairs(rows: list[dict], mad_max: float, shortlist_mad: float = 4.0) -> list[tuple[int, int, float]]:
    """Pairs of different-pixel images with the same dimensions that are almost the same picture."""
    by_dim: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r["ok"]:
            by_dim[(r["width"], r["height"])].append(i)
    pairs: list[tuple[int, int, float]] = []
    for idxs in by_dim.values():
        if len(idxs) < 2:
            continue
        thumbs = np.stack([np.frombuffer(rows[i]["thumb"], np.uint8) for i in idxs]).astype(np.float32)
        for a in range(len(idxs) - 1):
            d = np.abs(thumbs[a + 1:] - thumbs[a]).mean(axis=1)
            for off in np.nonzero(d <= shortlist_mad)[0]:
                i, j = idxs[a], idxs[a + 1 + int(off)]
                if rows[i]["pixel_hash"] == rows[j]["pixel_hash"]:
                    continue  # identical pixels are handled as exact duplicates
                ga, gb = _load_gray(rows[i]["abs_path"]), _load_gray(rows[j]["abs_path"])
                mad = float(np.abs(ga.astype(np.int16) - gb.astype(np.int16)).mean())
                if mad <= mad_max:
                    pairs.append((i, j, round(mad, 3)))
    return pairs


# ----------------------------------------------------------------------------- split
def split_key(seed: int, content_hash: str) -> str:
    return hashlib.sha256(f"{seed}:{content_hash}".encode()).hexdigest()


def assign_splits(rows: list[dict], val_frac: float, test_frac: float, seed: int) -> None:
    """Stratified per class; all members of a duplicate group go to the same split."""
    by_class: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        if r["split"] == "":
            by_class[r["class"]][r["group_id"]].append(i)
    for cls, groups in by_class.items():
        order = sorted(groups, key=lambda g: split_key(seed, min(rows[i]["pixel_hash"] for i in groups[g])))
        n = sum(len(groups[g]) for g in order)
        n_test, n_val = int(round(n * test_frac)), int(round(n * val_frac))
        taken = 0
        for g in order:
            name = "test" if taken < n_test else "val" if taken < n_test + n_val else "train"
            for i in groups[g]:
                rows[i]["split"] = name
            taken += len(groups[g])


# ----------------------------------------------------------------------------- reporting
def _dist(values) -> dict:
    a = np.asarray(list(values), dtype=np.float64)
    if a.size == 0:
        return {}
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return {"min": float(a.min()), "p05": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
            "mean": round(float(a.mean()), 2), "p75": float(q[3]), "p95": float(q[4]), "max": float(a.max())}


def plots(rows: list[dict], classes: list[str], out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[note] matplotlib is not installed: plots skipped")
        return
    used = [r for r in rows if r["split"] in ("train", "val", "test")]
    counts = {s: Counter(r["class"] for r in used if r["split"] == s) for s in ("train", "val", "test")}
    order = sorted(classes, key=lambda c: -sum(counts[s][c] for s in counts))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 1.6))
    left = np.zeros(len(order))
    for s, shade in (("train", "0.25"), ("val", "0.55"), ("test", "0.80")):
        v = np.array([counts[s][c] for c in order])
        ax.barh(order, v, left=left, color=shade, edgecolor="black", linewidth=0.4, label=s)
        left += v
    for y, total in enumerate(left):
        ax.text(total, y, f" {int(total):,}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("images (after removing corrupted files and duplicates)")
    ax.set_title("Images per class and split")
    ax.legend(frameon=False)
    ax.set_xlim(0, left.max() * 1.12)
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png", dpi=150)
    plt.close(fig)

    w = np.array([r["width"] for r in used]); h = np.array([r["height"] for r in used])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].hexbin(w, h, gridsize=60, bins="log", cmap="Greys", mincnt=1)
    axes[0].set_xlabel("width (px)"); axes[0].set_ylabel("height (px)"); axes[0].set_title("Image dimensions")
    axes[1].hist(np.maximum(w, h), bins=60, color="0.35"); axes[1].set_xlabel("longest side (px)"); axes[1].set_title("Longest side")
    axes[2].hist(np.log2(w / h), bins=60, color="0.35"); axes[2].set_xlabel("log2(width / height)"); axes[2].set_title("Aspect ratio")
    for a in axes[1:]:
        a.set_ylabel("images")
    fig.tight_layout()
    fig.savefig(out / "image_sizes.png", dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", required=True, help="one or more dataset folders, each with one sub-folder per class")
    ap.add_argument("--out", required=True, help="folder for the manifest and the audit (created if missing)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--near-dup-mad", type=float, default=2.0,
                    help="same-size images whose mean absolute difference is at most this many grey levels share a split")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    args = ap.parse_args()
    if not (0 < args.val_frac < 0.5 and 0 < args.test_frac < 0.5):
        raise SystemExit("--val-frac and --test-frac must be between 0 and 0.5")

    parts = [Path(p).resolve() for p in args.parts]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = discover(parts)
    if not rows:
        raise SystemExit("No image files found.")
    print(f"Found {len(rows):,} image files in {len(parts)} part(s). Reading every file ...")
    with Pool(args.workers) as pool:
        probed = pool.map(probe, [r["abs_path"] for r in rows], chunksize=256)
    for r, p in zip(rows, probed):
        r.update(p)
        r.update(split="", note="", group_id=-1)

    # ---- classes ------------------------------------------------------------
    classes = sorted({r["class"] for r in rows})
    class_parts: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        class_parts[r["class"]].add(r["part"])
    shared = {c: sorted(p) for c, p in class_parts.items() if len(p) > 1}

    # ---- corrupted ----------------------------------------------------------
    corrupted = [r for r in rows if not r["ok"]]
    for r in corrupted:
        r["split"], r["note"] = "excluded", f"corrupted: {r.get('error', '?')}"

    # ---- duplicates ---------------------------------------------------------
    ds = DisjointSet(len(rows))
    first_by_sha: dict[str, int] = {}
    first_by_pix: dict[str, int] = {}
    byte_dups = pixel_dups = 0
    for i, r in enumerate(rows):
        if not r["ok"]:
            continue
        j = first_by_sha.setdefault(r["sha256"], i)
        if j != i:
            ds.union(i, j); byte_dups += 1
        k = first_by_pix.setdefault(r["pixel_hash"], i)
        if k != i:
            ds.union(i, k)
            if j == i:
                pixel_dups += 1
    print("Searching for near-duplicates ...")
    near = near_duplicate_pairs(rows, args.near_dup_mad)
    for i, j, _mad in near:
        ds.union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r["ok"]:
            r["group_id"] = ds.find(i)
            groups[r["group_id"]].append(i)
    conflicts = 0
    removed_duplicates = 0
    for members in groups.values():
        if len(members) == 1:
            continue
        if len({rows[i]["class"] for i in members}) > 1:
            conflicts += 1
            for i in members:
                others = sorted({rows[k]["class"] for k in members} - {rows[i]["class"]})
                rows[i]["split"], rows[i]["note"] = "excluded", "same image is also filed under: " + ", ".join(others)
            continue
        seen: dict[str, int] = {}
        for i in sorted(members, key=lambda k: (rows[k]["part_index"], rows[k]["rel_path"])):
            keep = seen.setdefault(rows[i]["pixel_hash"], i)
            if keep != i:
                rows[i]["split"], rows[i]["note"] = "excluded", f"identical to {rows[keep]['part']}/{rows[keep]['rel_path']}"
                removed_duplicates += 1

    # ---- split --------------------------------------------------------------
    assign_splits(rows, args.val_frac, args.test_frac, args.seed)
    class_index = {c: i for i, c in enumerate(classes)}

    # leakage self-check: no content hash and no duplicate group may appear in two splits
    seen_split: dict[str, str] = {}
    group_split: dict[int, str] = {}
    for r in rows:
        if r["split"] in ("train", "val", "test"):
            if seen_split.setdefault(r["pixel_hash"], r["split"]) != r["split"]:
                raise SystemExit("internal error: one image content landed in two splits")
            if group_split.setdefault(r["group_id"], r["split"]) != r["split"]:
                raise SystemExit("internal error: one duplicate group landed in two splits")

    # ---- write manifest -----------------------------------------------------
    fields = ["part", "rel_path", "class", "class_index", "split", "width", "height", "mode", "format", "bytes",
              "mean", "std", "background", "sha256", "pixel_hash", "group_id", "note"]
    with open(out / "dataset_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({**{k: r.get(k, "") for k in fields}, "class_index": class_index[r["class"]]})
    (out / "dataset_roots.json").write_text(json.dumps(
        {"note": "Paths on the computer where prepare_dataset.py ran. Pass --parts to the other scripts if the data moved.",
         "parts": [{"name": p.name, "path": str(p)} for p in parts]}, indent=2), encoding="utf-8")

    # ---- audit --------------------------------------------------------------
    ok = [r for r in rows if r["ok"]]
    used = [r for r in rows if r["split"] in ("train", "val", "test")]
    per_class = {}
    for c in classes:
        mine = [r for r in rows if r["class"] == c]
        mine_ok = [r for r in mine if r["ok"]]
        per_class[c] = {
            "part": sorted(class_parts[c]),
            "files": len(mine),
            "corrupted": sum(1 for r in mine if not r["ok"]),
            "excluded_duplicates_or_conflicts": sum(1 for r in mine if r["ok"] and r["split"] == "excluded"),
            "usable": sum(1 for r in mine if r["split"] in ("train", "val", "test")),
            **{s: sum(1 for r in mine if r["split"] == s) for s in ("train", "val", "test")},
            "median_width": float(np.median([r["width"] for r in mine_ok])) if mine_ok else None,
            "median_height": float(np.median([r["height"] for r in mine_ok])) if mine_ok else None,
            "median_longest_side": float(np.median([max(r["width"], r["height"]) for r in mine_ok])) if mine_ok else None,
            "mean_intensity": round(float(np.mean([r["mean"] for r in mine_ok])), 2) if mine_ok else None,
        }
    usable_counts = [v["usable"] for v in per_class.values()]
    small = [min(r["width"], r["height"]) for r in ok]
    audit = {
        "script": f"ai/training/prepare_dataset.py v{SCRIPT_VERSION}",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "parts": [p.name for p in parts],
        "files_found": len(rows),
        "classes": classes,
        "class_count": len(classes),
        "classes_present_in_more_than_one_part": shared,
        "formats": dict(Counter(r["format"] for r in ok)),
        "extensions": dict(Counter(Path(r["rel_path"]).suffix.lower() for r in rows)),
        "pixel_modes": dict(Counter(r["mode"] for r in ok)),
        "grayscale_content": {"gray": sum(1 for r in ok if r["is_gray"]), "colour": sum(1 for r in ok if not r["is_gray"])},
        "dimensions": {
            "width": _dist(r["width"] for r in ok), "height": _dist(r["height"] for r in ok),
            "longest_side": _dist(max(r["width"], r["height"]) for r in ok),
            "shortest_side": _dist(small),
            "aspect_ratio_long_over_short": _dist(max(r["width"], r["height"]) / min(r["width"], r["height"]) for r in ok),
            "distinct_sizes": len({(r["width"], r["height"]) for r in ok}),
            "shortest_side_below": {str(t): int(sum(1 for s in small if s < t)) for t in (16, 32, 64, 128)},
        },
        "file_size_bytes": _dist(r["bytes"] for r in ok),
        "intensity": {"mean_of_means": round(float(np.mean([r["mean"] for r in ok])), 2),
                      "background_level": _dist(r["background"] for r in ok)},
        "corrupted_files": [{"file": f"{r['part']}/{r['rel_path']}", "error": r.get("error")} for r in corrupted],
        "duplicates": {
            "files_with_identical_bytes_to_an_earlier_file": byte_dups,
            "files_with_identical_pixels_but_different_bytes": pixel_dups,
            "near_duplicate_pairs": len(near),
            "near_duplicate_definition": f"same pixel dimensions and mean absolute difference <= {args.near_dup_mad} grey levels",
            "near_duplicate_examples": [{"a": f"{rows[i]['part']}/{rows[i]['rel_path']}", "b": f"{rows[j]['part']}/{rows[j]['rel_path']}",
                                         "mean_abs_difference": m} for i, j, m in near[:20]],
            "groups_with_conflicting_labels": conflicts,
            "duplicate_copies_removed": removed_duplicates,
            "files_excluded_for_conflicting_labels": sum(1 for r in rows if r["note"].startswith("same image is also filed")),
        },
        "usable_images": len(used),
        "imbalance": {"largest_class": max(per_class, key=lambda c: per_class[c]["usable"]),
                      "smallest_class": min(per_class, key=lambda c: per_class[c]["usable"]),
                      "ratio_largest_to_smallest": round(max(usable_counts) / max(1, min(usable_counts)), 2)},
        "split": {"seed": args.seed, "val_frac": args.val_frac, "test_frac": args.test_frac,
                  "train": sum(1 for r in used if r["split"] == "train"),
                  "val": sum(1 for r in used if r["split"] == "val"),
                  "test": sum(1 for r in used if r["split"] == "test"),
                  "method": "stratified per class; order decided by sha256(seed + image content hash); duplicate groups stay together",
                  "split_unit": "single image (file names carry no sample, slide or date, so images of one water sample "
                                "can be on both sides of the split)",
                  "leakage_self_check": "passed: no image content and no duplicate group appears in two splits"},
        "per_class": per_class,
    }
    (out / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    plots(rows, classes, out)

    # ---- console summary ----------------------------------------------------
    print(f"\nClasses: {len(classes)}   files: {len(rows):,}   usable: {len(used):,}   "
          f"corrupted: {len(corrupted)}   duplicate copies removed: {removed_duplicates}   label conflicts: {conflicts}")
    print(f"{'class':38s} {'files':>7s} {'usable':>7s} {'train':>7s} {'val':>6s} {'test':>6s}")
    for c in classes:
        v = per_class[c]
        print(f"{c:38s} {v['files']:7d} {v['usable']:7d} {v['train']:7d} {v['val']:6d} {v['test']:6d}")
    print(f"\nWritten to {out}: dataset_manifest.csv, dataset_audit.json, dataset_roots.json, class_distribution.png, image_sizes.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
