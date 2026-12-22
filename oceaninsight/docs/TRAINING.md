# Training a model

Two kinds of model can be registered. Pick by the data you have.

| You have | Train | Scripts |
|---|---|---|
| **One organism per image**, sorted into one folder per class (flow-cytometer images, crops) | an image **classifier** | `prepare_dataset.py`, `train_classifier.py`, `evaluate_classifier.py` |
| **Whole microscope frames with a box drawn round every organism** (YOLO labels) | an object **detector** | `train.py`, `evaluate.py` |

A classifier that was trained on the 11-class phytoplankton dataset ships in
`ai/models`. You do not need to train anything to use it. This page is for
training again, on the same data or on your own.

---

## A. Image classifier

The classifier names an organism; it does not find it. In the app a small image
is classified whole, and in a large frame the classical detector finds the
objects and each one is classified (see `docs/MODEL_TRANSPARENCY.md`).

### 1. Install

In a VS Code terminal (PowerShell) in the project folder:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
```

This installs PyTorch, timm, onnx and matplotlib. On Windows the plain command
gives the CPU build of PyTorch, which is enough. With an NVIDIA GPU, install the
matching build from <https://pytorch.org/get-started/locally/> first and add
`--device cuda` to the training command.

### 2. Put the data in place

One folder per class, in one or more "parts". Nothing in these folders is ever
changed:

```
D:\data\Claude_Upload_Part1\Skeletonema_marinoi\*.png
D:\data\Claude_Upload_Part2\Heterocapsa_triquetra\*.png
```

Rules that matter:

- **`Unknown` is not a class.** It is what the app says when the confidence is
  below the threshold.
- Every class needs enough images to leave some for testing: with the default
  split, 15% of each class is test data.

### 3. Check the data and make the split

```powershell
.\.venv\Scripts\python.exe ai\training\prepare_dataset.py --parts D:\data\Claude_Upload_Part1 D:\data\Claude_Upload_Part2 --out runs\phyto\dataset
```

It reads every file and writes to `runs\phyto\dataset`:

| File | What it holds |
|---|---|
| `dataset_manifest.csv` | one row per image: class, size, checksum, and `train`, `val`, `test` or `excluded` |
| `dataset_audit.json` | classes, formats, sizes, class imbalance, corrupted files, duplicates |
| `class_distribution.png`, `image_sizes.png` | the same as pictures |

How leakage between the splits is prevented:

- a file that cannot be decoded is excluded;
- identical files (same bytes or same pixels) count once;
- near-identical images (same size, mean difference of at most 2 grey levels)
  always go to the same split;
- the same image filed under two classes is excluded from both;
- the split is 70 / 15 / 15, stratified per class, and decided by a hash of the
  image content and the seed, so it is the same on every computer.

What it cannot prevent: if the file names do not say which water sample an image
came from, images of one sample land in both training and test. The audit says
so (`split_unit`). Test accuracy is then optimistic for a new sample.

### 4. Get the starting weights

Training starts from a network that already knows ordinary photographs
(ImageNet). Download this file once and put it in a folder named `pretrained`:

<https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth>

(47 MB, the ResNet-18 weights published by the timm library, Apache-2.0. The last
eight characters of the name are the start of its SHA-256.) To train without it,
pass `--pretrained none`; expect clearly worse results for the same time.

### 5. Train

```powershell
.\.venv\Scripts\python.exe ai\training\train_classifier.py --dataset runs\phyto\dataset --out runs\phyto\train --arch resnet18 --pretrained pretrained\resnet18_a1_0-d63eafa0.pth --epochs 5
```

What the script does, in plain words:

| | |
|---|---|
| Preprocessing | greyscale; background brought to one grey level; padded to a square so the organism is never stretched; resized to 160 px. The same function (`ai/roi_classifier.standardise`) runs in the app. |
| Augmentation | flips, rotation, zoom, shift, brightness, contrast, blur, noise. An organism has no "up", so these do not change its class. |
| Class imbalance | each epoch draws every class in proportion to the square root of its size, so rare classes are seen more often than their share. |
| Against over-fitting | augmentation, label smoothing, weight decay, dropout, and the checkpoint is chosen by **validation macro-F1**. |
| Every epoch | validation loss, accuracy and macro-F1, and the same on a fixed clean sample of the training images, so the gap between the two is visible. |
| Output | `best.pt`, `last.pt`, `history.csv`, `training_curves.png`, `train_config.json` |

`--resume` continues after an interruption. `--train-per-class 500 --epochs 3`
gives a quick trial run. The test split is not read during training.

Time, measured for the shipped model: 84 minutes for 5 epochs
on 2 CPU cores without a GPU.

### 6. Measure and register

```powershell
.\.venv\Scripts\python.exe ai\training\evaluate_classifier.py --dataset runs\phyto\dataset --run runs\phyto\train --model-version 1.0.0 --class-info ai\training\class_info_phytoplankton.json --register
```

This is the only script that produces the figures the app shows. It:

1. exports `best.pt` to ONNX and checks that the export answers like PyTorch;
2. fits two numbers on the validation split: the softmax temperature, so that
   the confidence is as honest as one number can make it, and the model's
   minimum confidence, the level below which the least certain 1% of the
   validation images fall (below it the app shows `Unknown`);
3. reads the **test split once** through the same code the app uses, starting
   from the original image files, and writes accuracy, balanced accuracy,
   precision, recall, F1 (macro, weighted, per class), the confusion matrix,
   calibration, and what each confidence threshold would turn into `Unknown`;
4. runs a stress test on altered validation images (lamp, focus, noise, JPEG,
   rotation, resolution, more background), and checks inside the app's own
   pipeline: how the app reads each test image, larger composite frames ("field
   mode"), generated drawings that are not plankton, and what the domain-shift
   indicator and the quality grade say about the test images;
5. with `--register`, copies the network to `ai\models`, and writes
   `manifest.json`, `MODEL_CARD.md` and the `evaluation` folder there.

Without `--register` the app is unchanged. `--class-info` is a small JSON file
that gives each class its platform group (`Diatom`, `Cyanobacteria`, ...), a
colour and a one-line description; rules written for the platform groups, such
as "cyanobacteria need laboratory verification", then keep working.

### 7. Use it

Restart the server (`.\run.bat`), or without restarting:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/system/model/reload
```

The chip in the header now names the model. If it still says "Classical engine",
Settings, Engine shows the reason: no measured accuracy in the manifest, a
weights file that is not the one that was measured, or a class named `Unknown`.

### Going back to the classical engine

Move `manifest.json` out of `ai\models` and reload. Nothing else changes.

---

## B. Object detector (YOLO)

### 1. Dependencies

```bash
pip install -r requirements-ai.txt
```

A GPU is strongly recommended; CPU training on microscopy imagery at 960 px is slow.

### 2. Dataset

Standard Ultralytics layout:

```
marine/
  images/train/  images/val/
  labels/train/  labels/val/     # YOLO txt: class cx cy w h, normalised
  marine.yaml
```

```yaml
path: D:/datasets/marine
train: images/train
val: images/val
names:
  0: Diatom
  1: Copepod
  2: Dinoflagellate
  3: Cyanobacteria
  4: Other
```

Notes that matter more than they look:

- **`Unknown` is not a class.** It is what the platform records when confidence
  falls below the threshold. Training it as a class breaks the unknown-organism
  module, which depends on `Unknown` meaning "the model declined to commit".
- **Hold out a real validation split**, ideally from different samples, slides or
  stations than the training images. Near-duplicate crops across splits inflate
  every metric you will later print in a report.
- Microscopy objects are small; keep `--imgsz` at 960 or higher and prefer
  tiling large frames over downscaling them.
- Record where the data came from and its version. It goes in the manifest, and
  from there into every PDF.

### 3. Train

```bash
python ai/training/train.py --data path/to/marine.yaml --epochs 100 --imgsz 960 --batch 8
```

Weights are copied to `ai/models/marine_yolo.pt`. The platform is **still**
running its current engine at this point, by design.

### 4. Evaluate — this is what registers the model

```bash
python ai/training/evaluate.py --weights ai/models/marine_yolo.pt \
    --data path/to/marine.yaml --split val \
    --model-version 1.0.0 --dataset-version 2026-03
```

This runs Ultralytics validation and writes `ai/models/manifest.json` containing
precision, recall, F1, mAP@50, mAP@50:95, per-class metrics, inference time and
the test image count — all measured, none estimated. Use `--dry-run` to see the
numbers without registering. Only one model is registered at a time: this
replaces a registered classifier.

### 5. Activate

```bash
curl -X POST http://127.0.0.1:8000/api/system/model/reload
```

The chip in the header should now show the model name and version, and
Settings, Engine should show the metrics.
If it still says "Classical engine", the reason is in `GET /api/system/model` and in the
server log — a missing weights file, a `task` mismatch, an empty class list, or
Ultralytics failing to load.

---

## Embeddings

The unknown-similarity embedder is independent of the detector and of the
classifier. The default `hc-v1` handcrafted embedder needs no extra
dependencies. With torch installed you can set `OI_EMBEDDING_BACKEND=resnet18`
for a generic CNN embedding — it is labelled generic because it was not trained
on marine imagery either.

Changing the embedder changes `feature_version`, and observations are only
compared within the same version. Older observations are not lost; they simply
stop being comparable with new ones, which is the honest behaviour.
