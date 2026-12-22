# Model registry

This folder is where a trained model is registered. From version 1.3.0 it holds
one: an image classifier for 11 phytoplankton classes.

| File | |
|---|---|
| `phyto_classifier.onnx` | the trained network |
| `manifest.json` | what the model is, how it was measured, and every figure the app shows |
| `MODEL_CARD.md` | the same in plain words, written by the evaluation script |
| `evaluation/` | confusion matrix, per-class table, training curves, calibration, the most confident mistakes, the test predictions, the dataset audit |

Read `MODEL_CARD.md` before you rely on a label. In particular: the classifier
knows only its own classes and cannot answer "none of these".

## What counts as a registered model

`manifest.json` must exist here, name a `weights_file` that exists in this
folder, and list a non-empty `classes` array. Then, by `task`:

**`"marine_microorganism_classification"`** (an image classifier, ONNX)

1. `metrics.accuracy` and `metrics.test_images` are present: a classifier
   without a measured result on held-out images is not registered;
2. `weights_sha256` equals the SHA-256 of the weights file, so the figures
   cannot end up attached to a different network;
3. `Unknown` is not one of the classes;
4. the network loads (OpenCV's DNN module, which the app already installs) and
   has as many outputs as there are classes.

The manifest of a classifier also carries `temperature` (so that the confidence
is calibrated), `min_confidence` (below it the app shows `Unknown` instead of a
class, whatever threshold is set), `preprocessing` (input size, the smallest
image side, the background border for cut-outs) and `image_stats` (the reference
of the domain-shift indicator). The evaluation script writes all of them.

**`"marine_microorganism_detection"`** (an Ultralytics YOLO detector, `.pt`)

1. the model loads through Ultralytics and its class names match the manifest.

If any rule fails, the app runs the classical engine and Settings, Engine shows
the reason.

**A weights file on its own is deliberately ignored.** Dropping a
COCO-pretrained `yolov8n.pt` or any `.onnx` here does not switch engines; the
start-up log says so. A generic network is not a marine microorganism model, and
presenting one as such would be the most misleading thing this project could do.

## Without a registered model

Move `manifest.json` away and reload. The interface then names the classical
engine, and:

- organisms are located by a classical computer-vision detector (real image
  processing, not a mock);
- labels come from a transparent morphology heuristic and are reported as
  `demo_heuristic`;
- no accuracy, precision, recall or mAP figure is shown anywhere, because none
  has been measured.

Counting, unknown tracking, similarity search, the database, analytics and PDF
reports work the same with every engine.

## Registering a model

A classifier, from images sorted into class folders:

```bash
pip install -r requirements-ai.txt
python ai/training/prepare_dataset.py   --parts path/to/Part1 path/to/Part2 --out runs/phyto/dataset
python ai/training/train_classifier.py  --dataset runs/phyto/dataset --out runs/phyto/train \
       --arch resnet18 --pretrained pretrained/resnet18_a1_0-d63eafa0.pth --epochs 5
python ai/training/evaluate_classifier.py --dataset runs/phyto/dataset --run runs/phyto/train \
       --model-version 1.0.0 --class-info ai/training/class_info_phytoplankton.json --register
```

A detector, from frames with YOLO box labels:

```bash
python ai/training/train.py    --data path/to/marine.yaml --epochs 100
python ai/training/evaluate.py --weights ai/models/marine_yolo.pt \
       --data path/to/marine.yaml --split val --model-version 1.0.0
```

Then reload without restarting:

```bash
curl -X POST http://127.0.0.1:8000/api/system/model/reload
```

The evaluation script is what registers a model, because it is what measures
it. `manifest.example.json` shows the structure for a detector; its metric
fields are `null` rather than plausible-looking numbers, so that a copied
example can never be mistaken for a validated model. Full walkthrough:
`docs/TRAINING.md`.

## Classes

The platform's own classes are `Diatom`, `Copepod`, `Dinoflagellate`,
`Cyanobacteria` and `Other`. A registered model may use these, or its own (the
shipped classifier has species and genus classes). For its own classes
`manifest.class_info` names the platform class each one belongs to, which keeps
rules written for the platform classes working.

`Unknown` is **not** a training class. It is the decision the platform makes
when a label falls below the confidence threshold, and it is what feeds the
unknown-organism module.

## Git

The registered classifier (`phyto_classifier.onnx`, 45 MB, with `manifest.json`,
`MODEL_CARD.md` and `evaluation/`) is meant to be committed, so that a clone of
the repository can use it. GitHub accepts files up to 100 MB. `.gitignore` leaves
out PyTorch checkpoints (`*.pt`, `*.pth`), the `runs` folder and the downloaded
starting weights in `pretrained`.
