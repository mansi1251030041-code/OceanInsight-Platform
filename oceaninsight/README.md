# OceanInsight

**AI-Powered Marine Microscopy & Biodiversity Intelligence Platform.**

> See what the model knows. Discover what it doesn't.

OceanInsight is not primarily "AI that recognises plankton". It recognises known
organisms, **measures when its own evidence is weak**, discovers recurring visual
patterns among the observations it cannot name, detects when acquisition
conditions have drifted, and turns that uncertainty into structured research data
a human can verify.

> **A trained classifier is included from version 1.3.0.** It names 11
> phytoplankton classes in single-organism images. On 7,228 held-out test
> images it reached 99.39% accuracy and 99.29% macro-F1. It knows only those
> 11 classes and cannot answer "none of these", and the figures apply to images
> like its training images, cropped the same way, not to every microscope. Read
> [`ai/models/MODEL_CARD.md`](ai/models/MODEL_CARD.md) before relying on a label.
>
> The interface names the active engine everywhere, and every figure it shows is
> read from the model manifest. Without a registered model the engine is classical
> computer vision plus a transparent morphology heuristic, and **no accuracy
> figure is displayed anywhere**. Counting, image quality, knowledge boundary,
> discovery, similarity, verification, analytics and reports work with every
> engine. See [`docs/MODEL_TRANSPARENCY.md`](docs/MODEL_TRANSPARENCY.md).

---

## Quick start

### Windows 10 / 11

```powershell
.\setup.bat
.\run.bat
```

`setup.bat` creates `.venv`, installs dependencies, copies `.env.example` to
`.env` and initialises the database. `run.bat` starts the server and opens
<http://127.0.0.1:8000>. The leading `.\` is needed in PowerShell, which is the
default terminal in VS Code, and does no harm in the Command Prompt.

**Updating from 1.2.0 or earlier.** Keep your `.env`, `database`, `uploads` and
`reports`, replace everything else, and start with `.\run.bat`. The database
gains one column by itself on the first start; nothing is deleted. Samples you
analysed before keep the engine they were analysed with. A browser that used an
earlier version keeps a saved copy of its pages: if the header does not name the
new model, press F5 once.

**Trying the trained classifier.** Start the app, open Analyze, and drop one of
the images from [`docs/examples/phyto`](docs/examples/phyto) (one test image per
class). The result names the class, its confidence and its group. Nothing extra
has to be installed: OpenCV runs the network.

### macOS / Linux

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m backend.init_db
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Requires **Python 3.10+**. No database server is needed — SQLite is the default.

| URL | |
|---|---|
| <http://127.0.0.1:8000> | landing page |
| <http://127.0.0.1:8000/app> | dashboard |
| <http://127.0.0.1:8000/api/docs> | interactive API documentation |

Run the tests with `.\test.bat`, or `python -m pytest tests -v`
(expected: `165 passed, 2 xfailed`; the two expected failures document that
touching organisms are not yet separated).

**Version 1.3.0** adds the trained classifier, the scripts that produced it, and
the option to read a small image as one organism. **Version 1.2.0** rebuilt the
interface on the same six views. **Version 1.1.0** fixed nine defects found in an
end-to-end audit. All are described in [`CHANGELOG.md`](CHANGELOG.md). What is and is not
implemented, what is scientifically supportable, and what is ready to use are in
[`docs/AUDIT_1_ARCHITECTURE_AND_CODE.md`](docs/AUDIT_1_ARCHITECTURE_AND_CODE.md),
[`docs/AUDIT_2_SCIENTIFIC_VALIDATION.md`](docs/AUDIT_2_SCIENTIFIC_VALIDATION.md),
[`docs/INNOVATION_AND_IP_REGISTER.md`](docs/INNOVATION_AND_IP_REGISTER.md) and
[`docs/AUDIT_4_PRODUCTION_READINESS.md`](docs/AUDIT_4_PRODUCTION_READINESS.md).

---

## The workflow

**See.** Drop one image or a whole batch (or capture from a USB microscope). Each
frame is validated, checksummed and stored, then run through seven stages you
watch complete with real timings.

**Understand.** Per-class counts, percentages and average confidence, with the
bounding box and crop behind every number kept on file.

**Question — the knowledge boundary.** Confidence alone is not evidence. Every
detection is measured against the reference material the system has actually
seen: prediction margin, similarity to known classes, density of its
neighbourhood in feature space, and the measured quality of the frame. The result
is `KNOWN`, `KNOWN_LOW_CONFIDENCE`, `UNCERTAIN`, `VISUAL_NOVELTY`,
`RECURRING_NOVELTY`, `POTENTIAL_OOD`, `INSUFFICIENT_QUALITY` or `UNRESOLVED` — and
when the label is withheld, a check-by-check explanation generated from the real
signals. Low confidence alone never produces an out-of-distribution claim.
→ [`docs/NOVELTY_DETECTION.md`](docs/NOVELTY_DETECTION.md)

**Discover.** Every observation is embedded and placed on a 2-D map of the whole
collection (PCA projection, DBSCAN clustering on the full embeddings). Unknowns
that sit far from known material but close to each other form **novelty
clusters** — recurring visual patterns no class explains, flagged for expert
review and never named as species.
→ [`docs/DISCOVERY.md`](docs/DISCOVERY.md)

**Verify.** Uncertain and novel observations go to a review queue ordered by how
little evidence the model had. Reviewers confirm, relabel, reject, mark uncertain
or escalate to an expert. Each decision is stored with the reviewer, their role,
the timestamp, the AI's original prediction and the model version — the
prediction is never overwritten.

**Only human- or expert-verified observations become reference material.** An
unverified model prediction never acts as ground truth, because measuring a model
against its own past guesses would tighten the knowledge boundary around its own
mistakes. On a fresh installation every detection reads `UNRESOLVED` until a human
builds the reference library.
→ [`docs/VERIFICATION.md`](docs/VERIFICATION.md) · [`docs/ACTIVE_LEARNING.md`](docs/ACTIVE_LEARNING.md)

**Track.** "What changed?" compares a sample with the previous one at the same
location and states only what the data supports — counts that moved, organisms
seen for the first time, unknowns that recurred, clusters that grew, acquisition
conditions that drifted. Every statement opens the samples behind it.

**Image quality & domain compatibility.** Sharpness, contrast, illumination,
noise and resolution are measured from the frame, and acquisition statistics are
compared against your history (or against training statistics, if the model
manifest carries them — the response always says which).
→ [`docs/DOMAIN_SHIFT.md`](docs/DOMAIN_SHIFT.md)

**Report.** A PDF with detection summary and crops, both images, image quality,
knowledge-boundary distribution, domain compatibility, flagged detections,
unknown observations with their historical matches, assessment, comparison with
the previous sample, historical trend, metadata, human verification, model and
embedding versions, and a limitations section that is never omitted.

---

## Project layout

```
ai/              detection, classification, embeddings, quality, novelty,
                 domain shift, model registry, training
ai/models/       the trained classifier, its manifest, model card and evaluation
ai/training/     dataset check and split, training, evaluation and export scripts
backend/         FastAPI app, SQLAlchemy models, services, routers
frontend/        landing page, dashboard, CSS, JS, vendored Chart.js
data/            assessment rules, synthetic frame generator, hero video renderer
database/        SQLite file, MySQL DDL and notes
docs/            architecture, API, training, transparency, assessment,
                 example images for the classifier
tests/           API and AI test suites
uploads/         originals, analysed images, crops (gitignored)
reports/         generated PDFs (gitignored)
```

---

## Configuration

Everything is environment-driven with the `OI_` prefix; see `.env.example`.
Nothing sensitive is hard-coded, and no credential is ever printed.

The settings you are most likely to change:

| Variable | Default | |
|---|---|---|
| `OI_DB_ENGINE` | `sqlite` | `mysql` for a server database |
| `OI_DEFAULT_CONFIDENCE_THRESHOLD` | `0.50` | below this, a detection is `Unknown`; the registered classifier's own minimum (0.90) applies when it is higher |
| `OI_SIMILARITY_MATCH_THRESHOLD` | `0.85` | cosine similarity for a historical match |
| `OI_DEMO_CLASSIFIER` | `morphology` | `unknown_only` labels nothing at all |
| knowledge-boundary thresholds | see Settings | `known_similarity`, `uncertain_similarity`, `unknown_similarity`, `density`, `margin`, `min_reference` |
| `OI_MAX_UPLOAD_MB` | `25` | |
| `OI_MIN_IMAGE_SIDE` | `64` | smallest accepted image side; the registered classifier lowers it to the smallest size it was trained on, and never raises it |
| `OI_SINGLE_MAX_SHORT_SIDE` | `320` | with a classifier: an image whose shorter side is below this is read as one organism |
| `OI_CLASSIFIER_BACKEND` | `auto` | what runs the classifier: `auto` / `opencv` need nothing extra, `onnxruntime` needs that package |

Thresholds and defaults can also be changed at runtime in **Settings**.

MySQL setup is in [`database/README.md`](database/README.md).

---

## The trained model, and training your own

`ai/models` holds the classifier that ships with this version: the network
(`phyto_classifier.onnx`), its manifest, a model card and the evaluation files.
It was trained with the three scripts below on a dataset of 48,194 images in
11 classes, on a CPU, in 84 minutes.

To train again, on the same data or on your own images sorted into one folder
per class:

```bash
pip install -r requirements-ai.txt
python ai/training/prepare_dataset.py    --parts path/to/Part1 path/to/Part2 --out runs/phyto/dataset
python ai/training/train_classifier.py   --dataset runs/phyto/dataset --out runs/phyto/train \
       --arch resnet18 --pretrained pretrained/resnet18_a1_0-d63eafa0.pth --epochs 5
python ai/training/evaluate_classifier.py --dataset runs/phyto/dataset --run runs/phyto/train \
       --model-version 1.0.0 --class-info ai/training/class_info_phytoplankton.json --register
curl -X POST http://127.0.0.1:8000/api/system/model/reload
```

The evaluation step is what registers a model, because it is what measures it.
A weights file dropped into `ai/models/` without a manifest is deliberately
ignored, and a classifier whose manifest has no measured accuracy, or whose
weights are not the file that was measured, is refused. A YOLO detector trained
on frames with box labels can be registered instead (`ai/training/train.py`,
`evaluate.py`). Full walkthrough, with the Windows commands, in
[`docs/TRAINING.md`](docs/TRAINING.md).

---

## Security

File uploads are checked for extension, size, decodability and dimensions before
anything touches disk; names are sanitised and made unique; content is SHA-256
checksummed. All queries go through SQLAlchemy with bound parameters. CORS
origins are configurable. Errors return a structured envelope without leaking
paths or stack traces to the client. The assessment rule engine uses a restricted
AST walker rather than `eval()`.

This is research software for a trusted local network. It has no authentication
layer — do not expose it to the public internet without putting one in front.

---

## Assets

`frontend/assets/media/hero.mp4` is **generated**, not filmed. It is rendered by
`data/hero_video.py` with OpenCV and ffmpeg so the repository ships no
third-party footage:

```bash
python data/hero_video.py --out frontend/assets/media --seconds 12
```

Replace it with licensed microscopy footage of the same file name whenever you
have some. `data/synthetic.py` generates synthetic brightfield frames for testing
the pipeline without real samples — they are synthetic, and no result produced
from them should be reported as an observation.

---

## Interface

Six views, plain files, no build step. Nothing is loaded from another host, so
it works without an internet connection.

| View | |
|---|---|
| Analyze | upload one image or several, or capture from a USB microscope; optional sample details, including whether the image shows one organism or several (with a classifier registered); recent samples |
| Results | one sample: the image viewer with zoom and vector boxes, the evidence bar, composition, image quality, comparison with the previous sample, provenance, the table of every object, analytics across all samples |
| Discover | the observation map, groups that look alike, the selected observation with its nearest matches |
| Review | the queue, the evidence for each object, the decision controls, the verification history, export of verified observations |
| Reports | generate a PDF for a sample and read it in the preview |
| Settings | your name and defaults, analysis thresholds, the engine and its measured accuracy (or "not measured"), stored samples, the system |

The engine in use is always named in the header. Selecting it opens a dialog
that says how objects are located, where labels come from and whether accuracy
has been measured.

### Checking the interface

`tests/test_frontend.py` runs with the normal test suite. A second check drives a
real browser through every view: uploads, zoom, the map, a review, a report,
deleting a sample, the phone layout. It needs Google Chrome and one extra
package, and the server must be started on an empty scratch database and
without a registered model, because the script checks the classical engine.

In a VS Code terminal (PowerShell) in the project folder:

```powershell
.\.venv\Scripts\python.exe -m pip install playwright
Remove-Item "$env:TEMP\oi_ui_check.db*" -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$env:TEMP\oi_no_model" | Out-Null
$env:OI_MODELS_DIR = "$env:TEMP\oi_no_model"
$env:OI_SQLITE_PATH = "$env:TEMP\oi_ui_check.db"
$env:OI_UPLOAD_DIR = "$env:TEMP\oi_ui_uploads"
$env:OI_REPORT_DIR = "$env:TEMP\oi_ui_reports"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

Leave that running. In a second terminal in the same folder:

```powershell
.\.venv\Scripts\python.exe scripts\audit\ui_check.py http://127.0.0.1:8010 . ui_out
```

Expected last line: `53 of 53 steps passed`. Screenshots are written to
`ui_out`. The `$env:` lines only affect that one terminal, so your own database
and the registered model are not touched, and the script puts back the three
settings it changes. If the script says the database already holds samples, or
that a trained model is registered, the `$env:` lines were not applied in the
terminal that started the server.

In the classic Command Prompt the same lines are
`set OI_SQLITE_PATH=%TEMP%\oi_ui_check.db` and so on (with
`mkdir "%TEMP%\oi_no_model"` and `set OI_MODELS_DIR=%TEMP%\oi_no_model`), and
the first is `del "%TEMP%\oi_ui_check.db*" 2>nul`.

To see the trained classifier in the browser instead, start the server the same
way but without the two `oi_no_model` lines, and run
`scripts\audit\ui_check_classifier.py` with the same three arguments. It uploads
the example images from `docs\examples\phyto` and checks what the interface
shows for them. Expected last line: `19 of 19 steps passed`. Eleven example
images show that the interface works; they are not a measurement of accuracy.

The frames the script uploads are generated drawings, so it checks that the
interface works, not how well the analysis performs on real samples.

## Limitations

- Counts are counts of *detected objects in one image*. They are not population
  densities; that needs calibrated volume and sampling protocol.
- Overlapping and out-of-focus organisms are the main source of miscounting.
  Touching organisms are merged into one detection, so dense frames are
  under-counted (30 drawn objects gave 14 to 23 detections in synthetic tests).
- Dust, bubbles and debris can be detected and labelled as organisms. There is
  no artifact class yet; a reviewer must reject them.
- Visual similarity is not taxonomic identity.
- Morphology cannot distinguish toxic from non-toxic strains. Cyanobacteria-like
  morphotypes are flagged for laboratory verification, never called harmful.
- Without a trained model, labels are provisional morphology heuristics and
  should not be used for any scientific conclusion.
- The trained classifier knows 11 classes and nothing else. It cannot answer
  "none of these": another organism, a bubble or debris is given the most similar
  class, sometimes with high confidence. Its minimum confidence of 0.90
  catches some of these cases, not all: 32 of 63 objects in generated
  drawings that contain no plankton were still given a class.
- With that minimum, 64 of the 7,228 test images are shown as `Unknown`
  instead of a class. Of the labels the app does show, 99.67% are right.
- Its accuracy was measured on held-out images from the same collection as its
  training images. The file names carry no sample or date, so the split is by
  image, not by water sample; expect less on a new sample and much less on
  another instrument.
- It classifies one organism per image well. In a larger frame it depends on the
  classical detector, which misses thin filaments and cuts chains into pieces.
  The model card reports a measured check of that path.
- A class label is a visual classification, not a taxonomic determination.
- A **novel visual pattern is not a new species.** The first is computable from
  pixels; the second requires taxonomic verification.
- The domain-shift indicator compares *imaging conditions*, not biological
  distributions, and is a distribution-distance heuristic rather than a validated
  domain-adaptation model. With the trained classifier its reference is the
  training images. In single-organism images some of its statistics follow the
  organism (a long filament is a large image), so ordinary images are sometimes
  flagged: 663 of the 7,228 test images came out MEDIUM and
  8 HIGH. The model card shows that table.
- Knowledge-boundary thresholds are engineering defaults, not validated
  constants; every status ships with the thresholds that produced it.
- There is no authentication layer. Do not expose this to the public internet
  without putting one in front.

## License

MIT — see [`LICENSE`](LICENSE). Chart.js is vendored under its own MIT license.
The network in `ai/models` was fine-tuned from the ResNet-18 ImageNet weights
published with the timm library (Apache-2.0). Its training images, and the
example images in `docs/examples/phyto`, come from the dataset the project
group supplied; the source and licence of that dataset are stated in
[`ai/models/MODEL_CARD.md`](ai/models/MODEL_CARD.md) and have to be confirmed
by the group before the model or the example images are published.
The bundled fonts (Fraunces, IBM Plex Sans, IBM Plex Mono) are under the SIL
Open Font License 1.1; their licence texts are in `frontend/assets/fonts/`.

The classifier in `ai/models` was fine-tuned from the ResNet-18 ImageNet weights
published with the timm library (Apache-2.0; ImageNet itself is for
non-commercial research use). The dataset it was trained on, its licence and
the citation it asks for are stated in `ai/models/MODEL_CARD.md` and
`docs/examples/phyto/README.md`.
