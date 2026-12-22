# Audit 4: Production readiness

**Version audited:** 1.1.0 (the delivered `oceaninsight_4_1.zip` plus the fixes listed here). Addenda for 1.2.0 and 1.3.0 follow.
**Date:** 11 December 2026.

## Addendum: version 1.3.0, the trained classifier (12 December 2026)

The rest of this report describes versions 1.1.0 and 1.2.0 and is kept as written.
Version 1.3.0 adds a trained image classifier and the scripts that produced it.
Without a registered model the application behaves as 1.2.0 did.

**What the model is, and what was measured.** A ResNet-18, fine-tuned on
33,738 single-organism phytoplankton images in 11 classes and
measured on 7,228 test images that were not used for training or for choosing
the checkpoint: accuracy 99.39%, balanced accuracy 99.46%, macro-F1
99.29% (44 images wrong). The per-class table, the confusion matrix and
the calibration are in `ai/models/MODEL_CARD.md`. These figures come from
`ai/models/manifest.json`, which the evaluation script wrote; `tests/test_shipped_model.py`
recomputes them from the stored confusion matrix.

**What was run on the unpacked 1.3.0 package, in a new virtual environment**
(Python 3.13.18, only `requirements.txt` installed: OpenCV 4.13.0, NumPy 2.5.5;
no PyTorch and no onnxruntime, so the network was executed by OpenCV)

| Check | Result |
|---|---|
| `pytest tests` | 165 passed, 2 expected failures |
| The six test files of 1.2.0, unchanged | 125 passed, 2 expected failures |
| Black-box HTTP audit, no model registered (`scripts/audit/live_api.py`) | 62 of 62 passed |
| Browser run through every view, no model registered (`scripts/audit/ui_check.py`) | 53 of 53 passed |
| Browser run with the classifier (`scripts/audit/ui_check_classifier.py`) | 19 of 19 passed |
| The 11 example images through the HTTP API | 11 of 11 given the class of their file name |
| 220 test images (20 per class) uploaded through the HTTP API, compared with the offline evaluation | same label for 220, same confidence for 220; 4 shown as `Unknown` |
| Database made by 1.2.0 (3 samples, 28 detections, 1 review, 1 report) opened with 1.3.0 | 13 of 13 checks passed |

The database gains one column (`samples.frame_mode`) on the first start. Samples
analysed before the update keep the engine they were analysed with.

**Checks beyond the test split, all in the manifest**

- *Larger frames (field mode).* 110 test organisms were pasted on plain
  backgrounds, one of every class per frame. The classical detector located
  104; 85 came back as exactly one box with the right
  class. These are composites, not microscope fields.
- *Things that are not one of the classes.* In 5 generated drawings that contain no
  plankton, 32 of 63 objects were still given a class by the app, in spite of the
  model's minimum confidence of 0.90 (55 had a confidence of at least 0.5). The
  domain-shift indicator marked 5 of the 5 frames HIGH.
- *The minimum confidence on the test images.* 64 of 7,228 are shown as `Unknown`;
  20 of the 44 wrong labels are withheld, and 44 right ones. Of the labels shown,
  99.67% are right.
- *Stress test.* 880 validation images altered by code: with background added until the
  organism was half as large, accuracy fell from 99.54% to 89.09%; the
  other changes (lamp, blur, noise, JPEG, rotation, half resolution) cost at most 2.0 points.
- *The domain-shift indicator on the dataset's own images.* Of the 7,228 test
  images, 663 were flagged MEDIUM and 8 HIGH.

**Risks added by 1.3.0**

1. *The accuracy figure will be read as general.* It was measured on images from
   the same collection as the training images, split by image and not by water
   sample, because the file names carry no sample information. On a new sample,
   and more so on another instrument, expect less. Nothing in this package
   measures how much less.
2. *The classifier cannot say "none of these".* See the second check above. Its
   minimum confidence and the Review view are the safeguards, and neither is
   complete.
3. *Field mode is the weak path.* See the first check above. For counting in
   frames with several organisms the classical detector's limits from Section 5
   still apply.
4. *The source of the dataset is not confirmed.* The class names match a public
   dataset; the group has to confirm the source and its licence before the model
   or the example images are published. `ai/models/MODEL_CARD.md` states what is
   known.

**Not done for 1.3.0**

- **No independent test data.** Every image used, for training and for testing,
  came from the two uploaded parts.
- **No real microscope fields.** Field mode was tried on composites only.
- **Windows was not available.** The training and evaluation scripts ran on
  Linux. The PowerShell commands in `docs/TRAINING.md` were written and read, not
  run.
- **No GPU.** Training ran on 2 CPU threads and took 83.6 minutes; no
  longer schedule, larger network or higher resolution was tried.
- **One browser.** Headless Google Chrome on Linux.
- **One training run.** One seed. The spread between runs was not measured.

## Addendum: version 1.2.0, the interface redesign (11 December 2026)

The rest of this report describes version 1.1.0 and is kept as written. Version
1.2.0 changes the interface. The analysis is unchanged: the same five frames
were analyzed by both versions and all 58 detections came back identical
(count, label, confidence, box, assessment), as did the quality scores and the
map positions. The feature status in Section 4 therefore still holds: none of
the master-prompt modules exists.

**What was run on the unpacked 1.2.0 package, in a new virtual environment**

| Check | SQLite | MariaDB 10.11.14 |
|---|---|---|
| `pytest tests` | 125 passed, 2 expected failures | 125 passed, 2 expected failures |
| Black-box HTTP audit (62 checks) | 62 passed | 62 passed |
| Browser run through every view (53 steps, `scripts/audit/ui_check.py`) | 53 passed | 53 passed |
| Requests to any other host during the browser run | none | none |

A database made by 1.1.0 (3 samples, 26 detections, 1 review, 1 report) was then
opened with 1.2.0: every row was present and the results view drew all eight
objects of the sample it opened. There is no schema change between 1.1.0 and
1.2.0.

**The update, tried in a browser that had used 1.1.0.** Chrome kept its saved
copy of the old pages and showed them without contacting the new server (the
access log recorded no request for `/app`). After the changes listed in the
changelog, the path through `run.bat` (landing page, "Open the app", results,
back through the logo) showed the new interface at every step. A bookmark
straight to `/app` still showed the old page on the first load and the new one
after a single ordinary reload.

**Statements in this report that 1.2.0 changes**

- Section 2, last bullet, and risk 5 in Section 5: the fonts are now bundled.
  The interface makes no request to Google or to any other host.
- Risk 2 in Section 5: the interface no longer says "Demo mode". The header says
  "Classical engine", and every composition table carries the line "Labels are
  suggestions from shape rules. No trained model is registered." The advice is
  the same: do not describe the labels as AI identification.
- Section 6: the expected last line of the test run is `125 passed, 2 xfailed`.

**Not done for 1.2.0**

- **No real micrographs.** Every image used was a generated drawing from
  `data/synthetic.py`. The redesign was checked for whether it works, not for
  how the analysis performs.
- **Windows was not available.** The PowerShell commands in the README were
  written and read, not run.
- **One browser.** Headless Google Chrome 158 on Linux. Edge, Firefox and Safari
  were not tried.
- **No phone.** The narrow layout was checked in Chrome at a 390 px wide window,
  not on a device, so touch gestures were not exercised.
- **No USB microscope.** The camera panel was not tested with a camera.
- **No trained model.** The check that the header would name a registered model
  rewrote two status responses inside the browser. Nothing was trained.
- **No screen-reader test.** Keyboard focus and labels were checked by reading
  the markup.

## 1. Verdict

**Ready to demonstrate and to use as a local research prototype. Not ready for scientific use and not ready to expose on a network.**

- The existing application runs end to end: upload, analysis, results, discovery map, human review, PDF report, settings.
- Nine defects were found and fixed. One of them (counting background as organisms) made every count on a crowded frame wrong.
- The "upgraded" features of the master prompt (overlap segmentation, multi-modal analysis, fingerprints, temporal intelligence, acquisition assistant, artifact analysis, sampling recommendations, evidence graph) are **not implemented** and therefore could not be tested.
- There is no trained model, no real dataset and no authentication.

## 2. What was run

| Check | Delivered ZIP | This package |
|---|---|---|
| Install from `requirements.txt` into a clean virtual environment | OK | OK |
| `pytest tests` on SQLite | 88 passed | **110 passed, 2 expected failures** |
| `pytest tests` on MariaDB 10.11 | 7 review tests fail with a SQL syntax error (run through the test-database switch added in this audit) | **110 passed, 2 expected failures** |
| Black-box HTTP audit, SQLite (62 checks) | 58 passed, 4 failed | **62 passed** |
| Black-box HTTP audit, MariaDB (62 checks) | Stopped at an HTTP 500 | **62 passed** |
| Browser run through the interface (16 steps) | not run | **16 passed** |
| Upgrade of a populated database made by the delivered code | n/a | Rows kept (3 samples, 26 detections, 1 review), new column and index added |
| `database/schema.sql` loaded into MariaDB | n/a | Loads; 10 tables |
| PDF report generated, opened and read | OK | OK: 5 pages, A4, engine and limitations stated |
| Statement coverage | 85% | 85% |

The two expected failures are deliberate. They assert that two touching objects are counted as two and five clumped objects as five. They fail because overlap separation does not exist. They are marked strict, so they will force attention the day that feature is added.

**Environment used:** Linux, Python 3.13.18, MariaDB 10.11.14, headless Chrome. The final checks (both test runs, both HTTP audits and the browser run) were repeated on the unpacked package in a new virtual environment.

**Not done:**

- **Windows was not available.** The `.bat` files and the commands in Section 6 were checked by reading them, not by running them on Windows.
- **Oracle MySQL was not available.** MariaDB was used as the MySQL-compatible server.
- **No USB microscope.** The live-capture panel was opened but no camera was attached.
- **No trained weights.** ACTIVE model mode, the YOLO detector and the training scripts were not exercised.
- The browser run reported one console error: the Google Fonts stylesheet could not be fetched in the offline test machine. The page falls back to system fonts.

## 3. Bugs fixed

Detail and evidence are in `AUDIT_1_ARCHITECTURE_AND_CODE.md`, Section 4. Tests are in `tests/test_audit_regressions.py`.

| ID | Bug | Files changed |
|---|---|---|
| A-01 | Background regions counted as organisms (38 detected on a 14-object frame) | `ai/detector.py` |
| A-02 | Sharpness fooled by noise; quality grade depended on how many organisms were present | `ai/quality.py`, `backend/services/report_service.py` |
| A-03 | Same image uploaded twice reported as recurring unknowns | `backend/models.py`, `backend/services/analysis_service.py`, `similarity_service.py`, `discovery_service.py`, `serializers.py`, `routers/discovery.py`, `frontend/js/app.js`, `database/schema.sql` |
| A-04 | Deleting a sample erased its human review history | `backend/routers/samples.py` |
| A-05 | Absolute server path exposed by the API | `ai/model_manager.py` |
| A-06 | Report list limit unvalidated (HTTP 500 on MySQL) | `backend/routers/reports.py` |
| A-07 | Migration helper did not create indexes for new columns | `backend/database.py` |
| A-08 | Review queue crashed on MySQL and MariaDB (`NULLS LAST`) | `backend/routers/discovery.py` |
| A-09 | Analyses interrupted by a server stop stayed "processing" forever | `backend/services/analysis_service.py`, `backend/main.py` |

Behaviour changes a user will notice:

- Counts are lower and now match what is visible, except where organisms touch.
- Sparse but sharp images are no longer refused as poor quality.
- A re-uploaded image is marked "Duplicate image" and adds nothing to recurrence, discovery or review.
- A sample with review history cannot be deleted (HTTP 409).

## 4. Feature status

### Existing system

| Feature | Status | Note |
|---|---|---|
| Image upload with validation (type, size, decode, dimensions, safe name, SHA-256) | WORKING | Negative paths tested |
| Batch upload | WORKING | API tested; interface control present |
| Classical detection of separated objects | WORKING | After A-01 |
| Counting | PARTIALLY WORKING | Correct for separated objects. Touching or overlapping objects are merged, so dense frames are under-counted |
| Morphology-rule labels | WORKING as a placeholder | Provisional by design; labels artifacts as organisms |
| Image quality grade and issue list | WORKING | After A-02. Thresholds uncalibrated |
| 435-value visual embedding | WORKING | |
| Knowledge-boundary status (8 statuses) | WORKING | Thresholds uncalibrated |
| Unknown-observation storage and historical similarity | WORKING | After A-03 |
| Discovery map and clusters | PARTIALLY WORKING | Runs correctly, but the clustering rule forms clusters even in structureless data (Audit 2, Section 8) |
| Domain-shift indicator | WORKING | Needs 3 earlier samples |
| Human review: confirm, relabel, reject, uncertain, escalate, skip | WORKING | Tested through the interface |
| Review audit history | WORKING | After A-04. Reviewer identity is free text |
| Verified-dataset export (CSV, JSON) | WORKING | |
| "What changed" comparison | PARTIALLY WORKING | Runs; compares raw counts without checking that samples are comparable |
| Analytics charts | WORKING | |
| PDF report | WORKING | |
| Environmental data capture | WORKING | Stored and displayed only |
| Environmental assessment rules | PARTIALLY WORKING | Engine works; every environmental rule ships disabled until validated |
| Runtime settings | WORKING | |
| SQLite | WORKING | |
| MySQL / MariaDB | WORKING | After A-06 and A-08. Tested on MariaDB 10.11 |
| Additive schema migration | PARTIALLY WORKING | Adds columns and indexes. Cannot rename, drop or retype. No Alembic |
| Live microscope capture | BLOCKED | No camera on the test machine. Code path present |
| Trained-model mode (YOLO) | BLOCKED | No weights, no dataset |
| Training and evaluation scripts | BLOCKED | Untested; need a labelled dataset |
| CNN embedding backend | BLOCKED | Needs torch; not installed in the test |
| Authentication and user accounts | NOT IMPLEMENTED | Stated in the README |
| Sample deletion from the interface | NOT IMPLEMENTED | API only |

### Master-prompt modules

| Feature | Status |
|---|---|
| Multi-modal intelligence engine and panel | NOT IMPLEMENTED |
| Acquisition assistant and recapture comparison | NOT IMPLEMENTED |
| Temporal biodiversity dashboard | NOT IMPLEMENTED |
| Organism fingerprints | NOT IMPLEMENTED |
| Sampling recommendations | NOT IMPLEMENTED |
| Evidence graph view | NOT IMPLEMENTED (a per-detection provenance trace exists in the API) |
| Artifact and contamination analysis | NOT IMPLEMENTED |
| Overlap detection, instance segmentation, occlusion analysis | NOT IMPLEMENTED |
| Eleven new database entities, Alembic migrations | NOT IMPLEMENTED |
| New API groups (`/api/intelligence`, `/api/overlap`, …) | NOT IMPLEMENTED |
| Real dataset pipelines and measured metrics | BLOCKED (no data) |

## 5. Risks to accept before a demonstration

1. Counts on crowded frames are low. Say so when showing them.
2. Labels are rule-based guesses. The interface says "Demo mode"; do not describe them as AI identification.
3. On a new installation the Discover view will show clusters that may mean nothing.
4. Anyone on the network can upload, review as "expert", and delete unreviewed samples. Run on `127.0.0.1` only.
5. The interface requests fonts from Google when online.

## 6. Installation and execution on Windows with VS Code

Requires Python 3.10 or newer from python.org, with "Add python.exe to PATH" ticked. Tested here on Python 3.13 (Linux).

Open the `oceaninsight` folder in VS Code, then **Terminal → New Terminal** (PowerShell).

**First-time setup**

```powershell
py -3 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python -m backend.init_db
```

**Run**

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000> (landing page), <http://127.0.0.1:8000/app> (dashboard) or <http://127.0.0.1:8000/api/docs> (API). Stop with `Ctrl+C`.

**Tests**

```powershell
python -m pytest tests -v
```

Expected last line: `110 passed, 2 xfailed`.

**Shortcut:** double-click `setup.bat` once, then `run.bat`. `test.bat` runs the tests.

**Try it without a microscope**

```powershell
python data\synthetic.py --out data\samples --count 3 --seed 7
```

Upload the files from `data\samples`. They are synthetic; do not report results from them as observations.

**Upgrading an existing database**

1. Stop the server.
2. Copy `database\oceaninsight.db`, the `uploads` folder and the `reports` folder somewhere safe.
3. Replace the code with this package (keep your `.env`, `database`, `uploads`, `reports`).
4. Run `python -m backend.init_db`. It adds the new `duplicate_of` column and its index and changes no existing row.

**Using MySQL or MariaDB instead of SQLite**

Create the database as described in `database\README.md`, then set in `.env`:

```
OI_DB_ENGINE=mysql
OI_MYSQL_HOST=127.0.0.1
OI_MYSQL_PORT=3306
OI_MYSQL_USER=oceaninsight
OI_MYSQL_PASSWORD=your-password
OI_MYSQL_DATABASE=oceaninsight
```

and run `python -m backend.init_db`. To run the test suite on an empty scratch MySQL database:

```powershell
$env:OI_TEST_DATABASE_URL = "mysql+pymysql://user:password@127.0.0.1:3306/oi_test?charset=utf8mb4"
python -m pytest tests -v
```

**Re-running this audit**

```powershell
python scripts\audit\sci_probe.py probe.json
python scripts\audit\live_api.py http://127.0.0.1:8000 . audit.json
```

Run `live_api.py` only against an empty scratch database: it uploads, reviews and deletes samples.

## 7. What is in the package

Included: `ai/`, `backend/`, `frontend/`, `data/` (rules and generators), `database/` (schema and notes), `docs/`, `scripts/audit/`, `tests/`, the three `.bat` files, `requirements*.txt`, `.env.example`, `.gitignore`, `README.md`, `CHANGELOG.md`, `LICENSE`, and empty `uploads/` and `reports/` folders.

Not included: virtual environments, `.env`, any database file, `data/settings.json`, uploaded images, crops, generated reports, model weights, `__pycache__`, test caches, version-control history.
