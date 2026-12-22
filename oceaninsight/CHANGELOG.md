# Changelog

## 1.3.0 (12 December 2026): trained phytoplankton classifier

The first version with a trained model. It was trained and measured on the
dataset the project group supplied (48,194 single-organism images in 11
classes). Everything the classical engine did before still works the same when
no model is registered; the 125 tests of 1.2.0 pass unchanged.

### Added

- **A trained classifier, registered in `ai/models`.** ResNet-18, started from
  ImageNet weights and fine-tuned for 5 epochs on 33,738 training
  images. On the 7,228 test images, which were not used for training or for
  choosing the checkpoint: accuracy 99.39%, balanced accuracy 99.46%,
  macro-F1 99.29% (44 images wrong). Per-class figures, the confusion
  matrix, calibration and the limits are in `ai/models/MODEL_CARD.md`.
- **Three scripts that produced it**, in `ai/training`:
  `prepare_dataset.py` (reads every file; finds corrupted, duplicate and
  conflicting images; writes a stratified 70 / 15 / 15 split that does not move or
  copy the originals), `train_classifier.py` (augmentation, class-imbalance
  sampling, validation after every epoch, resumable) and
  `evaluate_classifier.py` (exports to ONNX, checks the export against PyTorch,
  measures the test split through the app's own code, writes the manifest and the
  model card).
- **`ai/roi_classifier.py`.** The preprocessing shared by training and the app,
  and the runtime. The network is executed by OpenCV's DNN module, so running the
  app with the model needs no new package. `onnxruntime` is optional.
- **Whole-image mode.** With a classifier registered, an image whose shorter side
  is under 320 px is read as one organism and classified whole; a larger frame is
  searched for objects first. The upload form ("The image shows") and the API
  (`frame_mode`) let the user state the mode. The mode applied is stored with the
  sample (new column `samples.frame_mode`, added automatically) and printed in
  the report.
- **Classes of the model in the interface.** `GET /api/system/status` lists the
  model's classes with their platform group and colour; the composition table,
  the charts, the review menu and the PDF use them. Each detection also returns
  `group` and the probability of every class.
- **Settings, Engine** shows accuracy, balanced accuracy, macro precision, recall
  and F1, the number of test images, a per-class table and what the figures do
  not cover.
- **The model's own minimum confidence (0.90).** Fitted on the validation
  split: the level below which its least certain 1% of validation images fall.
  Below it the app shows `Unknown`, whatever threshold is set in Settings, and
  the threshold applied is stored with the sample. On the test images this
  leaves 64 of 7,228 without a class, withholds 20 of the 44
  wrong labels and 44 right ones; 99.67% of the labels shown are right.
- **A stress test and four checks inside the app's pipeline**, all recorded in
  the manifest and the model card: altered validation images, how the app reads
  every test image, composite frames, drawings that are not plankton, and what
  the domain-shift indicator and the quality grade say about the test images.
- **Example images**: one test image per class in `docs/examples/phyto`.
- 40 new tests (`tests/test_roi_classifier.py`, `tests/test_shipped_model.py`).

### Changed

- **Smallest accepted image side follows the model.** More than half of the
  dataset's images are under 64 px high and were refused by 1.2.0. With the
  classifier registered the limit is the smallest size it was trained on; the
  value in force is `limits.min_image_side` in `GET /api/system/status`. Without a
  registered classifier it is 64 px as before.
- **Rules written for the platform classes follow the model's classes.** A
  detection labelled with a cyanobacteria species still gets "laboratory
  verification recommended", and `count_cyanobacteria` in the assessment rules
  counts it.
- **The PDF report** names the classifier and states that it cannot answer "none
  of these". It prints the evaluation figures only for samples analysed by the
  model that is registered now.
- `requirements-ai.txt` lists what each kind of training needs.
- `.gitignore` no longer leaves out `ai/models/*.onnx` and `manifest.json`: the
  registered classifier belongs to the project. Checkpoints, `runs` and
  `pretrained` stay out.
- A confidence is never shown as 100% unless it is exactly 1: the classifier
  reports at most 99.9%, and whole percentages are not rounded up to 100.
- **Image quality of a single-organism image.** The "resolution" measure asks
  whether a frame is large enough to find small objects in. For an image that is
  read whole as one organism it is shown as "n/a" and no longer counts towards
  the quality grade (before, every such image carried "low resolution limits
  small-object detection"). Frames searched for several objects are rated as
  before.

### Registration rules for a classifier

A classifier is accepted only if its manifest carries a measured accuracy and a
test image count, and only if the weights file has the SHA-256 the manifest
names. `Unknown` may not be a class. Otherwise the app stays on the classical
engine and says why.

### Known limits of this model

- It knows 11 classes. Anything else is given one of them:
  32 of 63 objects in generated drawings that are not plankton
  still received a class, in spite of the minimum confidence.
- It goes by how large the organism is in the picture. With background added
  until the organism was half as large, accuracy on 880 validation images
  fell from 99.54% to 89.09%.
- The split is by image, not by water sample, because the file names carry no
  sample information. Accuracy on a new sample is expected to be lower; it was not measured.
- Field mode depends on the classical detector: on composite frames built from
  test images, 85 of 110 organisms came back as one box with
  the right class.
- All training images are greyscale images from one kind of instrument.

## 1.2.0 (11 December 2026): interface redesign

The interface was rebuilt on the same six views. The analysis is unchanged: on
five test frames (58 detections) 1.1.0 and 1.2.0 returned identical counts,
labels, confidences, boxes, assessments, quality scores and map positions. The
only backend edits are the wording of one stored reason sentence and the
styling of the engine note in the PDF report.

### Changed

- **Engine status.** The yellow strip across the top and the warning-coloured
  boxes are gone. The engine is named in a plain chip in the header, which opens
  an "Analysis engine" dialog, and in one caption under the composition table.
  The statements themselves are unchanged: no trained model is registered,
  labels come from shape rules, accuracy has not been measured.
- **Image viewer.** Detections are drawn as vectors over the micrograph, so
  boxes and labels stay sharp at any zoom. Zoom with the buttons, a double-click
  or Ctrl + wheel; drag to move. A confidence slider and Boxes / Labels switches
  sit in the viewer toolbar. On small screens labels appear when you zoom in.
- **Results and Discover** share one layout: the picture or the map on the left,
  what was found on the right. The evidence bar shows how the objects of a
  sample divide by assessment and filters the image when a part is chosen.
- **Observation map.** Groups are drawn as outlines round their members instead
  of circles. The legend lists exactly the marks that are on the map. Plain
  scrolling no longer zooms the map (Ctrl + wheel or the buttons do). The
  caption states how much of the visual variation the flat projection keeps.
- **Review.** One decision button that says what it will record ("Confirm as
  Diatom", "Relabel as Copepod"), so the audit history separates the two. An
  unknown object cannot be confirmed until a class is chosen.
- **Reports** open in the preview after generation instead of in a new tab.
- **Landing page** brought into the same visual system. Its copy no longer says
  the system "recognises the organisms it was trained to recognise".
- **PDF report.** The engine statement at the top is set as a neutral note
  instead of an amber box. Its wording and the limitations section are unchanged.
- Fonts (Fraunces, IBM Plex Sans, IBM Plex Mono) are bundled, so the interface
  makes no request to any other host and works without an internet connection.
- **After an update.** A browser that used 1.1.0 can show its saved copy of
  the old pages without asking the server; this was reproduced. Three things
  now prevent it: the pages address their scripts and stylesheets with the
  version (`app.js?v=1.2.0`), the server asks browsers to check interface files
  before reusing them, and `run.bat` opens an address the browser has not
  saved, after which each page replaces the saved copy of the other. One case
  is left: a bookmark straight to `/app` in a browser that used the old version
  shows the old page until it is reloaded once (F5).
- The version number comes from the code (`backend/config.py`), no longer from
  `.env`. A leftover `OI_APP_VERSION` line in an existing `.env` is ignored.

### Added

- Links to a sample, a settings tab, an object under review or a report
  (`#/results?sample=…`, `#/settings?tab=data`, `#/review?focus=…`,
  `#/reports?open=…`), older / newer buttons in Results, recent samples on the
  Analyze view.
- Delete a sample from Settings, Data, with a confirmation. Samples that carry
  review records are kept and the interface says why.
- Optional sample details are checked in the browser against the ranges the
  server enforces.
- `tests/test_frontend.py` (15 tests) and a rewritten browser check,
  `scripts/audit/ui_check.py` (53 steps).

### Fixed

- Landing-page links pointed to views that do not exist (`#/analysis`,
  `#/discovery`, `#/research`).
- The reason stored with an object referred to the "Research Lab"; it now names
  the Review view, for stored records as well.
- The map legend showed assessment colours while the points were coloured by
  label.
- The camera stays off when another view is opened, and its controls reset when
  the panel is closed.

## 1.1.0 (11 December 2026): audit fixes

No new features. Nine defects found in the audit of 1.0.0 are fixed, each with a
regression test in `tests/test_audit_regressions.py`. Full evidence is in
`docs/AUDIT_1_ARCHITECTURE_AND_CODE.md`.

### Fixed

- **A-01 Detection.** Regions of plain background beside real objects, and noise
  blobs on empty frames, were boxed and counted (38 detections on a frame with 14
  drawn objects). A candidate must now differ from its surroundings in the
  original image by contrast or texture. `ai/detector.py`
- **A-02 Image quality.** Sharpness (variance of the Laplacian) rewarded sensor
  noise, and sharpness and contrast both rose with the number of organisms, so
  sparse samples were graded POOR. Sharpness is now edge acutance and contrast is
  the robust content range. `ai/quality.py`
- **A-03 Duplicates.** The same image uploaded twice was reported as recurring
  unknowns. Duplicates are linked through `samples.duplicate_of` and left out of
  matching, the knowledge-boundary pools, the discovery map and the review queue.
- **A-04 Audit trail.** Deleting a sample erased its human reviews. A sample that
  carries reviews can no longer be deleted (HTTP 409).
- **A-05** `/api/system/model` and `/api/system/status` no longer return an
  absolute server path.
- **A-06** `/api/reports?limit=` is validated (it returned HTTP 500 on MySQL for
  negative values).
- **A-07** The additive migration now also creates missing indexes.
- **A-08 MySQL / MariaDB.** The review queue used `NULLS LAST`, which those
  servers reject. The Review view now works on them.
- **A-09** Analyses interrupted by a server stop are marked failed at the next
  start instead of staying "processing" forever.

### Changed

- Database: new nullable column `samples.duplicate_of` with an index. Added
  automatically by `python -m backend.init_db`; existing rows are untouched.
- `image_quality.raw` gains `edge_acutance` and `content_range`.
  `laplacian_variance` and `rms_contrast` are still reported.
- `shape_features` of a detection gains `texture_excess`.
- Test `test_similarity_matching_finds_previous_observation` no longer uploads
  the same file twice (that was defect A-03); it uploads a re-imaged copy.
- The test suite can run on MySQL or MariaDB through `OI_TEST_DATABASE_URL`.

### Added

- `tests/test_audit_regressions.py`: 24 test cases; 22 pass and 2 are expected failures that
  document the missing overlap separation.
- `scripts/audit/`: the black-box HTTP audit, the controlled probes and the
  browser check used in the audit.
- `docs/AUDIT_1_ARCHITECTURE_AND_CODE.md`, `docs/AUDIT_2_SCIENTIFIC_VALIDATION.md`,
  `docs/INNOVATION_AND_IP_REGISTER.md`, `docs/AUDIT_4_PRODUCTION_READINESS.md`.

### Known and not fixed

- Touching and overlapping organisms are merged into one detection.
- Dust and bubbles can be detected and labelled as organisms.
- The discovery clustering forms clusters even in structureless data.
- No trained model, no real dataset, no authentication.

## 1.0.0

As delivered in `oceaninsight_4_1.zip`.
