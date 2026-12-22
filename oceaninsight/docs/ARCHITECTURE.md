# Architecture

```
                 browser
   landing (index.html)      dashboard (app.html)
        |                          |
        +------------ HTTP/JSON ---+
                       |
              FastAPI (backend/)
   routers ── services ── models ── SQLAlchemy ── SQLite / MySQL
                  |
              ai/ package
   preprocessing → detector → classifier → feature_extractor
                  |
        uploads/ (originals, analyzed, crops)   reports/ (PDF)
```

## Layers

**`ai/`** — pure image processing and inference. Knows nothing about HTTP or the
database, so it can be unit-tested and replaced independently.

| Module | Responsibility |
|---|---|
| `preprocessing.py` | illumination flattening, CLAHE, resizing to `inference_max_side` |
| `detector.py` | `ClassicalDetector`, `YoloDetector` (trained detector) and `FrameAwareDetector` (used with a trained classifier: one box for a single-organism image, classical localisation for a field); all emit the same `Detection` dataclass |
| `roi_classifier.py` | `standardise` (the image preprocessing shared by training and the app) and `RoiClassifier`, which runs the exported ONNX classifier with OpenCV's DNN module |
| `classifier.py` | `MorphologyHeuristicClassifier`, `UnknownOnlyClassifier`, `PassthroughClassifier` (active mode: the detector already labels) |
| `feature_extractor.py` | `HandcraftedEmbedder` (`hc-v1`, 435 dims: HOG + HSV histogram + LBP + shape/Hu) and optional `CnnEmbedder` (resnet18) |
| `model_manager.py` | mode decision, manifest validation, transparency payload |
| `annotate.py` | draws boxes, labels and the demo-mode footer onto the analysed image |
| `inference.py` | `InferencePipeline.run()` — orchestrates the seven stages with progress callbacks |

**`backend/`** — API, persistence, orchestration.

| Module | Responsibility |
|---|---|
| `config.py` | pydantic-settings, `OI_` env prefix, path helpers |
| `database.py` | engine, session factory, pragmas, `init_db` |
| `models.py` | nine SQLAlchemy 2.0 tables |
| `services/validation.py` | extension, size, decodability, dimension and checksum checks |
| `services/analysis_service.py` | sample creation and the background analysis task |
| `services/similarity_service.py` | cosine search over stored embeddings, recurrence status |
| `services/assessment.py` | restricted-AST rule evaluator (no `eval`) |
| `services/report_service.py` | ten-section reportlab PDF |
| `services/analytics_service.py` | every chart series, computed from the database |
| `routers/` | `analysis`, `samples`, `analytics`, `reports`, `system` |

**`frontend/`** — no build step, no framework. `api.js` (client, formatting and
the plain-language status names), `charts.js` (Chart.js wrappers), `live.js`
(getUserMedia), `viewer.js` (the micrograph viewer: zoom, pan, detections drawn
as SVG), `discovery-map.js` (the observation map on a canvas), `app.js` (the six
views) and `landing.js` (landing page). Chart.js and the three font families are
bundled, so the interface makes no request to another host.

## The analysis request

1. `POST /api/analysis/upload` validates the file **before** anything is written
   and rejects with a specific code (`unsupported_type`, `file_too_large`,
   `corrupted_image`, `bad_dimensions`).
2. A `Sample` row is created with status `queued` and a stage log of seven
   pending stages; the response is `202` with a progress URL.
3. A FastAPI `BackgroundTask` opens its own session and runs the pipeline,
   updating the stage log as each stage finishes with its real duration.
4. The client polls `GET /api/analysis/{id}/progress`. The staged animation is
   paced in the browser (~350 ms minimum per stage) so it is readable — the
   backend never sleeps to make processing look slower than it is.
5. On completion the progress response carries the full sample detail.

## Unknown organism intelligence

When a detection's confidence falls below the threshold it is stored as
`Unknown`, cropped to `uploads/crops/{sample_id}/`, embedded, and written as an
`UnknownObservation`. The embedding is compared by cosine similarity against
every stored observation **from other samples** that shares the same
`feature_version`. Matches above the similarity threshold are persisted as
`HistoricalMatch` rows and summarised as `NEW UNKNOWN`, `POSSIBLE RECURRENCE`
(one match) or `RECURRING UNKNOWN` (two or more).

The comparison is deliberately scoped: mixing embeddings from different
extractors would produce similarity numbers that look meaningful and are not.

## Storage

```
uploads/originals/{safe-stem}_{uuid}.{ext}    as uploaded, unmodified
uploads/analyzed/{sample_id}_analyzed.jpg     boxes, labels, mode footer
uploads/crops/{sample_id}/det_000.png         one per detection
reports/{report_id}_{sample_id}.pdf
```

File names are sanitised and made unique; the database stores paths relative to
the project root when storage lives inside it and absolute paths otherwise, and
URLs are resolved against the configured upload directory rather than by string
matching.
