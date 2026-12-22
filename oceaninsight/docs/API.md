# API reference

Interactive documentation is generated at `/api/docs` (Swagger) and
`/api/redoc` while the server is running; the OpenAPI schema is at
`/api/openapi.json`. This file is the quick version.

Every error uses the same envelope:

```json
{ "error": { "code": "file_too_large", "message": "The image exceeds the 25 MB limit." } }
```

## Analysis

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/analysis/upload` | multipart. `file` plus optional `location`, `latitude`, `longitude`, `sample_type`, `image_source`, `collected_at`, `analyst`, `notes`, `threshold`, `temperature_c`, `ph`, `salinity_ppt`, `dissolved_oxygen_mgl`, `turbidity_ntu`, `depth_m`, `batch_id`, `frame_mode`. Returns `202` with `sample_id`, `progress_url`, `result_url`. |
| `GET` | `/api/analysis/{sample_id}/progress` | `status`, `current_stage`, `stages[]` with real durations; includes the full `result` once completed. |

Rejection codes: `unsupported_type` (415), `file_too_large` (413),
`empty_file`, `corrupted_image`, `bad_dimensions` (400), `invalid_frame_mode` (422).

`frame_mode` matters only when a trained **classifier** is registered:

| Value | Meaning |
|---|---|
| `auto` (default) | an image whose shorter side is under `OI_SINGLE_MAX_SHORT_SIDE` (320 px) is read as one organism, a larger one as a field |
| `single` | the whole image is one organism: one detection covering it, classified as a whole |
| `field` | several organisms: the classical detector locates them and each one is classified |

The sample detail returns the mode that was **applied** in `frame_mode` (`single` or
`field`). Each detection carries `label` (the class), `confidence`, `group` (the
platform class the label belongs to, for example `Diatom`) and `class_scores` (the
probability of every trained class).

For a sample read as one organism, `image_quality.scores.resolution` is `null` and
`image_quality.not_rated.resolution` says why: the measure asks whether a frame is
large enough to find small objects in, which does not apply. A confidence returned
by the classifier is at most `0.999`.

`confidence_threshold` in the sample is the threshold that was **applied**. With a
classifier that carries a minimum confidence (`model.min_confidence` in
`GET /api/system/status`) it is the larger of that minimum and the threshold asked for.

The smallest accepted image side is `limits.min_image_side` in `GET /api/system/status`:
`OI_MIN_IMAGE_SIDE` (64 px), lowered to the registered classifier's own minimum if that
is smaller.

## Samples

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/samples` | filters `q`, `organism`, `known`, `location`, `status`, `date_from`, `date_to`; `page`, `page_size`, `sort` (`newest`, `oldest`, `most_unknown`, `most_total`). |
| `GET` | `/api/samples/{sample_id}` | full detail: counts, organism table, detections, unknown observations with matches, assessment, model provenance, comparison with the previous sample. |
| `DELETE` | `/api/samples/{sample_id}` | also removes images, crops and reports. `409` while still processing, and `409 has_verification_history` when the sample carries human reviews (the audit trail is never deleted). |
| `GET` | `/api/samples/{sample_id}/detections` | optional `min_confidence`. |
| `GET` | `/api/gallery` | detection crops; `unknown_only`, `label`, `sample_id`, `limit`. |
| `GET` | `/api/unknowns` | `recurring_only`, `limit`. |
| `GET` | `/api/unknowns/{id}` | one observation with its ranked historical matches. |
| `GET` | `/api/locations` | distinct sampling locations. |

Sample responses include `duplicate_of`: the `sample_id` of an earlier sample with
the same image file (SHA-256), or `null`. Duplicates are not used as recurrence
evidence and do not appear in the discovery map or the review queue.

## Analytics

`GET /api/analytics/overview`, `/distribution`, `/timeseries`, `/confidence`,
`/recurring-unknowns`, `/compare?a=&b=`, `/alerts`.

All series are computed from stored samples. An empty database returns empty
arrays — never placeholder data.

## Discovery

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/discovery/map` | every embedded observation with its 2-D PCA coordinates, boundary status, novelty and cluster id, plus cluster descriptors and explained variance. `available: false` with a message below four observations. |
| `GET` | `/api/discovery/clusters` | cluster descriptors only. |
| `GET` | `/api/discovery/observation/{detection_id}` | one observation: knowledge-boundary signals and checks, full provenance trace, nearest neighbours with similarity, its cluster, and its review history. |

## Human verification

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/reviews/queue` | observations awaiting review, ordered by novelty then ascending confidence. Filters: `status`, `sample_id`, `limit`. |
| `POST` | `/api/reviews` | `{detection_id, action: confirm\|unknown\|other\|skip, label?, reviewer, note?}` → `201`. The AI prediction is preserved; `verified_label` is stored alongside it. |
| `GET` | `/api/reviews` | decision history with counts per action. |
| `GET` | `/api/reviews/export?fmt=json\|csv` | the verified dataset, for future training. |

## Batch

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/analysis/upload` | accepts an optional `batch_id` form field (4–32 of `A-Za-z0-9_-`). |
| `GET` | `/api/analysis/batch/{batch_id}` | aggregate: images, processed, failed, totals, boundary tally and per-sample rows. |

## What changed

`GET /api/analytics/what-changed?sample_id=` — evidence-backed statements
comparing a sample with the previous one at the same location. Each item carries
`kind`, `text` and an `evidence` object naming the samples, timestamps,
locations, model versions and the detection ids behind it.

## Reports

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/reports` | recent reports. |
| `POST` | `/api/reports/{sample_id}` | generates the PDF. `409` unless the sample is completed. |
| `GET` | `/api/reports/{report_id}` | metadata. |
| `GET` | `/api/reports/{report_id}/download` | attachment. |
| `GET` | `/api/reports/{report_id}/view` | inline, for the preview pane. |
| `DELETE` | `/api/reports/{report_id}` | removes the row and the file. |

## System

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/system/health` | database and model mode. |
| `GET` | `/api/system/status` | app, database, model, counts, limits, classes, settings. |
| `GET` | `/api/system/model` | mode, banner, reason, detector, classifier, embedder, metrics (or `null`), full manifest. |
| `POST` | `/api/system/model/reload` | re-reads the manifest without a restart. |
| `GET`/`PUT` | `/api/system/settings` | thresholds, `similarity_top_k`, `demo_classifier`, defaults. |

## Static

`/` landing, `/app` dashboard, `/static/*` frontend assets, `/uploads/*` stored
images and crops.

## curl walkthrough

```bash
curl -s http://127.0.0.1:8000/api/system/health

SID=$(curl -s -X POST http://127.0.0.1:8000/api/analysis/upload \
  -F "file=@sample.png" -F "location=Station B-12" -F "threshold=0.5" \
  | python -c "import sys,json; print(json.load(sys.stdin)['sample_id'])")

curl -s "http://127.0.0.1:8000/api/analysis/$SID/progress" | python -m json.tool
curl -s -X POST "http://127.0.0.1:8000/api/reports/$SID" | python -m json.tool
```
