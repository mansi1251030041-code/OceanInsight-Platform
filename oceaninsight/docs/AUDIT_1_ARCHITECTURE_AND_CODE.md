# Audit 1: Architecture and code

**Subject:** `oceaninsight_4_1.zip` as delivered, compared with the master development prompt.
**Date:** 11 December 2026.
**Rule used:** nothing is marked complete unless an implementation file and a test can be named.

## 1. Headline

1. The delivered project is a working, well-structured application. All 88 of its own tests pass, and
   its documentation is unusually honest about having no trained model.
2. **None of the eight innovation modules in the master prompt exists in the code.** There is no
   `ai/multimodal.py`, `ai/fingerprint.py`, `ai/overlap_detection.py`, `ai/instance_segmentation.py`,
   `ai/occlusion_analysis.py`, `ai/acquisition_assistant.py`, `ai/artifact_detection.py`,
   `backend/services/temporal_intelligence.py`, `backend/services/sampling_recommendation.py` or
   `backend/services/evidence_graph.py`. The ZIP is the *existing* system, not the upgraded one.
3. The existing system had nine real defects. The most serious: **the detector counted empty
   background as organisms** (38 detections on a frame with 14 drawn objects). All nine are fixed
   in this package and each has a regression test (Section 4).
4. After the fixes: 110 tests pass on SQLite and on MariaDB 10.11, plus 2 tests marked
   expected-to-fail that document the missing overlap separation.

## 2. How the audit was done

| Step | What was run |
|---|---|
| Read the code | Every Python module in `ai/` and `backend/`, the database schema, the frontend API calls |
| Existing tests | `pytest tests` on the untouched ZIP: 88 passed |
| Coverage | `pytest --cov`: 85% of 3,163 statements executed |
| Route cross-check | 38 API routes from the OpenAPI schema compared with every call in `frontend/js` |
| Schema cross-check | `database/schema.sql` compared column by column with `backend/models.py` |
| Black-box HTTP audit | 62 checks against a running server (`scripts/audit/live_api.py`) |
| Controlled probes | Counting, false positives, quality, embeddings, clustering (`scripts/audit/sci_probe.py`) |
| Browser test | Headless Chrome through the real interface, 16 steps (`scripts/audit/ui_check.py`) |
| Second database | Full suite and the HTTP audit repeated on MariaDB 10.11 |

Synthetic images were used throughout. They test the software. They are not evidence of scientific accuracy.

## 3. Master prompt compared with the code

Status words: **DONE** (implementation and test exist), **PARTIAL**, **NOT IMPLEMENTED**, **BLOCKED** (needs data, weights or hardware).

### 3.1 The eight modules (Part 3)

| # | Module | Status | Nearest thing that exists | Evidence |
|---|---|---|---|---|
| 1 | Multi-modal intelligence engine | NOT IMPLEMENTED | Environmental values are stored and shown. Image quality blocks inference before novelty is considered. | `environmental_data` table; `ai/novelty.py` `decide()`; no baseline, no environmental anomaly score, no fusion |
| 2 | Recapture and adaptive acquisition | NOT IMPLEMENTED | Quality grade with a list of issues and one fixed sentence asking to re-image | `ai/quality.py`; no recapture comparison, no calibration, no camera control |
| 3 | Temporal biodiversity intelligence | PARTIAL | "What changed" compares a sample with the previous one; a time-series endpoint exists | `routers/discovery.py` `what_changed`; `analytics_service.py`; tests in `test_discovery_api.py`. No effort or volume normalisation, no seasonal view, no dashboard |
| 4 | Unknown-organism digital fingerprints | NOT IMPLEMENTED | Each unknown has a stored embedding and top-k historical matches; clusters are recomputed on every map build | `unknown_observations`, `historical_matches`. **Cluster codes (N-01…) are not persistent**: they change when data changes |
| 5 | Sampling recommendation engine | NOT IMPLEMENTED | None | |
| 6 | Evidence graph | PARTIAL | A per-detection provenance trace is assembled on request | `routers/discovery.py` `trace_for()`; relationships are derived from foreign keys, not stored as a graph; no interactive view |
| 7 | Artifact, contamination and duplicate detection | NOT IMPLEMENTED | A reviewer can reject a detection. Duplicate *files* are now detected (fix A-03) | No artifact categories, no within-image duplicate analysis |
| 8 | Occlusion-aware analysis | NOT IMPLEMENTED | Greedy box NMS only | Touching objects merge into one detection: `tests/test_audit_regressions.py` (2 expected-fail tests) |

### 3.2 Database (Part 4)

| Requirement | Status | Evidence |
|---|---|---|
| Ten existing tables preserved | DONE | `backend/models.py`; `schema.sql` matches the models column for column |
| Eleven proposed new entities | NOT IMPLEMENTED | None of them exists |
| SQLite and MySQL both supported | DONE after fix A-08 | Delivered code crashed the review queue on MariaDB. Suite now passes on both |
| Safe migration, not `create_all()` alone | PARTIAL | `backend/database.py` `_add_missing_columns()` adds new columns (and, after fix A-07, their indexes). It cannot rename, drop or retype a column. Alembic is not used |
| `docs/DATABASE_DESIGN.md` with ER diagram | NOT IMPLEMENTED | File does not exist |
| Verification history never deleted | DONE after fix A-04 | Delivered code erased reviews when a sample was deleted |

### 3.3 AI architecture, datasets and training (Parts 5 and 6)

| Requirement | Status | Evidence |
|---|---|---|
| Modular `ai/` package | DONE | Ten focused modules, none over 330 lines |
| Independent model configuration per task | PARTIAL | One manifest for one detection model (`ai/model_manager.py`). No segmentation, classification or artifact model slots |
| Generic pretrained model never shown as marine | DONE | Weights without a manifest are ignored; test in `test_ai.py` |
| Heavy libraries optional | DONE | `torch` and `ultralytics` are imported lazily |
| Dataset sourcing and licence documentation | NOT IMPLEMENTED | `docs/TRAINING.md` explains the commands but documents no dataset |
| Reproducible training and evaluation scripts | BLOCKED and UNTESTED | `ai/training/train.py` and `evaluate.py` exist for YOLO detection only, with 0% test coverage. They cannot be exercised without a labelled dataset |
| Split by sample or slide to prevent leakage | NOT IMPLEMENTED | Splitting is left to the user's YAML file |
| Real measured metrics | BLOCKED | No real dataset, no weights. The interface correctly shows "not available" |

### 3.4 Frontend (Part 7)

| Requirement | Status | Evidence |
|---|---|---|
| Existing identity and navigation preserved | DONE | Six views: Analyze, Results, Discover, Review, Reports, Settings |
| Eight new dashboard sections | NOT IMPLEMENTED | None exists |
| Original and analysed image, counts, quality, novelty, review status | DONE | Browser test steps pass |
| Segmentation overlay, individual masks, mask correction | NOT IMPLEMENTED | No masks are produced |
| No fake data, no inert controls | DONE | Every chart and number comes from an API call; no dead buttons found in the browser run |
| Environmental context shown, missing values shown as missing | DONE | "Not provided" is displayed; nothing is estimated |

### 3.5 Verification, API, testing, security, documentation (Parts 8 to 13)

| Requirement | Status | Evidence |
|---|---|---|
| Review records reviewer, time, previous AI prediction, result, reason, model version | DONE | `reviews` table; `test_confirm_review_is_audited…` |
| AI prediction never overwritten | DONE | `detections.label` is untouched; the human label goes to `verified_label`. HTTP audit check passes |
| Unverified predictions never enter the reference library | DONE | `analysis_service.boundary_index()`; `test_reference_library_only_grows_from_verified_reviews` |
| Review of segmentation, overlap, artifacts, fingerprints, environmental anomalies | NOT IMPLEMENTED | Those objects do not exist |
| New endpoint groups (`/api/intelligence`, `/api/overlap`, …) | NOT IMPLEMENTED | |
| Pydantic models, validation, status codes | PARTIAL | JSON bodies use Pydantic. The upload form is validated by hand (tested). Responses are plain dictionaries with no response models |
| Pagination and filtering | PARTIAL | `/api/samples` only |
| No local filesystem paths exposed | DONE after fix A-05 | |
| Background processing | DONE | FastAPI background task per upload. Interrupted jobs are now recovered (fix A-09) |
| Mandatory overlap test scenarios | PARTIAL | Isolated, separate, touching, clumped, noisy and dust cases are now in the suite. Low-contrast and occluded cases are not |
| MySQL tests | DONE | `OI_TEST_DATABASE_URL` runs the suite on MySQL or MariaDB |
| Migration tests | DONE | `test_additive_migration_restores_column_and_index_without_losing_rows`, plus a real upgrade of a populated database |
| Upload validation, path traversal, SQL injection | DONE | HTTP audit checks; `test_api.py` |
| Authentication | NOT IMPLEMENTED | Stated openly in the README. Do not expose to the internet |
| The 14 documents in Part 13 | PARTIAL | `ARCHITECTURE.md` and `API.md` exist. `EXISTING_SYSTEM_AUDIT` (this file covers it), `INNOVATION_AND_IP_REGISTER` and `KNOWN_LIMITATIONS` content now exist. `DATABASE_DESIGN`, `AI_PIPELINE`, `OVERLAP_ANALYSIS`, `MULTIMODAL_INTELLIGENCE`, `FINGERPRINT_SYSTEM`, `TEMPORAL_INTELLIGENCE`, `TESTING`, `INSTALLATION`, `EDI_PROJECT_EXPLANATION` do not |

### 3.6 The twenty strict rules (Part 16)

Rules 2 to 6, 8 to 12, 14, 15, 18 and 19 were already respected by the delivered code. Three were broken:

| Rule | Broken by | Now |
|---|---|---|
| 7. Do not count without evidence | Background regions with zero contrast were counted | Fixed (A-01) |
| 9. Do not silently overwrite or lose verification history | Deleting a sample erased its reviews | Fixed (A-04) |
| 16. No undocumented database changes | n/a before; the one column added in this audit is documented in `schema.sql`, `database/README.md` and `CHANGELOG.md` | Respected |

Rules 1, 13, 17 and 20 concern how future work is done and cannot be tested on this ZIP.

## 4. Defects found in the existing code

All were reproduced on the untouched ZIP first. All are fixed and each fix has a test in `tests/test_audit_regressions.py`.

| ID | Defect | Evidence on delivered code | Fix |
|---|---|---|---|
| A-01 | **Phantom detections.** Illumination flattening creates halos beside real objects. The thresholded mask boxed plain background, and those boxes were counted and labelled. | 14 objects drawn, 38 detected. 30 drawn, 53 detected. Two separate discs gave 3 detections, the third with measured contrast 0.0. An empty frame with noise gave 132 detections. | A candidate must differ from its surroundings in the original image by contrast or texture, by at least 6 grey levels or 3 noise standard deviations. `ai/detector.py` |
| A-02 | **Quality score wrong in two ways.** Laplacian variance reads sensor noise as sharpness, and both sharpness and contrast rose with the number of organisms. | A blurred frame with noise scored sharpness 1.00. The same optics graded POOR with 5 objects and MARGINAL with 40, so sparse samples were refused as "insufficient quality". | Sharpness is now edge acutance (strongest gradients divided by content range, after a light denoise). Contrast is the robust content range. `ai/quality.py` |
| A-03 | **Duplicate upload reported as recurrence.** The SHA-256 was stored but never used. | Re-uploading one file flagged 19 of 19 unknowns as recurring. | `samples.duplicate_of` records the earlier sample. Duplicates are excluded from matching, the knowledge-boundary pools, the discovery map and the review queue. |
| A-04 | **Deleting a sample erased human verification.** Reviews cascade from samples. | `DELETE` returned 200 and the review count went from 1 to 0. | Deleting a sample that carries reviews now returns 409 `has_verification_history`. |
| A-05 | Absolute server path returned by `/api/system/model` and `/api/system/status`. | `models_dir: /tmp/…/models` | Only the directory name is returned. |
| A-06 | `/api/reports?limit=` unvalidated. | HTTP 500 on MariaDB for `limit=-5`. | `Query(ge=1, le=500)`. |
| A-07 | Additive migration added columns but not their indexes. | Read from `_add_missing_columns()`. | Missing declared indexes are now created. |
| A-08 | **Review queue used `NULLS LAST`, which MySQL and MariaDB reject.** | 7 of the suite's tests fail on MariaDB; the Review view cannot load. | Portable ordering by `IS NULL` first. |
| A-09 | A sample left "processing" by a server stop stayed that way forever and could not be deleted. | Read from code: no start-up recovery; delete refuses busy samples. | Interrupted samples are marked failed at start-up. |

One existing test was changed, on purpose: `test_similarity_matching_finds_previous_observation` uploaded the same file twice and expected a near-perfect match. That is defect A-03 written as a test. It now uploads a re-imaged copy of the field (shifted, fresh noise) and still requires similarity above 0.95.

## 5. Features that are not connected end to end

**Backend routes the interface never calls** (they work, they are tested, nothing uses them):

`GET /api/analytics/alerts`, `/api/analytics/compare`, `/api/analytics/overview`, `/api/analytics/recurring-unknowns`, `/api/discovery/clusters`, `/api/gallery`, `/api/unknowns`, `/api/unknowns/{id}`, `/api/system/health`.

**Actions the interface cannot perform:** delete a sample (API only).

**Frontend calls with no backend:** none.

## 6. Database relationships that are missing or weak

| Item | Finding |
|---|---|
| Reviewer identity | `reviews.reviewer` and `detections.verified_by` are free text. There is no foreign key to `users`, so a reviewer cannot be traced to an account. With no authentication, anyone can type any name and tick "I am an expert". |
| Model registry | Model name and version are copied as text onto each sample. There is no `models` table, so two samples cannot be proven to have used the same weights file. |
| Embedding stored twice | The same vector is in `detections.embedding_json` and `unknown_observations.embedding_json`. They can drift apart. |
| Duplicate link | `samples.duplicate_of` holds a sample ID as text, not a foreign key, so that it survives deletion of the first copy. This is deliberate and documented. |
| Clusters | Not stored. Nothing in the database identifies "the same unknown pattern" over time. |
| Segmentation, overlap, artifacts, baselines, recommendations | No tables. |

## 7. Incorrect assumptions

| Where | Assumption | Reality |
|---|---|---|
| Master prompt, "Existing architecture" | The project uses scikit-learn | It is not a dependency. PCA and DBSCAN are written by hand in NumPy (`discovery_service.py`). |
| Master prompt, Part 4 | Existing tables include `reviews` | Correct, but `models.py` and `database/README.md` still list nine tables and omit it. |
| `ai/novelty.py` | The signal named `mahalanobis` is a Mahalanobis distance | It is cosine distance to a class prototype divided by the spread of that class. There is no covariance matrix. Rename it. |
| `database/schema.sql` header | The file is generated from the models "so the two cannot drift" | It is edited by hand. It matches today; nothing enforces it. |
| README, "Interface" | Ten views | The navigation has six. Analytics, database, model and live capture are tabs, panels or dialogs inside them. |
| Discovery | A DBSCAN cluster means a recurring pattern | The radius is set from the data's own 75th-percentile neighbour distance, so most points become core points by construction. On 60 random vectors with no structure it put 58 in one cluster. See Audit 2. |
| Name and titles | "AI-powered", "AI Marine Microorganism Analysis Report" | No learned model is present. Detection is classical image processing and labels come from hand-written rules. The body text says so; the titles do not. |

## 8. Code with no tests

| File | Coverage | Why it matters |
|---|---|---|
| `ai/training/train.py`, `ai/training/evaluate.py` | 0% | The only route to a real model has never been executed here |
| `backend/init_db.py` | 0% by pytest | Exercised by hand in this audit (works) |
| `ai/detector.py` `YoloDetector` | 0% | Needs weights |
| `ai/feature_extractor.py` `CnnEmbedder` | 0% | Needs torch |
| `ai/model_manager.py` ACTIVE-mode branches | about 30% missed | A manifest with real weights has never been loaded |
| `backend/services/assessment.py` environmental rules | about 24% missed | All environmental rules ship disabled |
| Frontend JavaScript | No unit tests | Covered only by the browser run in this audit |

## 9. Course documents compared with this code

The logbook (Weeks 13 and 14), the project report, the IEEE paper and FF-180 Review 2 were written before this ZIP was available. They describe items that are **not in this code**:

| Claimed in the documents | In this code |
|---|---|
| 215 automated tests | 88 as delivered, 110 after this audit |
| Conformal prediction with 0.942 coverage | Not present |
| HDBSCAN with a recurrence test | Hand-written DBSCAN. Recurrence is cross-sample similarity |
| Isotonic calibration, ECE 0.272 to 0.008 | Not present |
| SHA-256 hash-chained record of AI and human decisions | Not present. Reviews are an append-only table without hash chaining |
| HOG from a 24×24 patch, 8×8 cells, 2×2 blocks | HOG from a 64×64 crop, 4×4 cells of 16 px, 9 bins, no block normalisation. The total of 435 values is correct (144 + 24 + 256 + 11) |
| Seven dashboard sections | Six navigation views |
| Three quality-measure corrections | The same class of defects did exist here and is now fixed (A-02), with different numbers |

Either port those features into this codebase or correct the documents before submission.

## 10. Prioritised correction plan

**P0. Done in this package.** A-01 to A-09.

**P1. Before any new module (foundation).**

1. Adopt Alembic. Create a baseline revision from the current models. Every later table arrives as a revision. *Why first:* seven of the eight modules need new tables, and the additive helper cannot change existing columns.
2. Add `segmentation_instances` and `overlap_groups` tables and a mask store.
3. Add a `models` table and reference it from samples.
4. Give reviewers a real identity: a `user_id` on reviews, even before full authentication.
5. Write `docs/DATABASE_DESIGN.md` with the ER diagram (assigned to the database owner in the team).

**P2. Core image intelligence.**

6. Watershed baseline for touching objects (`ai/overlap_detection.py`), with `overlap_status` and a confidence. The two expected-fail tests become the acceptance tests.
7. Artifact flags (`ai/artifact_detection.py`): ring-like bubbles, sub-threshold specks, border-clipped objects. Categories only, reviewed by a human.
8. Replace the DBSCAN radius rule with one that can return "no structure", and require at least two distinct source samples before a cluster is called a novelty cluster.
9. Persistent fingerprint IDs for unknown clusters (`ai/fingerprint.py`), versioned by `feature_version`.

**P3. Evidence and context.**

10. Environmental baselines per location and an independent environmental anomaly score. Keep it separate from the visual score.
11. Evidence view built on the existing `trace_for()`.
12. Temporal comparison that refuses to compare samples whose volume, method or magnification differ or are unknown.

**P4. Needs real data. Blocked until obtained.**

13. A labelled field-of-view dataset with boxes and masks. Without it no detection, counting or overlap metric can be reported.
14. Train and evaluate a detector; calibrate every threshold that today is an "engineering default".

**P5. Housekeeping.**

15. Wire or remove the nine unused endpoints. Add sample deletion to the interface.
16. Bundle the fonts so the interface makes no request to Google.
17. Rename `mahalanobis`; correct the README view list; add `reviews` to the table lists.
18. Lower `OI_MAX_IMAGE_SIDE` or add tiling: a 12,000 px square image needs more than 400 MB per copy in memory.
