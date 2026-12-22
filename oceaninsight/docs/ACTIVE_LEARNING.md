# Human verification & active-learning architecture

**Status: verification implemented; retraining is a documented manual step and
deliberately not automatic.**

```
   MODEL
     ↓
   UNCERTAIN / NOVEL OBSERVATION      ai/novelty.py
     ↓
   HUMAN REVIEW                       /app#/research
     ↓
   VERIFIED LABEL                     reviews table (append-only)
     ↓
   CURATED DATASET                    /api/reviews/export
     ↓
   FUTURE RETRAINING                  ai/training/train.py — run by you
```

## The review queue

Populated automatically with detections that are unknown, flagged for review, or
whose boundary status is `UNCERTAIN`, `NOVEL` or `POTENTIAL_OOD`. Ordered by
novelty descending, then by confidence ascending — the observations where the
model has the least evidence come first. That ordering *is* the active-learning
acquisition function: it selects the samples whose labels would be most
informative.

## What a decision records

Every action writes a row to `reviews` and never overwrites the AI's prediction:

| Field | |
|---|---|
| `action` | confirm · unknown · other · skip |
| `label` | the verified class |
| `previous_label`, `previous_confidence`, `previous_status` | what the AI said |
| `model_version`, `feature_version` | what produced that prediction |
| `reviewer`, `created_at`, `note` | who and when |

The detection keeps `label` (AI) and gains `verified_label` + `review_status`.
The UI shows `display_label`, which prefers the verified one. You can always see
what the model originally thought and what a human concluded — the entire point
of an audit trail.

## Effect on the platform, immediately

Confirmed detections become **reference material** for the knowledge boundary:
the next analysis measures similarity against them, so verification tightens the
boundary without touching model weights. Verified labels also recolour the
discovery map and are excluded from the unknown pool.

## Export

`GET /api/reviews/export?fmt=json|csv` produces the verified dataset: detection
id, sample, crop path, verified label, AI label and confidence, boundary status,
reviewer, timestamp, model and embedding version, and the bounding box.

## Why retraining is not automatic

1. **Reproducibility.** A model that silently changes under you cannot be cited.
   Every OceanInsight result names a model version; that guarantee breaks if the
   weights drift between analyses.
2. **Feedback loops.** Training on the model's own uncertain predictions,
   confirmed by a reviewer who saw those predictions, compounds bias. A
   deliberate retraining step with a held-out split is the check on that.
3. **Evaluation.** Metrics may only come from a real validation run
   (`ai/training/evaluate.py`). An auto-retrained model would have no measured
   accuracy, and this platform refuses to show unmeasured numbers.

To use verified data: export it, merge it into your labelled dataset with crops
and boxes, retrain with `ai/training/train.py`, evaluate on a held-out split, and
register the result. See `docs/TRAINING.md`.
