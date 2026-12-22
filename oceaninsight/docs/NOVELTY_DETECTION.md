# Knowledge boundary & novelty detection

**Status: implemented.** Every stored detection carries a boundary status and the
signals behind it.

The question this layer answers is not "what is this organism?" but **"does the
system have evidence for the label it just produced?"**

## Signals

All measured, per detection, in `ai/novelty.py`:

| Signal | Source |
|---|---|
| `confidence` | classifier / model confidence for the top label |
| `margin` | top-1 minus top-2 class score |
| `reference_similarity` | cosine similarity to the nearest **verified** reference observation (see [`VERIFICATION.md`](VERIFICATION.md)) — unverified predictions are excluded |
| `prototype_similarity` | similarity to the nearest verified class prototype |
| `mahalanobis` | prototype distance scaled by that class's own spread |
| `neighbour_density` | mean similarity to the k nearest embeddings of any kind |
| `recurrence_similarity` | similarity to the nearest other *unverified* unknown observation |
| image quality | grade of the parent frame (`ai/quality.py`) |

When there is no reference material yet, the distance signals are `None` — not
zero, not a guess. The status is then `UNRESOLVED` and the interface says so.

## Statuses

| Status | Meaning |
|---|---|
| `KNOWN` | confident label, supported by nearby **verified** reference observations |
| `KNOWN_LOW_CONFIDENCE` | close to verified material, but the classifier is not confident or the margin is thin |
| `UNCERTAIN` | evidence insufficient for a reliable classification |
| `VISUAL_NOVELTY` | visually unlike anything in the verified library |
| `RECURRING_NOVELTY` | unlike the library **and** seen before in this collection |
| `POTENTIAL_OOD` | unlike the library **and** isolated in observation space |
| `INSUFFICIENT_QUALITY` | the frame is too degraded for reliable inference — no claim is made |
| `UNRESOLVED` | no verified reference library yet, so nothing can be measured |

**Low confidence alone never produces `POTENTIAL_OOD`.** Confidence is a property
of the classifier; being outside the visual distribution is a property of the
feature space. The distance signals have to agree before the platform makes that
claim. This is the single most important rule in the module.

## "Why did the AI abstain?"

The explanation is generated from the checks, not written in advance. Each check
reports its measured value:

```
✓ Image quality acceptable            frame quality ACCEPTABLE
✓ Classification confidence ≥ 0.50    0.62
✕ Prediction margin ≥ 0.15            0.04
✓ Reference embeddings available      42 reference embeddings
✕ Known-class similarity ≥ 0.80       0.61 to Diatom
✕ Neighbourhood density ≥ 0.55        0.48

ABSTAIN — Insufficient evidence for reliable classification:
prediction margin, known-class similarity, feature-space neighbourhood density.
```

If a check fails, it appears in the reason. Nothing is hard-coded.

## The reference contamination rule

Similarity is measured **only** against human- or expert-verified observations.
Unverified model predictions never act as reference material. This is the single
most important rule in the module — see [`VERIFICATION.md`](VERIFICATION.md).

## Thresholds

Defaults live in `ai/novelty.DEFAULT_THRESHOLDS` and are editable at runtime in
**Settings → Knowledge-boundary thresholds**, then stored in `data/settings.json`:

| Threshold | Default | Effect |
|---|---|---|
| `known_similarity` | 0.80 | similarity needed for `KNOWN` |
| `uncertain_similarity` | 0.66 | above this it stays `UNCERTAIN` rather than novel / OOD |
| `unknown_similarity` | 0.80 | similarity to another unknown that counts as recurring |
| `density` | 0.55 | below this an unexplained observation is isolated |
| `margin` | 0.15 | prediction-margin floor |
| `min_reference` | 5 | **verified** references before distances are trusted |
| `mahalanobis_max` | 3.0 | prototype distance above which support weakens |

They are engineering defaults, not validated constants. The status always ships
with the thresholds that produced it, so a reader can judge it.

## Novelty score

`novelty = 0.7 × (1 − reference_similarity) + 0.3 × (1 − neighbour_density)`, clipped
to 0–1, and `None` when there is no reference. It orders the review queue; it is
not a probability.

## What this is not

A **novel visual pattern is not a new species.** The first can be computed from
pixels; the second needs taxonomic and, usually, genetic verification. The UI,
the API wording and the PDF all keep that line. See `docs/DISCOVERY.md`.
