# Verification states & the reference contamination rule

**Status: implemented and enforced in the database, the AI pipeline, the API,
the frontend and the PDF report.**

## The problem this solves

An earlier version of OceanInsight used *every* confidently-labelled detection
as reference material for the knowledge boundary. That is circular: the model
was measured against its own past predictions, so the "known region" would
tighten around whatever the model happened to be confident about — including
its systematic errors. A consistent misclassification would, after a few
samples, become the reference definition of the class it was wrong about.

The fix is a hard separation between what the model *said* and what a human has
*verified*.

## States

| State | Meaning | Reference material? |
|---|---|---|
| `UNVERIFIED` | the model's own output, nothing more | **no** |
| `REVIEW_PENDING` | queued for review, marked uncertain, or escalated to an expert | **no** |
| `HUMAN_VERIFIED` | a reviewer confirmed the identification | yes |
| `EXPERT_VERIFIED` | an expert confirmed it | yes |
| `REJECTED` | a human rejected it — artifact, debris, mis-detection | **no** (excluded from every pool) |
| `REFERENCE_ELIGIBLE` | curated into the reference library | yes |

Only `HUMAN_VERIFIED`, `EXPERT_VERIFIED` and `REFERENCE_ELIGIBLE` influence the
knowledge boundary. This is `VerificationState.REFERENCE_STATES` in
`backend/models.py`, and it is the single place the rule is defined.

## Two pools, never mixed

`ai/novelty.ReferenceIndex` holds them separately:

**Reference pool** — verified observations only. The sole source of
`reference_similarity`, `prototype_similarity` and `mahalanobis`. With an empty
library those values are `None`, the status is `UNRESOLVED`, and the interface
explains that similarity cannot be measured yet. No number is invented.

**Observation pool** — every non-rejected embedded detection. Supplies
`neighbour_density` and `recurrence_similarity` only. That an unusual pattern
has recurred across samples is a checkable fact about the collection; it is not
evidence about identity, and it can never produce a `KNOWN` status.

Rejected detections are excluded from both. A human has said they are not
usable organism observations, so they should not shape the feature space.

## Review actions

| Action | Resulting state | Effect |
|---|---|---|
| `confirm` | `HUMAN_VERIFIED` / `EXPERT_VERIFIED` | joins the reference library with the confirmed label |
| `relabel` | `HUMAN_VERIFIED` / `EXPERT_VERIFIED` | joins it with a different label than the AI proposed |
| `reject` | `REJECTED` | leaves both pools entirely |
| `uncertain` | `REVIEW_PENDING` | stays out of the library |
| `escalate` | `REVIEW_PENDING` | routed to an expert; an expert review cannot be escalated |
| `skip` | unchanged | no state change, still audited |

The reviewer's role (`reviewer` or `expert`) decides which verified state is
reached. Every action appends an immutable `reviews` row recording the previous
state, the previous AI label and confidence, the resulting state, the reviewer,
the role, the model version and the feature version. The AI's prediction is
never overwritten: `label` stays, `verified_label` is stored alongside it.

## Observable consequence

On a fresh installation every detection is `UNRESOLVED` and nothing is
presented as an identification. After confirming a handful of observations the
statuses spread across `KNOWN`, `KNOWN_LOW_CONFIDENCE`, `UNCERTAIN`,
`VISUAL_NOVELTY` and `RECURRING_NOVELTY`. The boundary is built by humans, not
bootstrapped by the model.

Regression tests: `tests/test_intelligence.py::test_unverified_predictions_are_not_reference_material`
and `tests/test_discovery_api.py::test_reference_library_only_grows_from_verified_reviews`.
