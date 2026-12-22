"""AI knowledge boundary.

Answers, per detection, "does the system have *verified* evidence for this?"

THE REFERENCE CONTAMINATION RULE
--------------------------------
The knowledge boundary measures a new observation against a **verified
reference library** — nothing else.  An unverified model prediction never
becomes ground truth, because measuring a model against its own past guesses
is circular: the boundary would tighten around whatever the model happened to
be confident about, including its systematic errors.

Two separate pools therefore exist, and they are never mixed:

``reference``    Detections whose ``verification_state`` is HUMAN_VERIFIED,
                 EXPERT_VERIFIED or REFERENCE_ELIGIBLE.  Only these produce
                 ``reference_similarity`` and class prototypes.  With an empty
                 library there is no similarity number at all — ``None``, not
                 a zero and not a guess.
``observation``  Every embedded detection, verified or not.  Used only for
                 *observation-space* signals — how crowded this region is and
                 whether the same visual pattern has recurred.  A recurrence
                 among unverified observations is a real, checkable fact about
                 the collection; it is not evidence about identity.

Signals
-------
    confidence            classifier / model confidence for the top label
    margin                top-1 minus top-2 class score
    reference_similarity  cosine similarity to the nearest VERIFIED reference
    prototype_similarity  similarity to the nearest verified class prototype
    mahalanobis           distance to that prototype scaled by the class's own
                          spread, when the class has enough verified members
    neighbour_density     mean similarity to the k nearest observations
    recurrence_similarity similarity to the nearest other UNVERIFIED unknown
    quality               image-quality grade of the parent frame

Statuses
--------
    KNOWN                 confident label, close to verified reference material
    KNOWN_LOW_CONFIDENCE  close to verified material, but the classifier is
                          not confident (or the margin is thin)
    UNCERTAIN             evidence insufficient for a reliable classification
    VISUAL_NOVELTY        visually unlike anything in the verified library
    RECURRING_NOVELTY     visually unlike the library AND seen before
    POTENTIAL_OOD         unlike the library and isolated in observation space
    INSUFFICIENT_QUALITY  the frame is too degraded for reliable inference
    UNRESOLVED            no verified reference library yet — nothing can be said

Low confidence alone never yields POTENTIAL_OOD: distance signals must agree.
Visual novelty is a statement about pixels, never about taxonomy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Verification states that may act as reference material
VERIFIED_STATES = ("HUMAN_VERIFIED", "EXPERT_VERIFIED", "REFERENCE_ELIGIBLE")

DEFAULT_THRESHOLDS = {
    "known_similarity": 0.80,       # >= this to a VERIFIED reference supports KNOWN
    "uncertain_similarity": 0.66,   # >= this keeps it UNCERTAIN rather than novel
    "unknown_similarity": 0.80,     # >= this to another unknown = recurrence
    "density": 0.55,                # mean k-NN similarity below this = isolated
    "margin": 0.15,                 # prediction margin below this = ambiguous
    "min_reference": 5,             # VERIFIED references needed before distances count
    "mahalanobis_max": 3.0,         # prototype distance above this weakens support
}

STATUS_LABELS = {
    "KNOWN": "Known",
    "KNOWN_LOW_CONFIDENCE": "Known — low confidence",
    "UNCERTAIN": "Uncertain",
    "VISUAL_NOVELTY": "Visual novelty",
    "RECURRING_NOVELTY": "Recurring novelty",
    "POTENTIAL_OOD": "Potential out-of-distribution",
    "INSUFFICIENT_QUALITY": "Insufficient image quality",
    "UNRESOLVED": "Unresolved — no verified reference library",
}

STATUS_DESCRIPTIONS = {
    "KNOWN": "Confident label, supported by nearby verified reference observations.",
    "KNOWN_LOW_CONFIDENCE": "Close to verified reference material, but the classifier is not confident enough to stand behind the label.",
    "UNCERTAIN": "Evidence is insufficient for a reliable classification.",
    "VISUAL_NOVELTY": "Visually different from the current verified reference library. This describes image features, not taxonomy.",
    "RECURRING_NOVELTY": "A visually unusual pattern that has appeared in earlier observations. Recurrence is a fact about this collection, not evidence of a new organism.",
    "POTENTIAL_OOD": "Unlike the verified library and isolated in observation space — it may lie outside the distribution the system has seen.",
    "INSUFFICIENT_QUALITY": "Image quality is inadequate for reliable inference; no classification claim is made.",
    "UNRESOLVED": "No verified reference library exists yet, so similarity cannot be measured. Verify observations in Review to build one.",
}

# statuses that must never be presented as an identification
NON_IDENTIFYING = ("UNCERTAIN", "VISUAL_NOVELTY", "RECURRING_NOVELTY", "POTENTIAL_OOD",
                   "INSUFFICIENT_QUALITY", "UNRESOLVED")
NOVELTY_STATUSES = ("VISUAL_NOVELTY", "RECURRING_NOVELTY", "POTENTIAL_OOD")


@dataclass
class ReferenceIndex:
    """Two strictly separated embedding pools.

    ``ref_*``  verified reference library — the only source of identity evidence
    ``obs_*``  all observations — density and recurrence only
    """
    feature_version: str
    ref_vectors: np.ndarray
    ref_labels: list[str]
    ref_ids: list[int]
    obs_vectors: np.ndarray
    obs_labels: list[str]
    obs_ids: list[int]
    obs_is_unknown: np.ndarray
    obs_verified: np.ndarray
    prototypes: dict[str, np.ndarray] = field(default_factory=dict)
    prototype_spread: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def _norm_matrix(rows: list) -> np.ndarray:
        if not rows:
            return np.zeros((0, 0), np.float32)
        mat = np.asarray(rows, dtype=np.float32)
        n = np.linalg.norm(mat, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return mat / n

    @classmethod
    def build(cls, feature_version: str, rows: list[dict]) -> "ReferenceIndex":
        """``rows``: {id, label, is_unknown, embedding, verification_state}."""
        ref = [r for r in rows if r.get("verification_state") in VERIFIED_STATES and not r.get("is_unknown")]
        idx = cls(
            feature_version=feature_version,
            ref_vectors=cls._norm_matrix([r["embedding"] for r in ref]),
            ref_labels=[r["label"] for r in ref],
            ref_ids=[r["id"] for r in ref],
            obs_vectors=cls._norm_matrix([r["embedding"] for r in rows]),
            obs_labels=[r["label"] for r in rows],
            obs_ids=[r["id"] for r in rows],
            obs_is_unknown=np.asarray([bool(r.get("is_unknown")) for r in rows], dtype=bool),
            obs_verified=np.asarray([r.get("verification_state") in VERIFIED_STATES for r in rows], dtype=bool),
        )
        # class prototypes from VERIFIED members only
        for lab in set(idx.ref_labels):
            sel = [i for i, l in enumerate(idx.ref_labels) if l == lab]
            if len(sel) >= 2:
                sub = idx.ref_vectors[sel]
                c = sub.mean(axis=0)
                n = np.linalg.norm(c)
                c = c / n if n > 0 else c
                idx.prototypes[lab] = c
                # spread = std of member-to-prototype cosine distance, floored so a
                # very tight class cannot produce absurd distance scores
                d = 1.0 - (sub @ c)
                idx.prototype_spread[lab] = float(max(np.std(d), 0.02))
        return idx

    @property
    def reference_count(self) -> int:
        return len(self.ref_ids)

    @property
    def observation_count(self) -> int:
        return len(self.obs_ids)


def _norm(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def compute_signals(embedding, class_scores: dict, confidence: float,
                    index: ReferenceIndex | None, exclude_detection_id: int | None = None,
                    k: int = 5) -> dict:
    """Measured signals. Anything unmeasurable is ``None`` — never a placeholder."""
    scores = sorted((float(v) for v in (class_scores or {}).values()), reverse=True)
    margin = round(scores[0] - scores[1], 4) if len(scores) >= 2 else (round(scores[0], 4) if scores else None)
    out: dict = {
        "confidence": round(float(confidence), 4), "margin": margin,
        "reference_similarity": None, "reference_label": None, "reference_detection_id": None,
        "prototype_similarity": None, "prototype_label": None, "mahalanobis": None,
        "neighbour_density": None, "recurrence_similarity": None,
        "reference_count": 0, "observation_count": 0, "neighbours": [],
    }
    if embedding is None or index is None:
        return out
    q = _norm(embedding)
    out["reference_count"] = index.reference_count
    out["observation_count"] = index.observation_count

    # ---- identity evidence: VERIFIED reference library only -----------------
    if index.reference_count:
        sims = index.ref_vectors @ q
        for i, did in enumerate(index.ref_ids):
            if did == exclude_detection_id:
                sims[i] = -2.0
        if float(sims.max()) > -1.5:
            j = int(np.argmax(sims))
            out["reference_similarity"] = round(float(sims[j]), 4)
            out["reference_label"] = index.ref_labels[j]
            out["reference_detection_id"] = index.ref_ids[j]
    if index.prototypes:
        best_label, best_sim = None, -2.0
        for lab, proto in index.prototypes.items():
            s = float(proto @ q)
            if s > best_sim:
                best_label, best_sim = lab, s
        if best_label is not None:
            out["prototype_similarity"] = round(best_sim, 4)
            out["prototype_label"] = best_label
            spread = index.prototype_spread.get(best_label, 0.1)
            out["mahalanobis"] = round(float((1.0 - best_sim) / spread), 3)

    # ---- observation-space signals: density and recurrence ------------------
    if index.observation_count:
        osims = index.obs_vectors @ q
        for i, did in enumerate(index.obs_ids):
            if did == exclude_detection_id:
                osims[i] = -2.0
        order = np.argsort(-osims)
        valid = [int(i) for i in order if osims[i] > -1.5][:k]
        if valid:
            out["neighbour_density"] = round(float(np.mean([osims[i] for i in valid])), 4)
            out["neighbours"] = [{
                "detection_id": index.obs_ids[i], "label": index.obs_labels[i],
                "similarity": round(float(osims[i]), 4), "is_unknown": bool(index.obs_is_unknown[i]),
                "verified": bool(index.obs_verified[i]),
            } for i in valid]
        unknown_mask = index.obs_is_unknown & (~index.obs_verified) & (osims > -1.5)
        if unknown_mask.any():
            out["recurrence_similarity"] = round(float(np.max(np.where(unknown_mask, osims, -2.0))), 4)
    return out


def decide(signals: dict, is_unknown: bool, threshold: float, quality_grade: str | None,
           thresholds: dict | None = None) -> dict:
    """Turn measured signals into a status plus an auditable check list."""
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    ref_sim = signals.get("reference_similarity")
    rec_sim = signals.get("recurrence_similarity")
    dens = signals.get("neighbour_density")
    margin = signals.get("margin")
    maha = signals.get("mahalanobis")
    conf = signals.get("confidence") or 0.0
    n_ref = signals.get("reference_count") or 0
    have_library = n_ref >= t["min_reference"] and ref_sim is not None

    checks = [
        {"id": "image_quality", "label": "Image quality adequate for inference",
         "passed": quality_grade in (None, "ACCEPTABLE", "MARGINAL"),
         "detail": f"frame quality {quality_grade or 'not assessed'}"},
        {"id": "confidence", "label": f"Classification confidence >= {threshold:.2f}",
         "passed": conf >= threshold, "detail": f"{conf:.2f}"},
        {"id": "margin", "label": f"Prediction margin >= {t['margin']:.2f}",
         "passed": margin is not None and margin >= t["margin"],
         "detail": "no class scores" if margin is None else f"{margin:.2f}"},
        {"id": "reference", "label": f"Verified reference library available (>= {t['min_reference']})",
         "passed": have_library,
         "detail": f"{n_ref} verified reference observation(s)"},
        {"id": "reference_similarity", "label": f"Verified-reference similarity >= {t['known_similarity']:.2f}",
         "passed": ref_sim is not None and ref_sim >= t["known_similarity"],
         "detail": "no verified reference" if ref_sim is None else f"{ref_sim:.2f} to {signals.get('reference_label')}"},
        {"id": "prototype", "label": f"Class-prototype distance <= {t['mahalanobis_max']:.1f}",
         "passed": maha is not None and maha <= t["mahalanobis_max"],
         "detail": "no verified prototype" if maha is None else f"{maha:.2f} to {signals.get('prototype_label')}"},
        {"id": "density", "label": f"Observation-space density >= {t['density']:.2f}",
         "passed": dens is not None and dens >= t["density"],
         "detail": "no neighbours" if dens is None else f"{dens:.2f}"},
    ]

    confident = conf >= threshold and margin is not None and margin >= t["margin"] and not is_unknown

    # ---- status decision ----------------------------------------------------
    if quality_grade == "POOR":
        status = "INSUFFICIENT_QUALITY"
    elif not have_library:
        status = "UNRESOLVED"
    elif ref_sim >= t["known_similarity"]:
        status = "KNOWN" if confident else "KNOWN_LOW_CONFIDENCE"
    elif ref_sim >= t["uncertain_similarity"]:
        status = "UNCERTAIN"
    elif rec_sim is not None and rec_sim >= t["unknown_similarity"]:
        status = "RECURRING_NOVELTY"
    elif dens is not None and dens < t["density"]:
        status = "POTENTIAL_OOD"
    else:
        status = "VISUAL_NOVELTY"

    novelty = None if ref_sim is None else float(np.clip(1.0 - ref_sim, 0.0, 1.0))
    if novelty is not None and dens is not None:
        novelty = float(np.clip(0.7 * novelty + 0.3 * (1.0 - dens), 0.0, 1.0))

    # ---- explanation, generated from the failing checks ---------------------
    failed = [c for c in checks if not c["passed"] and c["id"] != "image_quality"]
    if status == "INSUFFICIENT_QUALITY":
        decision = "ABSTAIN"
        reason = ("Image quality is inadequate for reliable inference, so no classification claim is made. "
                  "Re-image the sample with better focus or contrast.")
    elif status == "UNRESOLVED":
        decision = "ABSTAIN"
        reason = (f"No verified reference library yet ({n_ref} verified observation(s); "
                  f"{t['min_reference']} needed). Similarity to known material cannot be measured, so the "
                  "label is withheld. Verify observations in Review to build the library.")
    elif status == "KNOWN":
        decision = "CLASSIFY"
        reason = "Confidence, prediction margin and similarity to verified reference material all support the label."
    elif status == "KNOWN_LOW_CONFIDENCE":
        decision = "CLASSIFY_LOW_CONFIDENCE"
        parts = [c["label"].split(" >=")[0].lower() for c in failed]
        reason = ("Close to verified reference material, but " + (", ".join(parts) if parts else "the classifier")
                  + " did not meet the bar. Treat the label as provisional.")
    else:
        decision = "ABSTAIN"
        parts = [c["label"].split(" >=")[0].lower() for c in failed]
        reason = "Insufficient evidence for reliable classification: " + (", ".join(parts) if parts else "signals disagree") + "."
        if status == "RECURRING_NOVELTY":
            reason += " The same visual pattern has appeared in earlier observations."
        elif status == "POTENTIAL_OOD":
            reason += " The observation is also isolated in observation space."

    return {
        "status": status, "status_label": STATUS_LABELS[status], "status_description": STATUS_DESCRIPTIONS[status],
        "decision": decision, "reason": reason, "identifying": status not in NON_IDENTIFYING,
        "novelty": round(novelty, 4) if novelty is not None else None,
        "checks": checks,
        "thresholds": {k: t[k] for k in DEFAULT_THRESHOLDS},
        "reference_policy": "Similarity is measured only against human- or expert-verified observations; "
                            "unverified model predictions never act as reference material.",
    }
