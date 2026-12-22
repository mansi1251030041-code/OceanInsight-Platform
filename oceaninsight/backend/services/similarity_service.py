"""Historical similarity search for unknown observations.

Compares a query embedding against every stored unknown observation that
shares the same feature version (embeddings from different extractors are
not comparable).  Cosine similarity measures VISUAL similarity only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from sqlalchemy.orm import Session

from backend.models import HistoricalMatch, Sample, UnknownObservation


@dataclass
class MatchCandidate:
    observation: UnknownObservation
    similarity: float


def _as_pk_list(exclude) -> list[int]:
    if exclude is None:
        return []
    if isinstance(exclude, int):
        return [exclude]
    return [int(x) for x in exclude]


def _load_index(db: Session, feature_version: str, exclude_sample_pk) -> tuple[list[UnknownObservation], np.ndarray]:
    """``exclude_sample_pk`` is one primary key or an iterable of them: the sample
    being analysed plus every sample that holds the same image (duplicates)."""
    q = db.query(UnknownObservation).filter(UnknownObservation.feature_version == feature_version)
    excluded = _as_pk_list(exclude_sample_pk)
    if excluded:
        q = q.filter(UnknownObservation.sample_pk.notin_(excluded))
    rows = q.all()
    if not rows:
        return [], np.zeros((0, 0), np.float32)
    mat = np.array([json.loads(r.embedding_json) for r in rows], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return rows, mat / norms


def find_matches(db: Session, embedding: np.ndarray, feature_version: str, exclude_sample_pk,
                 top_k: int = 5) -> list[MatchCandidate]:
    rows, mat = _load_index(db, feature_version, exclude_sample_pk)
    if not rows:
        return []
    q = np.asarray(embedding, dtype=np.float32)
    n = np.linalg.norm(q)
    q = q / n if n > 0 else q
    sims = mat @ q
    order = np.argsort(-sims)[:top_k]
    return [MatchCandidate(rows[i], float(np.clip(sims[i], -1.0, 1.0))) for i in order]


def recurrence_status(match_count: int) -> str:
    if match_count >= 2:
        return "RECURRING UNKNOWN"
    if match_count == 1:
        return "POSSIBLE RECURRENCE"
    return "NEW UNKNOWN"


def record_matches(db: Session, query_obs: UnknownObservation, candidates: list[MatchCandidate],
                   threshold: float) -> dict:
    """Persist HistoricalMatch rows and summarise recurrence for the query observation."""
    above = [c for c in candidates if c.similarity >= threshold]
    for rank, c in enumerate(candidates, start=1):
        db.add(HistoricalMatch(query_observation=query_obs, matched_observation=c.observation,
                               similarity=round(c.similarity, 4), rank=rank, above_threshold=c.similarity >= threshold))
    query_obs.best_similarity = round(candidates[0].similarity, 4) if candidates else None
    query_obs.match_count = len(above)
    query_obs.recurrence_status = recurrence_status(len(above))
    dates = sorted(c.observation.observed_at for c in above)
    locations = sorted({c.observation.location_name for c in above if c.observation.location_name})
    return {
        "match_count": len(above), "candidates": len(candidates),
        "best_similarity": query_obs.best_similarity, "status": query_obs.recurrence_status,
        "first_observed": dates[0].isoformat() if dates else None,
        "last_observed": dates[-1].isoformat() if dates else None,
        "locations": locations,
    }


def serialise_match(m: HistoricalMatch, url_for) -> dict:
    obs = m.matched_observation
    sample: Sample | None = obs.sample if obs else None
    return {
        "match_id": m.id,
        "observation_id": obs.id if obs else None,
        "similarity": round(m.similarity, 4),
        "similarity_pct": round(m.similarity * 100.0, 1),
        "above_threshold": bool(m.above_threshold),
        "rank": m.rank,
        "wording": "High visual similarity with previous observation" if m.above_threshold
                   else "Partial visual similarity with previous observation",
        "observed_at": obs.observed_at.isoformat() if obs else None,
        "sample_id": sample.sample_id if sample else None,
        "location": obs.location_name if obs else None,
        "crop_url": url_for(obs.crop_path) if obs else None,
    }
