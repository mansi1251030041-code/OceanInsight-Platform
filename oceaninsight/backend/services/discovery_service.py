"""Novelty discovery: an explorable map of every stored observation.

Method (chosen for a zero-dependency Windows install; see docs/DISCOVERY.md):

* **Projection — PCA to 2-D** (numpy SVD).  Deterministic, instant for
  thousands of points, and the axes have a meaning (directions of largest
  variance in the feature space).  t-SNE/UMAP produce prettier blobs but
  need extra packages, are stochastic, and their inter-cluster distances are
  not interpretable.  A researcher must be able to trust that two points near
  each other on the map are near each other in feature space, which PCA
  guarantees up to the discarded variance — which is reported.
* **Clustering — DBSCAN** on the full-dimensional (L2-normalised) embeddings,
  cosine distance, ``eps`` derived from the k-distance curve of the data so
  the setting adapts to the density of the collection, ``min_samples = 3``.
  Density-based clustering does not need the number of clusters in advance
  and leaves isolated observations as noise instead of forcing them into a
  group — exactly the behaviour a novelty tool needs.

Clusters that consist mostly of unknown / novel observations are reported as
**novelty clusters**: recurring visual patterns that no known class explains.
They are never called species.

The projection is cached in memory and invalidated whenever the set of
stored embeddings changes.
"""
from __future__ import annotations

import datetime as dt
import json
import threading

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from ai.novelty import STATUS_LABELS
from backend.models import Detection, Sample, VerificationState
from backend.services.seed import color_for
from backend.services.storage import url_for

MIN_POINTS = 4
MIN_SAMPLES = 3
_lock = threading.Lock()
_cache: dict = {"key": None, "payload": None}


# --------------------------------------------------------------------------- maths
def _normalise(mat: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return mat / n


def pca_2d(mat: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Centred PCA to two components. Returns coords (n, 2) and explained variance ratios."""
    centred = mat - mat.mean(axis=0, keepdims=True)
    if centred.shape[0] < 2:
        return np.zeros((centred.shape[0], 2), np.float32), [0.0, 0.0]
    u, s, _vt = np.linalg.svd(centred, full_matrices=False)
    coords = u[:, :2] * s[:2]
    total = float((s ** 2).sum()) or 1.0
    ratios = [float(s[i] ** 2 / total) if i < len(s) else 0.0 for i in range(2)]
    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((coords.shape[0], 2 - coords.shape[1]), coords.dtype)])
    return coords.astype(np.float32), [round(r, 4) for r in ratios]


def choose_eps(dist: np.ndarray, k: int = MIN_SAMPLES) -> float:
    """Knee-free heuristic: the 75th percentile of each point's k-th nearest
    cosine distance. Adapts to how tightly the collection is packed."""
    n = dist.shape[0]
    if n <= k:
        return 0.3
    kth = np.sort(dist, axis=1)[:, min(k, n - 1)]
    return float(np.clip(np.percentile(kth, 75), 0.05, 0.6))


def dbscan(dist: np.ndarray, eps: float, min_samples: int = MIN_SAMPLES) -> np.ndarray:
    """Plain DBSCAN over a precomputed distance matrix. Labels: -1 = noise."""
    n = dist.shape[0]
    labels = np.full(n, -1, dtype=int)
    neighbours = [np.where(dist[i] <= eps)[0] for i in range(n)]
    core = np.array([len(nb) >= min_samples for nb in neighbours])
    cluster = 0
    for i in range(n):
        if labels[i] != -1 or not core[i]:
            continue
        labels[i] = cluster
        stack = list(neighbours[i])
        while stack:
            j = stack.pop()
            if labels[j] == -1:
                labels[j] = cluster
                if core[j]:
                    stack.extend(int(x) for x in neighbours[j] if labels[x] == -1)
        cluster += 1
    return labels


# ------------------------------------------------------------------------ loading
def _rows(db: Session, feature_version: str) -> list[dict]:
    q = (db.query(Detection, Sample.sample_id, Sample.created_at, Sample.collected_at, Sample.location_name,
                  Sample.model_version, Sample.model_mode)
         .join(Sample, Sample.id == Detection.sample_pk)
         .filter(Sample.status == "completed", Sample.duplicate_of.is_(None),
                 Detection.feature_version == feature_version,
                 Detection.embedding_json.isnot(None),
                 Detection.verification_state != VerificationState.REJECTED)
         .order_by(Detection.id.asc()))
    out = []
    for det, sid, created, collected, location, model_version, mode in q.all():
        verified = (det.verification_state or "UNVERIFIED") in VerificationState.REFERENCE_STATES
        label = det.verified_label if verified and det.verified_label else det.label
        is_unknown = det.is_unknown and not verified
        out.append({
            "id": det.id, "sample_id": sid, "label": label, "ai_label": det.label, "is_unknown": bool(is_unknown),
            "confidence": round(det.confidence, 4), "status": det.boundary_status or "UNRESOLVED",
            "novelty": det.novelty_score, "verification_state": det.verification_state or "UNVERIFIED",
            "verified": verified,
            "crop_url": url_for(det.crop_path), "observed_at": (collected or created).isoformat(),
            "location": location, "model_version": model_version, "model_mode": mode,
            "embedding": json.loads(det.embedding_json), "requires_review": bool(det.requires_review),
        })
    return out


def _cache_key(db: Session, feature_version: str) -> tuple:
    n, mx = db.query(func.count(Detection.id), func.max(Detection.id)).filter(
        Detection.feature_version == feature_version, Detection.embedding_json.isnot(None)).one()
    reviews = db.query(func.count(Detection.id)).filter(
        Detection.verification_state != VerificationState.UNVERIFIED).scalar() or 0
    return (feature_version, int(n or 0), int(mx or 0), int(reviews))


# --------------------------------------------------------------------------- api
def build_map(db: Session, feature_version: str) -> dict:
    key = _cache_key(db, feature_version)
    with _lock:
        if _cache["key"] == key and _cache["payload"] is not None:
            return _cache["payload"]
    rows = _rows(db, feature_version)
    payload = _compute(rows, feature_version)
    with _lock:
        _cache["key"], _cache["payload"] = key, payload
    return payload


def _compute(rows: list[dict], feature_version: str) -> dict:
    n = len(rows)
    base = {"feature_version": feature_version, "n": n,
            "method": {"projection": "PCA (2 components, numpy SVD)",
                       "clustering": f"DBSCAN on cosine distance, min_samples={MIN_SAMPLES}, eps from k-distance percentile"},
            "status_labels": STATUS_LABELS}
    if n < MIN_POINTS:
        return {**base, "available": False, "points": [], "clusters": [],
                "message": f"Discovery analysis needs at least {MIN_POINTS} embedded observations ({n} stored)."}

    mat = _normalise(np.asarray([r["embedding"] for r in rows], dtype=np.float32))
    coords, ratios = pca_2d(mat)
    dist = np.clip(1.0 - mat @ mat.T, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    eps = choose_eps(dist)
    labels = dbscan(dist, eps)

    # normalise coordinates into a unit box for the canvas
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    span = np.where((hi - lo) > 1e-9, hi - lo, 1.0)
    unit = (coords - lo) / span

    points = []
    for i, r in enumerate(rows):
        points.append({k: r[k] for k in r if k != "embedding"} | {
            "x": round(float(unit[i, 0]), 4), "y": round(float(unit[i, 1]), 4),
            "cluster": int(labels[i]) if labels[i] >= 0 else None,
            "color": color_for(r["label"]),
        })

    clusters = []
    for c in sorted(set(int(x) for x in labels if x >= 0)):
        members = [i for i in range(n) if labels[i] == c]
        sub = mat[members]
        centroid = sub.mean(axis=0)
        centroid /= (np.linalg.norm(centroid) or 1.0)
        cohesion = float(np.mean(sub @ centroid))
        unknown = [i for i in members if rows[i]["is_unknown"] and not rows[i]["verified"]]
        label_counts: dict[str, int] = {}
        for i in members:
            label_counts[rows[i]["label"]] = label_counts.get(rows[i]["label"], 0) + 1
        dates = sorted(rows[i]["observed_at"] for i in members)
        samples = sorted({rows[i]["sample_id"] for i in members})
        locations = sorted({rows[i]["location"] for i in members if rows[i]["location"]})
        unknown_fraction = len(unknown) / len(members)
        # similarity of this cluster to known material = best centroid similarity to any identified member outside it
        # similarity to VERIFIED material only — unverified predictions are not "known"
        known_out = [i for i in range(n) if labels[i] != c and rows[i]["verified"]]
        known_sim = float(np.max(mat[known_out] @ centroid)) if known_out else None
        reviewed = sum(1 for i in members if rows[i]["verification_state"] != "UNVERIFIED")
        novelty_cluster = unknown_fraction >= 0.6
        clusters.append({
            "cluster_id": c, "code": f"N-{c + 1:02d}" if novelty_cluster else f"K-{c + 1:02d}",
            "kind": "novelty" if novelty_cluster else "known",
            "size": len(members), "unknown_count": len(unknown), "unknown_fraction": round(unknown_fraction, 3),
            "samples": len(samples), "sample_ids": samples[:12], "locations": locations,
            "first_observed": dates[0], "last_observed": dates[-1],
            "label_counts": label_counts, "dominant_label": max(label_counts, key=label_counts.get),
            "cohesion": round(cohesion, 4), "known_similarity": round(known_sim, 4) if known_sim is not None else None,
            "reviewed": reviewed, "member_ids": [rows[i]["id"] for i in members][:200],
            "cx": round(float(unit[members, 0].mean()), 4), "cy": round(float(unit[members, 1].mean()), 4),
            "status": ("REQUIRES EXPERT REVIEW" if novelty_cluster and reviewed < len(members)
                       else "REVIEWED" if novelty_cluster else "KNOWN GROUP"),
            "wording": ("Potential novel visual pattern — recurring unknown observations that no known class explains. "
                        "Not a species determination." if novelty_cluster else
                        "Group dominated by identified observations."),
        })

    status_counts: dict[str, int] = {}
    for p_ in points:
        status_counts[p_["status"]] = status_counts.get(p_["status"], 0) + 1
    return {**base, "available": True, "points": points, "clusters": clusters,
            "explained_variance": ratios, "eps": round(eps, 4),
            "noise": int((labels < 0).sum()), "status_counts": status_counts,
            "novelty_clusters": sum(1 for c in clusters if c["kind"] == "novelty")}


def observation_detail(db: Session, detection_id: int, k: int = 6) -> dict | None:
    det = db.get(Detection, detection_id)
    if not det:
        return None
    payload = build_map(db, det.feature_version) if det.feature_version else None
    neighbours: list[dict] = []
    if det.embedding_json and payload and payload.get("available"):
        rows = _rows(db, det.feature_version)
        mat = _normalise(np.asarray([r["embedding"] for r in rows], dtype=np.float32))
        me = [i for i, r in enumerate(rows) if r["id"] == det.id]
        if me:
            sims = mat @ mat[me[0]]
            sims[me[0]] = -2
            for i in np.argsort(-sims)[:k]:
                if sims[i] < -1:
                    break
                r = rows[i]
                neighbours.append({k2: r[k2] for k2 in ("id", "sample_id", "label", "is_unknown", "confidence", "status",
                                                        "crop_url", "observed_at", "location", "verification_state", "verified")}
                                  | {"similarity": round(float(sims[i]), 4)})
    cluster = None
    if payload and payload.get("available"):
        point = next((p for p in payload["points"] if p["id"] == det.id), None)
        if point and point["cluster"] is not None:
            cluster = next((c for c in payload["clusters"] if c["cluster_id"] == point["cluster"]), None)
    return {"neighbours": neighbours, "cluster": cluster}


def invalidate() -> None:
    with _lock:
        _cache["key"], _cache["payload"] = None, None


def sample_clusters(db: Session, sample: Sample) -> list[dict]:
    """Clusters that contain at least one detection of this sample."""
    if not sample.feature_version:
        return []
    payload = build_map(db, sample.feature_version)
    if not payload.get("available"):
        return []
    ids = {d.id for d in sample.detections}
    return [c for c in payload["clusters"] if ids & set(c["member_ids"])]


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
