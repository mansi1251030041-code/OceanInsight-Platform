# Discovery engine

**Status: implemented.** `/app#/discovery`, backed by `/api/discovery/*`.

Every detection is embedded, so the platform can place the whole collection in
one space and ask which observations group together.

## Method, and why

**Projection — PCA to 2-D** (numpy SVD, `backend/services/discovery_service.pca_2d`).

Chosen over t-SNE and UMAP deliberately:

- deterministic — the same data always produces the same map, so a screenshot in
  a report still matches the platform a week later;
- distances mean something — points near each other on the map are near each
  other in feature space, up to the discarded variance, which is displayed
  ("PCA 26%+13% variance");
- no extra dependencies, instant for thousands of points on a laptop.

t-SNE and UMAP make prettier separations, but their inter-cluster distances are
not interpretable and both are stochastic. For a tool whose purpose is to tell a
researcher *how far* an observation sits from known material, that trade is wrong.

**Clustering — DBSCAN** on the full-dimensional L2-normalised embeddings, cosine
distance, `min_samples = 3`, with `eps` taken from the 75th percentile of each
point's k-th nearest distance so the setting adapts to how tightly this
particular collection is packed.

Density-based clustering needs no cluster count in advance and, crucially,
**leaves isolated observations as noise** instead of forcing them into a group.
K-means would assign every outlier to some cluster, which is the opposite of what
a novelty tool should do. Clustering runs on the full embedding, not the 2-D
projection, so the projection's discarded variance cannot invent a group.

## Novelty clusters

A cluster whose members are ≥ 60% unknown is reported as a **novelty cluster**
(`N-01`, `N-02`, …). For each one the platform reports only measured values:
observation count, unknown count and fraction, sample count, locations, first and
last observed, cohesion (mean similarity to the cluster centroid), similarity to
the nearest known material, and how many members a human has reviewed.

Wording, fixed in code:

> Potential novel visual pattern — recurring unknown observations that no known
> class explains. Not a species determination.

Status is `REQUIRES EXPERT REVIEW` until every member has been reviewed.

## The map

- fill colour = organism class (yellow for unknown)
- ring = knowledge-boundary status, when it is anything other than "known" or
  "no reference yet"
- outline round a set of points = a group (dashed and yellow for a novelty group)
- dark centre = human-verified
- point size grows with novelty
- drag to pan; Ctrl + wheel, the buttons or the + and - keys to zoom; click to
  select; arrow keys to step through

The legend above the map is built from the points that are on it, so it never
lists a mark that is not there. The caption states how much of the variation the
two-dimensional projection keeps: the map is a view of the data, and distances
on it are approximate.

Selecting a point opens the crop, its provenance, its knowledge-boundary reason,
its cluster and its nearest historical observations with similarity scores.

## Caching and invalidation

The map is computed on demand and cached in memory, keyed on the number of
embedded detections, the maximum detection id and the review count. Any new
analysis, review or deletion invalidates it. On a laptop-sized collection the
full recomputation is milliseconds; the cache exists so that panning the map
does not recompute PCA on every request.

## Empty states

Below four embedded observations the endpoint returns `available: false` with
the count, and the UI explains that discovery compares observations against each
other so it needs a few first. No placeholder clusters are ever drawn.
