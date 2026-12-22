# Audit 2: Scientific validation

**Role taken:** independent reviewer of marine microscopy and AI validation.
**Date:** 11 December 2026.

## 1. Verdict

**No capability of OceanInsight has been scientifically validated, because no real, labelled marine
image has ever been run through it.** Everything measured so far, in the project and in this audit,
comes from synthetic drawings of ellipses, discs and chains. Those measurements show whether the
software does what its code says. They say nothing about plankton.

That is the main finding. What follows separates three things for each capability:

- **Design:** is the idea defensible?
- **Engineering evidence:** what did controlled synthetic probes show? (Reproduce with `scripts/audit/sci_probe.py`.)
- **Validation still needed:** the experiment that would turn it into a scientific claim.

No number below may be quoted as accuracy.

| Capability | Design | State of the code | Scientific status |
|---|---|---|---|
| Object detection and counting | Reasonable baseline | Works on separated objects after fix A-01 | Not validated |
| Overlapping-object separation | n/a | Not implemented | Nothing to validate |
| Occlusion handling | n/a | Not implemented | Nothing to validate |
| Image quality gate | Sound after fix A-02 | Works | Thresholds uncalibrated |
| Class labels (morphology rules) | Openly a placeholder | Works as designed | Must not be used for any conclusion |
| Visual similarity (435-value embedding) | Reasonable baseline | Works | Thresholds uncalibrated |
| Knowledge boundary and novelty | Strongest part of the design | Works | Not validated |
| Discovery clusters | Flawed radius rule | Works, but finds clusters in noise | Not defensible as is |
| Domain-shift indicator | Honest heuristic | Works | Not validated |
| Environmental analysis | n/a | Storage only | Nothing to validate |
| Fingerprinting | n/a | Not implemented | Nothing to validate |

## 2. Detection and counting

**What it is.** Illumination flattening, CLAHE, Otsu and adaptive thresholds, morphology, external contours, greedy box NMS (`ai/detector.py`). No learning.

**Engineering evidence (synthetic).**

| Case | Drawn | Delivered code | After fix A-01 |
|---|---|---|---|
| One isolated disc | 1 | 1 | 1 |
| Two separate discs | 2 | 3 | 2 |
| Two touching discs | 2 | 3 | 1 |
| Two discs overlapping 25% | 2 | 1 | 1 |
| Three touching in a chain | 3 | 5 | 1 |
| Five clumped | 5 | 1 | 1 |
| Project's own generator, 14 objects (3 seeds) | 14 | 38 on the seed inspected | 10, 12, 15 |
| Project's own generator, 30 objects (3 seeds) | 30 | 53 on the seed inspected | 14, 21, 23 |
| Empty frame, noise sigma 12 | 0 | 132 | 0 |
| 40 dust specks of 3 to 6 px, no organisms | 0 | 8 | 8 |
| One bubble-like ring | 0 | 1 | 1 |

**False-positive risks.**

- *Fixed:* halo regions beside real objects and noise blobs on empty frames were counted. This inflated every count the delivered system ever produced on a crowded frame.
- *Open:* dust and bubbles are detected and then **labelled "Diatom"** by the morphology rules (the ring scored 0.57 confidence). There is no artifact class.
- *Open:* detritus, fibres, sediment and air-water interfaces have never been presented to it.

**False-negative risks.**

- *Open and large:* touching or overlapping organisms merge into one detection. At 30 objects per frame the count was 14 to 23. Under-counting grows with density, so the error is **not random: it biases dense samples downward** and would distort any trend or comparison.
- *Open:* translucent organisms. The new evidence gate keeps an outlined cell with a background-coloured interior (tested), but real low-contrast specimens are untested.

**Unreliable metric.** "Total organisms" is the number of connected blobs that passed a threshold. It is not an organism count and must not be shown as one without the overlap caveat next to it.

**Experiments needed.**

| # | Experiment | Data | Measure | Minimum to claim anything |
|---|---|---|---|---|
| D1 | Detection on real fields of view | At least 200 micrographs with expert boxes, from at least 3 sampling sessions, split by session | Precision, recall, mAP@50 | Report the numbers, with confidence intervals, whatever they are |
| D2 | Counting error against density | The same set, binned by objects per frame | Signed count error per bin | Show whether bias grows with density |
| D3 | Empty-field and debris frames | At least 50 frames with no organisms | False detections per frame | State the rate |
| D4 | Two annotators on 50 frames | | Inter-annotator count agreement | The system cannot be asked to beat the humans' own disagreement |

## 3. Overlap separation and occlusion

**Not implemented.** There is no watershed step, no instance mask, no overlap group, no visible-area estimate. The only related code is box NMS at IoU 0.55, which removes duplicate boxes and does nothing for touching objects.

Two tests in `tests/test_audit_regressions.py` are marked expected-to-fail and record today's behaviour (two touching discs give 1; five clumped give 1).

**What is and is not knowable.** A single 2D brightfield image can support separating objects that touch or partly overlap when their outlines are still visible. It cannot reveal an organism fully hidden behind another. Any future module must output "cannot be resolved" for those cases. A count that silently assumes one organism per blob, or guesses hidden ones, would be indefensible either way.

**Experiments needed once a baseline exists.**

| # | Experiment | Measure |
|---|---|---|
| O1 | Watershed baseline on frames with expert instance masks | Mask IoU, Dice, over- and under-segmentation rate |
| O2 | The same frames, stratified as separate, touching, overlapping | Count error per stratum |
| O3 | Compare watershed with one learned instance-segmentation model on the same split | Same metrics, same data, plus run time |
| O4 | Focal stacks where available | Whether extra planes change the count |

Do not report any of these until O1 has been run on real masks.

## 4. Image quality gate

**Design.** Sound, and important: a frame graded POOR makes every detection `INSUFFICIENT_QUALITY`, so image problems are separated from novelty before novelty is considered.

**Defects found and fixed (A-02).**

| Case | Delivered | Fixed |
|---|---|---|
| Sharp synthetic frame | MARGINAL, sharpness 0.46 | ACCEPTABLE, 0.89 |
| Blurred, sigma 4 | POOR, 0.00 | POOR, 0.07 |
| Blurred sigma 4 plus noise sigma 10 | **MARGINAL, 1.00** | POOR, 0.08 |
| Same optics, 5 objects | **POOR** | ACCEPTABLE |
| Same optics, 40 objects | MARGINAL | ACCEPTABLE |

The delivered sharpness measure (variance of the Laplacian) rewarded noise, and both sharpness and contrast rose with the amount of content. A sparse, well-focused sample would have been refused.

**Remaining limits.**

- The anchors (edge acutance 0.08 to 0.30, content range 6% to 40% of full scale) are engineering defaults chosen on synthetic frames.
- Thick specimens are partly out of focus by nature. One global score cannot express "this organism is sharp, that one is not".
- Darkfield, phase contrast and stained preparations are untested.

**Experiment Q1.** Take 100 real frames. Have two microscopists grade each usable or not usable. Measure agreement between the gate and the humans (Cohen's kappa) and set the thresholds from that data, not before it.

## 5. Class labels

The morphology classifier is a set of hand-written ranges on aspect ratio, circularity and solidity, with confidence capped at 0.72 (`ai/classifier.py`). The code, the interface and the PDF all say it is provisional. That honesty is correct and must stay.

**Unsupported if ever claimed:** that these labels identify diatoms, copepods, dinoflagellates or cyanobacteria. In the probes, a bubble-like ring and dust specks were both labelled "Diatom", because the rules look only at outline shape.

**Risk that deserves attention.** The rule "label Cyanobacteria, then flag for laboratory verification" will fire on any filament: fibres, hairs, chains of debris. In a water-quality setting, false cyanobacteria flags have consequences. Keep the wording that nothing is called harmful.

**Experiment C1.** None is worth running on the heuristic. Replace it with a trained classifier and evaluate that on a split made by sample or slide.

## 6. Visual similarity

**What it is.** 435 values per crop: gradient-orientation histograms (4×4 cells × 9 bins on a 64×64 crop), HSV histograms (24), local binary patterns (256), shape and Hu moments (11), compared by cosine similarity.

**Engineering evidence (4 synthetic shape families, 8 examples each).**

| Quantity | Value |
|---|---|
| Similarity within a shape family | min 0.40, median 0.82, max 0.97 |
| Similarity between different families | min 0.27, median 0.47, max 0.94 |
| Different-family pairs at or above 0.85 (the recurrence threshold) | 4.2% |
| Same-family pairs at or above 0.85 | 36.6% |
| Same object rotated 90° | 0.849 |
| Same object blurred, sigma 2 | 0.903 |
| Same object 40% darker | 0.899 |

**Reading.**

- The embedding separates crude shape families on average. That is all it shows.
- At the default threshold, about 1 in 24 pairs of *different* shapes would be called a match, and about 2 in 3 pairs of the *same* shape would not. A rotated copy of the same object falls just under the threshold. The threshold of 0.85 has no empirical basis.
- 256 of the 435 values are texture histograms of a 64×64 crop. On real images this block will respond to focus, noise and JPEG compression. Similarity may therefore track *imaging conditions* as much as organisms.

**Experiment S1.** On a labelled set of single-organism crops (see Section 11), compute same-class and different-class similarity distributions, split by sample. Report the ROC curve and choose the threshold from it. Repeat with the texture block removed, and with a learned embedding, on the same split.

## 7. Knowledge boundary and novelty

**Design.** This is the most defensible part of the system.

- Identity evidence comes only from human-verified observations. Unverified predictions never become reference material (`boundary_index()`), which avoids a model grading itself.
- With no verified library, every detection is `UNRESOLVED`. The system does not guess.
- Poor image quality is decided first, so a blurred frame is not reported as novelty.
- Low confidence alone never produces an out-of-distribution status.
- The sample being analysed is excluded from its own reference pool.

**Leakage found and fixed (A-03).** The same image uploaded twice was treated as two observations. Every unknown in the second upload matched the first at similarity 1.0 and was reported as recurring. Duplicates are now excluded.

**Leakage still possible.**

| Route | Why it matters |
|---|---|
| Near-duplicates: overlapping fields from one slide, video frames, re-saved JPEGs | Different bytes, same organisms. "Recurrence" would then mean "photographed twice". Recurrence should require different slides or sampling events, which the database does not record. |
| A reviewer confirming the heuristic's own label | The reference library then encodes the heuristic. Reviews should be done blind to the suggested label, at least for a validation subset. |
| One reviewer, no second opinion | A single person's errors become ground truth. |
| "I am an expert" is a checkbox | `EXPERT_VERIFIED` currently certifies nothing. |

**Unsupported claims to avoid.** "Detects unknown organisms", "discovers new species", "measures what the model does not know". What is computed is: this crop's feature vector is far from the vectors of crops a person has labelled. Distance in a handcrafted feature space is not biological novelty. The project's own wording ("visual novelty, not taxonomy") is right; keep it everywhere, including titles.

**Thresholds.** `known_similarity` 0.80, `uncertain_similarity` 0.66, `density` 0.55, `margin` 0.15, `min_reference` 5: all are stated to be engineering defaults. Five reference observations is far too few for a class prototype or a spread estimate.

**Experiments needed.**

| # | Experiment | Measure |
|---|---|---|
| N1 | Hold-out-class test: build the reference library from K classes, present crops of a class never included | Recall on the held-out class at a fixed false-novelty rate on known classes; AUROC |
| N2 | Repeat N1 for each class in turn, split by sample | Mean and spread |
| N3 | Artifacts as queries (bubbles, debris) | How many are called novelty. This is the false-discovery rate that matters in practice |
| N4 | Same organisms, different microscope or magnification | Whether domain change alone produces "novelty" |
| N5 | Calibration | Whether "confidence" corresponds to observed correctness. Only meaningful once a trained classifier exists |

## 8. Discovery clusters

**Flaw in the method.** DBSCAN's radius is set to the 75th percentile of each point's third-nearest-neighbour distance (`choose_eps`). By construction about three quarters of all points are then core points. The procedure cannot return "there is no structure here".

**Engineering evidence.**

| Input | Result |
|---|---|
| 60 random non-negative vectors, no structure | 1 cluster holding 58 points |
| 4 synthetic shape families × 8 | 5 clusters, 0 noise (true groups: 4) |

**Consequence.** Any pile of unlabelled detections will produce at least one "novelty cluster" flagged "requires expert review". On a fresh installation, where everything is unknown, the Discover view will show discoveries that are an artefact of the algorithm.

Also: a cluster is called a novelty cluster when 60% of its members are unknown. There is no requirement that members come from more than one sample, and cluster codes are recomputed on every change, so "N-01" today need not be "N-01" tomorrow.

**Corrections proposed.**

1. Compare cluster cohesion with a null (the same number of points drawn at random from the collection); report only clusters that beat it.
2. Require members from at least two distinct sampling events.
3. Store clusters with persistent identifiers.

**Experiment K1.** On labelled crops with labels hidden, measure cluster purity and adjusted Rand index against the true classes, and run the same pipeline on shuffled features as a negative control.

## 9. Domain-shift indicator

A z-score distance of seven image statistics from earlier samples (`ai/domain.py`). It is described as a heuristic about imaging conditions, which is accurate. Two cautions: three earlier samples is a very small reference, and after fix A-02 the `sharpness_log` statistic still uses Laplacian variance, so it still mixes noise and content. That is acceptable for "conditions changed", not for "focus changed".

**Experiment M1.** Image one slide under deliberately varied illumination, exposure and magnification. Check that the band moves with the change and stays LOW on repeats.

## 10. Environmental analysis, temporal comparison, fingerprinting

- **Environmental analysis:** values are validated for range, stored and printed. No baseline, no anomaly score, no relationship to the image. All environmental rules ship disabled because nobody has validated them. That restraint is correct. There is nothing to validate yet.
- **Temporal comparison ("What changed"):** compares raw object counts of two samples. If no earlier sample exists at the same location, it silently falls back to the most recent sample anywhere. Counts are not densities: without sampled volume, method and magnification, "Diatom 12 → 19 (+58%)" is not a statement about the water. Combined with the density-dependent under-count in Section 2, such comparisons are currently unreliable. Refuse the comparison when protocol fields are missing or differ.
- **Fingerprinting:** not implemented. Stored embeddings and top-5 matches exist; persistent identities do not.

## 11. Dataset limitations

| Limitation | Effect |
|---|---|
| Only synthetic images exist in the project | No biological claim is possible |
| The synthetic generator draws four shape families with flat colours | Every probe above is optimistic compared with real specimens |
| Tests assert that code runs and returns the right fields, not that outputs are correct | Defect A-01 passed 88 tests for this reason |
| No sampling metadata beyond free-text location | Slide, sampling event, volume and magnification are unknown, so leakage and comparability cannot be controlled |

**Candidate public data. Check each licence and access condition before downloading anything.**

| Source | What it offers | Fits |
|---|---|---|
| WHOI-Plankton (Sosik, Peacock, Brownlee; hdl.handle.net/10.1575/1912/7341) | Millions of expert-labelled single-organism images from an imaging flow cytometer, about 100 categories, with an item-specific licence file | Classification, similarity (S1), novelty (N1 to N3). **Not** detection or overlap: each image is one pre-cropped particle |
| Open-set plankton sets released with Kareinen et al. 2025 (arXiv:2503.11318) | Phyto- and zooplankton images arranged for open-set evaluation | N1, N2 |
| DYB-PlanktonNet, as used by Han et al. 2025 (arXiv:2510.17179) | Out-of-distribution benchmarks | N1 to N4 |
| Your own microscope | Whole fields of view with real overlap, debris and your optics | The only route to D1 to D4, O1 to O4, Q1. Needs annotation by the team and review by a biologist |

Flow-cytometer crops look very different from a slide under a USB microscope. Results on the first do not transfer to the second without test N4.

## 12. Statements that are safe today

- "The software pipeline runs end to end and is covered by 110 automated tests on synthetic images."
- "On synthetic test frames, separated objects are detected and touching objects are merged."
- "The system withholds labels when no human-verified reference exists."
- "No detection, classification, counting or novelty accuracy has been measured on real marine images."

## 13. Statements that are not supported

- Any accuracy, precision, recall or F1 figure.
- "Counts organisms reliably."
- "Identifies" or "classifies" marine microorganisms.
- "Detects unknown or novel organisms."
- "Handles overlapping organisms", "occlusion-aware", "multi-modal", "fingerprints".
- Any statement about change in a water body over time.
