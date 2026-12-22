# Innovation and IP register (Audit 3: patent differentiation)

**Date:** 11 December 2026. **Status of every entry: preliminary.**

## Read this first

1. **This is research support, not legal advice.** Nothing here says an idea is or is not patentable. Only a registered patent agent or attorney can give that opinion, after a professional search.
2. **The search was limited.** It used general web search on 11 December 2026. It did not run structured queries in the Indian Patent Office database (InPASS), WIPO PATENTSCOPE, Espacenet or Google Patents by classification code, and it read abstracts and extracts, not full claims. Every "prior-art status" below is therefore **review required**.
3. **Three of the four mechanisms named in the brief are not implemented.** Multi-modal biological-versus-imaging differentiation, persistent fingerprints and occlusion-aware instance analysis do not exist in the code (see Audit 1). An idea without a working, tested mechanism cannot be compared claim-to-claim with prior art, and cannot be demonstrated. Those entries record the idea and the closest prior art only.
4. **Keep it confidential until advised.** Publishing the mechanism (a paper, a public repository, a poster, a competition demo) before filing can destroy novelty. Exceptions in Indian law are narrow. Ask a patent agent *before* the IEEE paper is submitted or the repository is made public.

## Indian law in brief

- A patent needs novelty, an inventive step and industrial applicability.
- Section 3(k) of the Patents Act, 1970 excludes mathematical methods, business methods, algorithms and computer programmes "per se".
- The Patent Office issued revised Guidelines for Examination of Computer Related Inventions in July 2025. They direct examiners to look for a technical effect or technical contribution, following court decisions such as *Ferid Allani v. Union of India* (Delhi High Court, 2019), which held that a computer-based invention showing a technical effect is not excluded merely for being software.
- Practical meaning for OceanInsight: a claim that reads as "compute similarity, compare with a threshold, show a status" is an algorithm. A claim tied to a measurable technical result in a physical process (for example, controlling image acquisition on a microscope, or reducing a measured counting error) stands on firmer ground. Whether any such claim would succeed is for a professional to assess.

Sources: sflc.in/?p=13592; aippi.org/news/decoding-cri-guidelines-2025; legal500.com (Draft CRI Guidelines); mondaq.com article 1665262.

## What already exists (shared prior art)

| Ref | Source | What it already does |
|---|---|---|
| P1 | Kareinen et al., "Open-Set Plankton Recognition", arXiv:2503.11318 (ECCV 2024 OOD-CV workshop) | Recognises known plankton classes and rejects images from unseen classes and non-plankton particles; studies rejection thresholds |
| P2 | Badreldeen Bdawy Mohamed et al., "Open-Set Plankton Recognition Using Similarity Learning", ISVC 2022, doi:10.1007/978-3-031-20713-6_13 | Compares a query with a gallery of known species by learned similarity and rejects below a threshold |
| P3 | Han et al., "Benchmarking Out-of-Distribution Detection for Plankton Recognition", arXiv:2510.17179 | Evaluates 22 out-of-distribution methods on plankton benchmarks |
| P4 | Schröder, Kiko, Koch, "MorphoCluster", Sensors 20(11):3060, 2020 | Clusters plankton images, lets a human validate clusters interactively, and reports novelty detection as a result |
| P5 | Walker et al., "Improving Rare-Class Recognition of Marine Plankton With Hard Negative Mining", ICCV Workshops 2021 | Out-of-distribution detection and dataset shift for plankton time series |
| P6 | US 12,229,959, "Systems and methods for determining cell number count in automated stereology z-stack images" | Describes distance transform plus watershed for touching and overlapping cells as known art, its failure on heavy overlap, and focal-stack counting |
| P7 | "MultiStar: Instance Segmentation of Overlapping Objects With Star-convex Polygons", arXiv:2011.13228 | Assigns more than one instance to pixels in an overlap region |
| P8 | Böhm et al., "ISOODL: Instance segmentation of overlapping biological objects using deep learning", ISBI 2018 | Detection and instance masks for overlapping translucent objects |
| P9 | "Detecting overlapping instances in microscopy images using extremal region trees", Medical Image Analysis, doi:10.1016/j.media.2015.03.002 | Detects and counts overlapping instances |
| P10 | arXiv:1802.10548, "Using Deep Learning for Segmentation and Counting within Microscopy Data" | Cell counts reported with an uncertainty; discusses overlap and poor focal plane |
| P11 | US 9,064,304 (General Electric), "Image quality assessment of microscopy images" | Automated assessment of focus, registration and area defects in acquired microscope images |
| P12 | US 12,554,114, "Automatically detecting system with microscope and method thereof" | Judges whether a captured image is unsuitable, adjusts microscope control parameters and recaptures |
| P13 | Yang et al., "Assessing microscope image focus quality with deep learning", BMC Bioinformatics 19:77, 2018 | Absolute focus quality per image patch with a certainty value |
| P14 | J. Mar. Sci. Eng. 13(9):1680, 2025 (mdpi.com/2077-1312/13/9/1680) | Phytoplankton recognition using a dataset that combines laboratory images with in-situ environmental data; discusses multimodal learning |

General methods used in the code that are long published and free to use: Otsu and adaptive thresholding, CLAHE, DBSCAN, PCA, HOG, LBP, Hu moments, cosine similarity, class prototypes, k-nearest-neighbour density.

## Register

### INV-01. Verified-only reference pool with a separate observation pool

| Field | Entry |
|---|---|
| Problem | A recognition system that compares new observations with its own past predictions reinforces its own errors. |
| Existing approaches | Gallery-based open-set recognition with a similarity threshold (P2); open-set rejection (P1); out-of-distribution scoring (P3). In all of these the gallery is a labelled training set fixed in advance. |
| Proposed mechanism | **Implemented and tested.** Two pools kept apart: identity evidence only from observations a human has verified; density and recurrence from all observations. With no verified pool the system returns `UNRESOLVED`. Human relabels supersede the model's label in the pool without overwriting it. (`ai/novelty.py`, `analysis_service.boundary_index()`; tests in `test_intelligence.py`, `test_discovery_api.py`.) |
| Technical contribution | Possibly the governance of a *growing* reference library by verification state inside the inference loop. The similarity mathematics itself is P2. |
| Obvious overlap | Thresholded similarity to a gallery (P2). Human-validated growth of labelled sets (P4, and active learning generally). |
| Evidence needed | Experiment N1 in Audit 2, run twice: once with a verified-only pool and once with a pool that includes unverified predictions. Show a measured difference in false-novelty rate. Without that difference there is no demonstrated technical effect. |
| Prior-art status | Preliminary web search only. Review required. |
| Patent assessment | Preliminary only. Reads largely as a data-handling rule plus an algorithm; Section 3(k) is a serious question. |
| Contributors | To be recorded by the team with dates. |

### INV-02. Quality-first, evidence-checked status decision

| Field | Entry |
|---|---|
| Problem | A blurred or noisy image can look "novel" to a similarity model. |
| Existing approaches | Image quality assessment as a separate step (P11, P13); out-of-distribution scoring (P3). |
| Proposed mechanism | **Implemented and tested.** An ordered decision: image quality first, then existence of a verified library, then similarity, then recurrence, then density. Eight named statuses. Each decision carries the list of checks that passed and failed and the thresholds used. Low confidence alone never yields out-of-distribution. (`ai/novelty.decide()`; `test_poor_quality_blocks_inference_entirely`.) |
| Technical contribution | A fixed precedence that separates acquisition failure from visual novelty, with an auditable check list. |
| Obvious overlap | Rule cascades and reject options are textbook. Quality gating before analysis is described in P11 and P12. |
| Evidence needed | Experiment N4 and Q1 in Audit 2: degrade real images and show how many degraded frames are reported as novelty with and without the gate. |
| Prior-art status | Review required. |
| Patent assessment | Preliminary only. Likely seen as a combination of known steps unless a measured technical effect is shown. |
| Contributors | To be recorded. |

### INV-03. Multi-modal biological-versus-imaging-versus-environmental anomaly differentiation

| Field | Entry |
|---|---|
| Problem | One anomaly score hides whether the cause is the organism, the image or the water. |
| Existing approaches | Image plus environmental data for recognition (P14). Separate quality assessment (P11, P13). |
| Proposed mechanism | **Not implemented.** Only the image-quality precedence of INV-02 exists. There is no environmental baseline, no environmental anomaly score and no fusion. |
| Technical contribution | Cannot be stated for a mechanism that does not exist. The idea of *keeping the three scores separate and reporting which one fired* is a design choice; whether it is new needs a claim-level search. |
| Obvious overlap | P14 for image plus environment; standard multi-sensor anomaly attribution. |
| Evidence needed | First build it (Audit 1, plan item 10). Then a dataset where the cause of each anomaly is known. |
| Prior-art status | Not searched at claim level. |
| Patent assessment | Not assessable. |
| Contributors | To be recorded. |

### INV-04. Persistent, versioned fingerprints of unknown visual patterns

| Field | Entry |
|---|---|
| Problem | A recurring unidentified morphotype has no stable identity across samples. |
| Existing approaches | Cluster-then-validate workflows with novelty discovery (P4). Morphotype catalogues kept by taxonomists. Embedding-based re-identification in other fields. |
| Proposed mechanism | **Not implemented.** The code stores an embedding and the top five matches per unknown. Cluster codes are recomputed whenever data changes and are not persistent. |
| Technical contribution | Cannot be stated yet. Candidates worth examining once built: versioning a fingerprint by feature-extractor version so that incompatible embeddings are never merged; refusing automatic merges on similarity alone. |
| Obvious overlap | P4 closely. Assigning identifiers to clusters is routine. |
| Evidence needed | Build it (plan item 9). Then show identifier stability when new data arrives, and a merge error rate on labelled data. |
| Prior-art status | Not searched at claim level. |
| Patent assessment | Not assessable. |
| Contributors | To be recorded. |

### INV-05. Occlusion-aware instance analysis with uncertainty-preserving counts

| Field | Entry |
|---|---|
| Problem | Touching and overlapping organisms are miscounted. |
| Existing approaches | Dense and well developed: P6, P7, P8, P9, P10, plus U-Net, Mask R-CNN and StarDist. |
| Proposed mechanism | **Not implemented.** Touching objects are merged into one detection today. |
| Technical contribution | None at present. The part of the idea least covered by the sources found is *reporting a count as a range with unresolved regions sent to a human*, but P10 already reports counts with uncertainty. |
| Obvious overlap | Very high. Distance transform plus watershed is described as known art in P6. |
| Evidence needed | Experiments O1 to O4 in Audit 2. |
| Prior-art status | Review required; expect substantial overlap. |
| Patent assessment | Not assessable; the least promising candidate on what was found. |
| Contributors | To be recorded. |

### INV-06. Targeted recapture advice from diagnosed quality failures

| Field | Entry |
|---|---|
| Problem | A quality score does not tell the user what to change. |
| Existing approaches | P12 judges unsuitability, adjusts microscope parameters and recaptures automatically. P11 and P13 assess focus. |
| Proposed mechanism | **Partly implemented.** `ai/quality.py` names the failing property (soft focus, low contrast, uneven illumination, dark, noisy, clipped, low resolution, no content). There is no recapture workflow and no before/after comparison. After this audit the sharpness measure is edge acutance, which does not depend on how many organisms are present. |
| Technical contribution | Possibly the content-independent, noise-robust sharpness measure for sparse fields. Similar focus measures are widely published, so this needs a careful search. |
| Obvious overlap | P12 directly for recapture. |
| Evidence needed | Experiment Q1. |
| Prior-art status | Review required. |
| Patent assessment | Preliminary only. |
| Contributors | To be recorded. |

### INV-07. Duplicate-aware recurrence evidence

| Field | Entry |
|---|---|
| Problem | Re-uploading or re-imaging the same field makes a pattern look recurrent. |
| Existing approaches | File de-duplication by hash is standard. Splitting by sample to prevent leakage is standard evaluation practice. |
| Proposed mechanism | **Implemented and tested in this audit.** Samples whose original image has the same SHA-256 are linked, and the later copy is excluded from matching, reference and observation pools, the discovery map and the review queue. |
| Technical contribution | Small. It is a correctness fix. A stronger version (near-duplicate fields, same slide) is not built. |
| Obvious overlap | High. |
| Prior-art status | Not searched. |
| Patent assessment | Recorded for completeness; unlikely to stand alone. |
| Contributors | Audit, December 2026. |

### INV-08. Evidence-linked decisions, sampling recommendations, contamination-aware detection

Evidence graph: a provenance trace exists (`trace_for()`); provenance models such as W3C PROV are established. Sampling recommendation and artifact detection: **not implemented**. No entry can be assessed.

## Summary

| ID | Mechanism | In the code? | Closest prior art found | Outlook on present evidence |
|---|---|---|---|---|
| INV-01 | Verified-only reference pool | Yes | P2, P4 | Worth a professional search; needs experiment N1 |
| INV-02 | Quality-first status decision | Yes | P11, P12, P3 | Combination of known steps unless an effect is measured |
| INV-03 | Three-way anomaly differentiation | No | P14 | Build first |
| INV-04 | Persistent fingerprints | No | P4 | Build first |
| INV-05 | Occlusion-aware analysis | No | P6 to P10 | Crowded field |
| INV-06 | Targeted recapture advice | Partly | P12 | Overlaps directly with P12 |
| INV-07 | Duplicate-aware recurrence | Yes | Standard practice | Housekeeping |

## Research gaps that remain

1. Claim-level reading of P6, P11 and P12 and their family members.
2. A structured search in InPASS, PATENTSCOPE and Espacenet using CPC classes such as G06T 7/00 (image analysis), G06V 20/69 (microscopic objects) and G01N 15 (particle analysis), with keywords plankton, open-set, novelty, gallery, verification.
3. Chinese-language patents: plankton imaging is an active area there and this search did not cover it.
4. A search for the specific combination in INV-01 (reference pool restricted by human-verification state during inference).
5. Experimental evidence for every entry. None exists on real data.

## How to keep this register

- One entry per mechanism, not per feature name.
- Record who contributed what, with dates, from lab notebooks or commit history.
- Update "In the code?" only when an implementation and a test exist.
- Do not move an entry to "invention" on the strength of this document.
