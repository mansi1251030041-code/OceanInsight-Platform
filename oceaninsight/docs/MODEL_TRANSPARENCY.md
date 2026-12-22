# Model transparency

The most important promise this platform makes is that it never claims to know
more than it does. This document states exactly what is measured, what is
provisional, and how to tell them apart.

## Three analysis engines

| | No trained model registered | Trained **classifier** registered (shipped from 1.3.0) | Trained **detector** registered |
|---|---|---|---|
| Engine label | `classical detection + morphology heuristic` | `classical detection + <model name> v<version>` | `<model name> v<version>` |
| Detection | classical computer vision (real image processing) | the same classical detector; a small image is read as one organism | trained YOLO model |
| Labels | morphology heuristic, source `demo_heuristic` | classifier predictions, source `cnn_classifier` | model predictions, source `yolo` |
| Confidence | capped at 0.72, blended with measured contrast evidence | softmax probability with a temperature fitted on validation data, reported up to 0.999 | model confidence |
| Metrics shown | **none** | accuracy, balanced accuracy, precision, recall and F1 (macro and per class), test image count | precision, recall, F1, mAP@50, mAP@50:95, per class, inference time, test image count |
| Everything else | fully functional | fully functional | fully functional |

Counting, image quality, the knowledge boundary, unknown tracking, similarity
search, discovery, domain shift, human verification, the database, analytics and
reports work identically either way.

The active engine is shown in the header of every view, in Settings, Engine, in
`GET /api/system/model`, on every sample record, in the analysed image footer,
and at the top of every PDF. It cannot be hidden.

### How the interface says it (from 1.2.0)

The statement is information, not an alarm, so it is no longer set as a yellow
banner. It appears in three plain places:

1. a chip in the header that reads "Classical engine" (or the model name and
   version) and opens an "Analysis engine" dialog: how objects are located, where
   labels come from, the classes, and "Measured accuracy: not measured";
2. one caption under the composition table of every result: "Labels are
   suggestions from shape rules. No trained model is registered.";
3. Settings, Engine, which also shows the registry reason.

`tests/test_frontend.py` fails if any of the three is removed.

## What the trained classifier does, and does not do

**It names, it does not find.** The classifier (`ai/roi_classifier.py`) receives
one picture of one organism and returns a probability for each of its classes.
Where that picture comes from depends on the frame:

| Frame | How it is read |
|---|---|
| shorter side under 320 px (a flow-cytometer image, a crop) | `single`: the whole image is one organism and is classified as it is |
| anything larger | `field`: the classical detector locates objects; each one is cut out with the background border the training images have, then classified |

The upload form ("The image shows") and the API (`frame_mode`) let the user state
the mode. The mode that was applied is stored with the sample and printed in the
report.

**It cannot say "none of these".** A softmax classifier always spreads 100% over
the classes it was trained on. An organism of another kind, a bubble or a piece
of debris receives the most similar class, sometimes with high confidence. Three
things reduce the damage, and none removes it: the confidence threshold (below
it the label is `Unknown`), the domain-shift indicator (which compares each
upload with the training images, because the manifest carries their statistics),
and the knowledge boundary, once a person has verified reference observations.
`ai/models/MODEL_CARD.md` reports how often generated drawings that are not
plankton still received a class.

**It has its own minimum confidence.** The evaluation script finds the
confidence below which the least certain 1% of the validation images fall and
writes it to the manifest (`min_confidence`). Below that level the app shows
`Unknown`, even when the threshold in Settings is lower; a higher threshold in
Settings still applies. The threshold that was applied is stored with every
sample. With the plain default of 0.50 the classifier would hardly ever decline:
its confidence is sharp, so nearly every image, right or wrong, lies above 0.50.
The model card shows what the minimum does on the test images: how many are
left without a class, and how many wrong labels that removes.

**Field mode is the weak path.** The detector was not trained; it misses thin
filaments and cuts chains into pieces, and each piece is then labelled. The model
card reports a measured check on composite frames.

**It also goes by how large the organism is in the picture.** The training
images are cut closely round the organism, so its size in the picture tells the
classifier its size in the water. An image with more background round the
organism, or taken at another magnification, is read as a smaller organism. The
model card's stress test measures this.

**A confidence is never shown as 100%.** The classifier reports at most 99.9%,
and a whole percentage is not rounded up to 100.

**Its figures describe its own kind of image.** They were measured on held-out
images from the same collection as the training images. They do not transfer to
another microscope.

## What the classical engine actually does

**Detection is real.** Illumination flattening, CLAHE, combined Otsu and adaptive
thresholding, morphological cleanup, contour filling, non-maximum suppression,
and an objectness score from local contrast. Nothing about the boxes is faked and
the count is a genuine count of localised objects.

**Classification is a transparent heuristic.** `MorphologyHeuristicClassifier`
scores trapezoid membership functions over aspect ratio, circularity, solidity
and relative area against five morphotype prototypes. It is written down, it is
reported as `demo_heuristic`, and reports state:

> Morphology-heuristic labels are provisional engineering outputs and are not
> validated taxonomic predictions.

If even provisional labels are more than you want, set
`OI_DEMO_CLASSIFIER=unknown_only` (or change it in Settings). Every detection is
then recorded as `Unknown`; counting, the knowledge boundary, discovery and
recurrence tracking all still work.

## Rules the code enforces

1. **No fabricated metrics.** Accuracy figures exist in exactly one place:
   `ai/models/manifest.json`, written by `ai/training/evaluate.py` or
   `ai/training/evaluate_classifier.py` from a real run on held-out images.
   Settings, Engine reads that file and shows "Not measured" if it is absent.
   There is no fallback value anywhere in the codebase. A PDF report prints the
   figures only for samples analysed by the model that is registered now.
2. **A checkpoint is not a model.** A `.pt` or `.onnx` file without a manifest is
   refused with a logged reason. A classifier is also refused when its manifest
   has no measured accuracy, or when the weights file is not the file that was
   measured (SHA-256). A COCO-pretrained YOLO is a generic object detector.
3. **No invented similarity.** With no reference embeddings, `known_similarity`
   and `novelty` are `null`, the status is `UNRESOLVED`, and the UI says why.
4. **Low confidence is not out-of-domain.** `POTENTIAL_OOD` requires the distance
   signals to agree — see `docs/NOVELTY_DETECTION.md`.
5. **Novel pattern ≠ new species.** Clusters are "potential novel visual
   patterns"; the phrase "not a species determination" is in the payload itself.
6. **Similarity is visual, not taxonomic.** Always accompanied by "Visual
   similarity is not proof of biological identity."
7. **Demo labels are not review flags.** Detections are flagged for measurable
   reasons: below threshold, within 0.10 of it, or a cyanobacteria-like
   morphotype needing laboratory verification. "Flagged" never means "harmful".
8. **No assessment without evidence.** Water-quality conclusions require
   environmental parameters and an enabled, validated rule. With neither, the
   assessment reads "Assessment requires additional environmental parameters."
9. **Provenance is never guessed.** Missing metadata displays as "Not provided".
10. **Demo data is never presented as results.** The hero video is a
    procedurally generated animation (`data/hero_video.py`); the landing page's
    microscope figure is captioned as an illustration; `data/synthetic.py` frames
    are for pipeline testing only. Charts and counts come from the database, and
    an empty database shows empty states.

## Registering a trained model

See `ai/models/README.md` and `docs/TRAINING.md`. Train, evaluate on a held-out
split, and the evaluation script registers the model. The model that ships with
this version is described in `ai/models/MODEL_CARD.md`. There is no way to switch
engines without measured metrics, and that is deliberate.
