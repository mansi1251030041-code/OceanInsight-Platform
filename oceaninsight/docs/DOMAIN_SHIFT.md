# Domain compatibility

**Status: implemented as a distribution-distance heuristic.** It is *not* a
validated domain-adaptation model, and the API says so in every response.

## What it measures

`ai/domain.py` reduces each frame to seven acquisition statistics: mean
intensity, RMS contrast, log sharpness, mean hue, mean saturation, log
resolution and noise MAD. A new frame is compared against a reference
distribution with per-statistic z-scores; the indicator is the RMS of those
z-scores.

| Band | RMS z | Meaning |
|---|---|---|
| LOW | < 1.0 | consistent with the reference; results are comparable |
| MEDIUM | 1.0 – 2.0 | noticeably different acquisition conditions |
| HIGH | ≥ 2.0 | markedly different; treat labels and counts with caution |

## Two reference sources, never conflated

1. **training** — used only if `ai/models/manifest.json` contains `image_stats`
   (mean and std per statistic over the training images). Then, and only then,
   is the comparison genuinely against the *training* domain.
2. **history** — otherwise the reference is the samples already analysed on this
   installation (minimum three).

The response always names which was used (`"reference": "training" | "history"`)
and how many samples it covers. Saying "shift against the training domain" when
the reference is really your own last ten frames would be a lie, so the platform
does not.

With neither available: `status: NO_REFERENCE`, no band, and an explanation.

## With the trained classifier

`ai/training/evaluate_classifier.py` writes `image_stats` into the manifest from
4,000 training images, so with the shipped classifier the reference is the
training domain. This is what flags an image from another kind of instrument:
of the 5 generated colour frames used in the checks, 5 came out HIGH.

One thing to know when reading it. The training images are single-organism
images, and in those some of the seven statistics follow the organism rather
than the instrument: a long filament is a large image, and a big dark cell makes
a dark, high-contrast image. Ordinary images of the dataset are therefore
sometimes flagged. Measured on the 7,228 test images: 663 came out
MEDIUM and 8 HIGH. The table in `ai/models/MODEL_CARD.md` also shows the
classification accuracy inside each band. Read MEDIUM as "unusual for this
collection"; it is HIGH that suggests another imaging domain.

## Recommendation

Generated from the largest deviation, in plain language:

> Brightness is markedly lower than the history reference (z = −2.4). Treat
> labels and counts with caution and, if possible, match illumination,
> magnification and exposure to earlier samples before comparing them.

## Limits

Image statistics are a proxy for acquisition conditions, not for biological
distribution shift. A genuinely different plankton community photographed on the
same microscope will show LOW shift — correctly, because the *imaging domain*
has not changed. Use this indicator to decide whether two samples are
*comparable*, not whether the water changed.
