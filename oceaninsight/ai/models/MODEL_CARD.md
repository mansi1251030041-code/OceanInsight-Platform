# Model card: phyto11-resnet18 v1.0.0

Written by `ai/training/evaluate_classifier.py` from `manifest.json`. Nothing here is typed by hand, so the
figures below are the figures the app shows.

## What it is

- An image classifier for **single-organism phytoplankton images**. It answers: which of its 11 classes does this image look most like?
- Network: resnet18, 11.2 million parameters, started from ImageNet weights (`resnet18_a1_0-d63eafa0.pth`) and fine-tuned.
- Input: greyscale, background brought to grey level 186, padded to a square, resized to 160 x 160 px.
- File: `phyto_classifier.onnx` (ONNX), SHA-256 `e40d2ab6b3c849e96eeba20fcb6172b0815eac24ea492f1f1f8a555ee3e773ca`. Run by OpenCV, which the app already installs.
- It does **not** locate organisms. In the app, a small image is classified whole; in a large frame the classical detector finds objects and each one is classified.

## Data

- Dataset: Phytoplankton single-organism images supplied by the project group (Claude_Upload_Part1 and Claude_Upload_Part2), 11 classes
- Source: Two folders uploaded by the project group on 11 December 2026. The class names and the kind of image (greyscale single-organism images from an imaging flow cytometer) match the public dataset SYKE-plankton_IFCB_2022 of the Finnish Environment Institute (Baltic Sea, Imaging FlowCytobot). The group has not yet confirmed that this is the source.
- Licence: Not confirmed. If the source is SYKE-plankton_IFCB_2022: its record lists Creative Commons Attribution (CC BY), which requires naming the authors.
- Citation: If the source is confirmed: Kraft, K. et al. (2022), Frontiers in Marine Science 9:867695, https://doi.org/10.3389/fmars.2022.867695; dataset https://doi.org/10.23728/b2share.abf913e5a6ad47e6baa273ae0ed6617a
- Images: 48,194 usable, split 33,738 training / 7,228 validation / 7,228 test (stratified per class, seed 42).
- Checks before training: 0 corrupted files, 0 duplicate copies, 0 near-duplicate pairs, 0 images filed under two classes.
- Split unit: single image (file names carry no sample, slide or date, so images of one water sample can be on both sides of the split).

## Results on the test split

Measured on 7,228 test images that were not used for training or for choosing the checkpoint (2026-12-11T21:11:07+00:00, runtime opencv-dnn).

| Measure | Value |
|---|---|
| Accuracy | 99.39% (44 of 7,228 wrong) |
| Balanced accuracy (mean recall per class) | 99.46% |
| Precision, macro average | 99.13% |
| Recall, macro average | 99.46% |
| F1, macro average | 99.29% |
| Precision / recall / F1, weighted by class size | 99.40% / 99.39% / 99.39% |
| Validation accuracy / macro-F1 (same exported network) | 99.32% / 99.24% |
| Accuracy on a clean sample of the training split, best epoch | 99.77% |

In the app, with the mode left on 'decide from the image size', 7,228 of the 7,228 test images are read whole as one organism, which is the reading these figures were measured with (0 would be searched for several objects, 0 would give no detection).

For comparison, on the same test images:

- always answering the largest class: 25.48%;
- a random forest that sees only the width and height of the image: 66.78%.

### Per class

| Class | Group | Training images | Test images | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Aphanizomenon_flosaquae | Cyanobacteria | 4,893 | 1,048 | 99.62% | 99.81% | 99.71% |
| Cryptophyceae-Teleaulax | Other | 4,782 | 1,024 | 99.90% | 99.61% | 99.76% |
| Dolichospermum-Anabaenopsis | Cyanobacteria | 8,596 | 1,842 | 99.51% | 98.64% | 99.07% |
| Dolichospermum-Anabaenopsis-coiled | Cyanobacteria | 1,752 | 376 | 94.37% | 98.14% | 96.22% |
| Eutreptiella_sp | Other | 1,207 | 258 | 98.46% | 99.22% | 98.84% |
| Heterocapsa_triquetra | Dinoflagellate | 2,294 | 491 | 99.80% | 99.80% | 99.80% |
| Oscillatoriales | Cyanobacteria | 2,854 | 612 | 100.00% | 99.84% | 99.92% |
| Peridiniella_catenata_single | Dinoflagellate | 629 | 135 | 99.26% | 99.26% | 99.26% |
| Skeletonema_marinoi | Diatom | 2,890 | 619 | 100.00% | 100.00% | 100.00% |
| Snowella-Woronichinia | Cyanobacteria | 2,066 | 442 | 100.00% | 99.77% | 99.89% |
| Thalassiosira_levanderi | Diatom | 1,775 | 381 | 99.48% | 100.00% | 99.74% |

### Most frequent confusions

| True class | Predicted as | Images | Share of the true class |
|---|---|---|---|
| Dolichospermum-Anabaenopsis | Dolichospermum-Anabaenopsis-coiled | 22 | 1.19% |
| Dolichospermum-Anabaenopsis-coiled | Dolichospermum-Anabaenopsis | 7 | 1.86% |
| Cryptophyceae-Teleaulax | Eutreptiella_sp | 4 | 0.39% |
| Dolichospermum-Anabaenopsis | Aphanizomenon_flosaquae | 3 | 0.16% |
| Aphanizomenon_flosaquae | Dolichospermum-Anabaenopsis | 2 | 0.19% |
| Eutreptiella_sp | Cryptophyceae-Teleaulax | 1 | 0.39% |
| Eutreptiella_sp | Thalassiosira_levanderi | 1 | 0.39% |
| Heterocapsa_triquetra | Thalassiosira_levanderi | 1 | 0.20% |

## Confidence

The raw network is not calibrated, so one number (temperature 0.5261) was fitted on the validation split. Expected calibration error on the test split: 0.0912 before, 0.0018 after.

What the app's confidence threshold does on the test images (a prediction below the threshold is shown as Unknown):

| Threshold | Kept | Accuracy of the kept | Wrong labels kept | Right labels turned Unknown |
|---|---|---|---|---|
| 0.00 | 100.00% | 99.39% | 44 | 0 |
| 0.50 | 100.00% | 99.39% | 44 | 0 |
| 0.60 | 99.85% | 99.45% | 40 | 7 |
| 0.70 | 99.64% | 99.53% | 34 | 16 |
| 0.80 | 99.46% | 99.58% | 30 | 25 |
| 0.90 | 99.11% | 99.67% | 24 | 44 |
| 0.95 | 98.71% | 99.72% | 20 | 69 |
| 0.99 | 97.54% | 99.89% | 8 | 142 |

**The model's own minimum confidence is 0.90.** Below it the app shows `Unknown` instead of a class, even if the threshold in Settings is lower (a higher threshold in Settings still applies). It is the calibrated confidence below which the least certain 1% of the validation images fall, rounded down to a whole percent. On the validation images this withheld 28 wrong labels and 44 right ones.

What that means on the test images, as the app shows them:

- given a class: 7,164 of 7,228 (99.11%); shown as `Unknown`: 64
- accuracy of the images given a class: 99.67% (24 wrong labels shown)
- withheld: 20 labels that would have been wrong and 44 that would have been right

The accuracy at the top of this page counts every test image by its best guess, including the ones the app shows as `Unknown`.

## Larger frames with several organisms (field mode)

The figures above are for one organism per image. In a larger frame the classical detector has to find the organisms first, and that step is the weak one: it misses thin filaments and cuts chains into pieces.

Check: 10 composites, each with one test-split organism of every class pasted on a plain background; not real microscope fields.

- organisms placed: 110
- located at all: 104
- returned as exactly one box with the right class (minimum confidence 0.90): 85
- some box with the right class: 98
- boxes drawn in total: 143

Each object is cut out with the background border the training images have (22 px left and right, 10 px above and below), which assumes the same pixel scale as the training images.

## Things that are not one of the classes

Check: objects found in 5 generated drawings (data/synthetic.py); none of them is plankton, so every class label is wrong.

- objects: 63
- still given a class by the app (minimum confidence 0.90): 32
- with a confidence of at least 0.5: 55; of at least 0.9: 32
- frames the domain-shift indicator marked HIGH: 5 of 5

A classifier of this kind always answers with one of its classes. The confidence threshold removes some of these, not all. The domain-shift indicator is the other warning the app gives for such an image.

## Stress test: the same images, altered

880 validation images (80 per class (fewer if the class has fewer)), each altered by code and classified again. This shows how much the answer depends on conditions that differ from one session to the next. It does not simulate another instrument.

| Change to the image | Accuracy | Answers that changed |
|---|---|---|
| unchanged | 99.54% | - |
| darker lamp (every pixel x 0.7) | 98.75% | 7 |
| brighter lamp (every pixel x 1.25) | 99.20% | 3 |
| out of focus (Gaussian blur, sigma 1.5 px) | 97.50% | 18 |
| sensor noise (sigma 8 grey levels) | 98.86% | 8 |
| saved as JPEG, quality 50 | 99.43% | 3 |
| turned by 90 degrees | 99.66% | 1 |
| half the resolution | 99.32% | 4 |
| organism at three-quarter size in the picture (background added all round) | 99.43% | 3 |
| organism at half size in the picture (background added all round) | 89.09% | 94 |

The last two rows are the ones to remember. The training images are cut closely round the organism, so how large it is in the picture tells the classifier how large it is in the water. An image with more background round the organism, or taken at another magnification, is read as a smaller organism.

## The domain-shift indicator on the dataset's own images

The app compares every upload with the training images (brightness, contrast, sharpness, noise, colour, image size) and reports LOW, MEDIUM or HIGH. In single-organism images some of these follow the organism, not the instrument: a long filament is a large image and a big dark cell is a dark image. So some ordinary images are flagged. On the test images:

| Band | Test images | Wrong labels | Accuracy |
|---|---|---|---|
| LOW | 6,557 | 43 | 99.34% |
| MEDIUM | 663 | 1 | 99.85% |
| HIGH | 8 | 0 | 100.00% |

- Most often flagged: Peridiniella_catenata_single (71.85% of its test images), Aphanizomenon_flosaquae (31.39% of its test images), Oscillatoriales (25.33% of its test images).
- What was furthest from the reference when an image was flagged: image size (267), contrast (202), brightness (177).
- Read MEDIUM as 'unusual for this collection', not as 'wrong'. HIGH on an image of another kind (colour, another microscope) is the case the indicator is for.

The image-quality grade the app gives the same test images (sharpness, contrast, illumination and noise; the frame size is not rated for an image read as one organism):

| Grade | Test images | Wrong labels | Accuracy |
|---|---|---|---|
| ACCEPTABLE | 7,096 | 44 | 99.38% |
| MARGINAL | 91 | 0 | 100.00% |
| POOR | 41 | 0 | 100.00% |

An image graded POOR is shown with the status 'Insufficient image quality' in the app, whatever label it carries.

## Training

- Script `ai/training/train_classifier.py`; 5 epochs, checkpoint of epoch 5 kept (chosen by validation macro-F1).
- Settings: {"img_size": 160, "batch": 64, "lr": 0.001, "weight_decay": 0.02, "label_smoothing": 0.1, "drop_rate": 0.2, "sampling": "sqrt", "augment": 1.0, "seed": 42}.
- Time: 83.6 minutes on 2 CPU threads (cpu), PyTorch 2.15.0+cu132.
- Export check: the ONNX file gave the same class as PyTorch on 400 of 400 validation images (largest output difference 6e-06).
- The same comparison in the runtime these figures were measured with (opencv-dnn, OpenCV 4.13.0): same class on 400 of 400.

## Speed

- 16.61 ms per image, one image at a time, preprocessing included (opencv-dnn, OpenCV 4.13.0, x86_64 CPU with 2 cores, no GPU).

## Limits

- Measured on images from the same collection as the training images. The file names carry no sample or date, so the split is by image, not by water sample; accuracy on a new sample is expected to be lower.
- The classifier knows only the classes listed. It cannot answer 'none of these': any other organism, debris or a bubble receives the most similar trained class, sometimes with high confidence.
- All training images are greyscale single-organism images from one kind of instrument. Images from another microscope are a different domain and the figures do not apply to them.
- The classifier also goes by how large the organism is in the picture. It expects an image framed like its training images (the organism fills the picture apart from a narrow border) at the same magnification. A looser crop or another magnification is read as a smaller organism and changes the answers.
- A label is a visual classification, not a taxonomic determination. Bloom or toxicity statements need laboratory verification.

## Files in this folder

- `phyto_classifier.onnx`: the network.
- `manifest.json`: everything above, machine-readable; the app reads its figures from here.
- `evaluation/`: confusion matrix, per-class table, training curves, calibration plot, the most confident mistakes, the test predictions and the dataset audit.
