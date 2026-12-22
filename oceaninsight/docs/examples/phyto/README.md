# Example images for the trained classifier

One image per class, to try the upload in the app: open Analyze and drop a file.
Each one is a single-organism image and is read whole.

| File | Original file in the dataset | Size (px) | Group |
|---|---|---|---|
| `Aphanizomenon_flosaquae.png` | `Aphanizomenon_flosaquae_1002.png` | 456 x 66 | Cyanobacteria |
| `Cryptophyceae-Teleaulax.png` | `Cryptophyceae_drop_1000.png` | 96 x 50 | Other |
| `Dolichospermum-Anabaenopsis.png` | `Dolichospermum_Anabaenopsis_10010.png` | 184 x 122 | Cyanobacteria |
| `Dolichospermum-Anabaenopsis-coiled.png` | `Dolichospermum_Anabaenopsis_round_curly_1001.png` | 168 x 122 | Cyanobacteria |
| `Eutreptiella_sp.png` | `Eutreptiella_sp_1007.png` | 96 x 50 | Other |
| `Heterocapsa_triquetra.png` | `Heterocapsa_triquetra_1007.png` | 104 x 50 | Dinoflagellate |
| `Oscillatoriales.png` | `Oscillatoriales_1014.png` | 320 x 42 | Cyanobacteria |
| `Peridiniella_catenata_single.png` | `Peridiniella_catenata_single_103.png` | 160 x 98 | Dinoflagellate |
| `Skeletonema_marinoi.png` | `Skeletonema_marinoi_1016.png` | 224 x 58 | Diatom |
| `Snowella-Woronichinia.png` | `Snowella_Woronichinia_sp._dense_1003.png` | 128 x 74 | Cyanobacteria |
| `Thalassiosira_levanderi.png` | `Thalassiosira_levanderi_1003.png` | 136 x 74 | Diatom |

## What these images are, and are not

- They come from the **test split** of the dataset the model was trained on, so the model did not see them during training.
- They were picked by a fixed rule: for each class, the first test image in file order that the model classified correctly with a confidence of at least 0.95, with a shorter side of at least 40 px and a longer side of at most 500 px.
- Because they were picked from the correct ones, **they say nothing about accuracy**. The measured figures are in `ai/models/MODEL_CARD.md`.

## Source and licence

- Dataset: Phytoplankton single-organism images supplied by the project group (Claude_Upload_Part1 and Claude_Upload_Part2), 11 classes
- Source: Two folders uploaded by the project group on 11 December 2026. The class names and the kind of image (greyscale single-organism images from an imaging flow cytometer) match the public dataset SYKE-plankton_IFCB_2022 of the Finnish Environment Institute (Baltic Sea, Imaging FlowCytobot). The group has not yet confirmed that this is the source.
- Licence: Not confirmed. If the source is SYKE-plankton_IFCB_2022: its record lists Creative Commons Attribution (CC BY), which requires naming the authors.
- Citation: If the source is confirmed: Kraft, K. et al. (2022), Frontiers in Marine Science 9:867695, https://doi.org/10.3389/fmars.2022.867695; dataset https://doi.org/10.23728/b2share.abf913e5a6ad47e6baa273ae0ed6617a
