OceanInsight - training run of the phytoplankton classifier
===========================================================

This archive is the record of the training run. The app does not need it:
the network the app uses is ai/models/phyto_classifier.onnx in the project ZIP.

training/best.pt            PyTorch checkpoint of the kept epoch (epoch 5 of 5).
                            Use it to continue training or to export again:
                            copy it into a run folder and run
                            ai/training/evaluate_classifier.py --run <that folder> ...
training/history.csv        loss and accuracy after every epoch (training sample and validation)
training/training_curves.png  the same as a picture
training/train_config.json  every setting, the starting weights and their SHA-256, the environment
training/training_log.txt   the console output of the run
evaluation/                 everything ai/training/evaluate_classifier.py wrote, except the exported
                            network (that is ai/models/phyto_classifier.onnx in the project ZIP):
                            evaluation.json, confusion matrix, per-class figures, calibration plot,
                            the most confident mistakes, one row per test image (test_predictions.csv),
                            and the console output (evaluation_log.txt)
evaluation/first_run/       the evaluation script was run twice on this network. The model's minimum
                            confidence (fitted on the validation split) was added to the script after
                            the first run. The best-guess figures are identical in both runs; this
                            folder keeps the first run's evaluation.json and console output as proof.
dataset_split/              dataset_manifest.csv: one row per image with its class, checksum and split
                            (train / val / test); dataset_audit.json: what the check of the data found
architecture_comparison/    the short comparison runs made before the full training (3 epochs on
                            500 images per class): ResNet-18 from ImageNet weights, MobileNetV3-Large
                            from ImageNet weights, ResNet-18 from random weights, and a baseline on
                            hand-made features. pilot_summary.json also records that the pilot
                            ResNet-18 checkpoint was scored on the test split once while the
                            evaluation script was being tried out; that figure was not used for any choice.

Paths inside dataset_split/ are relative to the two dataset folders. To use the split on
another computer pass the folders with --parts (docs/TRAINING.md in the project).
