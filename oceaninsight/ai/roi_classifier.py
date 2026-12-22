"""Trained image classifier for single-organism images ("regions of interest").

A classification model answers one question: *which of the classes it was
trained on does this picture of one organism look most like?*  It is registered
through ``ai/models/manifest.json`` with ``"task":
"marine_microorganism_classification"`` (see ``ai/model_manager.py``).

Two things live here, and both are used by training AND by the running app, so
the two can never drift apart:

* ``standardise`` – the image preprocessing.  Greyscale, background brought to a
  fixed level, padded to a square (the organism is never stretched), resized.
* ``RoiClassifier`` – runs the exported ONNX network.  It needs nothing beyond
  the core requirements: OpenCV's own DNN module executes the network, and
  ``onnxruntime`` is used instead only when it is installed and asked for.

What a classifier cannot do is say "none of my classes".  Softmax always sums to
one over the trained classes, so an object from outside them is forced into one.
The confidence threshold and the knowledge-boundary checks (``ai/novelty.py``)
are what catch such cases, and neither is a guarantee.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from ai.classifier import UNKNOWN_LABEL, BaseClassifier, ClassificationResult

log = logging.getLogger("oceaninsight.ai.roi_classifier")

PREPROCESS_VERSION = "roi-v1"
MAX_REPORTED_CONFIDENCE = 0.999

#: Defaults. A registered model carries its own values in ``manifest.preprocessing``.
DEFAULT_PREPROCESSING = {
    "version": PREPROCESS_VERSION,
    "input_size": 160,
    "background_target": 186,      # grey level the background is brought to
    "invert_below": 110,           # background darker than this = bright objects on a dark field: invert
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    # Background, in pixels, that the training images carry left/right and above/below the
    # organism. An object cut out of a larger frame is given the same border before it is
    # classified, so it fills the picture the way a training image does. None = tight crop.
    "field_crop_margin": None,
}


# ----------------------------------------------------------------------------- preprocessing
def to_gray(img: np.ndarray) -> np.ndarray:
    """8-bit greyscale from a grey, BGR or BGRA array."""
    if img.ndim == 2:
        gray = img
    elif img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    elif img.shape[2] == 1:
        gray = img[:, :, 0]
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def border_median(gray: np.ndarray) -> int:
    """Median of the outermost pixel frame: the background level around one organism."""
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return int(np.median(gray))
    frame = np.concatenate([gray[0, :], gray[-1, :], gray[1:-1, 0], gray[1:-1, -1]])
    return int(np.median(frame))


def standardise(img: np.ndarray, size: int, background_target: int = 186, invert_below: int = 110) -> np.ndarray:
    """One organism image -> ``size`` x ``size`` uint8, ready for the network.

    1. greyscale;
    2. if the background is dark (bright organism on a dark field) the image is inverted,
       so the organism is always darker than its surroundings;
    3. every pixel is multiplied by ``background_target / background`` – lamp
       brightness and exposure differ between instruments and days, and the model
       should not read them as a property of the organism;
    4. padded to a square with the background level, organism centred, shape unchanged;
    5. resized (area averaging when shrinking, bilinear when enlarging).
    """
    gray = to_gray(img)
    bg = border_median(gray)
    if bg < invert_below:
        gray = 255 - gray
        bg = 255 - bg
    work = gray.astype(np.float32) * (float(background_target) / float(max(bg, 1)))
    work = np.clip(np.rint(work), 0, 255).astype(np.uint8)
    h, w = work.shape
    side = max(h, w)
    canvas = np.full((side, side), background_target, np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = work
    if side == size:
        return canvas
    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(canvas, (size, size), interpolation=interp)


def to_network_input(batch_u8: np.ndarray, mean, std) -> np.ndarray:
    """``[N, S, S]`` uint8 -> ``[N, 3, S, S]`` float32, the grey image repeated on three channels."""
    x = batch_u8.astype(np.float32) / 255.0
    m = np.asarray(mean, np.float32).reshape(1, 3, 1, 1)
    s = np.asarray(std, np.float32).reshape(1, 3, 1, 1)
    return (np.repeat(x[:, None, :, :], 3, axis=1) - m) / s


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / max(float(temperature), 1e-6)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


# ----------------------------------------------------------------------------- runtime
class _OpenCvBackend:
    name = "opencv-dnn"

    def __init__(self, path: str):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def run(self, x: np.ndarray) -> np.ndarray:
        out = []
        for i in range(x.shape[0]):          # one image per call: every OpenCV build handles that shape
            self.net.setInput(np.ascontiguousarray(x[i:i + 1]))
            out.append(np.asarray(self.net.forward(), np.float32).reshape(1, -1))
        return np.concatenate(out, axis=0)


class _OnnxRuntimeBackend:
    name = "onnxruntime"

    def __init__(self, path: str):
        import onnxruntime as ort  # optional dependency

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def run(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.session.run(None, {self.input_name: np.ascontiguousarray(x)})[0], np.float32)


def _open_backend(path: str, backend: str):
    backend = (backend or "auto").lower()
    if backend == "onnxruntime":
        return _OnnxRuntimeBackend(path)
    if backend in ("opencv", "auto"):
        try:
            return _OpenCvBackend(path)
        except Exception as exc:  # noqa: BLE001
            if backend == "opencv":
                raise
            log.warning("OpenCV could not load %s (%s); trying onnxruntime", Path(path).name, exc)
            return _OnnxRuntimeBackend(path)
    raise ValueError(f"Unknown classifier backend {backend!r} (use auto, opencv or onnxruntime)")


class RoiClassifier(BaseClassifier):
    """Labels one organism image with one of the trained classes and a confidence."""

    name = "roi-cnn"
    source = "cnn_classifier"

    def __init__(self, weights_path: str | Path, classes: list[str], preprocessing: dict | None = None,
                 temperature: float = 1.0, version: str = "unknown", backend: str = "auto",
                 min_confidence: float | None = None):
        if not classes:
            raise ValueError("A classifier needs a non-empty class list.")
        if UNKNOWN_LABEL in classes:
            raise ValueError("'Unknown' must not be a trained class: it is the decision made below the threshold.")
        self.classes = list(classes)
        self.version = version
        self.temperature = float(temperature or 1.0)
        # Below this confidence the model does not commit to a class, whatever threshold the user set
        # (``manifest.min_confidence``, fitted on validation images by the evaluation script).
        self.min_confidence = min(max(float(min_confidence or 0.0), 0.0), 0.99)
        self.pre = {**DEFAULT_PREPROCESSING, **(preprocessing or {})}
        if self.pre.get("version") != PREPROCESS_VERSION:
            raise ValueError(f"Model expects preprocessing {self.pre.get('version')!r}; this build provides {PREPROCESS_VERSION!r}.")
        self.size = int(self.pre["input_size"])
        margin = self.pre.get("field_crop_margin")
        self.field_margin = (int(margin["x"]), int(margin["y"])) if margin else None
        self._lock = threading.Lock()   # analyses run in a thread pool; one forward pass at a time
        self._backend = _open_backend(str(weights_path), backend)
        self.backend_name = self._backend.name
        probe = self._logits([np.full((self.size, self.size), int(self.pre["background_target"]), np.uint8)])
        if probe.shape[1] != len(self.classes):
            raise ValueError(f"Network has {probe.shape[1]} outputs but the manifest lists {len(self.classes)} classes.")

    # -- inference -----------------------------------------------------------
    def prepare(self, image: np.ndarray) -> np.ndarray:
        return standardise(image, self.size, int(self.pre["background_target"]), int(self.pre["invert_below"]))

    def _logits(self, prepared: list[np.ndarray]) -> np.ndarray:
        x = to_network_input(np.stack(prepared), self.pre["mean"], self.pre["std"])
        with self._lock:
            return self._backend.run(x)

    def predict_logits(self, images: list[np.ndarray], batch: int = 64) -> np.ndarray:
        """Raw network outputs, ``[N, len(classes)]`` (used by the evaluation script)."""
        out = []
        for i in range(0, len(images), batch):
            out.append(self._logits([self.prepare(im) for im in images[i:i + batch]]))
        return np.concatenate(out, axis=0) if out else np.zeros((0, len(self.classes)), np.float32)

    def predict_proba(self, images: list[np.ndarray], batch: int = 64) -> np.ndarray:
        """Class probabilities, ``[N, len(classes)]``, for BGR or grey images of one organism each."""
        return softmax(self.predict_logits(images, batch), self.temperature) if images else np.zeros((0, len(self.classes)), np.float32)

    def classify(self, crop_bgr, shape_features, label=None, confidence=None) -> ClassificationResult:
        if crop_bgr is None or crop_bgr.size == 0:
            return ClassificationResult(label=UNKNOWN_LABEL, confidence=0.0, source=self.source, scores={})
        p = self.predict_proba([crop_bgr])[0]
        top = int(np.argmax(p))
        # A probability is never reported as certainty: 99.9% is the most the app will say.
        return ClassificationResult(
            label=self.classes[top], confidence=min(round(float(p[top]), 4), MAX_REPORTED_CONFIDENCE), source=self.source,
            scores={c: min(round(float(v), 4), MAX_REPORTED_CONFIDENCE) for c, v in zip(self.classes, p)},
        )
