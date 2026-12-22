"""Visual feature embeddings for the unknown-organism similarity search.

``HandcraftedEmbedder`` (default, no heavy dependencies) builds a fixed-length
L2-normalised descriptor from an organism crop:

* orientation normalisation (crop rotated so its principal axis is horizontal)
* HOG-style gradient orientation histograms (4x4 cells x 9 bins)
* HSV colour histograms (hue 12, saturation 6, value 6)
* local binary pattern (LBP) texture histogram (256 bins)
* scale-free shape descriptors + log Hu moments

Cosine similarity between two embeddings is a measure of VISUAL similarity.
It is never a proof of biological identity, and the UI wording reflects that.

``CnnEmbedder`` (optional, ``OI_EMBEDDING_BACKEND=resnet18``) uses ImageNet
ResNet-18 penultimate features via torchvision.  It is a generic visual
feature extractor, not a marine model, and is labelled as such.
"""
from __future__ import annotations

import logging
import math

import cv2
import numpy as np

log = logging.getLogger("oceaninsight.ai.features")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


class BaseEmbedder:
    name = "base"
    version = "0"
    dim = 0

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class HandcraftedEmbedder(BaseEmbedder):
    name = "handcrafted"
    version = "hc-v1"
    SIZE = 64
    CELLS = 4
    BINS = 9

    def __init__(self):
        self.dim = self.CELLS * self.CELLS * self.BINS + 24 + 256 + 11

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _foreground_mask(gray: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, m = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # object should be the minority region; invert if the mask covers > half the crop
        if m.mean() > 127:
            m = 255 - m
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    @staticmethod
    def _normalise_orientation(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mom = cv2.moments(mask, binaryImage=True)
        if mom["m00"] < 1e-3:
            return img, mask
        angle = 0.5 * math.degrees(math.atan2(2 * mom["mu11"], mom["mu20"] - mom["mu02"]))
        h, w = mask.shape
        rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        diag = int(math.ceil(math.hypot(w, h)))
        rot[0, 2] += (diag - w) / 2.0
        rot[1, 2] += (diag - h) / 2.0
        img_r = cv2.warpAffine(img, rot, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask_r = cv2.warpAffine(mask, rot, (diag, diag), flags=cv2.INTER_NEAREST, borderValue=0)
        return img_r, mask_r

    def _square(self, img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ys, xs = np.where(mask > 0)
        if len(xs) > 10:
            x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            img, mask = img[y1:y2, x1:x2], mask[y1:y2, x1:x2]
        h, w = mask.shape[:2]
        s = max(h, w, 1)
        pad_img = np.full((s, s, 3), int(np.median(img)), np.uint8)
        pad_mask = np.zeros((s, s), np.uint8)
        oy, ox = (s - h) // 2, (s - w) // 2
        pad_img[oy:oy + h, ox:ox + w] = img
        pad_mask[oy:oy + h, ox:ox + w] = mask
        return (cv2.resize(pad_img, (self.SIZE, self.SIZE), interpolation=cv2.INTER_AREA),
                cv2.resize(pad_mask, (self.SIZE, self.SIZE), interpolation=cv2.INTER_NEAREST))

    def _hog(self, gray: np.ndarray) -> np.ndarray:
        g = gray.astype(np.float32) / 255.0
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
        cell = self.SIZE // self.CELLS
        feats = []
        for cy in range(self.CELLS):
            for cx in range(self.CELLS):
                sl = (slice(cy * cell, (cy + 1) * cell), slice(cx * cell, (cx + 1) * cell))
                hist, _ = np.histogram(ang[sl], bins=self.BINS, range=(0, 180), weights=mag[sl])
                feats.append(hist)
        v = np.concatenate(feats).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    @staticmethod
    def _colour(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = mask if (mask > 0).sum() > 8 else None
        parts = []
        for ch, bins, rng in ((0, 12, (0, 180)), (1, 6, (0, 256)), (2, 6, (0, 256))):
            h = cv2.calcHist([hsv], [ch], m, [bins], rng).flatten()
            parts.append(h / (h.sum() + 1e-8))
        return np.concatenate(parts).astype(np.float32)

    @staticmethod
    def _lbp(gray: np.ndarray) -> np.ndarray:
        g = gray.astype(np.int16)
        c = g[1:-1, 1:-1]
        code = np.zeros_like(c, dtype=np.uint8)
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
        for bit, (dy, dx) in enumerate(offsets):
            nb = g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx]
            code |= ((nb >= c).astype(np.uint8) << bit)
        hist = np.bincount(code.ravel(), minlength=256).astype(np.float32)
        return hist / (hist.sum() + 1e-8)

    @staticmethod
    def _shape(mask: np.ndarray) -> np.ndarray:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return np.zeros(11, np.float32)
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c); per = cv2.arcLength(c, True)
        hull_area = cv2.contourArea(cv2.convexHull(c))
        x, y, w, h = cv2.boundingRect(c)
        circ = 4 * math.pi * area / (per ** 2) if per > 0 else 0.0
        solidity = area / hull_area if hull_area > 0 else 0.0
        extent = area / (w * h) if w * h else 0.0
        aspect = max(w, h) / max(min(w, h), 1)
        hu = cv2.HuMoments(cv2.moments(c)).flatten()
        hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
        hu = np.clip(hu / 12.0, -1, 1)  # log-scale to ~[-1,1]
        return np.array([min(circ, 1.0), solidity, extent, min(aspect, 8.0) / 8.0, *hu], np.float32)

    # -- public -------------------------------------------------------------
    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        if crop_bgr is None or crop_bgr.size == 0:
            return np.zeros(self.dim, np.float32)
        if crop_bgr.ndim == 2:
            crop_bgr = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
        gray0 = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        mask0 = self._foreground_mask(gray0)
        img_r, mask_r = self._normalise_orientation(crop_bgr, mask0)
        img, mask = self._square(img_r, mask_r)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blocks = [
            (self._hog(gray), 1.0),
            (self._colour(img, mask), 0.6),
            (self._lbp(gray), 0.8),
            (self._shape(mask), 0.7),
        ]
        parts = []
        for vec, weight in blocks:
            n = np.linalg.norm(vec)
            parts.append((vec / n if n > 0 else vec) * weight)
        v = np.concatenate(parts).astype(np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


class CnnEmbedder(BaseEmbedder):
    """Optional ImageNet ResNet-18 features (generic, not marine-specific)."""

    name = "resnet18-imagenet"
    version = "cnn-r18-v1"
    dim = 512

    def __init__(self):
        import torch  # noqa: F401
        import torchvision
        from torchvision.models import ResNet18_Weights

        self.torch = torch
        model = torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Identity()
        model.eval()
        self.model = model
        self.preprocess = ResNet18_Weights.DEFAULT.transforms()

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        from PIL import Image

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.preprocess(Image.fromarray(rgb)).unsqueeze(0)
        with self.torch.no_grad():
            feat = self.model(tensor)[0].cpu().numpy().astype(np.float32)
        n = np.linalg.norm(feat)
        return feat / n if n > 0 else feat


def build_embedder(backend: str = "handcrafted") -> BaseEmbedder:
    if backend.lower() == "resnet18":
        try:
            return CnnEmbedder()
        except Exception as exc:  # noqa: BLE001
            log.warning("CNN embedder unavailable (%s); falling back to handcrafted features", exc)
    return HandcraftedEmbedder()
