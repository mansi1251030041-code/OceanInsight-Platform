"""Process-wide singletons: model manager, pipeline, runtime settings."""
from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path

from ai.inference import InferencePipeline
from ai.model_manager import ModelManager
from backend.config import get_settings

_lock = threading.Lock()
STARTED_AT = dt.datetime.now(dt.timezone.utc)

_settings = get_settings()
model_manager = ModelManager(_settings.models_path, demo_classifier=_settings.demo_classifier,
                             embedding_backend=_settings.embedding_backend,
                             classifier_backend=_settings.classifier_backend,
                             single_max_short_side=_settings.single_max_short_side)
pipeline = InferencePipeline(model_manager, max_detections=_settings.max_detections,
                             inference_max_side=_settings.inference_max_side)

RUNTIME_KEYS = {
    "confidence_threshold": (float, 0.05, 0.99),
    "similarity_threshold": (float, 0.50, 0.999),
    "similarity_top_k": (int, 1, 25),
    "demo_classifier": (str, None, None),
    "default_location": (str, None, None),
    "default_sample_type": (str, None, None),
    "analyst_name": (str, None, None),
    # knowledge-boundary thresholds (ai/novelty.py)
    "known_similarity": (float, 0.5, 0.99),
    "uncertain_similarity": (float, 0.3, 0.98),
    "unknown_similarity": (float, 0.5, 0.99),
    "density": (float, 0.1, 0.95),
    "margin": (float, 0.0, 0.9),
    "min_reference": (int, 1, 500),
}


def _runtime_path() -> Path:
    return _settings.data_path / "settings.json"


def _defaults() -> dict:
    return {
        "confidence_threshold": _settings.default_confidence_threshold,
        "similarity_threshold": _settings.similarity_match_threshold,
        "similarity_top_k": _settings.similarity_top_k,
        "demo_classifier": _settings.demo_classifier,
        "default_location": "",
        "default_sample_type": "Surface water",
        "analyst_name": "",
        **{k: v for k, v in __import__("ai.novelty", fromlist=["DEFAULT_THRESHOLDS"]).DEFAULT_THRESHOLDS.items()},
    }


def get_runtime_settings() -> dict:
    data = _defaults()
    p = _runtime_path()
    if p.exists():
        try:
            stored = json.loads(p.read_text(encoding="utf-8"))
            data.update({k: v for k, v in stored.items() if k in RUNTIME_KEYS})
        except Exception:  # noqa: BLE001
            pass
    return data


def update_runtime_settings(patch: dict) -> dict:
    with _lock:
        current = get_runtime_settings()
        for k, v in patch.items():
            if k not in RUNTIME_KEYS or v is None:
                continue
            typ, lo, hi = RUNTIME_KEYS[k]
            try:
                v = typ(v)
            except (TypeError, ValueError):
                continue
            if lo is not None:
                v = max(lo, min(hi, v))
            if k == "demo_classifier" and v not in ("morphology", "unknown_only"):
                continue
            current[k] = v
        _runtime_path().parent.mkdir(parents=True, exist_ok=True)
        _runtime_path().write_text(json.dumps(current, indent=2), encoding="utf-8")
        if current["demo_classifier"] != model_manager.demo_classifier:
            model_manager.demo_classifier = current["demo_classifier"]
            model_manager.load()
        return current
