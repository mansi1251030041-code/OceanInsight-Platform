"""Test fixtures: isolated SQLite DB + temp storage, synthetic images, API client."""
from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="oceaninsight_test_"))
os.environ.update({
    # Default: a throw-away SQLite file. To run the same suite on MySQL / MariaDB,
    # point OI_TEST_DATABASE_URL at an EMPTY scratch database, e.g.
    #   mysql+pymysql://user:password@127.0.0.1:3306/oi_test?charset=utf8mb4
    "OI_DATABASE_URL": os.environ.get("OI_TEST_DATABASE_URL") or f"sqlite:///{(_TMP / 'test.db').as_posix()}",
    "OI_UPLOAD_DIR": str(_TMP / "uploads"),
    "OI_REPORT_DIR": str(_TMP / "reports"),
    "OI_DATA_DIR": str(ROOT / "data"),
    "OI_MODELS_DIR": str(_TMP / "models"),          # empty -> classical engine
    "OI_DEMO_CLASSIFIER": "morphology",
    "OI_LOG_LEVEL": "warning",
})

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402
from data.synthetic import make_frame  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:  # triggers lifespan (init_db, dirs, model load)
        yield c


def encode(img: np.ndarray, ext: str = ".png") -> bytes:
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="session")
def synthetic_png() -> bytes:
    return encode(make_frame(width=900, height=700, seed=11, n_objects=14))


@pytest.fixture(scope="session")
def synthetic_png_2() -> bytes:
    return encode(make_frame(width=900, height=700, seed=23, n_objects=12))


def upload(client, data: bytes, filename: str = "frame.png", **fields):
    files = {"file": (filename, io.BytesIO(data), "image/png")}
    r = client.post("/api/analysis/upload", files=files, data={k: str(v) for k, v in fields.items()})
    return r


def wait_completed(client, sample_id: str) -> dict:
    # TestClient runs BackgroundTasks synchronously after the response, so the sample is done already
    r = client.get(f"/api/analysis/{sample_id}/progress")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "completed", body
    return body["result"]
