"""API-level tests: health, upload, invalid images, database, samples, counting,
unknown detection, similarity matching, analytics, report generation."""
from __future__ import annotations

import io

import numpy as np
import pytest

from tests.conftest import encode, upload, wait_completed


def test_health(client):
    r = client.get("/api/system/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"


def test_status_reports_demo_mode(client):
    body = client.get("/api/system/status").json()
    assert body["model"]["mode"] == "DEMO"
    assert "no trained marine model registered" in body["model"]["banner"].lower()
    assert body["model"]["metrics"] is None  # never a fabricated accuracy figure
    assert body["model"]["metrics"] is None  # never fabricated
    assert body["database"]["ok"] is True


def test_database_connection_and_seed(client):
    body = client.get("/api/system/status").json()
    names = {c["name"] for c in body["classes"]}
    assert {"Diatom", "Copepod", "Dinoflagellate", "Cyanobacteria", "Unknown"} <= names


def test_landing_and_app_pages(client):
    assert client.get("/").status_code == 200
    assert client.get("/app").status_code == 200
    assert "OCEANINSIGHT" in client.get("/").text.upper()


def test_invalid_file_type_rejected(client):
    files = {"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")}
    r = client.post("/api/analysis/upload", files=files)
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_type"


def test_corrupted_image_rejected(client):
    files = {"file": ("broken.png", io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"garbage" * 50), "image/png")}
    r = client.post("/api/analysis/upload", files=files)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "corrupted_image"


def test_empty_file_rejected(client):
    files = {"file": ("empty.png", io.BytesIO(b""), "image/png")}
    r = client.post("/api/analysis/upload", files=files)
    assert r.status_code == 400


def test_tiny_image_rejected(client):
    tiny = encode(np.full((10, 10, 3), 200, np.uint8))
    files = {"file": ("tiny.png", io.BytesIO(tiny), "image/png")}
    r = client.post("/api/analysis/upload", files=files)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "bad_dimensions"


def test_upload_creates_sample_and_processes(client, synthetic_png):
    r = upload(client, synthetic_png, location="Test Station A", sample_type="Surface water",
               temperature_c=24.5, ph=7.9, salinity_ppt=34)
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["sample_id"].startswith("OI-")
    result = wait_completed(client, body["sample_id"])
    assert result["status"] == "completed"
    assert result["model_mode"] == "DEMO"
    assert result["images"]["original_url"] and result["images"]["analyzed_url"]
    # stored files are served
    assert client.get(result["images"]["analyzed_url"]).status_code == 200
    stages = {s["stage"]: s for s in result["stages"]}
    for name in ("validation", "preprocessing", "detection", "classification", "unknown_analysis",
                 "historical_matching", "storage"):
        assert stages[name]["status"] == "done", stages
    assert result["environmental"]["temperature_c"] == 24.5


def test_organism_counting(client, synthetic_png):
    r = upload(client, synthetic_png, location="Test Station A")
    result = wait_completed(client, r.json()["sample_id"])
    counts = result["counts"]
    assert counts["total"] >= 5, "synthetic frame should yield several detections"
    assert counts["total"] == counts["identified"] + counts["unknown"]
    table = result["organism_table"]
    assert sum(row["count"] for row in table) == counts["total"]
    assert abs(sum(row["percentage"] for row in table) - 100.0) < 1.0
    for d in result["detections"]:
        assert d["x2"] > d["x1"] and d["y2"] > d["y1"]
        assert 0.0 <= d["confidence"] <= 1.0
        assert d["classification_source"] == "demo_heuristic"


def test_unknown_detection_with_high_threshold(client, synthetic_png_2):
    r = upload(client, synthetic_png_2, location="Test Station B", threshold=0.99)
    result = wait_completed(client, r.json()["sample_id"])
    assert result["counts"]["total"] > 0
    assert result["counts"]["unknown"] == result["counts"]["total"]  # nothing passes a 99% threshold
    assert all(d["label"] == "Unknown" and d["is_unknown"] for d in result["detections"])
    assert len(result["unknown_observations"]) == result["counts"]["unknown"]
    obs = result["unknown_observations"][0]
    assert obs["feature_version"] == "hc-v1" and obs["embedding_dim"] > 100
    assert obs["crop_url"] and client.get(obs["crop_url"]).status_code == 200


def _reimaged(png_bytes: bytes, shift: int = 9, sigma: float = 2.0) -> bytes:
    """The same field imaged again: shifted a few pixels with fresh sensor noise.
    Different bytes (so not a duplicate file), same objects."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    img = np.roll(img, (shift, shift), axis=(0, 1))
    noisy = img.astype(np.float32) + np.random.default_rng(5).normal(0, sigma, img.shape)
    return cv2.imencode(".png", np.clip(noisy, 0, 255).astype(np.uint8))[1].tobytes()


def test_similarity_matching_finds_previous_observation(client, synthetic_png_2):
    # CHANGED (audit, Dec 2026): this test used to upload the SAME file twice and
    # expect a near-perfect match. That is a duplicate, not a recurrence, and the
    # platform now excludes it (see test_duplicate_image_is_not_a_recurrence).
    # A genuine re-observation is the same field imaged again: different bytes.
    r = upload(client, _reimaged(synthetic_png_2), location="Test Station B", threshold=0.99)
    result = wait_completed(client, r.json()["sample_id"])
    assert result["duplicate_of"] is None
    unknowns = result["unknown_observations"]
    assert unknowns
    best = max(u["best_similarity"] or 0 for u in unknowns)
    assert best > 0.95, best
    matched = [u for u in unknowns if u["match_count"] >= 1]
    assert matched, "expected high-similarity matches with the earlier upload"
    u = matched[0]
    assert u["recurrence_status"] in ("POSSIBLE RECURRENCE", "RECURRING UNKNOWN")
    assert u["matches"][0]["above_threshold"] is True
    assert "similarity" in u["matches"][0]["wording"].lower()
    assert "identity" in u["note"].lower()  # careful wording present
    # detail endpoint for a single observation
    r2 = client.get(f"/api/unknowns/{u['id']}")
    assert r2.status_code == 200 and r2.json()["matches"]


def test_sample_listing_and_filters(client):
    body = client.get("/api/samples", params={"page_size": 5}).json()
    assert body["total"] >= 3 and len(body["items"]) <= 5
    unk = client.get("/api/samples", params={"known": "unknown"}).json()
    assert all(i["unknown"] > 0 for i in unk["items"])
    loc = client.get("/api/samples", params={"location": "Test Station B"}).json()
    assert all(i["location"] == "Test Station B" for i in loc["items"]) and loc["total"] >= 2
    org = client.get("/api/samples", params={"organism": "Unknown"}).json()
    assert org["total"] >= 2
    assert client.get("/api/samples/OI-00000000-XXXX").status_code == 404
    assert client.get("/api/locations").json()["items"]


def test_sample_detail_and_comparison(client):
    sid = client.get("/api/samples", params={"location": "Test Station B", "sort": "newest"}).json()["items"][0]["sample_id"]
    d = client.get(f"/api/samples/{sid}").json()
    assert d["comparison"] and d["comparison"]["previous_sample_id"] != sid
    assert d["assessment"]["status"] in ("insufficient_data", "no_validated_rules", "no_rule_matched", "rule_matched")


def test_analytics_endpoints_use_database(client):
    ov = client.get("/api/analytics/overview").json()
    assert ov["samples"] >= 3 and ov["detections"] > 0
    dist = client.get("/api/analytics/distribution").json()
    assert sum(dist["values"]) == ov["detections"]
    ts = client.get("/api/analytics/timeseries").json()
    assert len(ts["labels"]) == ov["completed_samples"]
    conf = client.get("/api/analytics/confidence").json()
    assert sum(conf["values"]) == ov["detections"]
    rec = client.get("/api/analytics/recurring-unknowns").json()
    assert sum(rec["with_history_match"]) >= 1
    ids = ts["sample_ids"]
    cmp_ = client.get("/api/analytics/compare", params={"a": ids[0], "b": ids[-1]}).json()
    assert cmp_["a"]["sample_id"] == ids[0]
    alerts = client.get("/api/analytics/alerts").json()["items"]
    assert any(a["code"] == "demo_mode" for a in alerts)
    assert any(a["code"] == "unknown_detected" for a in alerts)


def test_gallery(client):
    items = client.get("/api/gallery", params={"limit": 10}).json()["items"]
    assert items and all(i["crop_url"] for i in items)
    unk = client.get("/api/gallery", params={"unknown_only": "true"}).json()["items"]
    assert all(i["is_unknown"] for i in unk)


def test_report_generation(client):
    sid = client.get("/api/samples", params={"location": "Test Station B"}).json()["items"][0]["sample_id"]
    r = client.post(f"/api/reports/{sid}")
    assert r.status_code == 201, r.text
    rep = r.json()
    assert rep["report_id"].startswith("RPT-")
    pdf = client.get(rep["download_url"])
    assert pdf.status_code == 200 and pdf.content[:5] == b"%PDF-" and len(pdf.content) > 20_000
    listed = client.get("/api/reports").json()["items"]
    assert any(x["report_id"] == rep["report_id"] for x in listed)
    assert client.get("/api/reports/RPT-00000000-XXXX").status_code == 404


def test_settings_roundtrip(client):
    r = client.put("/api/system/settings", json={"confidence_threshold": 0.6, "similarity_top_k": 3})
    assert r.status_code == 200
    s = client.get("/api/system/settings").json()
    assert s["confidence_threshold"] == 0.6 and s["similarity_top_k"] == 3
    client.put("/api/system/settings", json={"confidence_threshold": 0.5, "similarity_top_k": 5})


def test_delete_sample(client, synthetic_png):
    r = upload(client, synthetic_png, location="Temp")
    sid = r.json()["sample_id"]
    wait_completed(client, sid)
    assert client.delete(f"/api/samples/{sid}").status_code == 200
    assert client.get(f"/api/samples/{sid}").status_code == 404


def test_hidden_attribute_is_authoritative_in_css(client):
    """Regression: several class selectors set `display`, which beats the UA rule
    `[hidden]{display:none}`. Without an explicit override, JS-hidden panels and
    empty-src images stay on screen (broken-image icons before any analysis)."""
    css = client.get("/static/css/base.css").text
    assert "[hidden] { display: none !important; }" in css


def test_no_empty_image_sources_are_assigned(client):
    """An empty src renders as a broken image; the app must never assign one."""
    js = client.get("/static/js/app.js").text
    assert 'src = detail.images.original_url || ""' not in js
    assert "const setSrc = (el, url) =>" in js
    assert 'if (!url) { el.removeAttribute("src"); el.hidden = true; return; }' in js


def test_dashboard_starts_on_the_upload_stage(client):
    """Only the upload stage is visible on load; processing and result are hidden."""
    html = client.get("/app").text
    assert 'id="stage-upload"' in html
    for fragment in ('id="stage-processing" hidden', 'id="stage-result" hidden',
                     'id="camera-panel" hidden', 'id="batch-line" hidden'):
        assert fragment in html, fragment


def test_navigation_is_six_destinations(client):
    """Information architecture: advanced views are reachable but not top-level."""
    html = client.get("/app").text
    nav = html.split('class="mainnav"')[1].split("</nav>")[0]
    for item in ("Analyze", "Results", "Discover", "Review", "Reports", "Settings"):
        assert f">{item}<" in nav or f'>{item}<span' in nav, item
    for removed in ("Live view", "Analytics", "Research lab", "Database", "Model lab"):
        assert f">{removed}<" not in nav, removed


def test_advanced_features_remain_available(client):
    """Hidden from the primary navigation, but still reachable behind disclosure."""
    html = client.get("/app").text
    for feature in ("Microscope", "Stored samples", "Verification history",
                    "knowledge boundary thresholds"):
        assert feature in html, feature
    js = client.get("/static/js/app.js").text
    for feature in ("Analytics across all samples", "Current model", "Knowledge boundary",
                    "Export verified observations", "Explore cluster"):
        assert feature in js, feature
