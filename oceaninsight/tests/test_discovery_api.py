"""API tests for the discovery, verification, batch and what-changed endpoints."""
from __future__ import annotations

import io
import time

import cv2
import pytest

from ai import novelty

from data.synthetic import make_frame
from tests.conftest import encode


def _upload(client, seed, **fields):
    img = make_frame(width=900, height=700, seed=seed, n_objects=14)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    r = client.post("/api/analysis/upload",
                    files={"file": (f"f{seed}.png", io.BytesIO(buf.tobytes()), "image/png")},
                    data={k: str(v) for k, v in fields.items()})
    assert r.status_code == 202, r.text
    sid = r.json()["sample_id"]
    for _ in range(100):
        p = client.get(f"/api/analysis/{sid}/progress").json()
        if p["status"] in ("completed", "failed"):
            return sid, p
        time.sleep(0.05)
    pytest.fail("analysis did not finish")


@pytest.fixture(scope="module")
def seeded(client):
    """A handful of samples so similarity and clustering have material to work with."""
    ids = []
    for seed in (11, 23, 37, 11):
        sid, p = _upload(client, seed, location="Station Q", threshold=0.5, temperature_c=26.5)
        assert p["status"] == "completed"
        ids.append(sid)
    sid, _ = _upload(client, 23, location="Station Q", threshold=0.99)  # force unknowns
    ids.append(sid)
    return ids


# ------------------------------------------------------------------ quality
def test_sample_carries_measured_quality_and_domain(client, seeded):
    d = client.get(f"/api/samples/{seeded[0]}").json()
    q = d["image_quality"]
    assert q and q["grade"] in ("ACCEPTABLE", "MARGINAL", "POOR")
    assert set(q["scores"]) == {"sharpness", "contrast", "illumination", "noise", "resolution"}
    assert q["raw"]["width"] == 900 and q["raw"]["height"] == 700
    assert "method" in q
    ds = d["domain_shift"]
    assert ds is not None and ds["status"] in ("OK", "NO_REFERENCE")


def test_domain_reference_grows_with_history(client, seeded):
    d = client.get(f"/api/samples/{seeded[-1]}").json()
    ds = d["domain_shift"]
    assert ds["status"] == "OK"
    assert ds["reference"] == "history"  # no training stats registered, so history is used and said so
    assert ds["band"] in ("LOW", "MEDIUM", "HIGH")


# -------------------------------------------------------- knowledge boundary
def test_every_detection_gets_a_boundary_status(client, seeded):
    d = client.get(f"/api/samples/{seeded[-1]}").json()
    assert d["detections"]
    for det in d["detections"]:
        assert det["boundary_status"] in novelty.STATUS_LABELS
        k = det["knowledge"]
        assert k and k["decision"] in ("CLASSIFY", "CLASSIFY_LOW_CONFIDENCE", "ABSTAIN")
        assert k["checks"] and all("passed" in c and "detail" in c for c in k["checks"])
        assert k["reason"]
    assert sum(d["boundary"].values()) == d["counts"]["total"]


def test_boundary_summary_matches_detection_rows(client, seeded):
    d = client.get(f"/api/samples/{seeded[0]}").json()
    tally: dict[str, int] = {}
    for det in d["detections"]:
        tally[det["boundary_status"]] = tally.get(det["boundary_status"], 0) + 1
    assert tally == d["boundary"]


def test_no_fabricated_similarity_without_reference(client):
    """The very first sample in an empty store cannot have known-similarity."""
    r = client.get("/api/samples?status=completed&sort=oldest&page_size=1").json()
    first = client.get(f"/api/samples/{r['items'][0]['sample_id']}").json()
    for det in first["detections"]:
        sig = det["knowledge"]["signals"]
        if sig["reference_count"] == 0:
            assert sig["reference_similarity"] is None
            assert det["knowledge"]["novelty"] is None


# ---------------------------------------------------------------- discovery
def test_discovery_map_is_built_from_stored_embeddings(client, seeded):
    m = client.get("/api/discovery/map").json()
    assert m["available"] is True
    assert m["n"] > 0 and len(m["points"]) == m["n"]
    assert "PCA" in m["method"]["projection"] and "DBSCAN" in m["method"]["clustering"]
    for p in m["points"]:
        assert 0.0 <= p["x"] <= 1.0 and 0.0 <= p["y"] <= 1.0
        assert p["sample_id"] and p["crop_url"] is not None
        assert p["status"] in novelty.STATUS_LABELS
    assert len(m["explained_variance"]) == 2


def test_discovery_clusters_do_not_claim_species(client, seeded):
    c = client.get("/api/discovery/clusters").json()
    for cl in c["clusters"]:
        assert cl["kind"] in ("novelty", "known")
        assert "species" not in cl["wording"].lower() or "not a species" in cl["wording"].lower()
        assert cl["size"] >= 1 and cl["first_observed"] <= cl["last_observed"]


def test_observation_detail_has_trace_and_neighbours(client, seeded):
    m = client.get("/api/discovery/map").json()
    det_id = m["points"][0]["id"]
    o = client.get(f"/api/discovery/observation/{det_id}").json()
    assert o["sample"]["sample_id"]
    t = o["trace"]
    for key in ("analysis_run", "model_version", "embedding_model", "source_sha256", "confidence_threshold"):
        assert key in t
    assert isinstance(o["neighbours"], list)
    for n in o["neighbours"]:
        assert 0.0 <= n["similarity"] <= 1.0


def test_observation_404(client):
    assert client.get("/api/discovery/observation/99999999").status_code == 404


# ------------------------------------------------------------------ reviews
def test_review_queue_prioritises_uncertain_observations(client, seeded):
    q = client.get("/api/reviews/queue?limit=10").json()
    assert q["total"] > 0 and q["items"]
    for it in q["items"]:
        assert it["verification_state"] not in ("HUMAN_VERIFIED", "EXPERT_VERIFIED", "REJECTED", "REFERENCE_ELIGIBLE")


def test_confirm_review_is_audited_and_changes_the_display_label(client, seeded):
    det = client.get("/api/reviews/queue?limit=1").json()["items"][0]
    r = client.post("/api/reviews", json={"detection_id": det["id"], "action": "confirm",
                                          "label": "Diatom", "reviewer": "Dr Test", "note": "clear pennate frustule"})
    assert r.status_code == 201
    body = r.json()
    assert body["review"]["previous_label"] == det["label"]
    assert body["review"]["previous_confidence"] == det["confidence"]
    assert body["review"]["reviewer"] == "Dr Test"
    assert body["detection"]["verification_state"] == "HUMAN_VERIFIED"
    assert body["detection"]["verified"] is True
    assert body["review"]["resulting_state"] == "HUMAN_VERIFIED"
    assert body["detection"]["verified_label"] == "Diatom"
    assert body["detection"]["display_label"] == "Diatom"
    assert body["detection"]["label"] == det["label"]  # the AI prediction is never overwritten


def test_review_state_machine(client, seeded):
    items = client.get("/api/reviews/queue?limit=8").json()["items"]

    # reject -> REJECTED, and it leaves both pools
    r = client.post("/api/reviews", json={"detection_id": items[0]["id"], "action": "reject", "reviewer": "Dr Test"})
    assert r.status_code == 201 and r.json()["detection"]["verification_state"] == "REJECTED"
    assert r.json()["detection"]["verified"] is False

    # uncertain / escalate keep it OUT of the reference library
    for act, det in (("uncertain", items[1]), ("escalate", items[2])):
        r = client.post("/api/reviews", json={"detection_id": det["id"], "action": act, "reviewer": "Dr Test"})
        assert r.status_code == 201
        assert r.json()["detection"]["verification_state"] == "REVIEW_PENDING"
        assert r.json()["detection"]["verified"] is False

    # expert confirmation reaches EXPERT_VERIFIED
    r = client.post("/api/reviews", json={"detection_id": items[3]["id"], "action": "confirm",
                                          "label": "Copepod", "reviewer": "Prof Expert", "reviewer_role": "expert"})
    assert r.json()["detection"]["verification_state"] == "EXPERT_VERIFIED"
    assert r.json()["detection"]["verified_by"] == "Prof Expert"

    # relabel changes the verified label without touching the AI prediction
    r = client.post("/api/reviews", json={"detection_id": items[4]["id"], "action": "relabel",
                                          "label": "Diatom", "reviewer": "Dr Test"})
    assert r.json()["detection"]["verified_label"] == "Diatom"
    assert r.json()["detection"]["label"] == items[4]["label"]

    # skip leaves the state untouched
    before = items[5]["verification_state"]
    r = client.post("/api/reviews", json={"detection_id": items[5]["id"], "action": "skip", "reviewer": "Dr Test"})
    assert r.json()["detection"]["verification_state"] == before


def test_review_validation(client, seeded):
    items = client.get("/api/reviews/queue?limit=5").json()["items"]
    bad = client.post("/api/reviews", json={"detection_id": items[0]["id"], "action": "confirm",
                                            "label": "Nessie", "reviewer": "Dr Test"})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_label"
    assert client.post("/api/reviews", json={"detection_id": 99999999, "action": "skip",
                                             "reviewer": "Dr Test"}).status_code == 404
    assert client.post("/api/reviews", json={"detection_id": items[1]["id"], "action": "confirm",
                                             "reviewer": ""}).status_code == 422
    assert client.post("/api/reviews", json={"detection_id": items[1]["id"], "action": "nonsense",
                                             "reviewer": "Dr Test"}).status_code == 422
    # an expert review cannot be escalated further
    r = client.post("/api/reviews", json={"detection_id": items[2]["id"], "action": "escalate",
                                          "reviewer": "Prof Expert", "reviewer_role": "expert"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "already_expert"


def test_reference_library_only_grows_from_verified_reviews(client, seeded):
    """The regression test for the contamination bug, end to end."""
    det = client.get("/api/reviews/queue?limit=1").json()["items"][0]
    before = client.post("/api/reviews", json={"detection_id": det["id"], "action": "uncertain",
                                               "reviewer": "Dr Test"}).json()
    size_after_uncertain = before["reference_library_size"]

    det2 = client.get("/api/reviews/queue?limit=1").json()["items"][0]
    after = client.post("/api/reviews", json={"detection_id": det2["id"], "action": "confirm",
                                              "label": "Diatom", "reviewer": "Dr Test"}).json()
    assert after["reference_library_size"] == size_after_uncertain + 1


def test_verified_dataset_export(client, seeded):
    j = client.get("/api/reviews/export?fmt=json")
    assert j.status_code == 200
    import json as _json
    payload = _json.loads(j.content)
    assert payload["count"] >= 1
    rec = payload["records"][0]
    for key in ("detection_id", "sample_id", "verified_label", "verification_state", "reference_eligible",
                "ai_label", "ai_confidence", "reviewer", "model_version"):
        assert key in rec
    c = client.get("/api/reviews/export?fmt=csv")
    assert c.status_code == 200 and b"detection_id" in c.content


def test_verified_labels_become_reference_material(client, seeded):
    """A confirmed detection is treated as known material by the next analysis."""
    before = client.get("/api/discovery/map").json()
    confirmed = [p for p in before["points"] if p["verification_state"] == "HUMAN_VERIFIED"]
    assert confirmed, "at least one confirmed observation expected"
    assert all(not p["is_unknown"] for p in confirmed)


def test_review_history_lists_decisions(client, seeded):
    h = client.get("/api/reviews").json()
    assert h["items"] and h["counts"]
    assert {"confirm", "unknown", "skip"} & set(h["counts"])


# ----------------------------------------------------------------- batch
def test_batch_upload_aggregates(client):
    batch = "TESTBATCH1"
    for seed in (5, 6):
        _upload(client, seed, location="Batch bay", threshold=0.5, batch_id=batch)
    b = client.get(f"/api/analysis/batch/{batch}").json()
    assert b["images"] == 2 and b["processed"] == 2 and b["failed"] == 0
    assert b["total_organisms"] == sum(s["total"] for s in b["samples"])
    assert b["done"] is True
    assert sum(b["boundary"].values()) == b["total_organisms"]


def test_batch_id_is_validated(client):
    img = make_frame(width=400, height=300, seed=2, n_objects=3)
    ok, buf = cv2.imencode(".png", img)
    r = client.post("/api/analysis/upload", files={"file": ("x.png", io.BytesIO(buf.tobytes()), "image/png")},
                    data={"batch_id": "bad id!"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_batch_id"


def test_unknown_batch_404(client):
    assert client.get("/api/analysis/batch/NOPE").status_code == 404


# ------------------------------------------------------------ what changed
def test_what_changed_is_evidence_backed(client, seeded):
    w = client.get("/api/analytics/what-changed").json()
    assert w["available"] is True
    assert w["sample_id"] and w["previous_sample_id"]
    assert "not ecological conclusions" in w["note"]
    for item in w["items"]:
        assert item["kind"] in ("count_up", "count_down", "new_observation", "recurring_unknown",
                               "novelty_cluster", "domain_shift", "confidence_change", "quality_change")
        assert item["text"]
        ev = item["evidence"]
        assert ev["samples"] == [w["previous_sample_id"], w["sample_id"]]
        assert len(ev["when"]) == 2 and len(ev["model"]) == 2


def test_what_changed_for_a_specific_sample(client, seeded):
    w = client.get(f"/api/analytics/what-changed?sample_id={seeded[2]}").json()
    assert w["sample_id"] == seeded[2]


def test_what_changed_never_claims_ecosystem_health(client, seeded):
    w = client.get("/api/analytics/what-changed").json()
    text = " ".join(i["text"] for i in w["items"]).lower()
    for phrase in ("ecosystem health", "water is unsafe", "harmful", "new species"):
        assert phrase not in text


# --------------------------------------------------------------- settings
def test_boundary_thresholds_roundtrip(client):
    r = client.put("/api/system/settings", json={"known_similarity": 0.77, "density": 0.4, "min_reference": 9})
    assert r.status_code == 200
    body = r.json()
    assert body["known_similarity"] == 0.77 and body["density"] == 0.4 and body["min_reference"] == 9
    client.put("/api/system/settings", json={"known_similarity": 0.80, "density": 0.55, "min_reference": 5})


def test_model_status_exposes_engine_label(client):
    m = client.get("/api/system/model").json()
    assert m["engine_label"]
    assert m["metrics"] is None  # no trained model registered in the test environment
    assert m["has_training_image_stats"] is False


# ---------------------------------------------------------------- reports
def test_report_includes_new_sections(client, seeded):
    r = client.post(f"/api/reports/{seeded[-1]}")
    assert r.status_code == 201
    pdf = client.get(f"/api/reports/{r.json()['report_id']}/download")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    assert len(pdf.content) > 20000
