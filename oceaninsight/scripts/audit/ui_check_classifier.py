"""Browser-driven check of the interface WITH the trained classifier (headless Chrome through Playwright).

It uploads the example images (one real test image per class) through the real
file input and checks what a person would see: the class, its confidence and its
group, the engine named in the header, the measured figures in Settings, the
review menu and the PDF report. Every step prints PASS or FAIL.

Needs:  pip install playwright   and Google Chrome installed.
Start the server on an EMPTY scratch database, with the model registered
(README, "Checking the interface"), then:

    python scripts/audit/ui_check_classifier.py http://127.0.0.1:8010 . ui_out_classifier

A fourth argument names another folder of example images; each file must be named
``<class>.png``.

The examples are eleven images. This script checks that the interface shows what
the model returned. It is not a measurement of accuracy: that is the test split
in ai/models/MODEL_CARD.md.
"""
import base64
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

BASE, PROJ, OUT = sys.argv[1].rstrip("/"), Path(sys.argv[2]), sys.argv[3]
EXAMPLES = Path(sys.argv[4]) if len(sys.argv) > 4 else PROJ / "docs" / "examples" / "phyto"
os.makedirs(OUT, exist_ok=True)

R = {"steps": [], "console_errors": [], "page_errors": [], "bad_responses": [], "other_hosts": []}
api = httpx.Client(base_url=BASE, timeout=60)
status = api.get("/api/system/status").json()
model = status["model"]
if model["mode"] != "ACTIVE" or model.get("task") != "marine_microorganism_classification":
    sys.exit(f"The server at {BASE} has no trained classifier registered ({model['reason']}).")
if status["counts"]["samples"] != 0:
    sys.exit("Start this script on an EMPTY scratch database: the server at " + BASE + " already holds samples.")
images = sorted(p for p in EXAMPLES.glob("*.png") if p.stem in model["classes"])
if not images:
    sys.exit(f"No example images named <class>.png in {EXAMPLES}.")
ORIGINAL = api.get("/api/system/settings").json()
KEEP = ("analyst_name", "default_location", "default_sample_type", "confidence_threshold")
api.put("/api/system/settings", json={"analyst_name": "UI Check", "default_location": "", "confidence_threshold": 0.5})


def step(name, ok, detail=""):
    R["steps"].append({"step": name, "ok": bool(ok), "detail": str(detail)[:240]})
    print(("PASS " if ok else "FAIL ") + name, "|", str(detail)[:150])
    return bool(ok)


def settle(pg, seconds=0.6):
    pg.wait_for_load_state("networkidle")
    time.sleep(seconds)


def open_view(pg, hash_):
    pg.goto(f"{BASE}/app{hash_}", wait_until="load")
    settle(pg, 0.9)


def upload(pg, path, frame_mode=None):
    open_view(pg, "#/analyze")
    if frame_mode:
        if not pg.locator("#stage-upload").is_visible():      # a result is still on screen: go back to the form
            pg.click("#res-new"); time.sleep(0.4)
        pg.select_option("#m-frame", frame_mode)
    pg.set_input_files("#file-input", str(path))
    pg.wait_for_selector("#stage-result:not([hidden]) .specimen-stage", timeout=60000)
    settle(pg, 1.0)
    return pg.locator("#res-title").inner_text().strip()


def pdf_text(pdf: bytes) -> str:
    out = []
    for raw in re.findall(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        raw = raw.strip()
        try:
            data = zlib.decompress(base64.a85decode(raw, adobe=True) if raw.endswith(b"~>") else raw)
        except Exception:
            continue
        if b"BT" not in data or b"Tj" not in data:
            continue
        for s in re.findall(rb"\((?:\\.|[^\\()])*\)", data):
            out.append(re.sub(rb"\\([()\\])", rb"\1", s[1:-1]).decode("latin-1"))
    return re.sub(r"\s+", " ", " ".join(out))


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True, args=["--no-sandbox"])
    ctx = browser.new_context(viewport={"width": 1440, "height": 950})
    pg = ctx.new_page()
    pg.on("console", lambda m: R["console_errors"].append(m.text[:240]) if m.type == "error" else None)
    pg.on("pageerror", lambda e: R["page_errors"].append(str(e)[:300]))
    pg.on("response", lambda r: R["bad_responses"].append(f"{r.status} {r.request.method} {r.url[len(BASE):][:110]}") if r.status >= 400 else None)
    pg.on("request", lambda r: R["other_hosts"].append(r.url[:120]) if r.url.startswith(("http://", "https://")) and not r.url.startswith(BASE) else None)

    # ------------------------------------------------------------------ the engine is named
    name = f"{model['model_name']} v{model['model_version']}"
    open_view(pg, "")
    chip = pg.locator("#chip-model-text").inner_text()
    step("header names the registered model", chip == name, chip)
    pg.click("#chip-model"); time.sleep(0.4)
    dialog = pg.locator("#modal-body").inner_text()
    step("engine dialog says a classifier is in use, how frames are read, and lists every class",
         "trained classifier" in dialog and "From the trained classifier" in dialog and "read as one organism" in dialog
         and all(c in dialog for c in model["classes"]), dialog.replace("\n", " ")[:150])
    floor = model.get("min_confidence")
    step("engine dialog states the model's minimum confidence, if it has one",
         (floor is None and "Minimum confidence" not in dialog) or (floor is not None and f"Minimum confidence" in dialog and f"{round(floor * 100)}%" in dialog),
         f"min_confidence = {floor}")
    pg.screenshot(path=f"{OUT}/classifier_01_engine_dialog.png")
    pg.keyboard.press("Escape"); time.sleep(0.3)
    step("the upload form offers the choice between one organism and several",
         pg.locator("#frame-mode-field").is_visible() and pg.locator("#m-frame option").count() == 3,
         pg.locator("#frame-mode-field").inner_text().replace("\n", " ")[:120])

    # ------------------------------------------------------------------ one image per class
    right, shown_ok, rows = 0, 0, []
    for n, path in enumerate(images):
        sid = upload(pg, path)
        d = api.get(f"/api/samples/{sid}").json()
        det = d["detections"][0] if d["detections"] else None
        body = pg.locator("#res-body").inner_text()
        label = det["label"] if det else "none"
        ok_shown = (det is not None and d["frame_mode"] == "single" and d["counts"]["total"] == 1
                    and int(pg.locator("#res-body .bignum .display").inner_text()) == 1
                    and label in body and "Labels come from the trained classifier" in body)
        shown_ok += ok_shown
        right += label == path.stem
        rows.append({"example": path.name, "label": label, "confidence": det["confidence"] if det else None,
                     "group": det["group"] if det else None, "sample": sid})
        if n in (0, len(images) // 2):
            pg.screenshot(path=f"{OUT}/classifier_02_result_{path.stem}.png", full_page=True)
    step("every example is analysed as one organism and the page shows the stored class",
         shown_ok == len(images), f"{shown_ok} of {len(images)}")
    step("every example image is given the class of its file name", right == len(images),
         f"{right} of {len(images)}: " + ", ".join(f"{r['example']}->{r['label']} {r['confidence']}" for r in rows if r["label"] + ".png" != r["example"]))
    last = api.get(f"/api/samples/{rows[-1]['sample']}").json()
    step("the result states the class, the confidence and the platform group",
         0.0 < last["detections"][0]["confidence"] <= 1.0 and last["detections"][0]["group"] in ("Diatom", "Dinoflagellate", "Cyanobacteria", "Other", "Copepod")
         and set(last["detections"][0]["class_scores"]) == set(model["classes"]),
         {k: last["detections"][0][k] for k in ("label", "confidence", "group")})
    step("the sample stores the threshold that was applied (the model's minimum when that is higher)",
         abs(last["confidence_threshold"] - max(0.5, floor or 0.0)) < 1e-9, last["confidence_threshold"])
    open_view(pg, f"#/results?sample={rows[-1]['sample']}")
    pg.locator("#view-results details.panel-disclose > summary").first.click(); time.sleep(0.3)
    step("sample details say how the image was read", "One organism (whole image classified)" in pg.locator("#view-results").inner_text())
    pg.screenshot(path=f"{OUT}/classifier_03_results.png", full_page=True)

    # ------------------------------------------------------------------ stating the mode
    sid_field = upload(pg, images[0], frame_mode="field")
    step("choosing 'several organisms' is stored with the sample", api.get(f"/api/samples/{sid_field}").json()["frame_mode"] == "field", sid_field)

    # ------------------------------------------------------------------ results table and discover
    open_view(pg, "#/discover")
    step("the discovery view draws the observations", pg.locator("#app-map").count() == 1 and "observations" in pg.locator("#view-discover").inner_text().lower(), "")
    pg.screenshot(path=f"{OUT}/classifier_04_discover.png", full_page=True)

    # ------------------------------------------------------------------ review
    queue = api.get("/api/reviews/queue?limit=60").json()
    if queue["items"]:
        open_view(pg, f"#/review?focus={queue['items'][0]['id']}")
        pg.wait_for_selector("#rv-label"); time.sleep(0.3)
        options = pg.locator("#rv-label option").all_inner_texts()
        step("the review menu offers the model's classes and the platform classes",
             all(c in options for c in model["classes"]) and "Copepod" in options and "Unknown" not in options, f"{len(options)} options")
        target = queue["items"][0]
        pg.select_option("#rv-label", target["label"] if target["label"] in model["classes"] else model["classes"][0])
        pg.fill("#rv-note", "ui check"); pg.locator("#rv-primary").click(); settle(pg, 1.0)
        rev = api.get("/api/reviews?limit=5").json()["items"]
        step("a review of a classifier label is stored", len(rev) == 1 and rev[0]["reviewer"] == "UI Check", rev[0]["action"] if rev else None)
        pg.screenshot(path=f"{OUT}/classifier_05_review.png", full_page=True)
    else:
        step("the review queue has entries to check", False, "empty queue")

    # ------------------------------------------------------------------ settings: the measured figures
    open_view(pg, "#/settings?tab=model")
    panel = pg.locator("#model-panel").inner_text()
    mt = model["metrics"]
    step("Settings shows the measured accuracy exactly as the manifest has it",
         f"{mt['accuracy'] * 100:.1f}%" in panel and f"{mt['macro_f1'] * 100:.1f}%" in panel and "held-out test images" in panel
         and "Not measured" not in panel, f"accuracy {mt['accuracy'] * 100:.1f}%")
    pg.locator("#model-panel details.disclose > summary").first.click(); time.sleep(0.3)
    step("the per-class table has one row per class", pg.locator("#model-panel table tbody tr").count() == len(model["classes"]),
         pg.locator("#model-panel table tbody tr").count())
    pg.locator("#model-panel details.disclose > summary").nth(1).click(); time.sleep(0.3)
    step("Settings says what the figures do not cover", "none of these" in pg.locator("#model-panel").inner_text(), "")
    sel = (model.get("metrics") or {}).get("min_confidence") or {}
    shown_note = pg.locator("#measured-shown").inner_text() if pg.locator("#measured-shown").count() else ""
    step("Settings says how many test images the app shows as Unknown, if the model has a minimum confidence",
         (not floor and not shown_note) or (bool(floor) and f"{sel['test']['shown_as_unknown']:,} of the {sel['test']['images']:,}" in shown_note
                                             and f"{sel['test']['accuracy_of_those'] * 100:.2f}%" in shown_note), shown_note[:160])
    pg.screenshot(path=f"{OUT}/classifier_06_settings_engine.png", full_page=True)

    # ------------------------------------------------------------------ report
    open_view(pg, "#/reports")
    pg.select_option("#rp-sample", rows[-1]["sample"]); pg.click("#rp-generate")
    pg.wait_for_selector("#rv-frame iframe", timeout=60000); time.sleep(2.5)   # the PDF preview keeps loading; do not wait for a quiet network
    reports = api.get("/api/reports?limit=5").json()["items"]
    text = pdf_text(api.get(reports[0]["download_url"]).content) if reports else ""
    step("the PDF report names the classifier, its limits and the measured figures",
         f"trained classifier {model['model_name']}" in text and "cannot answer 'none of these'" in text
         and "whole image read as one organism" in text and f"measured on {mt['test_images']} held-out" in text, text[:120])
    pg.screenshot(path=f"{OUT}/classifier_07_report.png")

    # ------------------------------------------------------------------ nothing went wrong on the way
    step("no script errors, no failed requests, nothing loaded from another host",
         not R["console_errors"] and not R["page_errors"] and not R["bad_responses"] and not R["other_hosts"],
         {"console": R["console_errors"][:3], "page": R["page_errors"][:3], "responses": R["bad_responses"][:3], "other_hosts": R["other_hosts"][:3]})
    browser.close()

api.put("/api/system/settings", json={k: ORIGINAL[k] for k in KEEP})        # leave the settings as they were found
R["examples"] = rows
R["passed"] = sum(1 for s in R["steps"] if s["ok"])
with open(f"{OUT}/ui_check_classifier.json", "w", encoding="utf-8") as fh:
    json.dump(R, fh, indent=1)
print(f"\n{R['passed']} of {len(R['steps'])} steps passed")
sys.exit(0 if R["passed"] == len(R["steps"]) else 1)
