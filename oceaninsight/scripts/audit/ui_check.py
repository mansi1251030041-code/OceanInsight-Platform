"""Browser-driven check of the interface (headless Chrome through Playwright).

It uploads generated test frames through the real file input and then uses the
application the way a person would: results, image viewer, discovery map,
review, reports, settings, and the landing page. Every step prints PASS or FAIL.

Needs:  pip install playwright   and Google Chrome installed.
Start the server on an EMPTY scratch database and WITHOUT a registered model
(README, "Checking the interface"), then:

    python scripts/audit/ui_check.py http://127.0.0.1:8010 . ui_out

The frames come from data/synthetic.py. They are drawings, not micrographs, so
this script checks that the interface works. It says nothing about how well the
analysis performs on real samples.

The script changes three settings while it runs (reviewer name, confidence
threshold, default location) and puts the original values back at the end.
"""
import json
import os
import sys
import time

import cv2
import httpx
from playwright.sync_api import sync_playwright

BASE, PROJ, OUT = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, PROJ)
from data.synthetic import make_frame  # noqa: E402

for seed, n, name in ((31, 12, "ui_a.png"), (32, 14, "ui_b.png"), (33, 9, "ui_c.png")):
    cv2.imwrite(f"{OUT}/{name}", make_frame(1000, 760, seed=seed, n_objects=n))

R = {"steps": [], "console_errors": [], "page_errors": [], "bad_responses": [], "other_hosts": []}
api = httpx.Client(base_url=BASE, timeout=60)
_model = api.get("/api/system/status").json()["model"]
if _model["mode"] != "DEMO":
    sys.exit(f"This script checks the classical engine, but the server at {BASE} has a trained model registered "
             f"({_model['model_name']}). Start the server with OI_MODELS_DIR set to an empty folder "
             "(README, \"Checking the interface\"). scripts/audit/ui_check_classifier.py checks the trained model.")
if api.get("/api/system/status").json()["counts"]["samples"] != 0:
    sys.exit("Start this script on an EMPTY scratch database: the server at " + BASE + " already holds samples.")
ORIGINAL = api.get("/api/system/settings").json()
KEEP = ("analyst_name", "default_location", "default_sample_type", "confidence_threshold")
api.put("/api/system/settings", json={"analyst_name": "", "default_location": "", "confidence_threshold": 0.5})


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


def upload(pg, name):
    open_view(pg, "#/analyze")
    pg.set_input_files("#file-input", f"{OUT}/{name}")
    pg.wait_for_selector("#stage-result:not([hidden]) .specimen-stage", timeout=60000)
    settle(pg, 1.2)
    return pg.locator("#res-title").inner_text().strip()


def toast_text(pg):
    return " | ".join(t.strip() for t in pg.locator("#toasts .toast").all_inner_texts())


def clear_toasts(pg):
    pg.evaluate("document.querySelectorAll('#toasts .toast').forEach(t => t.remove())")


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True, args=["--no-sandbox"])
    ctx = browser.new_context(viewport={"width": 1440, "height": 950})
    pg = ctx.new_page()
    pg.on("console", lambda m: R["console_errors"].append(m.text[:240]) if m.type == "error" else None)
    pg.on("pageerror", lambda e: R["page_errors"].append(str(e)[:300]))
    pg.on("response", lambda r: R["bad_responses"].append(f"{r.status} {r.request.method} {r.url[len(BASE):][:110]}") if r.status >= 400 else None)
    # only http(s) counts: chrome:// and chrome-extension:// are Chrome's own PDF viewer drawing the report preview
    pg.on("request", lambda r: R["other_hosts"].append(r.url[:120]) if r.url.startswith(("http://", "https://")) and not r.url.startswith(BASE) else None)

    # ------------------------------------------------------------------ empty state
    open_view(pg, "")
    step("app opens on the upload stage with six navigation views",
         pg.locator("nav.mainnav a[data-view]").count() == 6 and pg.locator("#stage-upload").is_visible()
         and not pg.locator("#stage-result").is_visible(), pg.locator("nav.mainnav").inner_text().replace("\n", " "))
    chip = pg.locator("#chip-model-text").inner_text()
    body_text = pg.locator("body").inner_text().lower()
    step("header names the analysis engine, with no banner and no 'demo' wording on screen",
         chip == "Classical engine" and "demo" not in body_text and pg.locator("#mode-strip").count() == 0, chip)
    pg.click("#chip-model"); time.sleep(0.4)
    dialog = pg.locator("#modal-body").inner_text()
    step("engine dialog states that no trained model is registered and that accuracy is not measured",
         "None registered" in dialog and "Not measured" in dialog and "Classical image processing" in dialog, dialog.replace("\n", " ")[:150])
    pg.keyboard.press("Escape"); time.sleep(0.3)
    step("Escape closes the dialog", not pg.locator("#modal").evaluate("d => d.open"))
    for view, phrase in (("results", "No samples yet"), ("discover", "Not enough observations"), ("review", "Nothing is waiting"), ("reports", "No reports yet")):
        open_view(pg, f"#/{view}")
        step(f"empty state of '{view}' says what belongs there", phrase.lower() in pg.locator(f"#view-{view}").inner_text().lower(), phrase)
    pg.screenshot(path=f"{OUT}/ui_01_empty_reports.png")

    # ------------------------------------------------------------------ analyze
    open_view(pg, "#/analyze")
    pg.locator("#sample-details > summary").click()
    pg.fill("#m-ph", "99")
    pg.set_input_files("#file-input", f"{OUT}/ui_a.png"); time.sleep(0.8)
    step("an out-of-range sample detail stops the upload and is pointed out",
         api.get("/api/system/status").json()["counts"]["samples"] == 0 and "Check the sample details" in toast_text(pg)
         and pg.evaluate("document.activeElement && document.activeElement.id") == "m-ph", toast_text(pg))
    clear_toasts(pg)

    pg.fill("#m-ph", "8.1"); pg.fill("#m-location", "Station UI-1"); pg.fill("#m-depth", "2.5")
    pg.set_input_files("#file-input", f"{OUT}/ui_a.png")
    pg.wait_for_selector("#stage-result:not([hidden]) .specimen-stage", timeout=60000); settle(pg, 1.2)
    sid_a = pg.locator("#res-title").inner_text().strip()
    a = api.get(f"/api/samples/{sid_a}").json()
    shown = int(pg.locator("#res-body .bignum .display").inner_text())
    step("upload is analyzed and the result shows the stored object count", shown == a["counts"]["total"] and a["counts"]["total"] > 0, f"{sid_a}: {shown} shown, {a['counts']['total']} stored")
    step("sample details typed in the form are stored with the sample",
         a["location"] == "Station UI-1" and a["environmental"] and a["environmental"].get("ph") == 8.1 and a["environmental"].get("depth_m") == 2.5,
         {k: a["environmental"].get(k) for k in ("ph", "depth_m")} if a["environmental"] else None)
    visible = [d for d in a["detections"] if d["is_unknown"] or d["confidence"] >= a["confidence_threshold"]]
    step("the viewer draws one box per stored detection", pg.locator("#res-body .box-layer .det").count() == len(visible), f"{pg.locator('#res-body .box-layer .det').count()} boxes, {len(visible)} detections")
    step("the result names how labels were produced", "No trained model is registered" in pg.locator("#res-body").inner_text())
    pg.screenshot(path=f"{OUT}/ui_02_result.png", full_page=True)

    sid_b = upload(pg, "ui_b.png")
    sid_c = upload(pg, "ui_c.png")
    sid_dup = upload(pg, "ui_a.png")
    step("the same file uploaded again is labelled as a repeat, not counted as new",
         "Same image as an earlier sample" in pg.locator("#res-body").inner_text() and api.get(f"/api/samples/{sid_dup}").json()["duplicate_of"] == sid_a, sid_dup)

    pg.locator("nav.mainnav a[data-view='analyze']").click(); settle(pg, 0.6)
    step("choosing Analyze again returns to the upload stage, with recent samples listed under it",
         pg.locator("#stage-upload").is_visible() and pg.locator("#recent-grid .recent").count() == 4, pg.locator("#recent-grid .recent").count())

    # ------------------------------------------------------------------ results
    open_view(pg, f"#/results?sample={sid_b}")
    b = api.get(f"/api/samples/{sid_b}").json()
    step("a results link opens the sample it names", pg.locator("#results-picker").input_value() == sid_b
         and int(pg.locator("#results-body .bignum .display").inner_text()) == b["counts"]["total"], sid_b)
    before = pg.locator("#results-picker").input_value()
    pg.click("#results-next"); settle(pg, 0.8)
    after = pg.locator("#results-picker").input_value()
    step("the older/newer buttons step through samples and the address follows", after != before and after in pg.url, f"{before} -> {after}")
    open_view(pg, f"#/results?sample={sid_b}")

    stage = pg.locator("#results-body .specimen-stage")
    w0 = pg.locator("#results-body .specimen-layer").bounding_box()["width"]
    pg.click("#results-body [data-zoom='in']"); pg.click("#results-body [data-zoom='in']"); time.sleep(0.3)
    w1 = pg.locator("#results-body .specimen-layer").bounding_box()["width"]
    zoom = pg.locator("#results-body [data-role='zoom-out']").inner_text()
    step("zoom buttons enlarge the image", w1 > w0 * 2 and zoom == "225%", f"{w0:.0f}px -> {w1:.0f}px, readout {zoom}")
    box = stage.bounding_box()
    x_before = pg.locator("#results-body .specimen-layer").bounding_box()["x"]
    pg.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2); pg.mouse.down()
    pg.mouse.move(box["x"] + box["width"] / 2 - 160, box["y"] + box["height"] / 2 - 60, steps=6); pg.mouse.up(); time.sleep(0.2)
    x_after = pg.locator("#results-body .specimen-layer").bounding_box()["x"]
    step("dragging moves the zoomed image", abs(x_after - x_before) > 100, f"moved {x_after - x_before:.0f}px")
    pg.screenshot(path=f"{OUT}/ui_03_zoomed.png")
    stage.focus(); pg.keyboard.press("0"); time.sleep(0.2)
    step("key 0 fits the image again", pg.locator("#results-body [data-role='zoom-out']").inner_text() == "100%")

    n_all = pg.locator("#results-body .box-layer .det").count()
    pg.locator("#results-body [data-role='thr']").evaluate("el => { el.value = 99; el.dispatchEvent(new Event('input', {bubbles: true})); }"); time.sleep(0.3)
    n_hi = pg.locator("#results-body .box-layer .det").count()
    unknown_b = sum(1 for d in b["detections"] if d["is_unknown"])
    step("the confidence slider hides identified boxes below it and keeps unknown ones", n_hi == unknown_b and n_hi < n_all
         and pg.locator("#results-body .thumb.is-dim").count() == n_all - n_hi, f"{n_all} -> {n_hi} boxes, {unknown_b} unknown stored")
    pg.locator("#results-body [data-role='thr']").evaluate("el => { el.value = 50; el.dispatchEvent(new Event('input', {bubbles: true})); }"); time.sleep(0.2)
    pg.click("#results-body [data-toggle='boxes']"); time.sleep(0.2)
    hidden = not pg.locator("#results-body .box-layer").is_visible()
    pg.click("#results-body [data-toggle='boxes']"); time.sleep(0.2)
    step("the Boxes switch hides and restores the overlay", hidden and pg.locator("#results-body .box-layer").is_visible())
    key = pg.locator("#results-body .kbkey button").first
    key.click(); time.sleep(0.2)
    pressed = key.get_attribute("aria-pressed")
    key.click(); time.sleep(0.2)
    step("an assessment in the evidence bar can be switched on and off as a filter", pressed == "true" and key.get_attribute("aria-pressed") == "false")

    pg.locator("#results-body .thumb").first.click(); pg.wait_for_selector("#modal[open] .assess", timeout=8000); time.sleep(0.3)
    pg.locator("#modal-body details > summary").first.click(); time.sleep(0.3)
    why = pg.locator("#modal-body").inner_text()
    step("an object opens a dialog with its evidence and the checks behind it", "Why?" in why and "Similarity to verified" in why and pg.locator("#modal-body .checks li").count() >= 4, pg.locator("#modal-body .checks li").count())
    pg.screenshot(path=f"{OUT}/ui_04_object.png")
    pg.keyboard.press("Escape"); time.sleep(0.3)

    pg.locator("#analytics-disclose > summary").click(); settle(pg, 1.5)
    drawn = pg.evaluate("""() => ['ch-dist','ch-time','ch-unknown','ch-conf'].map(id => {
        const c = document.getElementById(id); if (!c || !c.width) return false;
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        for (let i = 3; i < d.length; i += 4) if (d[i]) return true; return false; })""")
    step("the four analytics charts are drawn from stored data", all(drawn), drawn)
    if pg.locator("#results-body [data-role='changed']").count():
        pg.locator("#results-body [data-role='changed']").click(); pg.wait_for_selector("#modal[open]"); time.sleep(0.5)
        step("'What changed' opens a comparison with the previous sample", "What changed" in pg.locator("#modal-body").inner_text())
        pg.keyboard.press("Escape"); time.sleep(0.3)

    # ------------------------------------------------------------------ discover
    open_view(pg, "#/discover"); time.sleep(1.2)
    payload = api.get("/api/discovery/map").json()
    painted = pg.evaluate("""() => { const c = document.getElementById('app-map'); const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 200) n++; return n; }""")
    step("the observation map is drawn and its summary matches the API", painted > 500 and pg.locator("#disc-summary li").first.inner_text().startswith(str(payload["n"])), f"{payload['n']} observations, {painted} opaque pixels")
    labels_on_map = {("Unknown" if q["is_unknown"] else q["label"]) for q in payload["points"]}
    legend = set(pg.locator("#map-legend span").all_inner_texts())
    step("the legend lists exactly the labels that are on the map", labels_on_map <= legend, sorted(legend))
    if pg.locator("#cluster-grid [data-cluster]").count():
        pg.locator("#cluster-grid [data-cluster]").first.click(); pg.wait_for_selector("#disc-selected .assess", timeout=8000); time.sleep(0.4)
        step("'Explore cluster' selects an observation and shows its evidence", pg.locator("#disc-selected .kv-list div").count() >= 4)
    pg.click("[data-mapzoom='in']"); time.sleep(0.3)
    z = pg.locator("#map-zoom").inner_text()
    pg.click("[data-mapzoom='fit']"); time.sleep(0.2)
    step("the map zoom buttons work", z == "140%" and pg.locator("#map-zoom").inner_text() == "100%", z)
    pg.screenshot(path=f"{OUT}/ui_05_discover.png", full_page=True)

    # ------------------------------------------------------------------ review
    open_view(pg, "#/review")
    waiting = api.get("/api/reviews/queue?limit=1").json()["total"]
    step("the review queue lists what is waiting", pg.locator("#rl-list .rl-item").count() == min(waiting, 60) and str(waiting) in pg.locator("#rl-count").inner_text(), waiting)
    pg.locator("#rl-stage [data-act='reject']").click(); settle(pg, 0.8)
    step("a decision cannot be recorded without a reviewer name; the app asks for it",
         "Add your name first" in toast_text(pg) and "tab=general" in pg.url and api.get("/api/reviews?limit=5").json()["items"] == [], toast_text(pg))
    clear_toasts(pg)
    pg.fill("#s-analyst", "UI Check"); pg.locator("#general-form button[type='submit']").click(); settle(pg, 0.6)
    step("the name saved in Settings reaches the server", api.get("/api/system/settings").json()["analyst_name"] == "UI Check")

    queue = api.get("/api/reviews/queue?limit=60").json()["items"]
    known = next(d for d in queue if not d["is_unknown"])
    unknown = next((d for d in queue if d["is_unknown"]), None)
    open_view(pg, f"#/review?focus={known['id']}")
    pg.wait_for_selector("#rv-primary"); time.sleep(0.3)
    first_text = pg.locator("#rv-primary").inner_text()
    other = next(c for c in ("Diatom", "Copepod", "Dinoflagellate") if c != known["label"])
    pg.select_option("#rv-label", other); time.sleep(0.2)
    second_text = pg.locator("#rv-primary").inner_text()
    step("the decision button says exactly what it will record", first_text == f"Confirm as {known['label']}" and second_text == f"Relabel as {other}", f"{first_text} / {second_text}")
    pg.select_option("#rv-label", known["label"]); pg.fill("#rv-note", "ui check"); pg.locator("#rv-primary").click(); settle(pg, 1.0)
    rev = api.get("/api/reviews?limit=5").json()["items"]
    det = api.get(f"/api/discovery/observation/{known['id']}").json()
    step("a confirmation made in the browser is stored with reviewer, note and original label",
         len(rev) == 1 and rev[0]["action"] == "confirm" and rev[0]["reviewer"] == "UI Check" and rev[0]["note"] == "ui check"
         and rev[0]["previous_label"] == known["label"] and det["verified"], rev[0] if rev else None)
    step("the queue moves on and the count in the navigation drops", int(pg.locator("#review-pip").inner_text()) == waiting - 1, pg.locator("#review-pip").inner_text())
    clear_toasts(pg)
    if unknown:
        open_view(pg, f"#/review?focus={unknown['id']}"); pg.wait_for_selector("#rv-primary"); time.sleep(0.3)
        step("an unknown object cannot be confirmed until a class is chosen",
             pg.locator("#rv-primary").is_disabled() and pg.locator("#rv-primary").inner_text() == "Choose a class")
        pg.locator("#rl-stage [data-act='reject']").click(); settle(pg, 1.0)
        step("a rejection is stored", api.get("/api/reviews?limit=5").json()["items"][0]["action"] == "reject")
    pg.locator("#view-review details.wide > summary").click(); time.sleep(0.5)
    step("the verification history lists the recorded decisions", pg.locator("#rl-history tbody tr").count() == len(api.get("/api/reviews?limit=50").json()["items"]))
    pg.screenshot(path=f"{OUT}/ui_06_review.png", full_page=True)
    clear_toasts(pg)

    # ------------------------------------------------------------------ reports
    open_view(pg, "#/reports")
    pg.select_option("#rp-sample", sid_b); pg.click("#rp-generate")
    pg.wait_for_selector("#rv-frame iframe", timeout=40000); settle(pg, 1.5)
    reports = api.get("/api/reports?limit=5").json()["items"]
    pdf = api.get(reports[0]["download_url"]).content if reports else b""
    step("a report generated in the browser is stored as a PDF and opened in the preview",
         len(reports) == 1 and reports[0]["sample_id"] == sid_b and pdf[:5] == b"%PDF-" and reports[0]["report_id"] in pg.url, reports[0]["report_id"] if reports else None)
    pg.screenshot(path=f"{OUT}/ui_07_report.png")
    clear_toasts(pg)
    pg.locator("#rp-table [data-del]").first.click(); pg.wait_for_selector("#confirm[open]"); pg.click("#confirm-no"); time.sleep(0.3)
    kept = len(api.get("/api/reports?limit=5").json()["items"]) == 1
    pg.locator("#rp-table [data-del]").first.click(); pg.wait_for_selector("#confirm[open]"); pg.click("#confirm-yes"); settle(pg, 0.8)
    step("deleting a report asks first; Cancel keeps it and Delete removes it", kept and api.get("/api/reports?limit=5").json()["items"] == [])
    clear_toasts(pg)

    # ------------------------------------------------------------------ settings
    open_view(pg, "#/settings?tab=data")
    step("stored samples are listed in Settings, Data", pg.locator("#db-table tbody tr").count() == 4, pg.locator("#db-table tbody tr").count())
    reviewed = {r["sample_id"] for r in api.get("/api/reviews?limit=50").json()["items"]}
    free = next(s for s in (sid_c, sid_b, sid_dup, sid_a) if s not in reviewed)        # a sample nobody has reviewed
    pg.fill("#f-q", free); pg.locator("#db-filters button[type='submit']").click(); settle(pg, 0.6)
    step("the sample search filters the list", pg.locator("#db-table tbody tr").count() == 1 and free in pg.locator("#db-table tbody").inner_text())
    pg.locator(f"#db-table [data-del='{free}']").click(); pg.wait_for_selector("#confirm[open]"); pg.click("#confirm-yes"); settle(pg, 0.8)
    step("a sample without review records can be deleted", api.get(f"/api/samples/{free}").status_code == 404, toast_text(pg))
    clear_toasts(pg)
    pg.locator("#db-filters button[type='reset']").click(); settle(pg, 0.6)
    reviewed_sample = known["sample_id"]
    pg.locator(f"#db-table [data-del='{reviewed_sample}']").click(); pg.wait_for_selector("#confirm[open]"); pg.click("#confirm-yes"); settle(pg, 0.8)
    step("a sample that carries review records is kept, and the app says why",
         api.get(f"/api/samples/{reviewed_sample}").status_code == 200 and "This sample is kept" in toast_text(pg), toast_text(pg))
    clear_toasts(pg)

    open_view(pg, "#/settings?tab=analysis")
    pg.locator("#s-conf").evaluate("el => { el.value = 60; el.dispatchEvent(new Event('input', {bubbles: true})); }")
    pg.locator("#analysis-form button[type='submit']").click(); settle(pg, 0.6)
    saved = api.get("/api/system/settings").json()["confidence_threshold"]
    api.put("/api/system/settings", json={"confidence_threshold": 0.5})
    step("analysis settings are saved to the server", saved == 0.6, saved)
    open_view(pg, "#/settings?tab=model")
    engine = pg.locator("#model-panel").inner_text()
    step("Settings, Engine shows the registry state and an honest 'not measured' accuracy panel", "No trained marine model is registered" in engine and "Not measured" in engine)
    open_view(pg, "#/settings?tab=system")
    step("Settings, System shows the running version", api.get("/api/system/status").json()["app"]["version"] in pg.locator("#system-panel").inner_text())

    # ------------------------------------------------------------------ landing
    pg.goto(BASE + "/", wait_until="load"); settle(pg, 1.5)
    links = set(pg.eval_on_selector_all("a[href^='/app']", "els => els.map(e => e.getAttribute('href'))"))
    counts = api.get("/api/system/status").json()["counts"]
    strip = pg.locator("#hero-strip").inner_text().replace("\n", " ")
    step("the landing page shows live figures from this installation", pg.locator("h1").count() == 1 and strip.startswith(f"{counts['samples']} Samples {counts['detections']} Observations"), strip)
    step("every landing link leads to an existing view", links <= {"/app", "/app#/analyze", "/app#/discover", "/app#/review", "/app#/reports", "/app#/results", "/app#/settings"}, sorted(links))
    pg.screenshot(path=f"{OUT}/ui_08_landing.png")

    # ------------------------------------------------------------------ narrow screens
    pg.set_viewport_size({"width": 390, "height": 800})
    overflow = {}
    for target in ["/", "/app#/analyze", "/app#/results", "/app#/discover", "/app#/review", "/app#/reports", "/app#/settings?tab=data"]:
        pg.goto(BASE + target, wait_until="load"); settle(pg, 1.0)
        overflow[target] = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    step("no page scrolls sideways at 390 px width", all(v <= 1 for v in overflow.values()), overflow)
    pg.goto(BASE + "/app#/results", wait_until="load"); settle(pg, 1.0)
    pg.screenshot(path=f"{OUT}/ui_09_phone_results.png", full_page=True)
    pg.set_viewport_size({"width": 1440, "height": 950})

    real_errors = {k: sorted(set(R[k])) for k in ("console_errors", "page_errors", "bad_responses", "other_hosts")}
    # two responses are expected: the review that was refused for lack of a name never reached the server,
    # but deleting a sample that carries review records is answered with 409 by design
    expected = [e for e in real_errors["bad_responses"] if e.startswith("409 DELETE /api/samples/")]
    unexpected = [e for e in real_errors["bad_responses"] if e not in expected]
    console = [e for e in real_errors["console_errors"] if "409" not in e]
    step("no script errors, no failed requests, nothing loaded from another host",
         not console and not real_errors["page_errors"] and not unexpected and not real_errors["other_hosts"],
         {"console": console, "page": real_errors["page_errors"], "responses": unexpected, "other_hosts": real_errors["other_hosts"]})

    # ------------------------------------------------------------------ a registered model, simulated
    # No trained model exists. To check that the interface would name one correctly, the two
    # status responses are rewritten inside the browser for this page only. Nothing is stored.
    mock = ctx.new_page()

    def with_model(route):
        r = route.fetch(); body = r.json()
        m = body["model"] if "model" in body else body
        m.update({"mode": "ACTIVE", "model_name": "simulated-detector", "model_version": "0.0-test", "reason": "Simulated in the browser by ui_check.py.",
                  "metrics": None, "classifier": {**m["classifier"], "source": "model"}})
        route.fulfill(response=r, json=body)

    mock.route("**/api/system/status", with_model)
    mock.route("**/api/system/model", with_model)
    mock.goto(f"{BASE}/app#/settings?tab=model", wait_until="load"); mock.wait_for_load_state("networkidle"); time.sleep(0.8)
    panel = mock.locator("#model-panel").inner_text()
    step("with a (simulated) registered model the header and Settings name it, and accuracy still reads 'not measured' when the manifest has none",
         mock.locator("#chip-model-text").inner_text() == "simulated-detector v0.0-test" and "simulated-detector v0.0-test is registered" in panel and "Not measured" in panel,
         mock.locator("#chip-model-text").inner_text())
    mock.close()
    browser.close()

api.put("/api/system/settings", json={k: ORIGINAL[k] for k in KEEP})        # leave the settings as they were found
R["passed"] = sum(1 for s in R["steps"] if s["ok"])
R["failed"] = [s["step"] for s in R["steps"] if not s["ok"]]
for k in ("console_errors", "page_errors", "bad_responses", "other_hosts"):
    R[k] = sorted(set(R[k]))
json.dump(R, open(f"{OUT}/ui_check.json", "w"), indent=1)
print(f"\n{R['passed']} of {len(R['steps'])} steps passed")
if R["failed"]:
    print("FAILED:", *R["failed"], sep="\n  ")
    sys.exit(1)
