"""The interface is plain files with no build step, so these tests read them the
way a browser receives them. They pin four promises of the v1.2.0 interface:

* it works with no internet connection (nothing is fetched from another host);
* the analysis engine is always named, in plain wording, and no accuracy
  figure is shown unless one has been measured;
* every link, script, stylesheet, icon and element the pages refer to exists;
* the PDF report still states the engine and its limitations.

The browser-driven check of behaviour (uploads, zoom, review, reports) lives in
``scripts/audit/ui_check.py``; it needs Chrome, so it is not part of this suite.
"""
from __future__ import annotations

import base64
import re
import zlib
from pathlib import Path

from tests.conftest import upload, wait_completed

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
VIEWS = {"analyze", "results", "discover", "review", "reports", "settings"}
OWN_FILES = [p for p in sorted(FRONTEND.rglob("*")) if p.suffix in {".html", ".css", ".js"} and "vendor" not in p.parts]


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ------------------------------------------------------------------ offline
def test_nothing_is_fetched_from_another_host():
    """A lab machine may have no internet. Fonts, scripts and styles are local."""
    allowed = ("http://www.w3.org/", "http://127.0.0.1")      # an XML namespace, and a help message
    for path in OWN_FILES:
        for url in re.findall(r"""https?://[^\s"'<>)]+""", _text(path)):
            assert url.startswith(allowed), f"{path.name} refers to {url}"
        assert "fonts.googleapis" not in _text(path), path.name


def test_fonts_are_served_from_the_application(client):
    css = client.get("/static/css/fonts.css")
    assert css.status_code == 200
    urls = re.findall(r"url\(\"([^\"]+)\"\)", css.text)
    assert len(urls) >= 6
    for rel in urls:
        r = client.get("/static/css/" + rel)            # the client resolves ../ like a browser does
        assert r.status_code == 200, rel
        assert r.content[:4] == b"wOF2", rel
    for licence in ("LICENSE-Fraunces.txt", "LICENSE-IBM-Plex.txt"):
        assert (FRONTEND / "assets" / "fonts" / licence).is_file(), licence


def test_every_file_a_page_names_exists(client):
    for page in ("/", "/app"):
        html = client.get(page).text
        refs = re.findall(r"""(?:src|href)="(/static/[^"]+)\"""", html)
        assert refs, page
        for ref in refs:
            assert client.get(ref).status_code == 200, f"{page} names {ref}"


# ------------------------------------------------------- after an update
def test_own_assets_carry_the_version_in_their_address(client):
    """A browser that used an earlier version must not pair the new page with a
    script or stylesheet it kept. Each of our own files is addressed with the
    application version, so a new version means a new address."""
    from backend.config import APP_VERSION as version

    assert client.get("/api/system/status").json()["app"]["version"] == version
    for page in ("/", "/app"):
        refs = re.findall(r'(?:src|href)="(/static/(?:css|js)/[^"]+)"', client.get(page).text)
        assert refs, page
        for ref in refs:
            assert ref.endswith(f"?v={version}"), f"{page}: {ref} should end with ?v={version}"


def test_pages_replace_the_saved_copy_of_each_other():
    """A browser that used a version before 1.2.0 can show its saved copy of a
    page without asking the server. The start script opens an address that
    browser has never saved, and each page then re-fetches the other one."""
    from backend.config import APP_VERSION

    assert 'cache: "reload"' in _text(FRONTEND / "js" / "api.js")
    assert 'refreshSavedPage("/", ' in _text(FRONTEND / "js" / "app.js")
    assert 'refreshSavedPage("/app", ' in _text(FRONTEND / "js" / "landing.js")
    run_bat = (FRONTEND.parent / "run.bat").read_bytes()
    assert f'http://127.0.0.1:8000/?v={APP_VERSION}"'.encode() in run_bat
    assert b"\r\n" in run_bat and b"\n" not in run_bat.replace(b"\r\n", b""), "run.bat must keep Windows line endings"


def test_interface_files_are_checked_before_reuse(client):
    for path in ("/", "/app", "/static/js/app.js", "/static/css/app.css"):
        assert client.get(path).headers.get("cache-control") == "no-cache", path
    first = client.get("/static/js/app.js")
    again = client.get("/static/js/app.js", headers={"If-None-Match": first.headers["etag"]})
    assert again.status_code == 304


# ------------------------------------------------------------ engine status
def test_engine_is_named_plainly_and_always(client):
    """The header says which engine is in use and opens a dialog about it.
    There is no banner and no alarm wording, and the statement that no trained
    model is registered is still made where labels are shown."""
    html = client.get("/app").text
    js = client.get("/static/js/app.js").text
    assert 'id="chip-model"' in html and 'id="chip-model-text"' in html
    assert "mode-strip" not in html and "mode-strip" not in js
    for source in (html, js, client.get("/").text, client.get("/static/js/landing.js").text):
        assert "demo mode" not in source.lower()
    for statement in ("Classical engine", "Analysis engine", "None registered",
                      "No trained model is registered", "Suggested by shape rules"):
        assert statement in js, statement


def test_no_accuracy_is_shown_unless_it_was_measured(client):
    """Without a model manifest the API reports no metrics, and the interface
    has a "not measured" state for exactly that case."""
    assert client.get("/api/system/model").json()["metrics"] is None
    js = client.get("/static/js/app.js").text
    assert "Not measured" in js and "Nothing is estimated" in js
    for path in OWN_FILES:                                   # no percentage is written next to an accuracy word
        assert not re.search(r"(accuracy|precision|recall|mAP)[^<\n]{0,40}\b\d{2}(\.\d)?\s?%", _text(path), re.I), path.name


# ------------------------------------------------------------------ wiring
def test_links_into_the_app_lead_to_real_views(client):
    for path in OWN_FILES:
        for view in re.findall(r"""/app#/([a-z]+)""", _text(path)):
            assert view in VIEWS, f"{path.name} links to /app#/{view}"
        for view in re.findall(r"""href=["'`]#/([a-z]+)""", _text(path)):
            assert view in VIEWS, f"{path.name} links to #/{view}"


def test_icons_in_use_are_defined():
    html = _text(FRONTEND / "app.html")
    defined = set(re.findall(r'<symbol id="i-([\w-]+)"', html))
    used = set(re.findall(r'href="#i-([\w-]+)"', html))
    for name in ("app.js", "viewer.js"):
        used |= set(re.findall(r'icon\("([\w-]+)"\)', _text(FRONTEND / "js" / name)))
    assert used and used <= defined, used - defined
    assert defined <= used, f"unused icons: {defined - used}"


def test_elements_the_script_looks_up_exist():
    """Every ``#id`` the application script queries is in the page, or is
    written by the script itself."""
    html, js = _text(FRONTEND / "app.html"), _text(FRONTEND / "js" / "app.js")
    in_page = set(re.findall(r'id="([\w-]+)"', html))
    made_by_script = set(re.findall(r'id="([\w-]+)"', js))
    wanted = set(re.findall(r"""\$\$?\(\s*["'`]#([\w-]+)""", js))
    missing = {i for i in wanted if i not in in_page and i not in made_by_script and not i.endswith("-")}
    assert not missing, missing


def test_the_viewer_and_map_are_loaded_before_the_application(client):
    html = client.get("/app").text
    order = re.findall(r'<script src="/static/(?:js|vendor)/([\w.-]+?)(?:\?v=[\d.]+)?"', html)
    for needed in ("api.js", "charts.js", "discovery-map.js", "live.js", "viewer.js"):
        assert needed in order and order.index(needed) < order.index("app.js"), needed


# ------------------------------------------------------------------ wording
def test_reasons_point_to_the_review_view(client, synthetic_png):
    """The reason stored with each object names the view where it can be
    verified. That view is called Review."""
    sid = upload(client, synthetic_png, location="Wording Station").json()["sample_id"]
    detail = wait_completed(client, sid)
    reasons = [d["knowledge"]["reason"] for d in detail["detections"] if d.get("knowledge")]
    assert reasons
    assert not any("Research Lab" in r for r in reasons)
    assert any("Review" in r for r in reasons)


def test_older_records_are_served_with_the_current_view_name():
    from types import SimpleNamespace

    from backend.services.serializers import _knowledge

    old = SimpleNamespace(novelty_json='{"reason": "Verify observations in the Research Lab to build the library.", "status": "UNRESOLVED"}')
    assert _knowledge(old)["reason"] == "Verify observations in Review to build the library."
    assert _knowledge(SimpleNamespace(novelty_json=None)) is None


# ------------------------------------------------------------------- report
def _pdf_text(pdf: bytes) -> str:
    """Text drawn by a ReportLab PDF: inflate each page stream, join its strings."""
    out = []
    for raw in re.findall(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        raw = raw.strip()
        try:
            data = zlib.decompress(base64.a85decode(raw, adobe=True) if raw.endswith(b"~>") else raw)
        except Exception:                                    # not a compressed stream
            continue
        if b"BT" not in data or b"Tj" not in data:           # an image or a font program, not page text
            continue
        for s in re.findall(rb"\((?:\\.|[^\\()])*\)", data):
            out.append(re.sub(rb"\\([()\\])", rb"\1", s[1:-1]).decode("latin-1"))
    return re.sub(r"\s+", " ", " ".join(out))


def test_report_states_the_engine_and_its_limits(client, synthetic_png_2):
    """The engine statement is set as a neutral note, but it is still made, and
    the limitations section still opens with it."""
    sid = upload(client, synthetic_png_2, location="Report Station").json()["sample_id"]
    wait_completed(client, sid)
    rep = client.post(f"/api/reports/{sid}").json()
    text = _pdf_text(client.get(rep["download_url"]).content)
    assert "Analysis engine:" in text
    assert "no trained marine model registered" in text
    assert "No trained marine microorganism model was used" in text
    assert "not validated taxonomic predictions" in text
