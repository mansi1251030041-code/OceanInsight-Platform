/* OceanInsight — application. Plain ES2020, no build step.
   Six destinations: Analyze, Results, Discover, Review, Reports, Settings.
   Every number on screen comes from an API call; nothing is pre-filled.

   Layout idea, used by Results and Discover alike: a bench and a notebook.
   The specimen (micrograph or observation map) sits on the left; what was
   found, and how sure the system is, reads down the right. */
(function () {
  "use strict";
  const { api, fmt, escapeHtml } = window.OI;
  const Charts = window.OICharts;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const COARSE = window.matchMedia("(pointer: coarse)").matches;      // a finger, not a mouse
  const KB = window.OI_KB_COLORS;
  const icon = (name) => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;
  const plural = (n, one, many) => `${fmt.num(n)} ${n === 1 ? one : (many || `${one}s`)}`;
  const sentence = (s) => { const t = String(s || "").trim(); return t ? t[0].toUpperCase() + t.slice(1) + (/[.!?]$/.test(t) ? "" : ".") : ""; };
  const q = encodeURIComponent;

  const ASSESS = window.OI.ASSESS;            // plain-language reading of each knowledge-boundary status
  const KB_ORDER = Object.keys(ASSESS);
  const assessOf = (st) => ASSESS[st] || ASSESS.UNRESOLVED;
  const V_NAMES = { UNVERIFIED: "Not verified", REVIEW_PENDING: "Pending review", HUMAN_VERIFIED: "Verified",
                    EXPERT_VERIFIED: "Expert verified", REJECTED: "Rejected", REFERENCE_ELIGIBLE: "Reference" };
  const ACTION_NAMES = { confirm: "Confirmed", relabel: "Relabelled", reject: "Rejected", uncertain: "Marked uncertain", escalate: "Escalated", skip: "Skipped" };

  const STEP_LABELS = {
    validation: "Image received", preprocessing: "Image quality checked", detection: "Objects located",
    classification: "Labels suggested", unknown_analysis: "Visual features measured",
    historical_matching: "Compared with earlier observations", storage: "Results stored",
  };
  const STEP_ORDER = Object.keys(STEP_LABELS);

  const state = { status: null, settings: null, sample: null, batch: null, map: null, mapPayload: null,
                  dbPage: 1, dbPages: 1, rlItems: [], rlSample: null, pollTimer: null, viewers: {} };

  /* ================================================================= ui == */
  function toast(title, text, kind = "") {
    const el = document.createElement("div");
    el.className = `toast ${kind ? "toast-" + kind : ""}`;
    el.innerHTML = `<div><div class="toast-title">${escapeHtml(title)}</div>${text ? `<div class="toast-text">${escapeHtml(text)}</div>` : ""}</div>`;
    const b = document.createElement("button");
    b.type = "button"; b.setAttribute("aria-label", "Dismiss"); b.innerHTML = icon("x"); b.onclick = () => el.remove();
    el.appendChild(b); $("#toasts").appendChild(el);
    setTimeout(() => el.remove(), 7000);
  }
  function openModal(html, { wide = false } = {}) {
    $("#modal-body").innerHTML = html;
    const m = $("#modal");
    m.classList.toggle("modal-wide", wide);
    if (!m.open) { if (typeof m.showModal === "function") m.showModal(); else m.setAttribute("open", ""); }
    return m;
  }
  const closeModal = () => { const m = $("#modal"); if (m.open) m.close(); };
  $(".modal-close").addEventListener("click", closeModal);
  $("#modal").addEventListener("click", (e) => {
    // a click on the backdrop, or on a link that leads to another view, closes the dialog
    if (e.target.id === "modal" || e.target.closest('a[href^="#/"]')) closeModal();
  });
  window.addEventListener("hashchange", closeModal);

  /* A question the page asks before it removes something. Resolves true or false. */
  function confirmDialog({ title, text, yes = "Delete" }) {
    const dlg = $("#confirm");
    $("#confirm-title").textContent = title;
    $("#confirm-text").textContent = text;
    $("#confirm-yes").textContent = yes;
    return new Promise((resolve) => {
      const done = (v) => { dlg.close(); $("#confirm-yes").onclick = $("#confirm-no").onclick = dlg.oncancel = null; resolve(v); };
      $("#confirm-yes").onclick = () => done(true);
      $("#confirm-no").onclick = () => done(false);
      dlg.oncancel = (e) => { e.preventDefault(); done(false); };
      dlg.showModal();
      $("#confirm-no").focus();
    });
  }

  function friendly(err) {
    const map = {
      network_error: ["The server is not responding", "Check that OceanInsight is still running, then try again."],
      unsupported_type: ["That file type is not supported", "Use JPG, PNG, TIFF, BMP or WEBP."],
      file_too_large: ["The image is too large", err.message],
      corrupted_image: ["The image could not be read", "The file is not a readable image, or it is incomplete."],
      bad_dimensions: ["The image size is out of range", err.message],
      empty_file: ["The file is empty", "Choose an image that contains data."],
      report_failed: ["The report could not be generated", "The analysis is intact; only the PDF failed. Details are in the server log."],
      internal_error: ["Something went wrong on the server", "The error has been written to the server log."],
      invalid_number: ["A sample detail is not a number", fieldNames(err.message)],
      out_of_range: ["A sample detail is out of range", fieldNames(err.message)],
    };
    const [t, m] = map[err.code] || [String(err.message || "Something went wrong").replace(/\.$/, ""), ""];
    return { title: t, text: m };
  }
  /* The server names form fields by their API name; say them the way the form does. */
  function fieldNames(message) {
    const names = { depth_m: "Depth", temperature_c: "Temperature", ph: "pH", salinity_ppt: "Salinity", dissolved_oxygen_mgl: "Dissolved oxygen",
                    turbidity_ntu: "Turbidity", latitude: "Latitude", longitude: "Longitude", threshold: "Confidence threshold" };
    return String(message || "").replace(/^[a-z_]+/, (w) => names[w] || w);
  }
  function showError(el, err, retry) {
    const f = friendly(err);
    el.innerHTML = `<div class="error-box" role="alert"><b>${escapeHtml(f.title)}.</b> ${escapeHtml(f.text || "")}${retry ? `<button class="btn btn-sm" type="button">Try again</button>` : ""}</div>`;
    if (retry) $(".btn", el).addEventListener("click", retry);
  }
  const setSrc = (el, url) => {
    if (!el) return;
    if (!url) { el.removeAttribute("src"); el.hidden = true; return; }
    el.onerror = () => { el.hidden = true; };
    el.src = url; el.hidden = false;
  };
  const assessBlock = (status) => {
    const a = assessOf(status);
    return `<div class="assess"><span class="assess-dot" style="background:${KB[status] || KB.UNRESOLVED}"></span>
      <div><h3>${escapeHtml(a.short)}</h3><p>${escapeHtml(a.text)}</p></div></div>`;
  };
  const kv = (rows) => `<dl class="kv-list">${rows.filter(Boolean).map(([k, v, mono]) =>
    `<div><dt>${escapeHtml(k)}</dt><dd${mono ? ' class="mono"' : ""}>${escapeHtml(String(v))}</dd></div>`).join("")}</dl>`;

  /* ============================================================== router = */
  const VIEWS = ["analyze", "results", "discover", "review", "reports", "settings"];
  function parseHash() {
    const raw = (location.hash || "").replace(/^#\/?/, "");
    const [path, qs] = raw.split("?");
    return { view: VIEWS.includes(path) ? path : "analyze", params: new URLSearchParams(qs || "") };
  }
  const currentView = () => parseHash().view;
  function route() {
    const { view, params } = parseHash();
    VIEWS.forEach((x) => { const s = $(`#view-${x}`); if (s) s.hidden = x !== view; });
    $$(".mainnav a").forEach((a) => {
      const on = a.dataset.view === view;
      a.classList.toggle("is-active", on);
      if (on) { a.setAttribute("aria-current", "page"); a.scrollIntoView({ block: "nearest", inline: "nearest" }); }
      else a.removeAttribute("aria-current");
    });
    document.title = `${view[0].toUpperCase() + view.slice(1)} — OceanInsight`;
    if (view !== "analyze" && live.camera.active) live.stop();     // the camera never stays on behind another view
    ({ analyze: loadAnalyze, results: loadResults, discover: loadDiscover, review: loadReview,
       reports: loadReports, settings: loadSettings }[view])(params);
    window.scrollTo(0, 0);
  }
  /* Navigate, and re-run the view even when the address is already the same. */
  function go(hash) { if (location.hash === hash) route(); else location.hash = hash; }
  window.addEventListener("hashchange", route);
  /* Choosing the view you are already in starts it afresh: Analyze goes back to
     the upload stage (unless an analysis is running), the others reload. */
  $$(".mainnav a").forEach((a) => a.addEventListener("click", (e) => {
    if (a.dataset.view !== currentView()) return;
    e.preventDefault();
    if (a.dataset.view !== "analyze") { go(`#/${a.dataset.view}`); return; }
    if ($("#stage-processing").hidden) { showStage("upload"); loadRecents(); window.scrollTo(0, 0); }
  }));

  /* ============================================================== status = */
  const isClassifier = (m) => m.mode === "ACTIVE" && m.task === "marine_microorganism_classification";
  const engineName = (m) => m.mode === "ACTIVE" ? `${m.model_name} v${m.model_version}`
    : m.demo_classifier === "unknown_only" ? "Classical engine, labels off" : "Classical engine";

  async function loadStatus() {
    try {
      const s = await api.get("/api/system/status");
      state.status = s; state.settings = s.settings;
      window.OI.setClasses(s.classes);
      $("#frame-mode-field").hidden = !(s.model && s.model.frame_modes);
      const floorNote = $("#s-conf-model-note");
      if (floorNote) {
        const floor = s.model && s.model.min_confidence;
        floorNote.hidden = !floor;
        floorNote.textContent = floor ? `The registered model does not name a class below ${Math.round(floor * 100)}%, so a lower value here does not change its labels.` : "";
      }
      window.OI.refreshSavedPage("/", s.app.version);
      $("#chip-model").className = "status-chip ok";
      $("#chip-model-text").textContent = engineName(s.model);
      $("#chip-db").className = `status-chip is-quiet ${s.database.ok ? "ok" : "bad"}`;
      $("#chip-db-text").textContent = s.database.engine === "sqlite" ? "SQLite" : "MySQL";
      $("#dz-max").textContent = s.limits.max_upload_mb;
      if (s.app.environment === "production-vercel-demo" && !$("#deployment-notice")) {
        const note = document.createElement("p");
        note.id = "deployment-notice";
        note.className = "card muted small";
        note.setAttribute("role", "status");
        note.textContent = "Public demo: use non-sensitive sample images only. Uploads, history and settings are shared, temporary and may reset.";
        $("#main").prepend(note);
      }
      applySettings(s.settings);
      const sel = $("#f-organism");
      if (sel && !sel.dataset.filled) {
        (s.classes || []).forEach((c) => { const o = document.createElement("option"); o.value = c.name; o.textContent = c.name; sel.appendChild(o); });
        sel.dataset.filled = "1";
      }
    } catch (err) {
      $("#chip-model").className = "status-chip bad";
      $("#chip-model-text").textContent = "Offline";
      const f = friendly(err); toast(f.title, f.text, "danger");
    }
  }
  function applySettings(st) {
    if (!st) return;
    [["#m-location", st.default_location], ["#m-type", st.default_sample_type], ["#m-analyst", st.analyst_name]]
      .forEach(([sel, v]) => { const el = $(sel); if (el && !el.value && v) el.value = v; });
  }
  function engineFacts(m) {
    const active = m.mode === "ACTIVE";
    const cls = isClassifier(m);
    return [
      ["Current model", active ? `${m.model_name} v${m.model_version}` : "None registered"],
      ["Detection", cls ? `Classical image processing. An image under ${m.frame_modes ? m.frame_modes.single_max_short_side : 320} px on its shorter side is read as one organism`
        : active ? `${m.detector.name} v${m.detector.version}` : `Classical image processing (${m.detector.name} v${m.detector.version})`],
      ["Labels", cls ? "From the trained classifier" : active ? "From the trained model" : m.classifier.source === "demo_unknown_only" ? "Switched off: every object is recorded as unidentified" : "Suggested by shape rules, confidence capped at 72%"],
      ...(cls && m.min_confidence ? [["Minimum confidence", `${Math.round(m.min_confidence * 100)}%. Below it the label is Unknown, even if a lower threshold is set`]] : []),
      ["Visual features", `${m.embedder.name}, ${m.embedder.dim} values`],
      ["Classes", m.classes.join(", ")],
      ["Measured accuracy", m.metrics ? "See Settings, Engine" : "Not measured"],
    ];
  }
  /* How a stored sample was analysed, in words. */
  function engineOfSample(model) {
    if (model.mode === "ACTIVE") return model.classification_source === "cnn_classifier" ? `Classical detection, labels from ${model.name}` : model.name;
    return model.classification_source === "demo_unknown_only" ? "Classical detection, labels off" : "Classical detection, labels from shape rules";
  }
  function showEngine() {
    const m = state.status && state.status.model;
    if (!m) return;
    openModal(`<h3>Analysis engine</h3>
      <p class="muted">${isClassifier(m) ? "A trained classifier is registered and in use. Objects are located by classical image processing and the classifier names each one. It knows only the classes listed here; anything else is given the closest of them unless the confidence is low."
        : m.mode === "ACTIVE" ? "A trained marine model is registered and in use."
        : "Objects are located by classical image processing. Labels are suggestions from shape rules until a trained model is registered."}</p>
      ${kv(engineFacts(m))}
      <div class="modal-actions"><a class="btn btn-sm" href="#/settings?tab=model">Open engine settings</a></div>`);
  }
  $("#chip-model").addEventListener("click", showEngine);

  /* ============================================== analyze 1: add a sample = */
  const dz = $("#dropzone"), fi = $("#file-input"), fim = $("#file-input-multi");
  dz.addEventListener("click", (e) => { if (!e.target.closest(".btn")) fi.click(); });   // the buttons inside serve the keyboard
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("is-over"); }));
  dz.addEventListener("drop", (e) => { const f = Array.from(e.dataTransfer.files || []); if (f.length) handleFiles(f); });
  $("#btn-upload").addEventListener("click", () => fi.click());
  $("#btn-multi").addEventListener("click", () => fim.click());
  fi.addEventListener("change", () => { const f = Array.from(fi.files || []); if (f.length) handleFiles(f); fi.value = ""; });
  fim.addEventListener("change", () => { const f = Array.from(fim.files || []); if (f.length) handleFiles(f); fim.value = ""; });
  $("#btn-camera").addEventListener("click", () => { $("#camera-panel").hidden = false; live.prepare(); $("#camera-panel").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" }); });
  $("#camera-close").addEventListener("click", async () => { await live.stop(); $("#camera-panel").hidden = true; });
  $("#res-new").addEventListener("click", () => { showStage("upload"); loadRecents(); });
  $("#res-report").addEventListener("click", () => { if (state.sample) generateReport(state.sample.sample_id); });
  $("#meta-form").addEventListener("submit", (e) => e.preventDefault());

  function showStage(which) {
    $("#stage-upload").hidden = which !== "upload";
    $("#stage-processing").hidden = which !== "processing";
    $("#stage-result").hidden = which !== "result";
  }
  function loadAnalyze() { if (!$("#stage-upload").hidden) loadRecents(); }

  async function loadRecents() {
    try {
      const l = await api.get("/api/samples?status=completed&page_size=6");
      $("#recents").hidden = !l.items.length;
      $("#recent-grid").innerHTML = l.items.map((s) => `<a class="recent" href="#/results?sample=${q(s.sample_id)}">
        ${s.thumbnail_url ? `<img src="${escapeHtml(s.thumbnail_url)}" alt="" loading="lazy">` : `<span class="recent-ph"></span>`}
        <span class="recent-meta"><b class="mono">${escapeHtml(s.sample_id)}</b>
          <span class="muted small">${fmt.date(s.created_at)}${s.location ? `, ${escapeHtml(s.location)}` : ""}</span>
          <span class="small">${plural(s.total, "object")}</span></span></a>`).join("");
    } catch (_) { $("#recents").hidden = true; }
  }

  function metaForm(batchId) {
    const fd = new FormData();
    new FormData($("#meta-form")).forEach((v, k) => { const s = String(v).trim(); if (s) fd.append(k, s); });
    if (batchId) fd.append("batch_id", batchId);
    return fd;
  }

  /* Sample details are optional, but a value that is filled in has to be a
     number in range. The first field that is not gets the focus. */
  function metaValid() {
    const bad = $("#meta-form :invalid");
    if (!bad) return true;
    const fold = bad.closest("details");
    if (fold) fold.open = true;
    const label = $(`label[for="${bad.id}"]`);
    toast("Check the sample details", `${label ? label.textContent : "A value"}: ${bad.validationMessage}`, "warn");
    bad.focus();
    return false;
  }

  function handleFiles(files) {
    const imgs = files.filter((f) => /^image\//.test(f.type) || /\.(jpe?g|png|tiff?|bmp|webp)$/i.test(f.name));
    if (!imgs.length) { toast("No images in that selection", "Use JPG, PNG, TIFF, BMP or WEBP.", "warn"); return undefined; }
    if (!metaValid()) return undefined;
    return imgs.length === 1 ? analyse(imgs[0]).catch(() => {}) : runBatch(imgs);
  }

  function renderSteps(stages) {
    $("#proc-steps").innerHTML = STEP_ORDER.map((id) => {
      const st = (stages || []).find((s) => s.stage === id) || { status: "pending" };
      const cls = st.status === "done" ? "is-done" : st.status === "running" ? "is-running" : st.status === "failed" ? "is-failed" : "";
      const mark = st.status === "done" ? icon("check") : st.status === "failed" ? icon("x") : `<i class="step-dot"></i>`;
      return `<li class="${cls}"><span class="mark">${mark}</span><span>${escapeHtml(STEP_LABELS[id])}</span></li>`;
    }).join("");
  }
  function uploadError(title, text) {
    showStage("upload");
    const box = $("#analysis-error");
    box.hidden = false;
    box.innerHTML = `<b>${escapeHtml(title)}.</b> ${escapeHtml(text || "")}`;
    box.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
  }

  async function analyse(file, opts = {}) {
    $("#analysis-error").hidden = true;
    showStage("processing");
    if (!opts.batchId) $("#proc-title").textContent = "Analyzing sample";
    $("#proc-sub").textContent = file.name || "";
    renderSteps([]);
    let started;
    try {
      const fd = metaForm(opts.batchId);
      fd.append("file", file, file.name || "capture.png");
      started = await api.post("/api/analysis/upload", fd);
    } catch (err) {
      const f = friendly(err);
      uploadError(f.title, f.text);
      throw err;
    }
    if (started.status === "completed" && started.result) {
      showResult(started.result, { animate: true });
      return started.result;
    }
    if (started.status === "failed") {
      uploadError("The analysis could not be completed", started.error_message || "");
      return null;
    }
    return poll(started.sample_id);
  }

  function poll(sampleId) {
    clearInterval(state.pollTimer);
    const t0 = Date.now();
    return new Promise((resolve) => {
      const tick = async () => {
        let p;
        try { p = await api.get(`/api/analysis/${sampleId}/progress`); }
        catch (err) {
          clearInterval(state.pollTimer);
          const f = friendly(err); uploadError(f.title, f.text);
          resolve(null); return;
        }
        // show the steps at a readable pace even when the analysis itself took 300 ms
        const allowed = Math.max(1, Math.floor((Date.now() - t0) / (reduceMotion ? 1 : 260)));
        renderSteps(p.stages.map((s, i) => (p.status !== "failed" && i > allowed && s.status === "done")
          ? { ...s, status: i === allowed + 1 ? "running" : "pending" } : s));
        if (p.status === "completed" && allowed >= STEP_ORDER.length) {
          clearInterval(state.pollTimer); showResult(p.result, { animate: true }); resolve(p.result);
        } else if (p.status === "failed") {
          clearInterval(state.pollTimer);
          uploadError("The analysis could not be completed", p.error_message || "");
          resolve(null);
        }
      };
      tick(); state.pollTimer = setInterval(tick, 300);
    });
  }

  async function runBatch(files) {
    const id = `B${Date.now().toString(36).toUpperCase()}`;
    state.batch = { id, total: files.length, done: 0, cancelled: false };
    $("#batch-line").hidden = false;
    $("#proc-title").textContent = `Analyzing ${files.length} images`;
    const bar = () => { $("#batch-fill").style.width = `${(state.batch.done / state.batch.total) * 100}%`;
                        $("#batch-text").textContent = `${state.batch.done} / ${state.batch.total}`; };
    bar();
    for (const f of files) {
      if (state.batch.cancelled) break;
      try { await analyse(f, { batchId: id }); } catch (_) { /* summarised below */ }
      state.batch.done += 1; bar();
    }
    $("#batch-line").hidden = true;
    try {
      const b = await api.get(`/api/analysis/batch/${id}`);
      toast("Batch finished", `${b.processed} of ${b.images} analyzed, ${plural(b.total_organisms, "object")}`, b.failed ? "warn" : "ok");
      showBatch(b);
    } catch (_) { /* nothing was uploaded */ }
  }
  $("#batch-cancel").addEventListener("click", () => { if (state.batch) { state.batch.cancelled = true; toast("Batch cancelled", "Images already uploaded will still finish.", "warn"); } });

  function showBatch(b) {
    openModal(`<h3>Batch <span class="mono">${escapeHtml(b.batch_id)}</span></h3>
      <ul class="statline">${[["images", b.images], ["analyzed", b.processed], ["failed", b.failed],
        ["objects", b.total_organisms], ["unknown", b.unknown], ["to review", b.requires_review]]
        .map(([k, v]) => `<li><b class="num">${fmt.num(v)}</b> ${k}</li>`).join("")}</ul>
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Sample</th><th>Status</th><th class="num">Objects</th><th>Image quality</th></tr></thead>
      <tbody>${b.samples.map((s) => `<tr class="is-clickable" data-sample="${escapeHtml(s.sample_id)}"><td class="mono">${escapeHtml(s.sample_id)}</td><td>${escapeHtml(s.status)}</td>
        <td class="num">${s.total}</td><td>${escapeHtml((s.quality_grade || "").toLowerCase() || "not assessed")}</td></tr>`).join("")}</tbody></table></div>`);
    $$("#modal-body tr[data-sample]").forEach((tr) => tr.addEventListener("click", () => go(`#/results?sample=${q(tr.dataset.sample)}`)));
  }

  /* =========================================== analyze 3: what was found = */
  function showResult(d, opts = {}) {
    state.sample = d;
    showStage("result");
    $("#res-title").textContent = d.sample_id;
    $("#res-sub").textContent = `Analyzed ${fmt.dateTime(d.created_at)} in ${fmt.ms(d.processing_time_ms)}. ${d.location ? `Location: ${d.location}.` : "Location not recorded."}`;
    $("#res-details").href = `#/results?sample=${q(d.sample_id)}`;
    workbench($("#res-body"), d, { key: "analyze", animate: opts.animate });
    loadReviewCount();
  }

  /* ============================================================ workbench = */
  function countsOf(d) {
    const b = d.boundary || {};
    return { b,
      known: (b.KNOWN || 0) + (b.KNOWN_LOW_CONFIDENCE || 0),
      unusual: (b.VISUAL_NOVELTY || 0) + (b.RECURRING_NOVELTY || 0) + (b.POTENTIAL_OOD || 0),
      review: (b.UNCERTAIN || 0) + (b.UNRESOLVED || 0) + (b.INSUFFICIENT_QUALITY || 0) };
  }

  function evidencePanel(d) {
    const { b } = countsOf(d), total = d.counts.total;
    if (!total) {
      return `<section class="panel panel-lead"><p class="bignum"><span class="display">0</span><span>objects detected</span></p>
        <p class="muted small">Nothing in this image stood out from its background. If organisms are visible to you, check focus and contrast, then analyze it again.</p></section>`;
    }
    const present = KB_ORDER.filter((k) => b[k]);
    const lead = present.slice().sort((x, y) => b[y] - b[x])[0];
    return `<section class="panel panel-lead" data-lead="${lead || ""}">
      <p class="bignum"><span class="display">${fmt.num(total)}</span><span>${total === 1 ? "object" : "objects"} detected</span></p>
      ${present.length ? `<div class="kbbar" role="img" aria-label="${escapeHtml(present.map((k) => `${b[k]} ${assessOf(k).short}`).join(", "))}">
        ${present.map((k) => `<i style="flex:${b[k]};background:${KB[k]}"></i>`).join("")}</div>
      <ul class="kbkey">${present.map((k) => `<li><button type="button" data-status="${k}" aria-pressed="false" title="Show only these on the image">
        <i style="background:${KB[k]}"></i><b class="num">${b[k]}</b><span>${escapeHtml(assessOf(k).short)}</span></button></li>`).join("")}</ul>
      <p class="muted small" data-role="kb-text">${escapeHtml(assessOf(lead).text)}</p>` : ""}
    </section>`;
  }

  function insightsPanel(d) {
    const { unusual, review, b } = countsOf(d), items = [];
    if (d.duplicate_of) {
      items.push({ tone: "info", title: "Same image as an earlier sample",
        text: `This file was already analyzed as ${d.duplicate_of}, so it is not counted as a new observation.`,
        href: `#/results?sample=${q(d.duplicate_of)}`, label: "Open the first one" });
    } else if (review) {
      items.push({ tone: "review", title: `${plural(review, "object")} waiting for review`,
        text: b.UNRESOLVED ? "A person has to verify a few observations before new ones can be compared with them."
                           : "The evidence was not enough to settle these.",
        href: `#/review?sample=${q(d.sample_id)}`, label: "Review these" });
    }
    if (unusual) {
      items.push({ tone: "novel", title: plural(unusual, "unusual pattern"),
        text: "These do not closely match the verified reference library.", href: "#/discover", label: "See on the map" });
    }
    if (!items.length) return "";
    return `<section class="panel"><ul class="insights">${items.map((it) => `<li class="insight tone-${it.tone}">
      <div><b>${escapeHtml(it.title)}</b><p>${escapeHtml(it.text)}</p></div>
      <a class="btn btn-sm" href="${it.href}">${escapeHtml(it.label)}</a></li>`).join("")}</ul></section>`;
  }

  function compositionPanel(d) {
    const rows = d.organism_table || [];
    if (!rows.length) return "";
    const classes = Object.fromEntries(((state.status && state.status.classes) || []).map((c) => [c.name, c]));
    const src = d.model.classification_source;
    const note = src === "demo_heuristic" ? "Labels are suggestions from shape rules. No trained model is registered."
      : src === "demo_unknown_only" ? "Labelling is switched off in Settings, so every object is recorded as unidentified."
      : src === "cnn_classifier" ? `Labels come from the trained classifier ${escapeHtml(d.model.name || "")}. It knows only its own classes, so an organism of any other kind is given the closest one.` : "";
    return `<section class="panel"><div class="panel-head"><h2>Composition</h2></div>
      <div class="table-wrap"><table class="data-table compact"><thead><tr><th>Organism</th><th class="num">Count</th><th class="num">Share</th><th class="num" title="Mean confidence of the labels in this row">Confidence</th></tr></thead>
      <tbody>${rows.map((r) => {
        const c = classes[r.organism];
        const taxon = c && c.known && r.organism !== "Other" && c.group && c.group !== r.organism ? c.group : "";
        return `<tr><td><span class="class-dot" style="background:${r.color}"></span>${escapeHtml(r.organism)}${taxon ? ` <span class="taxon">${escapeHtml(taxon)}</span>` : ""}</td>
          <td class="num">${r.count}</td><td class="num">${r.percentage}%</td><td class="num">${fmt.conf(r.avg_confidence)}</td></tr>`;
      }).join("")}</tbody></table></div>
      ${note ? `<p class="muted small panel-note">${note}</p>` : ""}</section>`;
  }

  function qualityPanel(d) {
    const qy = d.image_quality;
    if (!qy) return "";
    const word = { ACCEPTABLE: "Acceptable", MARGINAL: "Marginal", POOR: "Poor" }[qy.grade] || qy.grade;
    const tone = qy.grade === "ACCEPTABLE" ? "ok" : qy.grade === "MARGINAL" ? "mid" : "low";
    return `<section class="panel"><div class="panel-head"><h2>Image quality</h2><span class="grade grade-${tone}">${escapeHtml(word)}</span></div>
      <div class="meters">${Object.entries(qy.scores).map(([k, v]) => {
        if (v === null || v === undefined) {   // a measure that does not apply to this image
          const why = (qy.not_rated && qy.not_rated[k]) || "not rated";
          return `<div class="meter is-na" title="${escapeHtml(sentence(why))}"><span class="k">${escapeHtml(k)}</span><span class="bar"></span><span class="v">n/a</span></div>`;
        }
        const c = v >= 0.6 ? "" : v >= 0.35 ? "is-warn" : "is-bad";
        return `<div class="meter ${c}"><span class="k">${escapeHtml(k)}</span><span class="bar"><i style="width:${(v * 100).toFixed(0)}%"></i></span><span class="v">${(v * 100).toFixed(0)}%</span></div>`;
      }).join("")}</div>
      ${qy.issues.length ? `<ul class="plain-list">${qy.issues.map((i) => `<li>${escapeHtml(sentence(i))}</li>`).join("")}</ul>` : ""}
      ${d.domain_shift && d.domain_shift.band ? `<p class="muted small panel-note">${escapeHtml(d.domain_shift.recommendation)}</p>` : ""}</section>`;
  }

  function comparisonPanel(d) {
    const c = d.comparison;
    if (!c || !c.rows || !c.rows.length) return "";
    return `<section class="card"><div class="panel-head"><h2>Compared with the previous sample</h2>
        <button class="btn btn-sm btn-ghost" type="button" data-role="changed">What changed</button></div>
      <p class="muted small">${escapeHtml(c.previous_sample_id)}, ${fmt.date(c.previous_date)}, ${c.same_location ? "same location" : "a different location"}</p>
      <div class="table-wrap"><table class="data-table compact"><thead><tr><th>Organism</th><th class="num">Before</th><th class="num">Now</th><th class="num">Change</th></tr></thead>
      <tbody>${c.rows.map((r) => `<tr><td><span class="class-dot" style="background:${r.color}"></span>${escapeHtml(r.organism)}${r.new_observation ? ` <span class="mini-chip">new here</span>` : ""}</td>
        <td class="num">${r.previous}</td><td class="num">${r.current}</td><td class="num ${r.change > 0 ? "up" : r.change < 0 ? "down" : ""}">${r.change > 0 ? "+" : ""}${r.change}</td></tr>`).join("")}</tbody></table></div>
      <p class="muted small panel-note">A difference between two frames, not an ecological conclusion.</p></section>`;
  }

  function recurringPanel(d) {
    const hits = (d.unknown_observations || []).filter((u) => u.match_count);
    if (!hits.length) return "";
    return `<section class="card"><div class="panel-head"><h2>Recurring patterns</h2></div>
      <ul class="plain-list">${hits.map((u) => `<li>Seen ${plural(u.match_count, "time")} before, best match ${u.best_similarity_pct}%. ${escapeHtml(sentence(u.wording))}</li>`).join("")}</ul>
      <p class="muted small panel-note">Looking alike is not proof of being the same organism.</p></section>`;
  }

  function detailsPanel(d) {
    const env = d.environmental ? Object.entries(d.environmental).filter(([, v]) => v != null) : [];
    const ENV = { temperature_c: "Temperature (°C)", ph: "pH", salinity_ppt: "Salinity (ppt)", dissolved_oxygen_mgl: "Dissolved oxygen (mg/L)", turbidity_ntu: "Turbidity (NTU)", depth_m: "Depth (m)" };
    return `<details class="disclose panel-disclose"><summary>Sample details and provenance</summary>
      ${kv([["Sample", d.sample_id, true], ["Analyzed", fmt.dateTime(d.created_at)],
        ["Collected", d.collected_at ? fmt.dateTime(d.collected_at) : "Not recorded"], ["Location", d.location || "Not recorded"],
        ["Coordinates", d.latitude != null ? `${d.latitude}, ${d.longitude}` : "Not recorded"],
        ["Sample type", d.sample_type || "Not recorded"], ["Instrument", d.image_source || "Not recorded"],
        ["Analyst", d.analyst || "Not recorded"], ["Engine", engineOfSample(d.model)], ["Engine version", d.model.version, true],
        ...(d.model.classification_source === "cnn_classifier" ? [["Image read as", d.frame_mode === "single" ? "One organism (whole image classified)" : "Several organisms (each located, then classified)"]] : []),
        ["Visual features", d.model.feature_version, true], ["Image file", d.images.original_filename || "Not recorded"],
        ["SHA-256", d.images.checksum_sha256 ? `${d.images.checksum_sha256.slice(0, 16)}…` : "Not recorded", true],
        ["Verified objects", `${d.verified_count || 0} of ${d.counts.total}`]])}
      <h4>Water parameters</h4>
      ${env.length ? kv(env.map(([k, v]) => [ENV[k] || k, v])) : `<p class="muted small">None recorded for this sample.</p>`}
      ${d.assessment ? `<p class="muted small panel-note">${escapeHtml(d.assessment.disclaimer)}</p>` : ""}
    </details>`;
  }

  const thumb = (x) => `<button class="thumb ${x.is_unknown ? "is-unknown" : ""}" type="button" data-det="${x.id}" data-status="${x.boundary_status || ""}">
      <img src="${escapeHtml(x.crop_url)}" alt="${escapeHtml(x.display_label)}" loading="lazy">
      <span class="tm"><span class="class-dot" style="background:${x.color}"></span>${escapeHtml(x.display_label)}</span></button>`;

  /* Renders one analysed sample into `root` and wires the image, the evidence
     bar, the object strip and the tables to each other. */
  function workbench(root, d, opts = {}) {
    const key = opts.key || "results";
    if (state.viewers[key]) { state.viewers[key].destroy(); state.viewers[key] = null; }
    const crops = (d.detections || []).filter((x) => x.crop_url);
    root.innerHTML = `
      <div class="bench">
        <div class="bench-main">
          <figure data-role="viewer"></figure>
          ${crops.length ? `<section class="strip"><div class="strip-head"><h2>Objects</h2><span class="muted small">Select one to see its evidence</span></div>
            <div class="thumbs">${crops.map(thumb).join("")}</div></section>` : ""}
          ${opts.full ? comparisonPanel(d) + recurringPanel(d) : ""}
        </div>
        <aside class="bench-side">
          ${evidencePanel(d)}${insightsPanel(d)}${compositionPanel(d)}${qualityPanel(d)}
          ${opts.full ? detailsPanel(d) : ""}
        </aside>
      </div>
      ${opts.full ? `
      <details class="disclose wide"><summary>Knowledge boundary: every object</summary>
        <p class="small">Each object is measured against the verified reference library: label confidence, prediction margin, similarity to verified observations, distance to the class prototype and how crowded its neighbourhood is.</p>
        <p class="policy-note">Only observations verified by a person act as reference material. Unverified predictions never do.</p>
        <div class="table-wrap"><table class="data-table"><thead><tr><th class="num">No.</th><th>Label</th><th class="num">Confidence</th><th>Assessment</th><th>Verification</th></tr></thead>
        <tbody>${(d.detections || []).map((x) => `<tr class="is-clickable" data-det="${x.id}" tabindex="0"><td class="num">${x.index + 1}</td>
          <td><span class="class-dot" style="background:${x.color}"></span>${escapeHtml(x.display_label)}</td>
          <td class="num">${x.confidence_pct}%</td><td><span class="kb-dot" style="background:${KB[x.boundary_status] || KB.UNRESOLVED}"></span>${escapeHtml(assessOf(x.boundary_status).short)}</td>
          <td>${escapeHtml(V_NAMES[x.verification_state] || "")}</td></tr>`).join("") || `<tr><td colspan="5" class="td-empty">No objects were detected in this image.</td></tr>`}</tbody></table></div>
      </details>
      <details class="disclose wide" id="analytics-disclose"><summary>Analytics across all samples</summary>
        <div class="charts-grid">
          <figure class="chart-card"><figcaption>Organism distribution</figcaption><div class="chart-box"><canvas id="ch-dist"></canvas></div></figure>
          <figure class="chart-card"><figcaption>Objects over time</figcaption><div class="chart-box"><canvas id="ch-time"></canvas></div></figure>
          <figure class="chart-card"><figcaption>Unknown objects over time</figcaption><div class="chart-box"><canvas id="ch-unknown"></canvas></div></figure>
          <figure class="chart-card"><figcaption>Confidence distribution</figcaption><div class="chart-box"><canvas id="ch-conf"></canvas></div></figure>
        </div>
      </details>` : ""}`;

    const thumbs = $$(".thumb", root);
    // a tile is dimmed when its box is hidden by the confidence slider, or when
    // an assessment is picked in the evidence bar and the tile is not one of those
    let shown = null, picked = null;
    const dimThumbs = () => thumbs.forEach((t) => t.classList.toggle("is-dim",
      (shown && !shown.has(Number(t.dataset.det))) || (!!picked && t.dataset.status !== picked)));
    const viewer = new window.OIViewer($('[data-role="viewer"]', root), {
      onSelect: (id) => showDetection(id),
      onHover: (id) => thumbs.forEach((t) => t.classList.toggle("is-hot", Number(t.dataset.det) === id)),
      onFilter: (ids) => { shown = new Set(ids); dimThumbs(); },
    });
    viewer.setSample(d, { animate: !!opts.animate && !reduceMotion });
    state.viewers[key] = viewer;

    thumbs.forEach((t) => {
      const id = Number(t.dataset.det);
      t.addEventListener("click", () => showDetection(id));
      t.addEventListener("mouseenter", () => viewer.highlight(id));
      t.addEventListener("mouseleave", () => viewer.highlight(null));
      t.addEventListener("focus", () => viewer.highlight(id));
      t.addEventListener("blur", () => viewer.highlight(null));
    });
    const lead = ($(".panel-lead", root) || {}).dataset ? $(".panel-lead", root).dataset.lead : "";
    $$(".kbkey button", root).forEach((btn) => btn.addEventListener("click", () => {
      const on = btn.getAttribute("aria-pressed") !== "true";
      $$(".kbkey button", root).forEach((x) => x.setAttribute("aria-pressed", "false"));
      btn.setAttribute("aria-pressed", String(on));
      picked = on ? btn.dataset.status : null;
      viewer.setStatusFilter(picked);
      dimThumbs();
      const txt = $('[data-role="kb-text"]', root);
      if (txt) txt.textContent = assessOf(picked || lead).text;
    }));
    $$("tr[data-det]", root).forEach((tr) => {
      const open = () => showDetection(Number(tr.dataset.det));
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
    });
    const ch = $('[data-role="changed"]', root);
    if (ch) ch.addEventListener("click", () => showChanged(d.sample_id));
    const an = $("#analytics-disclose", root);
    if (an) {
      an.addEventListener("toggle", function () { if (this.open) loadCharts(); });
      if (opts.analytics) { an.open = true; setTimeout(() => an.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" }), 120); }
    }
    return viewer;
  }

  /* ------------------------------------------- one object, with its "Why?" */
  async function showDetection(id) {
    let d;
    try { d = await api.get(`/api/discovery/observation/${id}`); }
    catch (err) { const f = friendly(err); toast("That object could not be opened", f.title, "danger"); return; }
    openModal(`
      <h3><span class="class-dot" style="background:${d.color}"></span>${escapeHtml(d.display_label)}
        <span class="muted small">${d.verified ? "verified label" : "suggested label"}</span></h3>
      <div class="modal-grid">
        <div><img id="det-crop" class="det-crop" alt="Detected object" hidden>
          <p class="muted small">${escapeHtml(d.sample.sample_id)}, object ${d.index + 1}</p></div>
        <div>
          ${assessBlock(d.boundary_status)}
          ${kv([["Confidence", `${d.confidence_pct}%`], ["Verification", V_NAMES[d.verification_state] || d.verification_state]])}
          ${d.knowledge ? `<details class="disclose sub"><summary>Why?</summary>${evidenceHtml(d.knowledge)}</details>` : ""}
          ${d.neighbours && d.neighbours.length ? `<details class="disclose sub"><summary>Similar observations (${d.neighbours.length})</summary>
            <div class="neighbours">${d.neighbours.slice(0, 5).map(neighbour).join("")}</div>
            <p class="policy-note">Looking alike is not proof of being the same organism.</p></details>` : ""}
          <div class="modal-actions"><a class="btn btn-sm btn-primary" href="#/review?focus=${d.id}">Review this object</a>
            <a class="btn btn-sm btn-ghost" href="#/results?sample=${q(d.sample.sample_id)}">Open its sample</a></div>
        </div>
      </div>`, { wide: true });
    setSrc($("#det-crop"), d.crop_url);
    $$("#modal-body .nb").forEach((el) => el.addEventListener("click", () => showDetection(Number(el.dataset.id))));
  }
  const neighbour = (n) => `<button class="nb" type="button" data-id="${n.id}" title="Open this observation">${n.crop_url ? `<img src="${escapeHtml(n.crop_url)}" alt="">` : "<span></span>"}
      <span class="meta"><b>${escapeHtml(n.label)}</b><span>${escapeHtml(n.sample_id)}${n.verified ? ", verified" : ""}</span></span>
      <span class="sim num" title="Visual similarity">${(n.similarity * 100).toFixed(0)}%</span></button>`;

  function evidenceHtml(k) {
    const s = k.signals || {};
    const sig = (label, value, sub) => `<div class="signal"><span class="k">${label}</span><span class="v num">${value}</span>${sub ? `<span class="sub">${sub}</span>` : ""}</div>`;
    return `<div class="evidence">
      <div class="signals">
        ${sig("Confidence", fmt.pct(s.confidence, 0))}
        ${sig("Similarity to verified", s.reference_similarity != null ? fmt.pct(s.reference_similarity, 0) : "none", s.reference_label ? `nearest: ${escapeHtml(s.reference_label)}` : "nothing verified yet")}
        ${sig("Novelty", k.novelty != null ? fmt.pct(k.novelty, 0) : "not measured")}
        ${sig("Neighbourhood density", s.neighbour_density != null ? fmt.pct(s.neighbour_density, 0) : "not measured")}
      </div>
      <ul class="checks">${k.checks.map((c) => `<li class="${c.passed ? "is-ok" : "is-fail"}">${icon(c.passed ? "check" : "x")}<span>${escapeHtml(c.label)}</span><span class="detail">${escapeHtml(c.detail)}</span></li>`).join("")}</ul>
      <p class="muted small">${escapeHtml(k.reason)}</p>
      <p class="policy-note">Knowledge boundary: <b>${escapeHtml(k.status_label)}</b>. ${escapeHtml(k.reference_policy)}</p>
    </div>`;
  }

  async function showChanged(sampleId) {
    let w;
    try { w = await api.get(`/api/analytics/what-changed${sampleId ? `?sample_id=${q(sampleId)}` : ""}`); }
    catch (err) { const f = friendly(err); toast("The comparison is unavailable", f.title, "danger"); return; }
    if (!w.available || !w.items.length) {
      openModal(`<h3>What changed</h3><div class="empty"><strong>Nothing to report</strong><span>${escapeHtml(w.message || "This sample does not differ from the previous one.")}</span></div>`);
      return;
    }
    openModal(`<h3>What changed since <span class="mono">${escapeHtml(w.previous_sample_id)}</span></h3>
      <p class="muted small">${w.same_location ? "Both samples are from the same location." : "The samples are from different locations, so their counts are not directly comparable."}</p>
      <ul class="plain-list spaced">${w.items.map((it) => `<li>${escapeHtml(sentence(it.text))}</li>`).join("")}</ul>
      <p class="policy-note">${escapeHtml(w.note || "")}</p>`);
  }

  /* ============================================================= RESULTS = */
  const pickerLabel = (s) => `${s.sample_id}  (${fmt.date(s.created_at)}${s.location ? `, ${s.location}` : ""})`;

  async function loadResults(params = new URLSearchParams()) {
    const picker = $("#results-picker"), body = $("#results-body");
    let list;
    try { list = await api.get("/api/samples?status=completed&page_size=100"); }
    catch (err) { showError(body, err, () => loadResults(params)); return; }
    if (!list.items.length) {
      picker.innerHTML = `<option value="">No samples yet</option>`;
      body.innerHTML = `<div class="empty"><strong>No samples yet</strong><span>Results appear here once an image has been analyzed.</span><a class="btn btn-sm btn-primary" href="#/analyze">Analyze an image</a></div>`;
      stepButtons();
      return;
    }
    const want = params.get("sample") || (state.sample && state.sample.sample_id) || list.items[0].sample_id;
    picker.innerHTML = list.items.map((s) => `<option value="${escapeHtml(s.sample_id)}">${escapeHtml(pickerLabel(s))}</option>`).join("");
    if (!list.items.some((s) => s.sample_id === want)) picker.insertAdjacentHTML("afterbegin", `<option value="${escapeHtml(want)}">${escapeHtml(want)}</option>`);
    picker.value = want;
    await renderResult(want, { analytics: params.get("analytics") === "1" });
  }
  function stepButtons() {
    const p = $("#results-picker");
    $("#results-prev").disabled = p.selectedIndex <= 0;
    $("#results-next").disabled = p.selectedIndex < 0 || p.selectedIndex >= p.options.length - 1;
    $("#results-report").disabled = !p.value;
  }
  function stepSample(delta) {
    const p = $("#results-picker"), i = p.selectedIndex + delta;
    if (i < 0 || i >= p.options.length) return;
    p.selectedIndex = i; renderResult(p.value);
  }
  $("#results-picker").addEventListener("change", (e) => renderResult(e.target.value));
  $("#results-prev").addEventListener("click", () => stepSample(-1));
  $("#results-next").addEventListener("click", () => stepSample(1));
  $("#results-report").addEventListener("click", () => { const s = $("#results-picker").value; if (s) generateReport(s); });
  $("#open-browse").addEventListener("click", () => go("#/settings?tab=data"));

  async function renderResult(sid, opts = {}) {
    if (!sid) return;
    const body = $("#results-body");
    body.innerHTML = `<div class="bench"><div class="bench-main"><div class="skeleton skeleton-stage"></div></div>
      <aside class="bench-side"><div class="skeleton skeleton-block"></div><div class="skeleton skeleton-block"></div></aside></div>`;
    stepButtons();
    let d;
    try { d = await api.get(`/api/samples/${q(sid)}`); }
    catch (err) {
      if (err.status === 404) {
        body.innerHTML = `<div class="empty"><strong>That sample no longer exists</strong><span>${escapeHtml(sid)} may have been deleted. Choose another sample above.</span></div>`;
      } else showError(body, err, () => renderResult(sid, opts));
      return;
    }
    if (d.status !== "completed") {
      body.innerHTML = `<div class="empty"><strong>This sample has no result</strong><span>${escapeHtml(d.error_message || `Its status is "${d.status}".`)}</span></div>`;
      return;
    }
    state.sample = d;
    if (currentView() === "results") history.replaceState(null, "", `#/results?sample=${q(sid)}`);
    workbench(body, d, { key: "results", full: true, analytics: opts.analytics });
  }

  async function loadCharts() {
    try {
      const [dist, series, conf] = await Promise.all([
        api.get("/api/analytics/distribution"), api.get("/api/analytics/timeseries?limit=40"),
        api.get("/api/analytics/confidence?bins=10")]);
      Charts.distribution("ch-dist", dist); Charts.countsOverTime("ch-time", series);
      Charts.unknownsOverTime("ch-unknown", series); Charts.confidence("ch-conf", conf);
    } catch (_) { /* each chart shows its own empty state */ }
  }

  /* ============================================================ DISCOVER = */
  const selectedEmpty = `<div class="panel-head"><h2>Selected observation</h2></div>
    <div class="empty slim"><strong>Nothing selected</strong><span>Click a point on the map, or explore a group.</span></div>`;

  async function loadDiscover() {
    let payload;
    try { payload = await api.get("/api/discovery/map"); }
    catch (err) { $("#disc-bench").hidden = true; $("#disc-empty").hidden = false; showError($("#disc-empty"), err, loadDiscover); return; }
    state.mapPayload = payload;
    const counts = payload.status_counts || {};
    const unusual = (counts.VISUAL_NOVELTY || 0) + (counts.RECURRING_NOVELTY || 0) + (counts.POTENTIAL_OOD || 0);
    const verified = (payload.points || []).filter((p) => p.verified).length;
    const cl = payload.clusters || [];
    $("#disc-summary").innerHTML = [[payload.n, "observation", "observations"], [cl.length, "group", "groups"],
      [unusual, "unusual", "unusual"], [verified, "verified reference", "verified references"]]
      .map(([v, one, many]) => `<li><b class="num">${fmt.num(v)}</b> ${v === 1 ? one : many}</li>`).join("");

    if (!payload.available) {
      $("#disc-bench").hidden = true;
      const e = $("#disc-empty"); e.hidden = false; e.className = "empty";
      e.innerHTML = `<strong>Not enough observations to map</strong><span>${escapeHtml(payload.message || "The map appears once a few objects have been analyzed.")}</span><a class="btn btn-sm btn-primary" href="#/analyze">Analyze an image</a>`;
      return;
    }
    $("#disc-empty").hidden = true;
    $("#disc-bench").hidden = false;
    if (!$("#disc-selected").dataset.filled) $("#disc-selected").innerHTML = selectedEmpty;

    $("#cluster-grid").innerHTML = cl.length ? cl.map((c) => `<article class="group ${c.kind === "novelty" ? "is-novel" : ""}">
      <div class="group-head"><h3>${c.kind === "novelty" ? "Recurring unknown" : "Group"} <span class="mono">${escapeHtml(c.code)}</span></h3>
        <span class="muted small">${plural(c.size, "observation")} in ${plural(c.samples, "sample")}</span></div>
      <dl class="group-facts"><div><dt>First seen</dt><dd>${fmt.date(c.first_observed)}</dd></div>
        <div><dt>Last seen</dt><dd>${fmt.date(c.last_observed)}</dd></div>
        <div><dt>Reviewed</dt><dd class="num">${c.reviewed} of ${c.size}</dd></div></dl>
      <p class="muted small">${c.kind === "novelty" ? "Appears repeatedly and does not closely match the verified reference library."
        : `Mostly identified observations${c.dominant_label ? `, chiefly ${escapeHtml(c.dominant_label)}` : ""}.`}</p>
      <button class="btn btn-sm" type="button" data-cluster="${c.cluster_id}">Explore cluster</button></article>`).join("")
      : `<div class="empty slim"><strong>No groups yet</strong><span>The observations are still too spread out to form any.</span></div>`;
    $$("#cluster-grid [data-cluster]").forEach((b) => b.addEventListener("click", () => {
      const first = (payload.points || []).find((p) => p.cluster === Number(b.dataset.cluster));
      if (first && state.map) { state.map.select(first.id); selectObservation(first.id); }
      $(".mapcard").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
    }));
    ensureMap(payload);
  }

  /* The legend lists only the marks that are on the map right now. */
  function mapLegend(payload) {
    const pts = payload.points || [];
    const order = window.OI.CLASS_ORDER;
    const seen = new Map();
    pts.forEach((p) => {
      const name = p.is_unknown ? "Unknown" : p.label;
      if (!seen.has(name)) seen.set(name, p.is_unknown ? window.OI_MAP_RULES.unknownFill : p.color);
    });
    const rank = (n) => { const i = order.indexOf(n); return i < 0 ? 98 : i; };
    const fills = [...seen.keys()].sort((x, y) => rank(x) - rank(y))
      .map((n) => `<span><i style="background:${seen.get(n)}"></i>${escapeHtml(n)}</span>`);
    const rings = KB_ORDER.filter((k) => window.OI_MAP_RULES.ringed(k) && pts.some((p) => p.status === k))
      .map((k) => `<span><i class="ring" style="border-color:${KB[k]}"></i>${escapeHtml(assessOf(k).short)}</span>`);
    const verified = pts.some((p) => p.verified) ? [`<span><i class="verified"></i>Verified</span>`] : [];
    return fills.concat(rings, verified).join("");
  }

  function ensureMap(payload) {
    if (!state.map) {
      state.map = new window.OIDiscoveryMap($("#app-map"), {
        onSelect: (p) => selectObservation(p.id),
        onView: (v) => { $("#map-zoom").textContent = `${Math.round(v.zoom * 100)}%`; },
        onHover: (p, x, y) => {
          const tip = $("#map-tip");
          if (!p) { tip.hidden = true; return; }
          tip.hidden = false;
          tip.style.left = `${Math.max(8, Math.min(x + 14, $("#app-map").clientWidth - 230))}px`;
          tip.style.top = `${Math.max(8, Math.min(y + 14, $("#app-map").clientHeight - 60))}px`;
          tip.innerHTML = `<b>${escapeHtml(p.label)}</b> <span class="num">${fmt.conf(p.confidence)}</span><span>${escapeHtml(p.sample_id)}, ${escapeHtml(assessOf(p.status).short.toLowerCase())}</span>`;
        },
      });
      $$("#disc-bench [data-mapzoom]").forEach((b) => b.addEventListener("click", () => {
        if (b.dataset.mapzoom === "fit") state.map.reset(); else state.map.zoomBy(b.dataset.mapzoom === "in" ? 1.4 : 1 / 1.4);
      }));
    }
    state.map.setData(payload);
    $("#map-legend").innerHTML = mapLegend(payload);
    const ev = payload.explained_variance || [];
    const kept = ev.length ? Math.round((ev[0] + (ev[1] || 0)) * 100) : null;
    $("#map-meta").textContent = `Colour shows the label, an outline marks a group that looks alike.`
      + (kept != null ? ` The map is a flat projection that keeps ${kept}% of the visual variation, so distances are approximate.` : "")
      + (COARSE ? ` Zoom with the buttons, then drag to move.` : ` Drag to move, hold Ctrl and scroll to zoom.`);
  }

  async function selectObservation(id) {
    const box = $("#disc-selected");
    box.dataset.filled = "1";
    box.innerHTML = `<div class="panel-head"><h2>Selected observation</h2></div><div class="skeleton skeleton-block"></div>`;
    let d;
    try { d = await api.get(`/api/discovery/observation/${id}`); }
    catch (err) { box.innerHTML = `<div class="panel-head"><h2>Selected observation</h2></div><div></div>`; showError(box.lastElementChild, err, () => selectObservation(id)); return; }
    box.innerHTML = `<div class="panel-head"><h2>Selected observation</h2></div>
      <div class="obs-top"><img class="obs-crop" id="obs-crop" alt="Selected object" hidden>
        <div>${assessBlock(d.boundary_status)}</div></div>
      ${kv([[d.verified ? "Verified label" : "Suggested label", d.display_label], ["Confidence", `${d.confidence_pct}%`],
            ["Sample", d.sample.sample_id, true], ["Observed", fmt.date(d.sample.created_at)]])}
      ${d.neighbours && d.neighbours.length ? `<h4>Most similar observations, by visual similarity</h4>
        <div class="neighbours">${d.neighbours.slice(0, 4).map(neighbour).join("")}</div>` : ""}
      <div class="modal-actions"><button class="btn btn-sm" id="obs-detail" type="button">See the evidence</button>
        <a class="btn btn-sm btn-ghost" href="#/review?focus=${d.id}">Review</a></div>`;
    setSrc($("#obs-crop"), d.crop_url);
    $$(".nb", box).forEach((el) => el.addEventListener("click", () => { const n = Number(el.dataset.id); if (state.map) state.map.select(n); selectObservation(n); }));
    $("#obs-detail").addEventListener("click", () => showDetection(d.id));
  }
  $("#open-analytics").addEventListener("click", () => go("#/results?analytics=1"));

  /* ============================================================== REVIEW = */
  async function loadReviewCount() {
    try {
      const r = await api.get("/api/reviews/queue?limit=1");
      const pip = $("#review-pip");
      pip.hidden = !r.total; pip.textContent = r.total > 99 ? "99+" : r.total;
      pip.setAttribute("aria-label", `${r.total} waiting`);
    } catch (_) { /* the badge is a convenience */ }
  }

  async function loadReview(arg) {
    let focusId = typeof arg === "number" ? arg : undefined;
    if (arg instanceof URLSearchParams) {
      state.rlSample = arg.get("sample");
      focusId = Number(arg.get("focus")) || undefined;
    }
    const pr = $("#rl-filter").value;
    let r;
    try { r = await api.get(`/api/reviews/queue?limit=60${pr ? `&priority=${pr}` : ""}${state.rlSample ? `&sample_id=${q(state.rlSample)}` : ""}`); }
    catch (err) { showError($("#rl-stage"), err, () => loadReview(arg)); return; }
    state.rlItems = r.items;
    $("#rl-count").innerHTML = `${fmt.num(r.total)} waiting, ${fmt.num(r.verified_total)} verified`
      + (state.rlSample ? ` <button class="mini-chip is-button" id="rl-clear" type="button" title="Show the whole queue">${escapeHtml(state.rlSample)} only ${icon("x")}</button>` : "");
    const clear = $("#rl-clear");
    if (clear) clear.addEventListener("click", () => go("#/review"));
    loadReviewCount();
    const list = $("#rl-list");
    if (!r.items.length && !focusId) {
      list.innerHTML = "";
      $("#rl-stage").innerHTML = `<div class="empty"><strong>Nothing is waiting</strong><span>${pr || state.rlSample ? "No observations match this filter."
        : "Uncertain and unusual observations arrive here on their own after each analysis."}</span><a class="btn btn-sm btn-primary" href="#/analyze">Analyze an image</a></div>`;
      loadHistory();
      return;
    }
    list.innerHTML = r.items.map((d) => `<li class="rl-item" data-id="${d.id}" tabindex="0">${d.crop_url ? `<img src="${escapeHtml(d.crop_url)}" alt="" loading="lazy">` : "<span></span>"}
        <span class="rl-item-text"><b>${escapeHtml(d.label)} <span class="num">${fmt.conf(d.confidence_pct / 100)}</span></b>
          <span><i class="kb-dot" style="background:${KB[d.boundary_status] || KB.UNRESOLVED}"></i>${escapeHtml(assessOf(d.boundary_status).short)}</span></span></li>`).join("");
    $$(".rl-item", list).forEach((li) => {
      const open = () => showReview(Number(li.dataset.id));
      li.addEventListener("click", open);
      li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
    });
    showReview(focusId || r.items[0].id);
    loadHistory();
  }
  $("#rl-filter").addEventListener("change", () => loadReview());
  $("#open-export").addEventListener("click", () => openModal(`<h3>Export verified observations</h3>
    <p>Every observation a person has verified, with its crop path, its label, what the system originally said and where it came from. This is the file to merge into a labelled dataset.</p>
    <p class="policy-note">Nothing retrains on its own. Export, merge, retrain, then evaluate on images the model has not seen.</p>
    <div class="modal-actions"><a class="btn btn-primary btn-sm" href="/api/reviews/export?fmt=csv">${icon("download")}Download CSV</a>
      <a class="btn btn-sm" href="/api/reviews/export?fmt=json">${icon("download")}Download JSON</a></div>`));

  async function showReview(id) {
    $$(".rl-item").forEach((li) => { const on = Number(li.dataset.id) === id; li.classList.toggle("is-on", on); if (on) li.scrollIntoView({ block: "nearest" }); });
    const stage = $("#rl-stage");
    stage.innerHTML = `<div class="skeleton skeleton-block"></div>`;
    let d;
    try { d = await api.get(`/api/discovery/observation/${id}`); }
    catch (err) { showError(stage, err, () => showReview(id)); return; }
    const classes = ((state.status && state.status.classes) || []).filter((c) => c.known).map((c) => c.name);
    const preset = d.verified_label || d.label;          // what the class menu starts on
    stage.innerHTML = `<div class="rl-grid">
      <div class="rl-specimen"><img class="rl-crop" id="rl-crop" alt="Object under review" hidden>
        <p class="muted small">${escapeHtml(d.sample.sample_id)}, object ${d.index + 1}<br>${fmt.dateTime(d.sample.created_at)}<br>${escapeHtml(d.sample.location || "Location not recorded")}</p>
        ${d.trace.source_image ? `<a class="btn btn-sm btn-ghost" href="${escapeHtml(d.trace.source_image)}" target="_blank" rel="noopener">${icon("external")}Whole image</a>` : ""}</div>
      <div>
        ${assessBlock(d.boundary_status)}
        ${kv([["System suggests", d.label], ["Confidence", `${d.confidence_pct}%`], ["Verification", V_NAMES[d.verification_state] || d.verification_state]])}
        ${d.knowledge ? `<details class="disclose sub"><summary>Why?</summary>${evidenceHtml(d.knowledge)}</details>` : ""}
        ${d.neighbours && d.neighbours.length ? `<details class="disclose sub"><summary>Compare with similar observations</summary>
          <div class="neighbours">${d.neighbours.slice(0, 4).map(neighbour).join("")}</div></details>` : ""}
        <div class="rl-decide">
          <div class="field"><label for="rv-label">Class</label>
            <select class="select" id="rv-label">${classes.includes(preset) ? "" : `<option value="" selected disabled>Choose a class</option>`}${classes.map((c) => `<option value="${escapeHtml(c)}"${c === preset ? " selected" : ""}>${escapeHtml(c)}</option>`).join("")}</select></div>
          <div class="rl-verify">
            <button class="btn btn-sm btn-primary" id="rv-primary" data-act="confirm" type="button">Confirm</button>
            <button class="btn btn-sm" data-act="uncertain" type="button">Mark uncertain</button>
            <button class="btn btn-sm btn-danger" data-act="reject" type="button">Reject</button>
            <button class="btn btn-sm btn-ghost" data-act="escalate" type="button">Escalate</button>
            <button class="btn btn-sm btn-ghost" data-act="skip" type="button">Skip</button>
          </div>
          <div class="field"><label for="rv-note">Note</label><input class="input" id="rv-note" maxlength="2000" placeholder="Optional"></div>
          <label class="switch"><input type="checkbox" id="rv-expert"><span class="track"></span>I am reviewing as an expert</label>
        </div>
        <p class="policy-note">Confirming or relabelling adds this observation to the verified reference library. Your name, your role and what the system originally said are recorded with the decision.</p>
        ${d.reviews && d.reviews.length ? `<details class="disclose sub"><summary>Earlier decisions (${d.reviews.length})</summary><ul class="plain-list">${d.reviews.map((r) =>
          `<li>${fmt.dateTime(r.created_at)}, ${escapeHtml(r.reviewer)} (${escapeHtml(r.reviewer_role)}): ${escapeHtml(ACTION_NAMES[r.action] || r.action)}${r.label ? ` as ${escapeHtml(r.label)}` : ""}</li>`).join("")}</ul></details>` : ""}
      </div></div>`;
    setSrc($("#rl-crop"), d.crop_url);
    /* One button for the positive decision. It agrees with the system when the
       chosen class is the suggested one, and records a relabel when it is not,
       so the audit history says which of the two actually happened. */
    const primary = $("#rv-primary"), menu = $("#rv-label");
    const syncPrimary = () => {
      const v = menu.value;
      primary.disabled = !v;
      primary.dataset.act = v && v === d.label ? "confirm" : "relabel";
      primary.textContent = !v ? "Choose a class" : v === d.label ? `Confirm as ${v}` : classes.includes(d.label) ? `Relabel as ${v}` : `Label as ${v}`;
    };
    menu.addEventListener("change", syncPrimary);
    syncPrimary();
    const expert = $("#rv-expert"), escalate = $('[data-act="escalate"]', stage);
    expert.addEventListener("change", () => { escalate.disabled = expert.checked; });
    $$("[data-act]", stage).forEach((b) => b.addEventListener("click", () => submitReview(d.id, b.dataset.act)));
    $$(".nb", stage).forEach((el) => el.addEventListener("click", () => showDetection(Number(el.dataset.id))));
  }

  async function submitReview(id, action) {
    const reviewer = ((state.settings && state.settings.analyst_name) || "").trim();
    if (!reviewer) {
      toast("Add your name first", "It is recorded with every decision. Settings, General, Your name.", "warn");
      go("#/settings?tab=general");
      return;
    }
    const body = { detection_id: id, action, reviewer, note: ($("#rv-note") && $("#rv-note").value) || null,
                   reviewer_role: $("#rv-expert") && $("#rv-expert").checked ? "expert" : "reviewer" };
    if (action === "confirm" || action === "relabel") body.label = $("#rv-label") && $("#rv-label").value;
    try {
      const res = await api.post("/api/reviews", body);
      toast(`${ACTION_NAMES[action] || action}${body.label ? ` as ${body.label}` : ""}`,
            `${plural(res.reference_library_size, "verified reference")} in the library`, "ok");
      const i = state.rlItems.findIndex((x) => x.id === id);
      const next = state.rlItems[i + 1];
      await loadReview(next ? next.id : undefined);
      if (state.map) {
        try {
          state.mapPayload = await api.get("/api/discovery/map");
          state.map.setData(state.mapPayload, { keepView: true });
          $("#map-legend").innerHTML = mapLegend(state.mapPayload);
        } catch (_) { /* the map refreshes on the next visit */ }
      }
    } catch (err) { toast("The decision was not recorded", err.message, "danger"); }
  }

  async function loadHistory() {
    const tbody = $("#rl-history tbody");
    try {
      const data = await api.get("/api/reviews?limit=50");
      tbody.innerHTML = data.items.length ? data.items.map((r) => `<tr><td>${fmt.dateTime(r.created_at)}</td>
        <td>${escapeHtml(r.reviewer)}${r.reviewer_role === "expert" ? ` <span class="mini-chip">expert</span>` : ""}</td><td class="mono">${escapeHtml(r.sample_id || "")}</td>
        <td>${escapeHtml(r.previous_label || "")}</td><td>${escapeHtml(ACTION_NAMES[r.action] || r.action)}</td>
        <td>${escapeHtml(r.label || V_NAMES[r.resulting_state] || "")}</td></tr>`).join("")
        : `<tr><td colspan="6" class="td-empty">No decisions have been recorded yet.</td></tr>`;
    } catch (err) { tbody.innerHTML = `<tr><td colspan="6"></td></tr>`; showError($("td", tbody), err, loadHistory); }
  }

  /* ============================================================= REPORTS = */
  async function loadReports(params = new URLSearchParams()) {
    const tbody = $("#rp-table tbody");
    tbody.innerHTML = `<tr><td colspan="4"><div class="skeleton skeleton-line"></div></td></tr>`;
    try {
      const [reports, samples] = await Promise.all([api.get("/api/reports?limit=100"), api.get("/api/samples?status=completed&page_size=100")]);
      $("#rp-sample").innerHTML = samples.items.length
        ? samples.items.map((s) => `<option value="${escapeHtml(s.sample_id)}">${escapeHtml(pickerLabel(s))}</option>`).join("")
        : `<option value="">No samples yet</option>`;
      if (state.sample && samples.items.some((s) => s.sample_id === state.sample.sample_id)) $("#rp-sample").value = state.sample.sample_id;
      $("#rp-generate").disabled = !samples.items.length;
      if (!reports.items.length) {
        tbody.innerHTML = `<tr><td colspan="4" class="td-empty">No reports yet. Choose a sample above and generate one.</td></tr>`;
        $("#rv-title").textContent = "No report selected"; $("#rv-download").hidden = true;
        $("#rv-frame").innerHTML = `<div class="empty"><strong>No report open</strong><span>Select a report from the list, or generate one for a sample.</span></div>`;
        return;
      }
      tbody.innerHTML = reports.items.map((r) => `<tr class="is-clickable" data-view="${escapeHtml(r.view_url)}" data-id="${escapeHtml(r.report_id)}" data-dl="${escapeHtml(r.download_url)}" tabindex="0">
        <td class="mono">${escapeHtml(r.sample_id || "")}</td><td>${fmt.dateTime(r.generated_at)}</td><td class="num">${fmt.bytes(r.file_size)}</td>
        <td class="row-actions"><button class="btn btn-sm btn-icon btn-ghost" type="button" data-del="${escapeHtml(r.report_id)}" aria-label="Delete report ${escapeHtml(r.report_id)}">${icon("trash")}</button></td></tr>`).join("");
      $$("#rp-table tbody tr").forEach((tr) => {
        const show = () => preview(tr.dataset.id, tr.dataset.view, tr.dataset.dl);
        tr.addEventListener("click", (e) => { if (!e.target.closest("button")) show(); });
        tr.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target === tr) show(); });
      });
      $$("#rp-table [data-del]").forEach((b) => b.addEventListener("click", async (e) => {
        e.stopPropagation();
        if (!await confirmDialog({ title: "Delete this report?", text: "The PDF file is removed. The sample and its analysis stay, and the report can be generated again.", yes: "Delete report" })) return;
        try { await api.del(`/api/reports/${b.dataset.del}`); toast("Report deleted", "", "ok"); loadReports(); }
        catch (err) { toast("The report was not deleted", err.message, "danger"); }
      }));
      const open = params.get("open");
      const row = (open && $(`#rp-table tbody tr[data-id="${CSS.escape(open)}"]`)) || $("#rp-table tbody tr");
      if (row) preview(row.dataset.id, row.dataset.view, row.dataset.dl);
    } catch (err) { tbody.innerHTML = `<tr><td colspan="4"></td></tr>`; showError($("td", tbody), err, () => loadReports(params)); }
  }
  function preview(id, view, dl) {
    $$("#rp-table tbody tr").forEach((tr) => tr.classList.toggle("is-on", tr.dataset.id === id));
    $("#rv-title").textContent = id;
    const b = $("#rv-download"); b.hidden = false; b.href = dl;
    $("#rv-frame").innerHTML = `<iframe src="${escapeHtml(view)}" title="Report ${escapeHtml(id)}"></iframe>`;
  }
  $("#rp-generate").addEventListener("click", () => {
    const s = $("#rp-sample").value;
    if (!s) { toast("There is no sample to report on", "Analyze an image first.", "warn"); return; }
    generateReport(s);
  });
  async function generateReport(sampleId) {
    const btns = [$("#rp-generate"), $("#results-report"), $("#res-report")].filter(Boolean);
    const labels = btns.map((b) => b.textContent);
    btns.forEach((b) => { b.disabled = true; b.innerHTML = `<span class="spinner"></span>Generating`; });
    try {
      const r = await api.post(`/api/reports/${q(sampleId)}`);
      toast("Report generated", `${sampleId}, ${fmt.bytes(r.file_size)}`, "ok");
      go(`#/reports?open=${q(r.report_id)}`);
      return r;
    } catch (err) { const f = friendly(err); toast(f.title, f.text, "danger"); return null; }
    finally { btns.forEach((b, i) => { b.disabled = false; b.textContent = labels[i]; }); }
  }

  /* ============================================================ SETTINGS = */
  const TABS = ["general", "analysis", "model", "data", "system"];
  function selectTab(name) {
    if (!TABS.includes(name)) name = "general";
    $$(".settings-tabs .tab").forEach((t) => { const on = t.dataset.tab === name; t.classList.toggle("is-on", on); t.setAttribute("aria-selected", String(on)); });
    $$(".tabpanel").forEach((p) => { p.hidden = p.dataset.tab !== name; });
    if (name === "model") loadModelPanel();
    if (name === "system") loadSystemPanel();
    if (name === "data") loadDatabase();
  }
  $$(".settings-tabs .tab").forEach((t) => t.addEventListener("click", () => {
    history.replaceState(null, "", `#/settings?tab=${t.dataset.tab}`); selectTab(t.dataset.tab);
  }));
  const bindRange = (id, out) => { const el = $(id); if (el) el.addEventListener("input", (e) => { $(out).textContent = (Number(e.target.value) / 100).toFixed(2); }); };
  ["#s-conf|#s-conf-out", "#s-sim|#s-sim-out", "#k-known|#k-known-out", "#k-unc|#k-unc-out", "#k-unk|#k-unk-out", "#k-dens|#k-dens-out"]
    .forEach((p) => { const [a, b] = p.split("|"); bindRange(a, b); });

  async function loadSettings(params = new URLSearchParams()) {
    const current = $(".settings-tabs .tab.is-on");
    selectTab(params.get("tab") || (current && current.dataset.tab) || "general");
    try {
      const st = await api.get("/api/system/settings");
      state.settings = st;
      const setR = (id, out, v) => { $(id).value = Math.round(v * 100); $(out).textContent = Number(v).toFixed(2); };
      setR("#s-conf", "#s-conf-out", st.confidence_threshold);
      setR("#s-sim", "#s-sim-out", st.similarity_threshold);
      setR("#k-known", "#k-known-out", st.known_similarity);
      setR("#k-unc", "#k-unc-out", st.uncertain_similarity);
      setR("#k-unk", "#k-unk-out", st.unknown_similarity);
      setR("#k-dens", "#k-dens-out", st.density);
      $("#s-topk").value = st.similarity_top_k; $("#s-demo").value = st.demo_classifier;
      $("#k-margin").value = st.margin; $("#k-ref").value = st.min_reference;
      $("#s-analyst").value = st.analyst_name || ""; $("#s-loc").value = st.default_location || ""; $("#s-stype").value = st.default_sample_type || "";
    } catch (err) { const f = friendly(err); toast("The settings could not be loaded", f.title, "danger"); }
  }
  const flash = (sel, ms) => { $(sel).hidden = false; setTimeout(() => { $(sel).hidden = true; }, ms); };
  $("#general-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      state.settings = await api.put("/api/system/settings", { analyst_name: $("#s-analyst").value,
        default_location: $("#s-loc").value, default_sample_type: $("#s-stype").value });
      flash("#g-saved", 2500);
      applySettings(state.settings);
    } catch (err) { toast("The changes were not saved", err.message, "danger"); }
  });
  $("#analysis-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      state.settings = await api.put("/api/system/settings", {
        confidence_threshold: Number($("#s-conf").value) / 100, similarity_threshold: Number($("#s-sim").value) / 100,
        similarity_top_k: Number($("#s-topk").value), demo_classifier: $("#s-demo").value,
        known_similarity: Number($("#k-known").value) / 100, uncertain_similarity: Number($("#k-unc").value) / 100,
        unknown_similarity: Number($("#k-unk").value) / 100, density: Number($("#k-dens").value) / 100,
        margin: Number($("#k-margin").value), min_reference: Number($("#k-ref").value) });
      flash("#a-saved", 3000);
      loadStatus();
    } catch (err) { toast("The changes were not saved", err.message, "danger"); }
  });

  /* Every figure here is read from the model manifest, which the evaluation script writes. */
  const METRIC_NAMES = [["accuracy", "Accuracy"], ["balanced_accuracy", "Balanced accuracy"], ["macro_precision", "Precision, macro"],
    ["macro_recall", "Recall, macro"], ["macro_f1", "F1, macro"], ["weighted_f1", "F1, weighted"],
    ["precision", "Precision"], ["recall", "Recall"], ["f1", "F1"], ["mAP50", "mAP@50"], ["mAP50_95", "mAP@50:95"]];
  function measuredHtml(m) {
    const mt = m.metrics, pct = (v) => `${(v * 100).toFixed(1)}%`;
    const tiles = METRIC_NAMES.filter(([k]) => mt[k] != null)
      .map(([k, name]) => `<div class="signal"><span class="k">${escapeHtml(name)}</span><span class="v num">${pct(mt[k])}</span></div>`).join("");
    const when = mt.measured_at ? fmt.dateTime(mt.measured_at) : "";
    const basis = mt.test_images ? `<p class="muted small panel-note">Measured on ${fmt.num(mt.test_images)} held-out ${escapeHtml(mt.split || "test")} images${when ? `, ${when}` : ""}. These images were not used for training.</p>` : "";
    const per = mt.per_class && Object.keys(mt.per_class).length ? `<details class="disclose sub"><summary>Per class</summary>
      <div class="table-wrap"><table class="data-table compact"><thead><tr><th>Class</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Test images</th></tr></thead>
      <tbody>${Object.entries(mt.per_class).map(([c, v]) => `<tr><td>${escapeHtml(c)}</td><td class="num">${v.precision != null ? pct(v.precision) : ""}</td><td class="num">${v.recall != null ? pct(v.recall) : ""}</td><td class="num">${v.f1 != null ? pct(v.f1) : ""}</td><td class="num">${v.support != null ? fmt.num(v.support) : ""}</td></tr>`).join("")}</tbody></table></div></details>` : "";
    const limits = m.manifest && Array.isArray(m.manifest.limitations) && m.manifest.limitations.length
      ? `<details class="disclose sub"><summary>What these figures do not cover</summary><ul class="plain-list">${m.manifest.limitations.map((t) => `<li>${escapeHtml(t)}</li>`).join("")}</ul></details>` : "";
    // what the app itself shows: a best guess under the model's minimum confidence appears as Unknown
    const mc = mt.min_confidence && mt.min_confidence.test && mt.min_confidence.value > 0 ? mt.min_confidence : null;
    const shown = mc ? `<p class="muted small panel-note" id="measured-shown">These figures count every test image by the model's best guess. In the app a guess under ${Math.round(mc.value * 100)}% confidence is shown as Unknown: ${fmt.num(mc.test.shown_as_unknown)} of the ${fmt.num(mc.test.images)} test images. Of the labels the app does show, ${(mc.test.accuracy_of_those * 100).toFixed(2)}% are right.</p>` : "";
    return `<div class="signals">${tiles}</div>${basis}${shown}${per}${limits}`;
  }

  async function loadModelPanel() {
    const box = $("#model-panel");
    try {
      const m = await api.get("/api/system/model");
      const active = m.mode === "ACTIVE";
      box.innerHTML = `<div class="card">
        <div class="panel-head"><h2>Analysis engine</h2><span class="grade grade-${active ? "ok" : "plain"}">${active ? "Trained model" : "Classical engine"}</span></div>
        <p class="notice${active ? " notice-ok" : ""}">${isClassifier(m) ? `<b>${escapeHtml(m.model_name)} v${escapeHtml(m.model_version)}</b> is registered and in use. It is a classifier: objects are located by classical image processing and the classifier names each one.`
          : active ? `<b>${escapeHtml(m.model_name)} v${escapeHtml(m.model_version)}</b> is registered and in use.`
          : "<b>No trained marine model is registered.</b> Objects are located by classical image processing, and labels are suggestions from shape rules."}</p>
        ${kv([...engineFacts(m).slice(0, 5), ["Registry", m.reason]])}
        <div class="modal-actions"><button class="btn btn-sm" id="btn-reload" type="button">Reload model registry</button>
          <a class="btn btn-sm btn-ghost" href="/api/docs" target="_blank" rel="noopener">${icon("external")}API documentation</a></div>
      </div>
      <div class="card"><div class="panel-head"><h2>Measured accuracy</h2></div>
        ${m.metrics ? measuredHtml(m)
          : `<div class="empty slim"><strong>Not measured</strong><span>Figures appear here only after a validation run on labelled images writes them to the model manifest. Nothing is estimated.</span></div>`}
      </div>`;
      $("#btn-reload").addEventListener("click", async () => {
        try { await api.post("/api/system/model/reload"); toast("Model registry reloaded", "", "ok"); loadModelPanel(); loadStatus(); }
        catch (err) { toast("The registry was not reloaded", err.message, "danger"); }
      });
    } catch (err) { showError(box, err, loadModelPanel); }
  }

  async function loadSystemPanel() {
    const box = $("#system-panel");
    try {
      const s = await api.get("/api/system/status");
      box.innerHTML = `<div class="card"><div class="panel-head"><h2>System</h2></div>
        ${kv([["Application", `${s.app.name} v${s.app.version} (${s.app.environment})`], ["Python", `${s.app.python} on ${s.app.os}`],
           ["Running for", `${Math.floor(s.app.uptime_s / 60)} min`], ["Database", `${s.database.engine}, ${s.database.message}`],
           ["Samples", fmt.num(s.counts.samples)], ["Objects", fmt.num(s.counts.detections)],
           ["Unknown objects", fmt.num(s.counts.unknown_observations)], ["In progress", fmt.num(s.counts.processing)],
           ["Largest upload", `${s.limits.max_upload_mb} MB`], ["Accepted types", s.limits.allowed_extensions.join(", ")]])}
      </div>`;
    } catch (err) { showError(box, err, loadSystemPanel); }
  }

  /* -------------------------------------------------- data: stored samples */
  $("#db-filters").addEventListener("submit", (e) => { e.preventDefault(); state.dbPage = 1; loadDatabase(); });
  $("#db-filters").addEventListener("reset", () => setTimeout(() => { state.dbPage = 1; loadDatabase(); }, 0));
  $("#db-prev").addEventListener("click", () => { if (state.dbPage > 1) { state.dbPage--; loadDatabase(); } });
  $("#db-next").addEventListener("click", () => { if (state.dbPage < state.dbPages) { state.dbPage++; loadDatabase(); } });

  async function loadDatabase() {
    const tbody = $("#db-table tbody");
    tbody.innerHTML = `<tr><td colspan="6"><div class="skeleton skeleton-line"></div></td></tr>`;
    const loc = $("#f-location");
    if (!loc.dataset.filled) {
      try { const l = await api.get("/api/locations"); l.items.forEach((x) => { const o = document.createElement("option"); o.value = x; o.textContent = x; loc.appendChild(o); }); loc.dataset.filled = "1"; } catch (_) { /* optional filter */ }
    }
    const p = new URLSearchParams({ page: String(state.dbPage), page_size: "25", sort: $("#f-sort").value || "newest" });
    [["q", "#f-q"], ["organism", "#f-organism"], ["location", "#f-location"]].forEach(([k, sel]) => { const v = $(sel).value.trim(); if (v) p.set(k, v); });
    let data;
    try { data = await api.get(`/api/samples?${p}`); }
    catch (err) { tbody.innerHTML = `<tr><td colspan="6"></td></tr>`; showError($("td", tbody), err, loadDatabase); return; }
    state.dbPages = data.pages;
    $("#db-total").textContent = plural(data.total, "sample");
    $("#db-pager").hidden = data.pages <= 1;
    $("#db-page").textContent = `Page ${data.page} of ${data.pages}`;
    $("#db-prev").disabled = data.page <= 1; $("#db-next").disabled = data.page >= data.pages;
    if (!data.items.length) { tbody.innerHTML = `<tr><td colspan="6" class="td-empty">No samples match these filters.</td></tr>`; return; }
    tbody.innerHTML = data.items.map((s) => {
      const b = s.boundary || {};
      const unusual = (b.VISUAL_NOVELTY || 0) + (b.RECURRING_NOVELTY || 0) + (b.POTENTIAL_OOD || 0);
      const chips = [s.status !== "completed" ? `<span class="mini-chip">${escapeHtml(s.status)}</span>` : "",
        s.unknown ? `<span class="mini-chip">${s.unknown} unknown</span>` : "",
        unusual ? `<span class="mini-chip is-novel">${unusual} unusual</span>` : "",
        s.duplicate_of ? `<span class="mini-chip">duplicate image</span>` : ""].join("");
      return `<tr class="is-clickable" data-sample="${escapeHtml(s.sample_id)}" tabindex="0">
        <td><span class="cell-sample">${s.thumbnail_url ? `<img src="${escapeHtml(s.thumbnail_url)}" alt="" loading="lazy">` : `<span class="cell-ph"></span>`}<span class="mono">${escapeHtml(s.sample_id)}</span></span></td>
        <td>${fmt.dateTime(s.created_at)}</td><td>${escapeHtml(s.location || "")}</td>
        <td class="num">${s.total}</td><td><span class="chips">${chips}</span></td>
        <td class="row-actions"><button class="btn btn-sm btn-ghost" type="button" data-open="${escapeHtml(s.sample_id)}">Open</button>
          <button class="btn btn-sm btn-icon btn-ghost" type="button" data-del="${escapeHtml(s.sample_id)}" aria-label="Delete sample ${escapeHtml(s.sample_id)}">${icon("trash")}</button></td></tr>`;
    }).join("");
    const open = (sid) => go(`#/results?sample=${q(sid)}`);
    $$("#db-table tbody tr").forEach((tr) => {
      tr.addEventListener("click", (e) => { if (!e.target.closest("button")) open(tr.dataset.sample); });
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target === tr) open(tr.dataset.sample); });
    });
    $$("#db-table [data-open]").forEach((b) => b.addEventListener("click", (e) => { e.stopPropagation(); open(b.dataset.open); }));
    $$("#db-table [data-del]").forEach((b) => b.addEventListener("click", async (e) => {
      e.stopPropagation();
      const sid = b.dataset.del;
      if (!await confirmDialog({ title: "Delete this sample?", text: `${sid}: the image, its crops, its detections and its reports are removed. This cannot be undone.`, yes: "Delete sample" })) return;
      try {
        await api.del(`/api/samples/${q(sid)}`);
        toast("Sample deleted", sid, "ok");
        if (state.sample && state.sample.sample_id === sid) state.sample = null;
        loadDatabase(); loadReviewCount();
      } catch (err) {
        if (err.code === "has_verification_history") toast("This sample is kept", "It carries human review records, and review history is never deleted.", "warn");
        else if (err.code === "busy") toast("This sample is still being analyzed", "Try again when it has finished.", "warn");
        else toast("The sample was not deleted", err.message, "danger");
      }
    }));
  }

  /* ================================================================ live = */
  const live = {
    camera: new window.OICamera(), prepared: false,
    async prepare() {
      if (this.prepared) return;
      this.prepared = true;
      if (!this.camera.supported) {
        $("#live-error").hidden = false;
        $("#live-error").innerHTML = `<b>This browser cannot reach a camera here.</b> On Windows, use Chrome or Edge at http://127.0.0.1. Uploading an image works everywhere.`;
        $("#live-start").disabled = true;
      }
    },
    async start() {
      $("#live-error").hidden = true;
      try {
        await this.camera.start($("#scope-stream"), $("#live-device").value || null);
        $("#scope-empty").hidden = true;
        const ds = await this.camera.devices();
        if (ds.length > 1) { const sel = $("#live-device"); sel.hidden = false;
          sel.innerHTML = ds.map((d, i) => `<option value="${escapeHtml(d.deviceId)}">${escapeHtml(d.label || `Camera ${i + 1}`)}</option>`).join(""); }
        return true;
      } catch (err) {
        $("#live-error").hidden = false;
        $("#live-error").innerHTML = `<b>${escapeHtml(sentence(err.message))}</b> Uploading an image still works.`;
        return false;
      }
    },
    /* Releases the camera and puts the controls back to "not started". */
    async stop() {
      await this.camera.stop($("#scope-stream"));
      $("#scope-empty").hidden = false;
      $("#live-capture").disabled = true; $("#live-stop").disabled = true;
      $("#live-start").disabled = !this.camera.supported;
    },
  };
  $("#live-start").addEventListener("click", async () => {
    const ok = await live.start();
    $("#live-capture").disabled = !ok; $("#live-stop").disabled = !ok; $("#live-start").disabled = ok;
  });
  $("#live-stop").addEventListener("click", () => live.stop());
  $("#live-capture").addEventListener("click", async () => {
    if (!metaValid()) return;
    try {
      const blob = await live.camera.capture($("#scope-stream"));
      await analyse(new File([blob], `capture-${Date.now()}.png`, { type: "image/png" }));
    } catch (err) { toast("The frame was not captured", err.message, "danger"); }
  });
  $("#live-device").addEventListener("change", async () => { if (live.camera.active) await live.start(); });

  /* ================================================================ boot = */
  (async function boot() {
    await loadStatus();
    route();
    loadReviewCount();
    setInterval(loadStatus, 60000);
  })();
})();
