/* OceanInsight — landing page. Every panel below is filled from the live API.
   A panel with nothing to show says so; no number is written into the page
   before the server has supplied it. */
(function () {
  "use strict";
  const { api, fmt, escapeHtml, ASSESS } = window.OI;
  const $ = (s, r = document) => r.querySelector(s);
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const KB = window.OI_KB_COLORS;
  const KB_ORDER = Object.keys(ASSESS);
  const nameOf = (status) => (ASSESS[status] || ASSESS.UNRESOLVED).short;
  const sentence = (s) => { const t = String(s || "").trim(); return t ? t[0].toUpperCase() + t.slice(1) + (/[.!?]$/.test(t) ? "" : ".") : ""; };
  const mark = (ok) => ok
    ? `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>`
    : `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>`;

  /* ---------------------------------------------------------------- nav */
  const nav = $("#site-nav");
  const onScroll = () => nav.classList.toggle("is-scrolled", window.scrollY > 24);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* --------------------------------------------------------- hero video */
  (function heroMedia() {
    const video = $("#hero-video");
    const canvas = $("#hero-canvas");
    if (!video) return;
    if (reduceMotion) { video.remove(); return; } // the poster stays

    let ready = false;
    const fallback = () => {
      if (ready) return;
      ready = true;
      video.remove();
      startCanvasFallback(canvas);
    };
    const markReady = () => {
      if (ready) return;
      ready = true;
      video.classList.add("is-ready");
    };

    // Set the property as well as the attribute: some Chromium builds ignore
    // the parsed `muted` attribute for autoplay policy purposes.
    video.muted = true;
    video.defaultMuted = true;
    video.setAttribute("muted", "");
    const src = document.createElement("source");
    src.src = "/static/assets/media/hero.mp4";
    src.type = "video/mp4";
    src.addEventListener("error", fallback, { once: true });
    video.addEventListener("error", fallback, { once: true });
    video.addEventListener("playing", markReady, { once: true });
    video.addEventListener("timeupdate", () => { if (video.currentTime > 0.1) markReady(); }, { once: true });
    video.appendChild(src);
    video.load();

    const tryPlay = () => {
      const p = video.play();
      if (p && typeof p.catch === "function") p.catch(() => { /* retried on the first gesture, below */ });
    };
    tryPlay();
    // if autoplay was blocked, the first gesture starts it (still muted)
    ["pointerdown", "keydown", "touchstart", "scroll"].forEach((ev) =>
      window.addEventListener(ev, () => { if (!ready && video.isConnected && video.paused) tryPlay(); }, { passive: true }));
    setTimeout(() => { if (!ready && video.isConnected && video.readyState < 2) fallback(); }, 8000);

    if ("IntersectionObserver" in window) {
      new IntersectionObserver((entries) => entries.forEach((e) => {
        if (!video.isConnected) return;
        if (e.isIntersecting) tryPlay(); else video.pause();
      }), { threshold: 0.05 }).observe($(".hero"));
    }
  })();

  function startCanvasFallback(canvas) {
    canvas.hidden = false;
    canvas.classList.add("is-ready");
    const ctx = canvas.getContext("2d");
    const dots = Array.from({ length: 40 }, () => ({
      x: Math.random(), y: Math.random(), r: 8 + Math.random() * 34, vx: (Math.random() - 0.5) * 0.0005 - 0.0004,
      vy: (Math.random() - 0.5) * 0.0003, a: Math.random() * Math.PI, hue: Math.random() < 0.3 ? "75,224,138" : "67,229,196",
      op: 0.06 + Math.random() * 0.18,
    }));
    const resize = () => { const dpr = Math.min(window.devicePixelRatio || 1, 2); canvas.width = canvas.clientWidth * dpr; canvas.height = canvas.clientHeight * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    resize();
    window.addEventListener("resize", resize);
    let raf = 0;
    const draw = () => {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);
      dots.forEach((d) => {
        d.x += d.vx; d.y += d.vy; d.a += 0.002;
        if (d.x < -0.15) d.x = 1.15; if (d.x > 1.15) d.x = -0.15;
        if (d.y < -0.15) d.y = 1.15; if (d.y > 1.15) d.y = -0.15;
        ctx.save(); ctx.translate(d.x * w, d.y * h); ctx.rotate(d.a);
        ctx.strokeStyle = `rgba(${d.hue},${d.op + 0.15})`; ctx.fillStyle = `rgba(${d.hue},${d.op * 0.5})`; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.ellipse(0, 0, d.r * 1.7, d.r * 0.5, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.restore();
      });
      raf = requestAnimationFrame(draw);
    };
    draw();
    document.addEventListener("visibilitychange", () => { if (document.hidden) cancelAnimationFrame(raf); else raf = requestAnimationFrame(draw); });
  }

  /* --------------------------------------------- SEE: illustration canvas */
  function startSeeIllustration() {
    const canvas = $("#see-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    const CL = [["Diatom", "#3ddc84"], ["Copepod", "#4f8ef7"], ["Dinoflagellate", "#b06bff"], ["Cyanobacteria", "#ff8a3d"], ["Unknown", "#ffd43b"]];
    const rnd = (a, b) => a + Math.random() * (b - a);
    const cells = Array.from({ length: 12 }, () => { const c = CL[Math.floor(Math.random() * CL.length)]; const rw = rnd(40, 90); return { x: rnd(80, W - 80), y: rnd(60, H - 60), rw, rh: rw * rnd(0.3, 0.9), a: rnd(0, Math.PI), vx: rnd(-0.18, 0.18), vy: rnd(-0.14, 0.14), va: rnd(-0.002, 0.002), name: c[0], color: c[1] }; });
    let t = 0, raf = 0, running = false;
    const loop = () => {
      t += 1;
      ctx.fillStyle = "#08111a"; ctx.fillRect(0, 0, W, H);
      const g = ctx.createRadialGradient(W * 0.45, H * 0.5, 30, W * 0.5, H * 0.5, W * 0.7);
      g.addColorStop(0, "rgba(28,70,90,0.55)"); g.addColorStop(1, "rgba(6,12,20,0.9)");
      ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
      cells.forEach((c, i) => {
        if (!reduceMotion) { c.x += c.vx; c.y += c.vy; c.a += c.va; }
        if (c.x < 50 || c.x > W - 50) c.vx *= -1;
        if (c.y < 40 || c.y > H - 40) c.vy *= -1;
        ctx.save(); ctx.translate(c.x, c.y); ctx.rotate(c.a);
        ctx.fillStyle = "rgba(120,190,210,0.16)"; ctx.strokeStyle = "rgba(160,220,230,0.55)"; ctx.lineWidth = 1.3;
        ctx.beginPath(); ctx.ellipse(0, 0, c.rw / 2, c.rh / 2, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke(); ctx.restore();
        const appear = reduceMotion ? 1 : Math.min(1, Math.max(0, (t - 30 - i * 12) / 26));
        if (appear <= 0) return;
        const bw = (c.rw + 18) * appear, bh = (Math.max(c.rh, c.rw * 0.5) + 18) * appear;
        ctx.save(); ctx.globalAlpha = appear; ctx.strokeStyle = c.color; ctx.lineWidth = 2;
        ctx.strokeRect(c.x - bw / 2, c.y - bh / 2, bw, bh);
        if (appear > 0.85) {
          // class names only: an illustration carries no confidence figures
          ctx.font = '500 12px "IBM Plex Sans", "Segoe UI", sans-serif';
          const tw = ctx.measureText(c.name).width + 12;
          ctx.fillStyle = c.color; ctx.fillRect(c.x - bw / 2 - 1, c.y - bh / 2 - 19, tw, 18);
          ctx.fillStyle = "#06121b"; ctx.fillText(c.name, c.x - bw / 2 + 5, c.y - bh / 2 - 6);
        }
        ctx.restore();
      });
      if (!reduceMotion) raf = requestAnimationFrame(loop);
    };
    const start = () => { if (running) return; running = true; loop(); };
    if ("IntersectionObserver" in window) new IntersectionObserver((e) => { if (e[0].isIntersecting) start(); }).observe(canvas); else start();
    document.addEventListener("visibilitychange", () => { if (document.hidden) cancelAnimationFrame(raf); else if (running && !reduceMotion) raf = requestAnimationFrame(loop); });
  }

  /* -------------------------------------------------------- data helpers */
  const setFact = (k, v) => { const el = document.querySelector(`[data-fact="${k}"]`); if (el) { el.textContent = v; const ul = el.closest("ul"); if (ul) ul.hidden = false; } };

  async function loadStatus() {
    const chip = $("#nav-status");
    try {
      const s = await api.get("/api/system/status");
      window.OI.refreshSavedPage("/app", s.app.version);
      const active = s.model.mode === "ACTIVE";
      chip.className = "badge badge-ok";
      chip.innerHTML = `<span class="dot"></span>Online`;
      setFact("samples", fmt.num(s.counts.samples));
      setFact("detections", fmt.num(s.counts.detections));
      setFact("unknowns", fmt.num(s.counts.unknown_observations));
      setFact("engine", active ? `${s.model.model_name} v${s.model.model_version}` : "Classical");
    } catch (_) {
      chip.className = "badge badge-danger";
      chip.innerHTML = `<span class="dot"></span>Server unreachable`;
    }
  }

  async function loadSee() {
    startSeeIllustration();
    const set = (k, v) => { const el = document.querySelector(`[data-see="${k}"]`); if (el) el.textContent = v; };
    try {
      const list = await api.get("/api/samples?status=completed&page_size=1");
      const s = list.items[0];
      $("#see-facts").hidden = false;
      if (!s) { set("sample", "None yet"); set("total", "0"); set("ms", "Not run"); return; }
      const d = await api.get(`/api/samples/${encodeURIComponent(s.sample_id)}`);
      set("sample", d.sample_id); set("total", fmt.num(d.counts.total)); set("ms", fmt.ms(d.processing_time_ms));
      renderChecks(d);
      renderBand(d.boundary);
      if (!d.images.analyzed_url) return;
      const img = $("#see-img");
      img.onload = () => {
        $("#see-canvas").hidden = true; img.hidden = false;
        $("#see-badge").textContent = "Your latest sample";
        $("#see-count").textContent = `${d.counts.total} object${d.counts.total === 1 ? "" : "s"}`;
        $("#see-cap").textContent = `${d.sample_id}, analyzed ${fmt.dateTime(d.created_at)}. ${d.images.width} × ${d.images.height} px${d.location ? `, ${d.location}` : ""}.`;
      };
      img.src = d.images.analyzed_url;
    } catch (_) { /* the illustration stays */ }
  }

  function renderBand(counts) {
    const total = KB_ORDER.reduce((a, k) => a + (counts && counts[k] ? counts[k] : 0), 0);
    if (!total) return;
    const present = KB_ORDER.filter((k) => counts[k]);
    $("#kb-band").innerHTML = present.map((k) => `<div class="seg" style="flex:${counts[k]};background:${KB[k]}" title="${escapeHtml(nameOf(k))}: ${counts[k]}"></div>`).join("");
    $("#kb-legend").innerHTML = present.map((k) => `<li><i style="background:${KB[k]}"></i><b class="num">${counts[k]}</b> ${escapeHtml(nameOf(k))}</li>`).join("");
  }

  function renderChecks(detail) {
    const det = (detail.detections || []).find((x) => x.knowledge && x.knowledge.decision === "ABSTAIN") ||
                (detail.detections || []).find((x) => x.knowledge);
    if (!det || !det.knowledge) return;
    const k = det.knowledge;
    $("#abstain-checks").innerHTML = k.checks.map((c) =>
      `<li class="${c.passed ? "is-ok" : "is-fail"}"><b>${mark(c.passed)}</b><span>${escapeHtml(c.label)}</span><span class="detail">${escapeHtml(c.detail)}</span></li>`).join("");
    $("#abstain-decision").innerHTML = `<span class="badge">${escapeHtml(nameOf(k.status))}</span>${escapeHtml(sentence(k.reason))} <span class="muted">Object ${det.index + 1} of ${escapeHtml(detail.sample_id)}.</span>`;
  }

  async function loadUnderstand() {
    let dist;
    try { dist = await api.get("/api/analytics/distribution"); } catch (_) { $("#und-empty").hidden = false; return; }
    if (!dist.total) { $("#und-empty").hidden = false; return; }
    if (!window.OI.themeCharts()) return;
    new Chart($("#und-chart"), {
      type: "doughnut",
      data: { labels: dist.labels, datasets: [{ data: dist.values, backgroundColor: dist.colors, borderColor: "#0b151d", borderWidth: 3, hoverOffset: 6 }] },
      options: { cutout: "62%", plugins: { legend: { position: "right", labels: { padding: 12 } } } },
    });
  }

  async function loadDiscover() {
    let payload;
    try { payload = await api.get("/api/discovery/map"); } catch (_) { $("#disc-empty").hidden = false; return; }
    if (!payload.available) { $("#disc-empty").hidden = false; return; }
    const map = new window.OIDiscoveryMap($("#disc-map"), { interactive: false, padding: 48 });
    map.setData(payload);
    const groups = (payload.clusters || []).length;
    $("#disc-n").textContent = `${payload.n} observations`;
    $("#disc-clusters").textContent = `${groups} group${groups === 1 ? "" : "s"}`;
    const ev = payload.explained_variance || [];
    const kept = ev.length ? Math.round((ev[0] + (ev[1] || 0)) * 100) : null;
    $("#disc-cap").textContent = `Each point is a stored observation, coloured by its label. An outline marks a group that looks alike.`
      + (kept != null ? ` The map is a flat projection that keeps ${kept}% of the visual variation, so distances are approximate.` : "");
  }

  async function loadVerify() {
    let q;
    try { q = await api.get("/api/reviews/queue?limit=1"); } catch (_) { return; }
    setFact("queue", fmt.num(q.total));
    setFact("verified", fmt.num(q.verified_total));
    setFact("verified2", fmt.num(q.verified_total));
    const set = (k, v) => { const el = document.querySelector(`[data-rv="${k}"]`); if (el) el.innerHTML = v; };
    const d = q.items[0];
    if (!d) { $("#review-cap").textContent = "Nothing is waiting for review right now."; return; }
    if (d.crop_url) $("#review-crop").innerHTML = `<img src="${escapeHtml(d.crop_url)}" alt="Crop of the next observation in the review queue">`;
    set("label", escapeHtml(d.label));
    set("conf", `${Math.round(d.confidence_pct)}%`);
    set("status", `<span class="kb-dot" style="background:${KB[d.boundary_status] || KB.UNRESOLVED}"></span>${escapeHtml(nameOf(d.boundary_status))}`);
    set("reason", escapeHtml(sentence(d.knowledge ? d.knowledge.reason : (d.review_reasons || []).join("; "))));
    $("#review-cap").textContent = `From ${d.sample_id}, ${fmt.dateTime(d.observed_at)}. ${q.total} observation${q.total === 1 ? "" : "s"} waiting for review.`;
  }

  async function loadTrack() {
    let w;
    try { w = await api.get("/api/analytics/what-changed"); } catch (_) { return; }
    const ul = $("#changes");
    if (!w.available || !w.items.length) {
      ul.innerHTML = `<li class="changes-empty">${escapeHtml(sentence(w.message || "No differences between the last two samples"))}</li>`;
      return;
    }
    ul.innerHTML = w.items.slice(0, 6).map((it) =>
      `<li class="k-${escapeHtml(it.kind)}"><b>${escapeHtml(it.arrow)}</b><span>${escapeHtml(sentence(it.text))}</span></li>`).join("") +
      `<li class="changes-empty">${escapeHtml(w.sample_id)} compared with ${escapeHtml(w.previous_sample_id)}, ${w.same_location ? "same location" : "a different location"}.</li>`;
  }

  async function loadLatestReport() {
    try {
      const r = await api.get("/api/reports?limit=1");
      const item = (r.items || [])[0];
      if (!item) return;
      const link = $("#latest-report-link");
      link.href = item.view_url; link.hidden = false;
    } catch (_) { /* none yet */ }
  }

  loadStatus(); loadSee(); loadUnderstand(); loadDiscover(); loadVerify(); loadTrack(); loadLatestReport();
})();
