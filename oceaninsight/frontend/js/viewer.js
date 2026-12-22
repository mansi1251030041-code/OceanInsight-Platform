/* OceanInsight — specimen viewer.
   The micrograph with its detections drawn as vectors on top, so the picture
   stays sharp at any zoom and every box can be pointed at.

     new OIViewer(figureElement, { onSelect(id), onHover(id|null) })
       .setSample(sampleDetail, { animate })
       .setStatusFilter("UNRESOLVED" | null)
       .highlight(detectionId | null)

   Zoom: buttons, double-click, Ctrl/Cmd + wheel, keys + and -. Fit: key 0.
   Pan: drag, or arrow keys, once zoomed in. Plain scrolling is left to the page. */
(function (global) {
  "use strict";
  const { escapeHtml } = global.OI;
  const NOVEL = new Set(["VISUAL_NOVELTY", "RECURRING_NOVELTY", "POTENTIAL_OOD"]);
  const MAX_ZOOM = 8;
  const COARSE = global.matchMedia && global.matchMedia("(pointer: coarse)").matches;   // finger, not mouse
  const icon = (name) => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;

  let measure = null;
  function textWidth(s) {
    if (!measure) measure = document.createElement("canvas").getContext("2d");
    measure.font = '500 11.5px "IBM Plex Sans", "Segoe UI", sans-serif';
    return measure.measureText(s).width;
  }

  const TEMPLATE = `
    <div class="specimen-bar">
      <div class="seg" role="group" aria-label="Overlay">
        <button class="btn btn-sm" type="button" data-toggle="boxes" aria-pressed="true">${icon("box")}Boxes</button>
        <button class="btn btn-sm" type="button" data-toggle="labels" aria-pressed="true">${icon("tag")}Labels</button>
      </div>
      <label class="thr"><span>Confidence from <output class="num" data-role="thr-out">0%</output></span>
        <input class="range" type="range" min="0" max="99" step="1" value="0" data-role="thr" aria-label="Hide identified objects below this confidence"></label>
      <span class="spacer"></span>
      <div class="zoomctl" role="group" aria-label="Zoom">
        <button class="btn btn-sm btn-icon" type="button" data-zoom="out" aria-label="Zoom out">${icon("minus")}</button>
        <output class="num" data-role="zoom-out">100%</output>
        <button class="btn btn-sm btn-icon" type="button" data-zoom="in" aria-label="Zoom in">${icon("plus")}</button>
        <button class="btn btn-sm btn-icon" type="button" data-zoom="fit" aria-label="Fit the whole image">${icon("fit")}</button>
      </div>
      <a class="btn btn-sm btn-ghost" data-role="original" href="#" target="_blank" rel="noopener">${icon("external")}Original</a>
    </div>
    <div class="specimen-stage" tabindex="0" aria-label="Micrograph. Plus and minus zoom, zero fits the image, arrow keys move it.">
      <div class="specimen-layer"><img alt="" draggable="false"><svg class="box-layer" aria-hidden="true"></svg></div>
      <div class="specimen-hint" hidden></div>
    </div>
    <figcaption class="specimen-cap muted small"><span data-role="cap"></span><span data-role="cap-compact" hidden> Zoom in to read the labels.</span></figcaption>`;

  class Viewer {
    constructor(root, opts = {}) {
      this.root = root;
      this.opts = opts;
      this.k = 1; this.x = 0; this.y = 0;
      this.fit = { w: 0, h: 0, s: 1 };
      this.sample = null; this.dets = [];
      this.threshold = 0; this.statusFilter = null; this.hotId = null;
      this.showBoxes = true; this.showLabels = true;
      this._drag = null; this._moved = false; this._hintTimer = 0;

      root.classList.add("specimen");
      root.innerHTML = TEMPLATE;
      const q = (s) => root.querySelector(s);
      this.stage = q(".specimen-stage"); this.layer = q(".specimen-layer");
      this.img = q(".specimen-layer img"); this.svg = q(".box-layer");
      this.hint = q(".specimen-hint"); this.cap = q('[data-role="cap"]'); this.capCompact = q('[data-role="cap-compact"]');
      this.thr = q('[data-role="thr"]'); this.thrOut = q('[data-role="thr-out"]');
      this.zoomOut = q('[data-role="zoom-out"]'); this.original = q('[data-role="original"]');

      this._bind();
      this._ro = new ResizeObserver(() => this._layout());
      this._ro.observe(this.stage);
    }

    /* ------------------------------------------------------------ data -- */
    setSample(d, { animate = false } = {}) {
      this.sample = d;
      this.dets = d.detections || [];
      this.threshold = Math.round((d.confidence_threshold || 0) * 100);
      this.thr.value = this.threshold;
      this.thrOut.textContent = `${this.threshold}%`;
      this.statusFilter = null; this.hotId = null;
      const w = d.images.width || 1, h = d.images.height || 1;
      this.stage.style.aspectRatio = `${w} / ${h}`;
      this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
      this.svg.setAttribute("preserveAspectRatio", "none");
      const url = d.images.original_url;
      if (url) {
        this.img.onerror = () => { this.img.hidden = true; this._say("The stored image file could not be loaded."); };
        this.img.onload = () => { this._layout(); };
        this.img.hidden = false; this.img.src = url; this.img.alt = `Micrograph of sample ${d.sample_id}`;
        this.original.href = url; this.original.hidden = false;
      } else { this.img.removeAttribute("src"); this.img.hidden = true; this.original.hidden = true; }
      const n = this.dets.length, dashed = this.dets.some((x) => NOVEL.has(x.boundary_status));
      this.cap.textContent = `${w} × ${h} px. ${n} object${n === 1 ? "" : "s"}, each box in its organism colour.`
        + (dashed ? " Dashed boxes mark unusual patterns." : "")
        + (COARSE ? " Zoom with the buttons, then drag to move." : " Double-click to zoom, drag to move.");
      this.k = 1;
      this._layout();
      this.render(animate);
      return this;
    }

    visible() {
      const t = this.threshold / 100;
      return this.dets.filter((d) => d.is_unknown || d.confidence >= t);
    }

    setStatusFilter(status) { this.statusFilter = status || null; this.render(false); return this; }

    highlight(id) {
      this.hotId = id == null ? null : Number(id);
      this.svg.querySelectorAll(".det").forEach((g) => g.classList.toggle("is-hot", Number(g.dataset.det) === this.hotId));
      return this;
    }

    /* ---------------------------------------------------------- render -- */
    render(animate) {
      this.svg.classList.toggle("is-entering", !!animate);
      this.svg.style.display = this.showBoxes ? "" : "none";
      this._vis = this.visible();
      this.svg.innerHTML = this._vis.map((d, i) => {
        const text = `${d.display_label} ${window.OI.fmt.conf(d.confidence)}`;
        const tw = Math.ceil(textWidth(text)) + 12;
        const dim = this.statusFilter && d.boundary_status !== this.statusFilter;
        const cls = `det${dim ? " is-dim" : ""}${d.id === this.hotId ? " is-hot" : ""}`;
        return `<g class="${cls}" data-det="${d.id}" data-tw="${tw}" style="--c:${d.color};--i:${Math.min(i, 24)}">
          <rect class="bx" x="${d.x1}" y="${d.y1}" width="${d.x2 - d.x1}" height="${d.y2 - d.y1}"${NOVEL.has(d.boundary_status) ? ' stroke-dasharray="6 4"' : ""}><title>${escapeHtml(text)}</title></rect>
          <g class="tag"><rect class="tagbg" width="${tw}" height="18" rx="3"></rect><text x="6" y="13">${escapeHtml(text)}</text></g>
        </g>`;
      }).join("");
      this._placeTags();
      if (animate) setTimeout(() => this.svg.classList.remove("is-entering"), 1400);
    }

    /* Tags are drawn in screen pixels: the image scale is undone so the text
       stays 11.5 px at any zoom. A tag sits above its box, moves inside when
       the box touches the top edge, and hangs from the right corner when it
       would otherwise run off the right side of the image. */
    _placeTags() {
      if (!this.sample || !this._vis) return;
      const S = (this.fit.s || 1) * this.k, inv = 1 / S;
      const W = this.sample.images.width || 1;
      // when the picture is shown very small the tags would cover it: keep the
      // boxes, and show a tag only for the box being pointed at, until zoomed in
      const compact = S < 0.5 && this._vis.length > 3;
      this.svg.classList.toggle("no-labels", !this.showLabels || compact);
      this.capCompact.hidden = !(compact && this.showLabels && this.showBoxes);
      this.svg.querySelectorAll(".det").forEach((g, i) => {
        const d = this._vis[i];
        if (!d) return;
        const tw = Number(g.dataset.tw);
        const above = d.y1 * S >= 20;
        const ty = above ? d.y1 - 19 * inv : d.y1 + 1 * inv;
        let tx = d.x1 - 1 * inv;
        if ((tx + tw * inv) > W) tx = Math.max(0, d.x2 + 1 * inv - tw * inv);
        g.querySelector(".tag").setAttribute("transform", `translate(${tx.toFixed(2)} ${ty.toFixed(2)}) scale(${inv.toFixed(5)})`);
      });
    }

    /* ---------------------------------------------------------- layout -- */
    _layout() {
      const d = this.sample;
      if (!d) return;
      const sw = this.stage.clientWidth, sh = this.stage.clientHeight;
      if (!sw || !sh) return;
      const iw = d.images.width || 1, ih = d.images.height || 1;
      const s = Math.min(sw / iw, sh / ih);
      this.fit = { w: iw * s, h: ih * s, s };
      this._apply();
    }

    _apply() {
      const sw = this.stage.clientWidth, sh = this.stage.clientHeight;
      const W = this.fit.w * this.k, H = this.fit.h * this.k;
      this.x = W <= sw ? (sw - W) / 2 : Math.min(0, Math.max(sw - W, this.x));
      this.y = H <= sh ? (sh - H) / 2 : Math.min(0, Math.max(sh - H, this.y));
      // the layer is resized, not scaled, so the picture and the vectors are redrawn sharp at every zoom
      this.layer.style.width = `${W}px`;
      this.layer.style.height = `${H}px`;
      this.layer.style.transform = `translate(${Math.round(this.x)}px, ${Math.round(this.y)}px)`;
      this.zoomOut.textContent = `${Math.round(this.k * 100)}%`;
      this.stage.classList.toggle("is-zoomed", this.k > 1.001);
      this._placeTags();
    }

    zoomAt(cx, cy, k2) {
      k2 = Math.min(MAX_ZOOM, Math.max(1, k2));
      const r = k2 / this.k;
      this.x = cx - (cx - this.x) * r;
      this.y = cy - (cy - this.y) * r;
      this.k = k2;
      this._apply();
    }
    zoomBy(f) { this.zoomAt(this.stage.clientWidth / 2, this.stage.clientHeight / 2, this.k * f); }
    reset() { this.k = 1; this._apply(); }

    _say(text) {
      this.hint.textContent = text; this.hint.hidden = false;
      clearTimeout(this._hintTimer);
      this._hintTimer = setTimeout(() => { this.hint.hidden = true; }, 2200);
    }

    /* ---------------------------------------------------------- events -- */
    _bind() {
      const root = this.root, stage = this.stage;
      const pos = (e) => { const r = stage.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };

      root.querySelectorAll("[data-toggle]").forEach((b) => b.addEventListener("click", () => {
        const on = b.getAttribute("aria-pressed") !== "true";
        b.setAttribute("aria-pressed", String(on));
        if (b.dataset.toggle === "boxes") this.showBoxes = on; else this.showLabels = on;
        this.render(false);
      }));
      this.thr.addEventListener("input", () => {
        this.threshold = Number(this.thr.value);
        this.thrOut.textContent = `${this.threshold}%`;
        this.render(false);
        if (this.opts.onFilter) this.opts.onFilter(this.visible().map((d) => d.id));
      });
      root.querySelectorAll("[data-zoom]").forEach((b) => b.addEventListener("click", () => {
        if (b.dataset.zoom === "fit") this.reset(); else this.zoomBy(b.dataset.zoom === "in" ? 1.5 : 1 / 1.5);
      }));

      stage.addEventListener("wheel", (e) => {
        if (!(e.ctrlKey || e.metaKey)) { if (this.k === 1) this._say("Hold Ctrl and scroll to zoom"); return; }
        e.preventDefault();
        const [mx, my] = pos(e);
        this.zoomAt(mx, my, this.k * (e.deltaY < 0 ? 1.2 : 1 / 1.2));
      }, { passive: false });

      stage.addEventListener("dblclick", (e) => {
        if (e.target.closest(".det")) return;
        const [mx, my] = pos(e);
        this.zoomAt(mx, my, this.k >= MAX_ZOOM - 0.01 ? 1 : this.k * 2);
      });

      stage.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        this._moved = false;
        if (this.k <= 1.001) return;
        this._drag = { px: e.clientX, py: e.clientY, x: this.x, y: this.y, id: e.pointerId };
      });
      stage.addEventListener("pointermove", (e) => {
        if (!this._drag) return;
        const dx = e.clientX - this._drag.px, dy = e.clientY - this._drag.py;
        if (!this._moved && Math.hypot(dx, dy) < 4) return;
        if (!this._moved) { this._moved = true; stage.setPointerCapture(this._drag.id); stage.classList.add("is-dragging"); }
        this.x = this._drag.x + dx; this.y = this._drag.y + dy;
        this._apply();
      });
      const end = () => { this._drag = null; stage.classList.remove("is-dragging"); };
      stage.addEventListener("pointerup", end);
      stage.addEventListener("pointercancel", end);

      stage.addEventListener("keydown", (e) => {
        const step = 60;
        if (e.key === "+" || e.key === "=") { e.preventDefault(); this.zoomBy(1.5); }
        else if (e.key === "-" || e.key === "_") { e.preventDefault(); this.zoomBy(1 / 1.5); }
        else if (e.key === "0") { e.preventDefault(); this.reset(); }
        else if (this.k > 1 && e.key.startsWith("Arrow")) {
          e.preventDefault();
          if (e.key === "ArrowLeft") this.x += step; if (e.key === "ArrowRight") this.x -= step;
          if (e.key === "ArrowUp") this.y += step; if (e.key === "ArrowDown") this.y -= step;
          this._apply();
        }
      });

      this.svg.addEventListener("click", (e) => {
        const g = e.target.closest(".det");
        if (!g || this._moved) return;
        if (this.opts.onSelect) this.opts.onSelect(Number(g.dataset.det));
      });
      this.svg.addEventListener("mouseover", (e) => {
        const g = e.target.closest(".det");
        if (g && this.opts.onHover) this.opts.onHover(Number(g.dataset.det));
      });
      this.svg.addEventListener("mouseout", (e) => {
        const g = e.target.closest(".det");
        if (g && !g.contains(e.relatedTarget) && this.opts.onHover) this.opts.onHover(null);
      });
    }

    destroy() { this._ro.disconnect(); clearTimeout(this._hintTimer); }
  }

  global.OIViewer = Viewer;
})(window);
