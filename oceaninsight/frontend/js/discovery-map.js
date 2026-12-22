/* OceanInsight — observation map.
   Draws /api/discovery/map payloads on a canvas. Every point is a stored
   observation; nothing is drawn when the payload is empty.

   What the marks mean (the page legend is built from the same rules):
     fill colour    the organism label (verified label when there is one)
     ring           the assessment, when it is anything other than "known"
                    or "no reference yet"
     dark centre    verified by a person
     outline        a group of observations that look alike

   Zoom: Ctrl/Cmd + wheel, keys + and -, or zoomBy(). Reset: key 0 or reset().
   Pan: drag. Arrow keys step through the observations. */
(function (global) {
  "use strict";

  const KB = {
    KNOWN: "#43e5c4", KNOWN_LOW_CONFIDENCE: "#8fd3ff", UNCERTAIN: "#f2b33d",
    VISUAL_NOVELTY: "#ffd43b", RECURRING_NOVELTY: "#ffa93d", POTENTIAL_OOD: "#ff7a59",
    INSUFFICIENT_QUALITY: "#a08cb0", UNRESOLVED: "#73878c",
  };
  const UNKNOWN_FILL = "#ffd43b";
  const RINGED = (status) => status !== "KNOWN" && status !== "UNRESOLVED";
  const MIN_ZOOM = 0.6, MAX_ZOOM = 8;

  /* Convex hull, Andrew's monotone chain. Returns the outline in order. */
  function hull(points) {
    const p = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (p.length < 3) return p;
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lower = [], upper = [];
    for (const q of p) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
      lower.push(q);
    }
    for (let i = p.length - 1; i >= 0; i--) {
      const q = p[i];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
      upper.push(q);
    }
    lower.pop(); upper.pop();
    return lower.concat(upper);
  }

  /* Path that stays `pad` pixels outside a convex outline: an arc round every
     corner, joined by straight edges. Two points give a capsule, one a circle. */
  function paddedOutline(ctx, pts, pad) {
    ctx.beginPath();
    const n = pts.length;
    if (n === 1) { ctx.arc(pts[0][0], pts[0][1], pad, 0, Math.PI * 2); return; }
    for (let i = 0; i < n; i++) {
      const prev = pts[(i - 1 + n) % n], cur = pts[i], next = pts[(i + 1) % n];
      // outward normal of the edge that arrives, then of the edge that leaves
      const a1 = Math.atan2(-(cur[0] - prev[0]), cur[1] - prev[1]);
      const a2 = Math.atan2(-(next[0] - cur[0]), next[1] - cur[1]);
      ctx.arc(cur[0], cur[1], pad, a1, a2, false);
    }
    ctx.closePath();
  }

  class DiscoveryMap {
    constructor(canvas, opts = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.opts = { interactive: true, onSelect: null, onHover: null, onView: null, padding: 44, ...opts };
      this.points = [];
      this.clusters = [];
      this.selectedId = null;
      this.hoverId = null;
      this.filter = null;
      this.view = { zoom: 1, ox: 0, oy: 0 };
      this.dpr = Math.min(global.devicePixelRatio || 1, 2);
      this.still = global.matchMedia && global.matchMedia("(prefers-reduced-motion: reduce)").matches;
      this._raf = 0;
      this._drag = null;
      this._moved = false;
      this._born = 0;
      this.resize();
      this._ro = new ResizeObserver(() => { this.resize(); this.draw(); });
      this._ro.observe(canvas);
      if (this.opts.interactive) this._bind();
    }

    resize() {
      const r = this.canvas.getBoundingClientRect();
      this.w = Math.max(10, r.width);
      this.h = Math.max(10, r.height);
      this.canvas.width = Math.round(this.w * this.dpr);
      this.canvas.height = Math.round(this.h * this.dpr);
      this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    }

    setData(payload, { keepView = false } = {}) {
      this.points = (payload && payload.points) || [];
      this.clusters = (payload && payload.clusters) || [];
      if (keepView) { this.draw(); return; }
      this.view = { zoom: 1, ox: 0, oy: 0 };
      this._changed();
      if (this.still) { this.draw(); return; }
      this._born = performance.now();
      this.animate();
    }

    setFilter(status) { this.filter = status || null; this.draw(); }
    select(id) { this.selectedId = id; this.draw(); }

    _xy(p) {
      const pad = this.opts.padding;
      const x = pad + p.x * (this.w - pad * 2);
      const y = pad + (1 - p.y) * (this.h - pad * 2);
      const cx = this.w / 2, cy = this.h / 2;
      return [(x - cx) * this.view.zoom + cx + this.view.ox, (y - cy) * this.view.zoom + cy + this.view.oy];
    }

    _radius(p) { return (p.is_unknown ? 5.5 : 5) + (p.novelty || 0) * 2.5; }
    _visible(p) { return !this.filter || p.status === this.filter; }
    _changed() { if (this.opts.onView) this.opts.onView(this.view); }

    animate() {
      cancelAnimationFrame(this._raf);
      const step = () => {
        const t = (performance.now() - this._born) / 800;
        this.draw(Math.min(1, t));
        if (t < 1) this._raf = requestAnimationFrame(step);
      };
      this._raf = requestAnimationFrame(step);
    }

    draw(progress = 1) {
      const ctx = this.ctx, w = this.w, h = this.h;
      ctx.clearRect(0, 0, w, h);

      // faint measurement grid that follows pan and zoom
      ctx.strokeStyle = "rgba(151,196,205,0.05)";
      ctx.lineWidth = 1;
      const g = 48 * this.view.zoom;
      const gx = ((w / 2 + this.view.ox) % g + g) % g, gy = ((h / 2 + this.view.oy) % g + g) % g;
      ctx.beginPath();
      for (let x = gx; x < w; x += g) { ctx.moveTo(Math.round(x) + 0.5, 0); ctx.lineTo(Math.round(x) + 0.5, h); }
      for (let y = gy; y < h; y += g) { ctx.moveTo(0, Math.round(y) + 0.5); ctx.lineTo(w, Math.round(y) + 0.5); }
      ctx.stroke();

      // groups: a padded outline round the members, labelled at its top
      const labels = [];
      this.clusters.forEach((c) => {
        const members = this.points.filter((p) => p.cluster === c.cluster_id && this._visible(p));
        if (members.length < 2) return;
        const outline = hull(members.map((p) => this._xy(p)));
        const novel = c.kind === "novelty";
        const col = novel ? "255,212,59" : "67,229,196";
        const pad = 16 + 4 * progress;
        ctx.globalAlpha = progress;
        paddedOutline(ctx, outline, pad);
        ctx.fillStyle = `rgba(${col},0.05)`;
        ctx.fill();
        ctx.strokeStyle = `rgba(${col},${novel ? 0.5 : 0.3})`;
        ctx.lineWidth = 1;
        ctx.setLineDash(novel ? [5, 4] : []);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1;
        const top = outline.reduce((a, b) => (b[1] < a[1] ? b : a));
        labels.push({ text: c.code, x: top[0], y: top[1] - pad, col });
      });

      // points; the selected or hovered one is drawn last
      const ordered = this.points.filter((p) => this._visible(p))
        .sort((a, b) => (a.id === this.selectedId || a.id === this.hoverId) - (b.id === this.selectedId || b.id === this.hoverId));
      ordered.forEach((p, i) => {
        const [x, y] = this._xy(p);
        const appear = Math.min(1, Math.max(0, progress * 1.4 - (i / Math.max(1, ordered.length)) * 0.4));
        if (appear <= 0) return;
        const r = this._radius(p);
        ctx.globalAlpha = appear;
        if (RINGED(p.status)) {
          ctx.strokeStyle = KB[p.status] || KB.UNRESOLVED; ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.arc(x, y, r + 3.5, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.fillStyle = p.is_unknown ? UNKNOWN_FILL : p.color;
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "rgba(4,8,12,0.75)"; ctx.lineWidth = 1;
        ctx.stroke();
        if (p.verified) {
          ctx.fillStyle = "#04080c";
          ctx.beginPath(); ctx.arc(x, y, Math.max(1.6, r * 0.38), 0, Math.PI * 2); ctx.fill();
        }
        if (p.id === this.selectedId || p.id === this.hoverId) {
          ctx.strokeStyle = "#e8f0ee"; ctx.lineWidth = p.id === this.selectedId ? 2 : 1.5;
          ctx.beginPath(); ctx.arc(x, y, r + 7, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.globalAlpha = 1;
      });

      // group codes, on top so points never cover them
      ctx.font = '500 11.5px "IBM Plex Mono", Consolas, monospace';
      ctx.textBaseline = "middle";
      labels.forEach((l) => {
        const tw = ctx.measureText(l.text).width + 14;
        const x = Math.min(w - tw - 6, Math.max(6, l.x - tw / 2));
        const y = Math.min(h - 26, Math.max(6, l.y - 22));
        ctx.globalAlpha = progress;
        ctx.fillStyle = "rgba(6,11,16,0.9)";
        ctx.strokeStyle = `rgba(${l.col},0.45)`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(x + 0.5, y + 0.5, tw, 20, 10); else ctx.rect(x + 0.5, y + 0.5, tw, 20);
        ctx.fill(); ctx.stroke();
        ctx.fillStyle = `rgb(${l.col})`;
        ctx.fillText(l.text, x + 7, y + 11);
        ctx.globalAlpha = 1;
      });
    }

    hit(mx, my) {
      let best = null, bd = 12;
      this.points.forEach((p) => {
        if (!this._visible(p)) return;
        const [x, y] = this._xy(p);
        const d = Math.hypot(x - mx, y - my);
        if (d < bd + this._radius(p)) { bd = d; best = p; }
      });
      return best;
    }

    /* Zoom so that the point under (mx, my) stays under it. */
    zoomAt(mx, my, zoom) {
      const z = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom));
      const k = z / this.view.zoom;
      const cx = this.w / 2, cy = this.h / 2;
      this.view.ox = (mx - cx) - (mx - cx - this.view.ox) * k;
      this.view.oy = (my - cy) - (my - cy - this.view.oy) * k;
      this.view.zoom = z;
      this.draw();
      this._changed();
    }
    zoomBy(f) { this.zoomAt(this.w / 2, this.h / 2, this.view.zoom * f); }
    reset() { this.view = { zoom: 1, ox: 0, oy: 0 }; this.draw(); this._changed(); }

    _pick(p) {
      this.selectedId = p.id;
      this.draw();
      if (this.opts.onSelect) this.opts.onSelect(p);
    }

    _bind() {
      const c = this.canvas;
      const pos = (e) => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
      c.style.cursor = "grab";
      c.style.touchAction = "pan-y";
      c.setAttribute("tabindex", "0");

      c.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        this._moved = false;
        // a finger scrolls the page until the map has been zoomed into
        if (e.pointerType === "touch" && this.view.zoom <= 1.001) return;
        const [x, y] = pos(e);
        this._drag = { x, y, ox: this.view.ox, oy: this.view.oy, id: e.pointerId };
      });
      c.addEventListener("pointermove", (e) => {
        const [mx, my] = pos(e);
        if (this._drag) {
          const dx = mx - this._drag.x, dy = my - this._drag.y;
          if (!this._moved && Math.hypot(dx, dy) < 4) return;
          if (!this._moved) { this._moved = true; c.setPointerCapture(this._drag.id); c.style.cursor = "grabbing"; }
          this.view.ox = this._drag.ox + dx;
          this.view.oy = this._drag.oy + dy;
          this.draw();
          return;
        }
        if (e.pointerType === "touch") return;
        const p = this.hit(mx, my);
        const id = p ? p.id : null;
        if (id !== this.hoverId) {
          this.hoverId = id;
          c.style.cursor = p ? "pointer" : "grab";
          this.draw();
        }
        if (this.opts.onHover) this.opts.onHover(p, mx, my);
      });
      const end = () => {
        if (this._drag && this._moved) this._changed();
        this._drag = null;
        c.style.cursor = this.hoverId ? "pointer" : "grab";
      };
      c.addEventListener("pointerup", end);
      c.addEventListener("pointercancel", end);
      c.addEventListener("pointerleave", () => {
        if (this._drag) return;
        this.hoverId = null; this.draw();
        if (this.opts.onHover) this.opts.onHover(null);
      });
      c.addEventListener("click", (e) => {
        if (this._moved) { this._moved = false; return; }
        const [mx, my] = pos(e);
        const p = this.hit(mx, my);
        if (p) this._pick(p);
      });
      c.addEventListener("wheel", (e) => {
        if (!(e.ctrlKey || e.metaKey)) return;       // plain scrolling belongs to the page
        e.preventDefault();
        const [mx, my] = pos(e);
        this.zoomAt(mx, my, this.view.zoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15));
      }, { passive: false });
      c.addEventListener("keydown", (e) => {
        if (e.key === "+" || e.key === "=") { e.preventDefault(); this.zoomBy(1.4); return; }
        if (e.key === "-" || e.key === "_") { e.preventDefault(); this.zoomBy(1 / 1.4); return; }
        if (e.key === "0") { e.preventDefault(); this.reset(); return; }
        const vis = this.points.filter((p) => this._visible(p));
        if (!vis.length) return;
        const i = vis.findIndex((p) => p.id === this.selectedId);
        if (e.key === "ArrowRight" || e.key === "ArrowDown") { e.preventDefault(); this._pick(vis[(i + 1) % vis.length]); }
        if (e.key === "ArrowLeft" || e.key === "ArrowUp") { e.preventDefault(); this._pick(vis[(i - 1 + vis.length) % vis.length]); }
      });
    }

    destroy() { cancelAnimationFrame(this._raf); this._ro.disconnect(); }
  }

  global.OIDiscoveryMap = DiscoveryMap;
  global.OI_KB_COLORS = KB;
  global.OI_MAP_RULES = { ringed: RINGED, unknownFill: UNKNOWN_FILL };
})(window);
