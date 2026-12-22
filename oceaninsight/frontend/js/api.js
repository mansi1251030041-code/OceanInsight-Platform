/* OceanInsight — shared API client and helpers (no build step, plain JS). */
(function (global) {
  "use strict";

  const CLASS_COLORS = {
    Diatom: "#3ddc84",
    Copepod: "#4f8ef7",
    Dinoflagellate: "#b06bff",
    Cyanobacteria: "#ff8a3d",
    Other: "#5ec8c0",
    Unknown: "#ffd43b",
  };
  const CLASS_ORDER = ["Diatom", "Copepod", "Dinoflagellate", "Cyanobacteria", "Other", "Unknown"];

  /* Plain-language reading of each knowledge-boundary status, shared by the
     landing page and the application. The technical vocabulary stays available
     under "Why?" and in the API. */
  const ASSESS = {
    KNOWN: { short: "Known", text: "Looks like observations a person has already verified." },
    KNOWN_LOW_CONFIDENCE: { short: "Likely known", text: "Close to a verified observation, but the label is not confident." },
    UNCERTAIN: { short: "Uncertain", text: "A possible match exists, but the evidence is not enough to settle it." },
    VISUAL_NOVELTY: { short: "Unusual pattern", text: "Does not closely match anything in the verified reference library." },
    RECURRING_NOVELTY: { short: "Recurring unknown", text: "An unusual pattern that has appeared in more than one sample." },
    POTENTIAL_OOD: { short: "Very unusual", text: "Unlike anything verified, and unlike the other observations too." },
    INSUFFICIENT_QUALITY: { short: "Image too poor", text: "The image quality is too low to assess this object." },
    UNRESOLVED: { short: "No reference yet", text: "Nothing has been verified yet, so there is nothing to compare with. Verifying a few observations in Review starts the reference library." },
  };

  class ApiError extends Error {
    constructor(status, code, message, details) {
      super(message);
      this.status = status;
      this.code = code;
      this.details = details;
    }
  }

  async function request(path, options = {}) {
    const opts = { method: options.method || "GET", headers: {} };
    if (options.body instanceof FormData) {
      opts.body = options.body;
    } else if (options.body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(options.body);
    }
    if (options.signal) opts.signal = options.signal;
    let res;
    try {
      res = await fetch(path, opts);
    } catch (err) {
      throw new ApiError(0, "network_error", "Cannot reach the OceanInsight server. Is it running?");
    }
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch (_) { data = { raw: text }; }
    if (!res.ok) {
      const e = (data && data.error) || {};
      throw new ApiError(res.status, e.code || "http_error", e.message || `HTTP ${res.status}`, e.details);
    }
    return data;
  }

  const api = {
    get: (p, o) => request(p, { ...o, method: "GET" }),
    post: (p, body, o) => request(p, { ...o, method: "POST", body }),
    put: (p, body, o) => request(p, { ...o, method: "PUT", body }),
    del: (p, o) => request(p, { ...o, method: "DELETE" }),
    ApiError,
  };

  /* ---- formatting ------------------------------------------------------ */
  const fmt = {
    pct(v, digits = 1) {
      if (v === null || v === undefined || Number.isNaN(v)) return "—";
      return `${(v * 100).toFixed(digits)}%`;
    },
    /* A confidence as a whole percentage. Anything short of exactly 1 is never rounded up to 100. */
    conf(v) {
      if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
      return Number(v) >= 1 ? "100%" : `${Math.min(99, Math.round(Number(v) * 100))}%`;
    },
    pctRaw(v, digits = 1) { // value already in percent
      if (v === null || v === undefined || Number.isNaN(v)) return "—";
      return `${Number(v).toFixed(digits)}%`;
    },
    num(v) {
      if (v === null || v === undefined || Number.isNaN(v)) return "—";
      return Number(v).toLocaleString("en-GB");
    },
    date(iso) {
      if (!iso) return "—";
      const d = new Date(iso);
      if (Number.isNaN(d.getTime())) return String(iso);
      return d.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
    },
    time(iso) {
      if (!iso) return "—";
      const d = new Date(iso);
      if (Number.isNaN(d.getTime())) return String(iso);
      return d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
    },
    dateTime(iso) {
      if (!iso) return "—";
      return `${fmt.date(iso)} ${fmt.time(iso)}`;
    },
    ms(v) {
      if (v === null || v === undefined) return "—";
      return v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`;
    },
    bytes(n) {
      if (n === null || n === undefined) return "—";
      if (n < 1024) return `${n} B`;
      if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
      return `${(n / 1024 / 1024).toFixed(2)} MB`;
    },
    label(v) { return v === null || v === undefined || v === "" ? "—" : String(v); },
  };

  function escapeHtml(s) {
    return String(s === null || s === undefined ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  /* Classes of a registered model arrive with /api/system/status. Their colours
     and order are taken from there; the six built-in classes are the fallback. */
  const CLASS_INFO = {};
  function setClasses(rows) {
    if (!Array.isArray(rows) || !rows.length) return;
    Object.keys(CLASS_INFO).forEach((k) => delete CLASS_INFO[k]);
    rows.forEach((c) => { CLASS_INFO[c.name] = c; });
    CLASS_ORDER.length = 0;
    rows.forEach((c) => CLASS_ORDER.push(c.name));
  }
  function colorFor(label) {
    return (CLASS_INFO[label] && CLASS_INFO[label].color) || CLASS_COLORS[label] || CLASS_COLORS.Other;
  }

  /* Chart.js theme — applied once Chart is available. */
  function themeCharts() {
    if (!global.Chart) return false;
    const C = global.Chart;
    C.defaults.color = "#b4c3c5";
    C.defaults.borderColor = "rgba(151, 196, 205, 0.13)";
    C.defaults.font.family = '"IBM Plex Sans", "Segoe UI", system-ui, sans-serif';
    C.defaults.font.size = 12;
    C.defaults.plugins.legend.labels.boxWidth = 10;
    C.defaults.plugins.legend.labels.boxHeight = 10;
    C.defaults.plugins.legend.labels.usePointStyle = true;
    C.defaults.plugins.legend.labels.pointStyle = "circle";
    C.defaults.plugins.tooltip.backgroundColor = "#152430";
    C.defaults.plugins.tooltip.borderColor = "rgba(151, 196, 205, 0.24)";
    C.defaults.plugins.tooltip.borderWidth = 1;
    C.defaults.plugins.tooltip.titleColor = "#e8f0ee";
    C.defaults.plugins.tooltip.bodyColor = "#b4c3c5";
    C.defaults.plugins.tooltip.padding = 8;
    C.defaults.animation.duration = 500;
    C.defaults.maintainAspectRatio = false;
    C.defaults.responsive = true;
    return true;
  }

  /* After an update, a browser can still hold its saved copy of a page from the
     earlier version and show it without asking the server. Each of the two
     pages therefore fetches the other one once per version with the cache
     switched off, which replaces that saved copy. */
  function refreshSavedPage(path, version) {
    try {
      const key = `oi-page-${path}`;
      if (!version || localStorage.getItem(key) === version) return;
      fetch(path, { cache: "reload" }).then((r) => { if (r.ok) localStorage.setItem(key, version); }).catch(() => {});
    } catch (_) { /* no storage in this browser mode: nothing else depends on it */ }
  }

  global.OI = Object.assign(global.OI || {}, { api, fmt, escapeHtml, colorFor, setClasses, CLASS_COLORS, CLASS_ORDER, ASSESS, themeCharts, refreshSavedPage });
})(window);
