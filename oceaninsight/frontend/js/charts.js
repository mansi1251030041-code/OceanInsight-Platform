/* OceanInsight — chart helpers.  Every dataset comes from the API; there are no
   hard-coded series anywhere in this file. */
(function (global) {
  "use strict";
  const { fmt } = global.OI;
  const charts = {};

  function ready() {
    return typeof global.Chart !== "undefined" && global.OI.themeCharts();
  }

  function destroy(id) {
    if (charts[id]) { charts[id].destroy(); delete charts[id]; }
  }

  function mount(id, config) {
    if (!ready()) return null;
    const el = document.getElementById(id);
    if (!el) return null;
    destroy(id);
    charts[id] = new global.Chart(el, config);
    return charts[id];
  }

  function noData(id, message) {
    const el = document.getElementById(id);
    if (!el) return;
    destroy(id);
    const box = el.parentElement;
    if (box && !box.querySelector(".chart-empty")) {
      const p = document.createElement("p");
      p.className = "chart-empty empty";
      p.innerHTML = `<strong>No data yet</strong><span class="small">${message || "Analyze an image to fill this chart."}</span>`;
      box.appendChild(p);
      el.hidden = true;
    }
  }

  function clearNoData(id) {
    const el = document.getElementById(id);
    if (!el) return;
    el.hidden = false;
    const box = el.parentElement;
    const e = box && box.querySelector(".chart-empty");
    if (e) e.remove();
  }

  const axisTime = (labels) => ({
    x: { ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: Math.min(8, labels.length || 1) }, grid: { display: false } },
    y: { beginAtZero: true, ticks: { precision: 0 } },
  });

  const OICharts = {
    destroy, mount, ready,

    distribution(id, data) {
      if (!data || !data.total) return noData(id, "No objects have been stored yet.");
      clearNoData(id);
      return mount(id, {
        type: "doughnut",
        data: { labels: data.labels, datasets: [{ data: data.values, backgroundColor: data.colors, borderColor: "#0a1219", borderWidth: 2, hoverOffset: 6 }] },
        options: {
          cutout: "58%",
          plugins: {
            legend: { position: "right", labels: { padding: 10 } },
            tooltip: { callbacks: { label: (c) => `${c.label}: ${c.parsed} (${((c.parsed / data.total) * 100).toFixed(1)}%)` } },
          },
        },
      });
    },

    countsOverTime(id, data) {
      const labels = (data.sample_ids || []).length ? data.sample_ids : (data.labels || []).map(fmt.date);
      if (!labels.length) return noData(id, "At least one analyzed sample is needed.");
      clearNoData(id);
      const datasets = (data.series || []).map((s) => ({
        label: s.label, data: s.values, borderColor: s.color, backgroundColor: s.color + "33",
        tension: 0, borderWidth: 2, pointRadius: 2, pointHoverRadius: 4, fill: false,
      }));
      datasets.unshift({
        label: "Total", data: data.total, borderColor: "#e8f0ee", backgroundColor: "rgba(232,240,238,0.06)",
        tension: 0, borderWidth: 2, borderDash: [5, 3], pointRadius: 2, fill: true,
      });
      return mount(id, {
        type: "line",
        data: { labels, datasets },
        options: {
          interaction: { mode: "index", intersect: false },
          plugins: { legend: { position: "bottom" }, tooltip: { callbacks: { title: (items) => `${items[0].label}` } } },
          scales: axisTime(labels),
        },
      });
    },

    unknownsOverTime(id, data) {
      const labels = (data.sample_ids || []).length ? data.sample_ids : (data.labels || []).map(fmt.date);
      if (!labels.length) return noData(id, "At least one analyzed sample is needed.");
      clearNoData(id);
      return mount(id, {
        type: "bar",
        data: {
          labels,
          datasets: [
            { label: "Unknown", data: data.unknown, backgroundColor: "rgba(255,212,59,0.55)", borderColor: "#ffd43b", borderWidth: 1 },
            { label: "Identified", data: data.identified, backgroundColor: "rgba(61,220,132,0.35)", borderColor: "#3ddc84", borderWidth: 1 },
          ],
        },
        options: { plugins: { legend: { position: "bottom" } }, scales: { ...axisTime(labels), x: { ...axisTime(labels).x, stacked: true }, y: { stacked: true, beginAtZero: true, ticks: { precision: 0 } } } },
      });
    },

    confidence(id, data) {
      if (!data || !data.n) return noData(id, "No objects have been stored yet.");
      clearNoData(id);
      return mount(id, {
        type: "bar",
        data: { labels: data.labels, datasets: [{ label: `Objects (n = ${data.n})`, data: data.values, backgroundColor: "rgba(67,229,196,0.4)", borderColor: "#43e5c4", borderWidth: 1 }] },
        options: { plugins: { legend: { display: false } }, scales: { x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 6 } }, y: { beginAtZero: true, ticks: { precision: 0 } } } },
      });
    },

    recurringUnknowns(id, data) {
      const labels = (data.sample_ids || []).length ? data.sample_ids : (data.labels || []).map(fmt.date);
      if (!labels.length) return noData(id, "At least one analyzed sample is needed.");
      clearNoData(id);
      return mount(id, {
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "Unknown observations", data: data.unknown, borderColor: "#ffd43b", backgroundColor: "rgba(255,212,59,0.15)", tension: 0, borderWidth: 2, pointRadius: 2, fill: true },
            { label: "With historical match", data: data.with_history_match, borderColor: "#b06bff", backgroundColor: "rgba(176,107,255,0.12)", tension: 0, borderWidth: 2, pointRadius: 2, fill: true },
          ],
        },
        options: { interaction: { mode: "index", intersect: false }, plugins: { legend: { position: "bottom" } }, scales: axisTime(labels) },
      });
    },

    compare(id, data) {
      if (!data || !data.labels || !data.labels.length) return noData(id, "Pick two completed samples to compare.");
      clearNoData(id);
      return mount(id, {
        type: "bar",
        data: {
          labels: data.labels,
          datasets: [
            { label: data.a.sample_id, data: data.a.values, backgroundColor: "rgba(79,142,247,0.55)", borderColor: "#4f8ef7", borderWidth: 1 },
            { label: data.b.sample_id, data: data.b.values, backgroundColor: "rgba(55,200,230,0.55)", borderColor: "#37c8e6", borderWidth: 1 },
          ],
        },
        options: { plugins: { legend: { position: "bottom" } }, scales: { x: { grid: { display: false } }, y: { beginAtZero: true, ticks: { precision: 0 } } } },
      });
    },
  };

  global.OICharts = OICharts;
})(window);
