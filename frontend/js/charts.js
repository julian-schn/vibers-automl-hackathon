// Dependency-free SVG charts. Every chart ships with: an accessible name, a hover tooltip,
// and a table view (<details>) so no value is reachable only by pointer or color.

import { fmt, h, s, table } from "./dom.js";
import { t } from "./i18n.js";

// Sequential blue ramp (reference palette, steps 100..700) for magnitude.
const SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
  "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"];

// More = more contrast with the surface: light->dark on light, dark->light on dark.
const isDark = () => document.documentElement.dataset.theme === "dark";
function ramp() { return isDark() ? [...SEQ].reverse() : SEQ; }
function seqColor(t) {
  const r = ramp();
  return r[Math.max(0, Math.min(r.length - 1, Math.round(t * (r.length - 1))))];
}

// ---------- tooltip ----------
const tip = () => document.getElementById("tooltip");

function bindTooltip(el, lines) {
  const show = (ev) => {
    const t = tip();
    t.replaceChildren(h("strong", {}, lines[0]), ...lines.slice(1).map((l) => h("div", {}, l)));
    t.hidden = false;
    const x = ev.clientX ?? el.getBoundingClientRect().right;
    const y = ev.clientY ?? el.getBoundingClientRect().top;
    const w = t.offsetWidth;
    t.style.left = `${Math.min(x + 12, window.innerWidth - w - 8)}px`;
    t.style.top = `${y + 12}px`;
  };
  const hide = () => { tip().hidden = true; };
  el.addEventListener("pointermove", show);
  el.addEventListener("pointerleave", hide);
}

function tableView(summary, columns, rows) {
  return h("details", {}, h("summary", {}, summary), table(columns, rows));
}

/**
 * Horizontal bar chart (single series, or emphasis: highlighted vs muted bars).
 * items: [{label, value, tooltip: [..lines], muted?}]
 */
export function barChart({ title, items, max = 1, format = (v) => v.toFixed(2), refLine, legend, tableColumns, tableRows }) {
  const row = 28, bar = 18, labelW = 150, valueW = 56, width = 640;
  const plotW = width - labelW - valueW;
  const top = 8, height = top + items.length * row + 22;
  const x = (v) => labelW + (Math.max(0, v) / max) * plotW;

  const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, width, role: "img", "aria-label": title });
  // gridlines + ticks at 0, .25 .. 1 of max
  for (let i = 0; i <= 4; i++) {
    const gx = labelW + (plotW * i) / 4;
    svg.append(s("line", { class: i === 0 ? "axis" : "gridline", x1: gx, x2: gx, y1: top - 4, y2: height - 20 }));
    svg.append(s("text", { x: gx, y: height - 6, "text-anchor": "middle" }, format((max * i) / 4)));
  }
  items.forEach((it, i) => {
    const y = top + i * row + (row - bar) / 2;
    const w = Math.max(1, x(it.value) - labelW);
    svg.append(s("text", { x: labelW - 8, y: y + bar / 2 + 4, "text-anchor": "end" }, truncate(it.label, 22)));
    // 4px rounded data end, square at the baseline: rect + square-off overlay on the left
    const g = s("g", {});
    g.append(s("rect", { class: `mark${it.muted ? " muted" : ""}`, x: labelW, y, width: w, height: bar, rx: Math.min(4, w / 2) }));
    if (w > 4) g.append(s("rect", { class: `mark${it.muted ? " muted" : ""}`, x: labelW, y, width: 4, height: bar }));
    // generous hit target: the full row
    const hit = s("rect", { x: 0, y: top + i * row, width, height: row, fill: "transparent" });
    g.append(hit);
    bindTooltip(hit, it.tooltip || [format(it.value), it.label]);
    svg.append(g);
    svg.append(s("text", { class: "value-label", x: labelW + w + 6, y: y + bar / 2 + 4 }, format(it.value)));
  });
  if (refLine) {
    const rx = x(refLine.value);
    svg.append(s("line", { class: "ref", x1: rx, x2: rx, y1: top - 4, y2: height - 20 }));
  }

  return h("figure", { class: "chart" },
    h("figcaption", { class: "visually-hidden" }, title),
    legend ? h("div", { class: "legend" }, legend) : null,
    svg,
    tableView(t("chart.show_table"), tableColumns, tableRows),
  );
}

/** Confusion matrix heatmap, row-normalized (share of each true class). */
export function confusionHeatmap({ labels, matrix }) {
  const n = labels.length;
  const cell = Math.max(18, Math.min(34, Math.floor(520 / n)));
  const left = 96, top = 92;
  const width = left + n * cell + 8, height = top + n * cell + 8;
  const short = (l) => l.replace(/^[A-Z]+_/, "");
  const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, width, role: "img",
    "aria-label": t("chart.confusion_aria") });

  svg.append(s("text", { x: left + (n * cell) / 2, y: 12, "text-anchor": "middle" }, t("chart.predicted")));
  svg.append(s("text", { x: 10, y: top - 8 }, t("chart.true")));
  labels.forEach((l, j) => {
    const cx = left + j * cell + cell / 2;
    svg.append(s("text", { x: cx, y: top - 8, "text-anchor": "start", transform: `rotate(-60 ${cx} ${top - 8})` }, short(l)));
  });
  matrix.forEach((r, i) => {
    const total = r.reduce((a, b) => a + b, 0) || 1;
    svg.append(s("text", { x: left - 6, y: top + i * cell + cell / 2 + 4, "text-anchor": "end" }, short(labels[i])));
    r.forEach((v, j) => {
      const share = v / total;
      const rect = s("rect", {
        class: "cell", x: left + j * cell, y: top + i * cell, width: cell, height: cell,
        fill: v === 0 ? "var(--surface-2)" : seqColor(share), rx: 2,
      });
      bindTooltip(rect, [`${fmt.pct(share, 1)} (${fmt.int(v)})`,
        t("chart.cell_tip", { truth: labels[i], predicted: labels[j] })]);
      svg.append(rect);
      if (i === j && cell >= 26 && share >= 0.995) { /* full diagonal is common; keep quiet */ }
    });
  });

  const legend = h("div", { class: "legend" },
    h("span", {}, t("chart.share_legend")),
    h("span", {}, h("span", { class: "swatch", style: `background:${ramp()[0]}` }), t("chart.low")),
    h("span", {}, h("span", { class: "swatch", style: `background:${ramp()[SEQ.length - 1]}` }), t("chart.high")),
    h("span", {}, h("span", { class: "swatch", style: "background:var(--surface-2);border:1px solid var(--border)" }), t("chart.none")),
  );

  const cols = [{ key: "true", label: t("chart.corner") },
    ...labels.map((l, j) => ({ key: j, label: short(l), num: true }))];
  const rows = matrix.map((r, i) => ({ true: labels[i], ...Object.fromEntries(r.map((v, j) => [j, v])) }));
  return h("figure", { class: "chart" },
    h("figcaption", { class: "visually-hidden" }, t("eval.confusion")),
    legend, svg, tableView(t("chart.show_counts"), cols, rows));
}

function truncate(text, n) {
  const t = String(text);
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
}
