// Daily money chart for the sponsor dashboard: stacked bars of paid / in review / stopped, per settled day.
// Status colours carry state, always with an icon and a label in the legend and tooltip, plus a table view.
import { esc, fmtDate, rm } from "./api";

export interface DayRow { date: string; paid: number; review: number; stopped: number }

const SERIES = [
  { key: "paid", label: "Paid to shelters", icon: "✓", color: "#0aac23" },
  { key: "review", label: "In review", icon: "…", color: "#fbb315" },
  { key: "stopped", label: "Stopped", icon: "✕", color: "#dc3c3d" },
] as const;

export function dailyChart(rows: DayRow[]): string {
  if (!rows.length) return `<p class="muted">No settled days yet.</p>`;
  const W = 640, H = 220, L = 44, R = 8, T = 10, B = 28;
  const max = Math.max(1, ...rows.map((r) => r.paid + r.review + r.stopped));
  const step = niceStep(max);
  const top = Math.ceil(max / step) * step;
  const bw = (W - L - R) / rows.length;
  const y = (v: number) => T + (H - T - B) * (1 - v / top);
  let grid = "";
  for (let v = 0; v <= top + 1e-9; v += step) {
    grid += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="${v === 0 ? "#c2c2c2" : "#e7e7e7"}" stroke-width="1"/>
      <text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" class="axis">${v === 0 ? "0" : `RM${v.toFixed(0)}`}</text>`;
  }
  let bars = "";
  const labelEvery = Math.ceil(rows.length / 7);
  rows.forEach((r, i) => {
    const x = L + i * bw + Math.max(1, bw * 0.15), w = Math.max(2, bw * 0.7);
    let base = 0;
    const segs = SERIES.map((s) => ({ s, v: r[s.key] })).filter((p) => p.v > 0);
    segs.forEach((p, k) => {
      const y0 = y(base), y1 = y(base + p.v);
      const gap = k > 0 ? 2 : 0;                                // 2px surface gap between stacked fills
      const hgt = Math.max(0, y0 - y1 - gap);
      const isTop = k === segs.length - 1;
      bars += isTop && hgt > 4
        ? `<path d="M${x},${y0 - gap} V${y1 + 4} Q${x},${y1} ${x + 4},${y1} H${x + w - 4} Q${x + w},${y1} ${x + w},${y1 + 4} V${y0 - gap} Z" fill="${p.s.color}"/>`
        : `<rect x="${x}" y="${y1}" width="${w}" height="${hgt}" fill="${p.s.color}"/>`;
      base += p.v;
    });
    const tip = `${fmtDate(r.date)} · ` + SERIES.map((s) => `${s.icon} ${s.label} ${rm(r[s.key])}`).join(" · ");
    bars += `<rect x="${L + i * bw}" y="${T}" width="${bw}" height="${H - T - B}" fill="transparent" data-tip="${esc(tip)}"/>`;
    if (i % labelEvery === 0) bars += `<text x="${L + i * bw + bw / 2}" y="${H - 8}" text-anchor="middle" class="axis">${esc(fmtDate(r.date))}</text>`;
  });
  const legend = SERIES.map((s) => `<span class="lg"><i style="background:${s.color}"></i>${s.icon} ${s.label}</span>`).join("");
  const table = `<table class="data"><thead><tr><th>Day</th>${SERIES.map((s) => `<th>${s.label}</th>`).join("")}</tr></thead><tbody>
    ${rows.map((r) => `<tr><td>${esc(fmtDate(r.date))}</td>${SERIES.map((s) => `<td>${rm(r[s.key])}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  return `<div class="chart"><div class="legend">${legend}</div>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Money per day: paid, in review and stopped">${grid}${bars}</svg>
    <div class="tip" hidden></div>
    <details><summary>Show as table</summary>${table}</details></div>`;
}

/** Hover / tap tooltips for any element with data-tip inside root. */
export function wireTips(root: HTMLElement) {
  root.querySelectorAll<HTMLElement>(".chart").forEach((ch) => {
    const tip = ch.querySelector<HTMLElement>(".tip")!;
    const show = (e: Event) => {
      const t = (e.target as Element).getAttribute?.("data-tip");
      if (!t) { tip.hidden = true; return; }
      tip.textContent = t; tip.hidden = false;
      const box = ch.getBoundingClientRect(), r = (e.target as Element).getBoundingClientRect();
      tip.style.left = `${Math.min(Math.max(r.left - box.left + r.width / 2, 90), box.width - 90)}px`;
      tip.style.top = `${r.top - box.top + 20}px`;
    };
    ch.addEventListener("mousemove", show);
    ch.addEventListener("click", show);
    ch.addEventListener("mouseleave", () => (tip.hidden = true));
  });
}

function niceStep(max: number) {
  const raw = max / 4, p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw;
}
