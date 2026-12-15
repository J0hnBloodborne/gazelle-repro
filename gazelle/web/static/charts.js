/* Pure vanilla SVG charts and booktabs tables for Gaze-LLE Studio Results tab. */

const SVG_NS = "http://www.w3.org/2000/svg";

export const COLORS = {
  official: "#0F172A",
  dinov2: "#1D4ED8",
  lang: "#BE123C",
  mae: "#D97706",
  accent: "#0F766E",
  muted: "#64748B",
  grid: "#E2E8F0",
  axis: "#475569",
};

const FAMILY_COLOR = {
  official: COLORS.official,
  dinov2: COLORS.dinov2,
  lang: COLORS.lang,
  mae: COLORS.mae,
};

function backboneColor(bb, id = "") {
  if (/official/i.test(id)) return COLORS.official;
  if (/clip|siglip/i.test(bb)) return COLORS.lang;
  if (/mae/i.test(bb)) return COLORS.mae;
  return COLORS.dinov2;
}

function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = String(text);
  return node;
}

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmt(v, d = 4) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "-";
  return Number(v).toFixed(d);
}

function fmtParams(n) {
  if (!Number.isFinite(Number(n)) || Number(n) === 0) return "-";
  return `${(Number(n) / 1e6).toFixed(2)}M`;
}

const tooltipEl = document.getElementById("chart-tooltip");

function showTip(ev, title, lines) {
  if (!tooltipEl) return;
  tooltipEl.innerHTML =
    `<strong>${esc(title)}</strong>` +
    lines.map((l) => `<div>${esc(l)}</div>`).join("");
  tooltipEl.hidden = false;
  moveTip(ev);
}

function moveTip(ev) {
  if (!tooltipEl || tooltipEl.hidden) return;
  const pad = 14;
  const rect = tooltipEl.getBoundingClientRect();
  let x = ev.clientX + pad;
  let y = ev.clientY + pad;
  if (x + rect.width + 8 > window.innerWidth) x = ev.clientX - rect.width - pad;
  if (y + rect.height + 8 > window.innerHeight) y = ev.clientY - rect.height - pad;
  tooltipEl.style.left = `${Math.max(8, x)}px`;
  tooltipEl.style.top = `${Math.max(8, y)}px`;
}

function hideTip() {
  if (tooltipEl) tooltipEl.hidden = true;
}

function bindTip(node, title, lines) {
  node.style.cursor = "pointer";
  node.addEventListener("mouseenter", (e) => showTip(e, title, lines));
  node.addEventListener("mousemove", moveTip);
  node.addEventListener("mouseleave", hideTip);
}

function makeScale(domain, range) {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0 || 1;
  return (v) => r0 + ((v - d0) / span) * (r1 - r0);
}

function buildPath(pts) {
  return pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
}

function renderBooktabs(el, { cols, rows, ruleBefore = [] }) {
  if (!el) return;
  const head = cols
    .map((c) => `<th${c.num ? ' class="num"' : ""}>${esc(c.label)}</th>`)
    .join("");
  const body = rows
    .map((r, i) => {
      const cls = ruleBefore.includes(i) ? ' class="bt-mid"' : "";
      const tds = r
        .map((cell, j) => `<td${cols[j]?.num ? ' class="num"' : ""}>${cell}</td>`)
        .join("");
      return `<tr${cls}>${tds}</tr>`;
    })
    .join("");
  el.innerHTML = `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
}

/* ==========================================================================
 * Sub-tab 1: GazeFollow Core Reproduction & Backbone Comparison
 * ========================================================================== */
export function renderCoreBackbones(data, metric = "auc") {
  const host = document.getElementById("chart-core");
  const tableEl = document.getElementById("table-core");
  const curvesHost = document.getElementById("chart-curves");
  const rows = data?.gazefollow_core || [];

  if (host) {
    host.innerHTML = "";
    if (!rows.length) {
      host.innerHTML = '<p class="chart-empty">No GazeFollow evaluation data available.</p>';
    } else {
      const cfg = {
        auc: { label: "ROC AUC (higher is better)", min: 0.92, max: 0.965, ticks: [0.92, 0.93, 0.94, 0.95, 0.96], digits: 4 },
        avg_l2: { label: "Avg L2 (lower is better)", min: 0.08, max: 0.17, ticks: [0.08, 0.10, 0.12, 0.14, 0.16], digits: 4 },
        min_l2: { label: "Min L2 (lower is better)", min: 0.03, max: 0.10, ticks: [0.04, 0.06, 0.08, 0.10], digits: 4 },
      }[metric] || { label: "ROC AUC", min: 0.92, max: 0.965, ticks: [0.92, 0.93, 0.94, 0.95, 0.96], digits: 4 };

      const W = 560;
      const rowH = 34;
      const M = { t: 28, r: 62, b: 36, l: 168 };
      const H = M.t + rows.length * rowH + M.b;
      const sx = makeScale([cfg.min, cfg.max], [M.l, W - M.r]);
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `GazeFollow ${metric}` });

      cfg.ticks.forEach((t) => {
        const x = sx(t);
        svg.appendChild(svgEl("line", { x1: x, x2: x, y1: M.t, y2: H - M.b, stroke: COLORS.grid, "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x, y: H - M.b + 16, "text-anchor": "middle", fill: COLORS.axis, "font-size": 10.5 }, fmt(t, metric === "auc" ? 2 : 2)));
      });

      const pub = data?.published?.gazefollow || {};
      [
        ["Pub ViT-B", pub.vitb?.[metric], COLORS.muted],
        ["Pub ViT-L", pub.vitl?.[metric], COLORS.official],
      ].forEach(([lbl, val, col], idx) => {
        if (!Number.isFinite(val)) return;
        const x = sx(val);
        svg.appendChild(svgEl("line", { x1: x, x2: x, y1: M.t - 6, y2: H - M.b, stroke: col, "stroke-width": 1.2, "stroke-dasharray": "3 3", opacity: 0.75 }));
        svg.appendChild(svgEl("text", { x: x + (idx === 0 ? -4 : 4), y: M.t - 10, "text-anchor": idx === 0 ? "end" : "start", fill: col, "font-size": 9.5, "font-weight": 600 }, `${lbl} (${fmt(val, 3)})`));
      });

      rows.forEach((r, i) => {
        const cy = M.t + i * rowH + rowH / 2;
        const val = Number(r[metric]);
        const col = FAMILY_COLOR[r.family] || COLORS.dinov2;
        const barX = sx(Math.max(cfg.min, Math.min(cfg.max, val)));
        svg.appendChild(svgEl("text", { x: M.l - 10, y: cy + 4, "text-anchor": "end", fill: COLORS.official, "font-size": 11.5 }, r.label));
        const bar = svgEl("rect", { x: M.l, y: cy - 9, width: Math.max(2, barX - M.l), height: 18, rx: 2, fill: col, "fill-opacity": 0.88 });
        bindTip(bar, r.label, [
          `Backbone: ${r.backbone}`,
          `AUC: ${fmt(r.auc, 4)} | Avg L2: ${fmt(r.avg_l2, 4)} | Min L2: ${fmt(r.min_l2, 4)}`,
          `Trainable: ${fmtParams(r.trainable_params)} (${r.trainable_pct}%)`,
        ]);
        svg.appendChild(bar);
        svg.appendChild(svgEl("text", { x: barX + 6, y: cy + 4, fill: COLORS.axis, "font-size": 10.5, class: "svg-mono" }, fmt(val, cfg.digits)));
      });

      svg.appendChild(svgEl("text", { x: (M.l + W - M.r) / 2, y: H - 4, "text-anchor": "middle", fill: COLORS.axis, "font-size": 11 }, cfg.label));
      host.appendChild(svg);
    }
  }

  if (tableEl) {
    const pub = data?.published?.gazefollow || {};
    const tRows = [];
    if (pub.vitb) {
      tRows.push(["Published ViT-B/14 (Paper)", "<code>dinov2_vitb14</code>", fmt(pub.vitb.auc, 3), fmt(pub.vitb.avg_l2, 3), fmt(pub.vitb.min_l2, 3), "~2.83M"]);
    }
    if (pub.vitl) {
      tRows.push(["Published ViT-L/14 (Paper)", "<code>dinov2_vitl14</code>", fmt(pub.vitl.auc, 3), fmt(pub.vitl.avg_l2, 3), fmt(pub.vitl.min_l2, 3), "~2.89M"]);
    }
    const ruleIdx = tRows.length;
    rows.forEach((r) => {
      tRows.push([
        esc(r.label),
        `<code>${esc(r.backbone)}</code>`,
        fmt(r.auc, 4),
        fmt(r.avg_l2, 4),
        fmt(r.min_l2, 4),
        `${fmtParams(r.trainable_params)} (${r.trainable_pct}%)`,
      ]);
    });
    renderBooktabs(tableEl, {
      cols: [
        { label: "Run" },
        { label: "Backbone" },
        { label: "AUC", num: true },
        { label: "Avg L2", num: true },
        { label: "Min L2", num: true },
        { label: "Trainable", num: true },
      ],
      rows: tRows,
      ruleBefore: ruleIdx > 0 ? [ruleIdx] : [],
    });
  }

  if (curvesHost) {
    curvesHost.innerHTML = "";
    const curves = data?.train_curves || {};
    const defs = [
      ["vitl_gazefollow", "DINOv2 ViT-L/14", COLORS.official],
      ["vitb_gazefollow", "DINOv2 ViT-B/14", COLORS.dinov2],
      ["dinov2_vits14_gazefollow", "DINOv2 ViT-S/14", COLORS.accent],
      ["clip_vitb16_gazefollow", "CLIP ViT-B/16", COLORS.lang],
      ["siglip_vitb16_gazefollow", "SigLIP ViT-B/16", "#E11D48"],
      ["mae_vitb16_gazefollow", "MAE ViT-B/16", COLORS.mae],
    ].filter(([k]) => Array.isArray(curves[k]) && curves[k].length > 1);

    if (!defs.length) {
      curvesHost.innerHTML = '<p class="chart-empty">No training curve logs available.</p>';
      return;
    }

    const W = 540;
    const H = 250;
    const M = { t: 24, r: 128, b: 36, l: 52 };
    const yKey = metric === "min_l2" ? "min_l2" : metric === "avg_l2" ? "avg_l2" : "auc";
    const allY = defs.flatMap(([k]) => curves[k].map((p) => p[yKey]).filter(Number.isFinite));
    const yLo = Math.min(...allY);
    const yHi = Math.max(...allY);
    const pad = (yHi - yLo) * 0.1 || 0.01;
    const sx = makeScale([1, 15], [M.l, W - M.r]);
    const sy = makeScale([yLo - pad, yHi + pad], [H - M.b, M.t]);
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "15-epoch validation curves" });

    for (let i = 0; i <= 4; i++) {
      const v = yLo - pad + (i / 4) * (yHi - yLo + 2 * pad);
      const y = sy(v);
      svg.appendChild(svgEl("line", { x1: M.l, x2: W - M.r, y1: y, y2: y, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: M.l - 8, y: y + 4, "text-anchor": "end", fill: COLORS.axis, "font-size": 10 }, fmt(v, 3)));
    }
    [1, 3, 5, 8, 10, 12, 15].forEach((ep) => {
      svg.appendChild(svgEl("text", { x: sx(ep), y: H - M.b + 16, "text-anchor": "middle", fill: COLORS.axis, "font-size": 10 }, String(ep)));
    });

    defs.forEach(([key, label, col], idx) => {
      const pts = curves[key].filter((p) => Number.isFinite(p[yKey]));
      svg.appendChild(svgEl("path", { d: buildPath(pts.map((p) => [sx(p.epoch), sy(p[yKey])])), fill: "none", stroke: col, "stroke-width": 2 }));
      const last = pts[pts.length - 1];
      const dot = svgEl("circle", { cx: sx(last.epoch), cy: sy(last[yKey]), r: 3.5, fill: col });
      bindTip(dot, `${label} (Epoch ${last.epoch})`, [
        `AUC: ${fmt(last.auc, 4)}`,
        `Avg L2: ${fmt(last.avg_l2, 4)} | Min L2: ${fmt(last.min_l2, 4)}`,
      ]);
      svg.appendChild(dot);

      const ly = M.t + 10 + idx * 17;
      svg.appendChild(svgEl("line", { x1: W - M.r + 10, x2: W - M.r + 24, y1: ly, y2: ly, stroke: col, "stroke-width": 2.2 }));
      svg.appendChild(svgEl("text", { x: W - M.r + 29, y: ly + 4, fill: COLORS.official, "font-size": 10.5 }, label));
    });

    svg.appendChild(svgEl("text", { x: (M.l + W - M.r) / 2, y: H - 4, "text-anchor": "middle", fill: COLORS.axis, "font-size": 11 }, "Epoch (GazeFollow test validation)"));
    curvesHost.appendChild(svg);
  }
}

/* ==========================================================================
 * Sub-tab 2: Secondary Datasets (GOO-Real OOD, VAT, ChildPlay)
 * ========================================================================== */
export function renderSecondaryTransfer(data, dataset = "gooreal") {
  const host = document.getElementById("chart-secondary");
  const tableEl = document.getElementById("table-secondary");
  const rows = data?.secondary?.[dataset] || [];

  if (host) {
    host.innerHTML = "";
    if (!rows.length) {
      host.innerHTML = '<p class="chart-empty">No secondary dataset results available.</p>';
    } else {
      const vals = rows.map((r) => r.auc).filter(Number.isFinite);
      const minV = Math.max(0.70, Math.floor((Math.min(...vals) - 0.02) * 20) / 20);
      const maxV = Math.min(0.98, Math.ceil((Math.max(...vals) + 0.015) * 20) / 20);
      const W = 580;
      const rowH = 30;
      const M = { t: 24, r: 92, b: 36, l: 178 };
      const H = M.t + rows.length * rowH + M.b;
      const sx = makeScale([minV, maxV], [M.l, W - M.r]);
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${dataset} AUC` });

      for (let i = 0; i <= 4; i++) {
        const v = minV + (i / 4) * (maxV - minV);
        const x = sx(v);
        svg.appendChild(svgEl("line", { x1: x, x2: x, y1: M.t, y2: H - M.b, stroke: COLORS.grid, "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x, y: H - M.b + 16, "text-anchor": "middle", fill: COLORS.axis, "font-size": 10 }, fmt(v, 2)));
      }

      rows.forEach((r, i) => {
        const cy = M.t + i * rowH + rowH / 2;
        const col = backboneColor(r.backbone, r.id);
        const bx = sx(r.auc);
        svg.appendChild(svgEl("text", { x: M.l - 10, y: cy + 4, "text-anchor": "end", fill: COLORS.official, "font-size": 11 }, r.label));
        const bar = svgEl("rect", { x: M.l, y: cy - 8, width: Math.max(2, bx - M.l), height: 16, rx: 2, fill: col, "fill-opacity": 0.88 });
        const tipLines = [
          `Mode: ${r.mode} | Backbone: ${r.backbone}`,
          `AUC: ${fmt(r.auc, 4)} | L2: ${fmt(r.l2, 4)}`,
        ];
        if (r.inout_ap !== null && r.inout_ap !== undefined) tipLines.push(`In/Out AP: ${fmt(r.inout_ap, 4)}`);
        bindTip(bar, r.label, tipLines);
        svg.appendChild(bar);
        svg.appendChild(svgEl("text", { x: bx + 6, y: cy + 4, fill: COLORS.axis, "font-size": 10, class: "svg-mono" }, `${fmt(r.auc, 4)} (L2 ${fmt(r.l2, 3)})`));
      });

      svg.appendChild(svgEl("text", { x: (M.l + W - M.r) / 2, y: H - 4, "text-anchor": "middle", fill: COLORS.axis, "font-size": 11 }, `${dataset.toUpperCase()} ROC AUC (higher is better)`));
      host.appendChild(svg);
    }
  }

  if (tableEl) {
    const hasAp = rows.some((r) => r.inout_ap !== null && r.inout_ap !== undefined);
    const cols = [
      { label: "Run" },
      { label: "Mode" },
      { label: "Backbone" },
      { label: "AUC", num: true },
      { label: "L2", num: true },
    ];
    if (hasAp) cols.push({ label: "In/Out AP", num: true });
    renderBooktabs(tableEl, {
      cols,
      rows: rows.map((r) => {
        const base = [esc(r.label), esc(r.mode), `<code>${esc(r.backbone)}</code>`, fmt(r.auc, 4), fmt(r.l2, 4)];
        if (hasAp) base.push(r.inout_ap != null ? fmt(r.inout_ap, 4) : "-");
        return base;
      }),
    });
  }
}

/* ==========================================================================
 * Sub-tab 3: Decoder Depth & Perturbation Robustness
 * ========================================================================== */
export function renderRobustness(data, metric = "auc") {
  const depthHost = document.getElementById("chart-depth");
  const pertHost = document.getElementById("chart-perturb");
  const tableEl = document.getElementById("table-robustness");

  const depths = data?.decoder_depth || [];
  if (depthHost) {
    depthHost.innerHTML = "";
    if (depths.length) {
      const vals = depths.map((d) => Number(d[metric]));
      const lo = metric === "auc" ? Math.min(0.925, Math.min(...vals) - 0.005) : 0.09;
      const hi = metric === "auc" ? 0.960 : Math.max(0.18, Math.max(...vals) + 0.01);
      const W = 460;
      const rowH = 38;
      const M = { t: 20, r: 58, b: 36, l: 136 };
      const H = M.t + depths.length * rowH + M.b;
      const sx = makeScale([lo, hi], [M.l, W - M.r]);
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Decoder depth ablation" });

      for (let i = 0; i <= 4; i++) {
        const v = lo + (i / 4) * (hi - lo);
        const x = sx(v);
        svg.appendChild(svgEl("line", { x1: x, x2: x, y1: M.t, y2: H - M.b, stroke: COLORS.grid, "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x, y: H - M.b + 16, "text-anchor": "middle", fill: COLORS.axis, "font-size": 10 }, fmt(v, 3)));
      }

      depths.forEach((d, i) => {
        const cy = M.t + i * rowH + rowH / 2;
        const val = Number(d[metric]);
        const bx = sx(val);
        const col = d.no_prompt ? COLORS.lang : d.num_layers === 2 ? COLORS.accent : COLORS.dinov2;
        svg.appendChild(svgEl("text", { x: M.l - 10, y: cy + 4, "text-anchor": "end", fill: COLORS.official, "font-size": 11 }, d.label));
        const bar = svgEl("rect", { x: M.l, y: cy - 9, width: Math.max(2, bx - M.l), height: 18, rx: 2, fill: col, "fill-opacity": 0.88 });
        bindTip(bar, d.label, [
          `AUC: ${fmt(d.auc, 4)} | Avg L2: ${fmt(d.avg_l2, 4)} | Min L2: ${fmt(d.min_l2, 4)}`,
          `Params: ${fmtParams(d.trainable_params)}`,
        ]);
        svg.appendChild(bar);
        svg.appendChild(svgEl("text", { x: bx + 6, y: cy + 4, fill: COLORS.axis, "font-size": 10.5, class: "svg-mono" }, fmt(val, 4)));
      });
      svg.appendChild(svgEl("text", { x: (M.l + W - M.r) / 2, y: H - 4, "text-anchor": "middle", fill: COLORS.axis, "font-size": 11 }, metric === "auc" ? "GazeFollow AUC" : "GazeFollow Avg L2"));
      depthHost.appendChild(svg);
    }
  }

  const perts = data?.perturbations || [];
  const condKeys = ["clean", "jitter_0.1", "jitter_0.25", "jitter_0.5", "prompt_drop", "swap_boxes"];
  const condLabels = ["Clean", "Jit 0.1", "Jit 0.25", "Jit 0.5", "Drop", "Swap"];
  const pColors = [COLORS.official, COLORS.accent, COLORS.dinov2];

  if (pertHost) {
    pertHost.innerHTML = "";
    if (perts.length) {
      const allV = perts.flatMap((p) => condKeys.map((c) => p.conditions?.[c]?.[metric]).filter(Number.isFinite));
      const lo = Math.min(...allV);
      const hi = Math.max(...allV);
      const pad = (hi - lo) * 0.12 || 0.01;
      const W = 500;
      const H = 248;
      const M = { t: 28, r: 22, b: 42, l: 54 };
      const sx = makeScale([0, condKeys.length - 1], [M.l, W - M.r]);
      const sy = makeScale([lo - pad, hi + pad], [H - M.b, M.t]);
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Bbox perturbation stress test" });

      for (let i = 0; i <= 4; i++) {
        const v = lo - pad + (i / 4) * (hi - lo + 2 * pad);
        const y = sy(v);
        svg.appendChild(svgEl("line", { x1: M.l, x2: W - M.r, y1: y, y2: y, stroke: COLORS.grid, "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x: M.l - 8, y: y + 4, "text-anchor": "end", fill: COLORS.axis, "font-size": 10 }, fmt(v, 3)));
      }
      condLabels.forEach((lbl, idx) => {
        svg.appendChild(svgEl("text", { x: sx(idx), y: H - M.b + 18, "text-anchor": "middle", fill: COLORS.axis, "font-size": 10.5 }, lbl));
      });

      perts.forEach((p, pi) => {
        const col = pColors[pi % pColors.length];
        const cleanVal = p.conditions?.clean?.[metric];
        const pts = [];
        condKeys.forEach((ck, ci) => {
          const entry = p.conditions?.[ck];
          if (entry && Number.isFinite(entry[metric])) pts.push({ ci, ck, entry, val: entry[metric] });
        });
        svg.appendChild(svgEl("path", { d: buildPath(pts.map((pt) => [sx(pt.ci), sy(pt.val)])), fill: "none", stroke: col, "stroke-width": 2.2 }));
        pts.forEach((pt) => {
          const dot = svgEl("circle", { cx: sx(pt.ci), cy: sy(pt.val), r: 4, fill: "#FFFFFF", stroke: col, "stroke-width": 2 });
          const delta = Number.isFinite(cleanVal) ? pt.val - cleanVal : 0;
          bindTip(dot, `${p.label} (${condLabels[pt.ci]})`, [
            `AUC: ${fmt(pt.entry.auc, 4)} | Avg L2: ${fmt(pt.entry.avg_l2, 4)}`,
            `Delta vs clean: ${delta >= 0 ? "+" : ""}${fmt(delta, 4)}`,
          ]);
          svg.appendChild(dot);
        });
        const lx = M.l + pi * 142;
        svg.appendChild(svgEl("line", { x1: lx, x2: lx + 14, y1: 12, y2: 12, stroke: col, "stroke-width": 2.2 }));
        svg.appendChild(svgEl("text", { x: lx + 19, y: 16, fill: COLORS.official, "font-size": 10.5 }, p.label));
      });
      pertHost.appendChild(svg);
    }
  }

  if (tableEl && perts.length) {
    renderBooktabs(tableEl, {
      cols: [
        { label: "Model" },
        ...condLabels.map((l) => ({ label: l, num: true })),
      ],
      rows: perts.map((p) => [
        esc(p.label),
        ...condKeys.map((ck) => fmt(p.conditions?.[ck]?.[metric], 4)),
      ]),
    });
  }
}

/* ==========================================================================
 * Sub-tab 4: Diagnostics & Further Work (PCD, UWTF Temporal, Residual Audit)
 * ========================================================================== */
function pcdSeriesLabel(key) {
  if (key.includes("gazefollow")) return "GazeFollow ViT-B";
  if (key.includes("vitl")) return "GOO-Real ViT-L";
  if (key.includes("clip")) return "GOO-Real CLIP";
  return "GOO-Real ViT-B";
}

export function renderDiagnosticsFurtherWork(data, diagMetric = "auc") {
  const diag = data?.diagnostics || {};
  const pcdHost = document.getElementById("chart-pcd");
  const tempHost = document.getElementById("chart-temporal");
  const auditEl = document.getElementById("table-audit");

  if (pcdHost) {
    pcdHost.innerHTML = "";
    const palette = [COLORS.dinov2, COLORS.official, COLORS.lang, COLORS.accent];
    const series = [];
    for (const [key, obj] of Object.entries(diag)) {
      const map = obj?.saliency_contrastive;
      if (!map || typeof map !== "object") continue;
      const pts = Object.entries(map)
        .map(([g, m]) => ({ g: Number(g), v: Number(m?.[diagMetric]), m }))
        .filter((p) => Number.isFinite(p.g) && Number.isFinite(p.v))
        .sort((a, b) => a.g - b.g);
      if (pts.length > 1) {
        series.push({ key, label: pcdSeriesLabel(key), color: palette[series.length % palette.length], pts });
      }
    }

    if (!series.length) {
      pcdHost.innerHTML = '<p class="chart-empty">No Prompt-Contrastive Decoding sweeps exported yet.</p>';
    } else {
      const W = 540;
      const H = 290;
      const M = { t: 28, r: 124, b: 42, l: 56 };
      const allG = [...new Set(series.flatMap((s) => s.pts.map((p) => p.g)))].sort((a, b) => a - b);
      const allV = series.flatMap((s) => s.pts.map((p) => p.v));
      const lo = Math.min(...allV);
      const hi = Math.max(...allV);
      const pad = (hi - lo) * 0.12 || 0.01;
      const sx = makeScale([Math.min(0, ...allG), Math.max(0, ...allG)], [M.l, W - M.r]);
      const sy = makeScale([lo - pad, hi + pad], [H - M.b, M.t]);
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Prompt-Contrastive Gaze Decoding sweep" });

      for (let i = 0; i <= 4; i++) {
        const v = lo - pad + (i / 4) * (hi - lo + 2 * pad);
        const y = sy(v);
        svg.appendChild(svgEl("line", { x1: M.l, x2: W - M.r, y1: y, y2: y, stroke: COLORS.grid, "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x: M.l - 8, y: y + 4, "text-anchor": "end", fill: COLORS.axis, "font-size": 10 }, fmt(v, 3)));
      }
      allG.filter((_, idx) => idx % 2 === 0 || idx === allG.length - 1).forEach((g) => {
        svg.appendChild(svgEl("text", { x: sx(g), y: H - M.b + 16, "text-anchor": "middle", fill: COLORS.axis, "font-size": 10 }, fmt(g, 2)));
      });
      svg.appendChild(svgEl("line", { x1: sx(0), x2: sx(0), y1: M.t, y2: H - M.b, stroke: COLORS.official, "stroke-width": 1.2, "stroke-dasharray": "4 3", opacity: 0.6 }));
      svg.appendChild(svgEl("text", { x: sx(0) + 5, y: M.t + 11, fill: COLORS.axis, "font-size": 9.5 }, "Baseline (gamma = 0)"));

      series.forEach((s, idx) => {
        svg.appendChild(svgEl("path", { d: buildPath(s.pts.map((p) => [sx(p.g), sy(p.v)])), fill: "none", stroke: s.color, "stroke-width": 2.2 }));
        s.pts.forEach((p) => {
          const dot = svgEl("circle", { cx: sx(p.g), cy: sy(p.v), r: 3.8, fill: "#FFFFFF", stroke: s.color, "stroke-width": 1.9 });
          bindTip(dot, `${s.label} (gamma = ${fmt(p.g, 2)})`, [
            `AUC: ${fmt(p.m.auc, 4)} | L2: ${fmt(p.m.l2, 4)}`,
            `Non-salient AUC: ${fmt(p.m.non_salient_auc, 4)} | L2: ${fmt(p.m.non_salient_l2, 4)}`,
          ]);
          svg.appendChild(dot);
        });
        const ly = M.t + 14 + idx * 18;
        svg.appendChild(svgEl("line", { x1: W - M.r + 10, x2: W - M.r + 24, y1: ly, y2: ly, stroke: s.color, "stroke-width": 2.2 }));
        svg.appendChild(svgEl("text", { x: W - M.r + 29, y: ly + 4, fill: COLORS.official, "font-size": 10.5 }, s.label));
      });

      const yTitle = { auc: "ROC AUC", l2: "L2 Error", non_salient_auc: "Non-salient AUC" }[diagMetric] || diagMetric;
      svg.appendChild(svgEl("text", { x: (M.l + W - M.r) / 2, y: H - 4, "text-anchor": "middle", fill: COLORS.axis, "font-size": 11 }, `Contrastive guidance weight gamma (${yTitle})`));
      pcdHost.appendChild(svg);
    }
  }

  if (tempHost) {
    tempHost.innerHTML = "";
    const videoKeys = Object.keys(diag).filter((k) => k.startsWith("video_") && diag[k]?.sweep);
    const pts = [];
    videoKeys.forEach((vk, vi) => {
      const dsLabel = vk.includes("vat") ? "VAT" : "ChildPlay";
      for (const [cfg, m] of Object.entries(diag[vk].sweep)) {
        if (!Number.isFinite(m?.gaze_jitter) || !Number.isFinite(m?.l2)) continue;
        const color =
          cfg.startsWith("raw") ? COLORS.official :
          cfg.includes("uwtf") ? (cfg.includes("window") ? COLORS.accent : COLORS.dinov2) :
          COLORS.muted;
        pts.push({ ds: dsLabel, vi, cfg, m, x: m.gaze_jitter, y: m.l2, color });
      }
    });

    if (!pts.length) {
      tempHost.innerHTML = '<p class="chart-empty">No video temporal filtering sweeps exported yet.</p>';
    } else {
      const W = 540;
      const H = 290;
      const M = { t: 28, r: 120, b: 42, l: 56 };
      const xs = pts.map((p) => p.x);
      const ys = pts.map((p) => p.y);
      const xLo = Math.min(...xs);
      const xHi = Math.max(...xs);
      const yLo = Math.min(...ys);
      const yHi = Math.max(...ys);
      const px = (xHi - xLo) * 0.1 || 0.005;
      const py = (yHi - yLo) * 0.12 || 0.005;
      const sx = makeScale([xLo - px, xHi + px], [M.l, W - M.r]);
      const sy = makeScale([yLo - py, yHi + py], [H - M.b, M.t]);
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Temporal gaze filtering jitter vs L2" });

      for (let i = 0; i <= 4; i++) {
        const yv = yLo - py + (i / 4) * (yHi - yLo + 2 * py);
        const yy = sy(yv);
        svg.appendChild(svgEl("line", { x1: M.l, x2: W - M.r, y1: yy, y2: yy, stroke: COLORS.grid, "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x: M.l - 8, y: yy + 4, "text-anchor": "end", fill: COLORS.axis, "font-size": 10 }, fmt(yv, 4)));
      }
      for (let i = 0; i <= 4; i++) {
        const xv = xLo - px + (i / 4) * (xHi - xLo + 2 * px);
        svg.appendChild(svgEl("text", { x: sx(xv), y: H - M.b + 16, "text-anchor": "middle", fill: COLORS.axis, "font-size": 10 }, fmt(xv, 3)));
      }

      pts.forEach((p) => {
        const mark =
          p.vi === 0
            ? svgEl("circle", { cx: sx(p.x), cy: sy(p.y), r: 4.5, fill: p.color, "fill-opacity": 0.88, stroke: "#FFFFFF", "stroke-width": 1.2 })
            : svgEl("rect", { x: sx(p.x) - 4.2, y: sy(p.y) - 4.2, width: 8.4, height: 8.4, fill: p.color, "fill-opacity": 0.88, stroke: "#FFFFFF", "stroke-width": 1.2 });
        bindTip(mark, `${p.ds}: ${p.cfg}`, [
          `AUC: ${fmt(p.m.auc, 4)} | L2: ${fmt(p.m.l2, 4)}`,
          `In/Out AP: ${fmt(p.m.inout_ap, 4)}`,
          `Gaze jitter: ${fmt(p.m.gaze_jitter, 4)} | Flip rate: ${fmt(p.m.inout_flip_rate, 4)}`,
        ]);
        svg.appendChild(mark);
      });

      [
        ["Raw baseline", COLORS.official],
        ["Uniform EMA/Win", COLORS.muted],
        ["Causal UWTF", COLORS.dinov2],
        ["Window UWTF", COLORS.accent],
      ].forEach(([lbl, col], idx) => {
        const ly = M.t + 14 + idx * 18;
        svg.appendChild(svgEl("circle", { cx: W - M.r + 14, cy: ly, r: 4, fill: col }));
        svg.appendChild(svgEl("text", { x: W - M.r + 24, y: ly + 4, fill: COLORS.official, "font-size": 10.5 }, lbl));
      });

      svg.appendChild(svgEl("text", { x: (M.l + W - M.r) / 2, y: H - 4, "text-anchor": "middle", fill: COLORS.axis, "font-size": 11 }, "Frame-to-frame gaze jitter vs L2 (circle: VAT, square: ChildPlay)"));
      tempHost.appendChild(svg);
    }
  }

  if (auditEl) {
    const rn = diag.audit?.residual_norms || {};
    const entries = Object.entries(rn);
    if (!entries.length) {
      auditEl.innerHTML = "";
    } else {
      renderBooktabs(auditEl, {
        cols: [
          { label: "Checkpoint" },
          { label: "Spatial mean norm", num: true },
          { label: "Spatial max norm", num: true },
          { label: "In/Out tok mean norm", num: true },
          { label: "In/Out logit |max|", num: true },
        ],
        rows: entries.map(([name, v]) => [
          `<code>${esc(name)}</code>`,
          fmt(v.spatial_mean_norm, 1),
          fmt(v.spatial_max_norm, 1),
          fmt(v.inout_tok_mean_norm, 1),
          fmt(v.inout_logit_absmax, 2),
        ]),
      });
    }
  }
}

/* ==========================================================================
 * Sub-tab 5: Multi-Person Latency & RTX 3070 Training Benchmarks
 * ========================================================================== */
export function renderEfficiency(data) {
  const latHost = document.getElementById("chart-latency");
  const benchEl = document.getElementById("table-bench");
  const lat = data?.efficiency?.multiperson_latency || {};

  if (latHost) {
    latHost.innerHTML = "";
    const defs = [
      ["official_vitb", "ViT-B/14 (Official)", COLORS.dinov2],
      ["official_vitl", "ViT-L/14 (Official)", COLORS.lang],
      ["retrained_vitb", "ViT-B/14 (Retrained)", COLORS.accent],
    ].filter(([k]) => Array.isArray(lat[k]) && lat[k].length);

    if (defs.length) {
      const W = 540;
      const H = 290;
      const M = { t: 28, r: 58, b: 42, l: 54 };
      const maxT = Math.max(...defs.flatMap(([k]) => lat[k].map((p) => p.total_ms))) * 1.12;
      const maxP = Math.max(...defs.flatMap(([k]) => lat[k].map((p) => p.ms_per_person))) * 1.12;
      const sx = makeScale([1, 16], [M.l, W - M.r]);
      const syL = makeScale([0, maxT], [H - M.b, M.t]);
      const syR = makeScale([0, maxP], [H - M.b, M.t]);
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Multi-person latency scaling" });

      for (let i = 0; i <= 4; i++) {
        const yy = M.t + (i / 4) * (H - M.b - M.t);
        svg.appendChild(svgEl("line", { x1: M.l, x2: W - M.r, y1: yy, y2: yy, stroke: COLORS.grid, "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x: M.l - 8, y: yy + 4, "text-anchor": "end", fill: COLORS.axis, "font-size": 10 }, fmt(maxT * (1 - i / 4), 0)));
        svg.appendChild(svgEl("text", { x: W - M.r + 8, y: yy + 4, fill: COLORS.mae, "font-size": 10 }, fmt(maxP * (1 - i / 4), 0)));
      }
      [1, 2, 4, 8, 16].forEach((n) => {
        svg.appendChild(svgEl("text", { x: sx(n), y: H - M.b + 16, "text-anchor": "middle", fill: COLORS.axis, "font-size": 10.5 }, String(n)));
      });

      defs.forEach(([key, label, col], idx) => {
        const pts = lat[key];
        svg.appendChild(svgEl("path", { d: buildPath(pts.map((p) => [sx(p.num_people), syL(p.total_ms)])), fill: "none", stroke: col, "stroke-width": 2.3 }));
        svg.appendChild(svgEl("path", { d: buildPath(pts.map((p) => [sx(p.num_people), syR(p.ms_per_person)])), fill: "none", stroke: col, "stroke-width": 1.6, "stroke-dasharray": "5 4", opacity: 0.85 }));
        pts.forEach((p) => {
          const dot = svgEl("circle", { cx: sx(p.num_people), cy: syL(p.total_ms), r: 3.8, fill: col });
          bindTip(dot, `${label} (N = ${p.num_people})`, [
            `Total: ${fmt(p.total_ms, 2)} ms`,
            `Per person: ${fmt(p.ms_per_person, 2)} ms`,
          ]);
          svg.appendChild(dot);
        });
        const lx = M.l + idx * 145;
        svg.appendChild(svgEl("line", { x1: lx, x2: lx + 14, y1: 12, y2: 12, stroke: col, "stroke-width": 2.2 }));
        svg.appendChild(svgEl("text", { x: lx + 19, y: 16, fill: COLORS.official, "font-size": 10.5 }, label));
      });

      svg.appendChild(svgEl("text", { x: (M.l + W - M.r) / 2, y: H - 4, "text-anchor": "middle", fill: COLORS.axis, "font-size": 11 }, "People per image N (solid: total ms, dashed: ms/person)"));
      latHost.appendChild(svg);
    }
  }

  if (benchEl) {
    const rows = data?.efficiency?.rtx3070_bench || [];
    renderBooktabs(benchEl, {
      cols: [
        { label: "Backbone" },
        { label: "Prec." },
        { label: "Batch", num: true },
        { label: "Alloc (GB)", num: true },
        { label: "Res. (GB)", num: true },
        { label: "img/s", num: true },
        { label: "Est 15 ep (h)", num: true },
      ],
      rows: rows.map((r) => [
        `<code>${esc(r.backbone)}</code>`,
        esc(r.precision),
        String(r.batch_size),
        fmt(r.peak_alloc_gb, 2),
        fmt(r.peak_reserved_gb, 2),
        fmt(r.throughput_ips, 1),
        fmt(r.est_15ep_h, 2),
      ]),
    });
  }
}
