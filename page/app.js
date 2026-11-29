'use strict';
/* Manifold Steering Lab: page logic.  Data comes from data.json (see build_page.py). */
const ALL = ["linear","pca_spline","ambient_replace","ambient_tangent","tangent_flow","graph_geodesic","discovered"];
const LABEL = {linear:"Linear (difference of means)", pca_spline:"PCA + manifold, replace", ambient_replace:"Full-space manifold, replace",
  ambient_tangent:"Full-space manifold, offset transported", tangent_flow:"Steering vector projected onto tangent", graph_geodesic:"Graph geodesic over raw activations",
  discovered:"Discovered geometry, no prior"};
const DESC = {
  linear:"<code>h + t (c_target − c_source)</code>. The usual steering vector, added to the natural activation. It cuts the chord across the manifold.",
  pca_spline:"The Goodfire recipe: reduce to 64 principal components, fit the manifold through the reduced centroids, overwrite those coordinates with a point moving along it, keep the orthogonal remainder.",
  ambient_replace:"The same manifold fitted directly in the full residual space, with no PCA. The activation is projected onto the manifold and replaced by on-manifold points.",
  ambient_tangent:"Full-space manifold, but only the base point moves. The off-manifold part <code>r</code> of the natural activation is kept and transported so it stays normal to the manifold.",
  tangent_flow:"The literal reading of projecting a steering direction: integrate <code>dh/dt = P_T(h) v</code>, where <code>P_T</code> projects the fixed linear vector <code>v</code> onto the tangent space. Given the same budget as linear steering, its path is never longer than the chord, so it stops short on a curved manifold.",
  graph_geodesic:"No fitted manifold: the shortest path through the k-nearest-neighbor graph of raw activations, ending at the target centroid.",
  discovered:"No prior about the concept's shape. The neighbor graph is recovered from the centroids with the relative neighborhood graph, dropping edges longer than 1.5 times the local spacing. The route is the shortest path through it, and the path is a cubic spline through the route's centroids with the offset transported."
};
const SCH_NOTE = {
  linear:"The steering vector is added in a straight line. The path cuts the chord, so it leaves the circle and passes close to the center when the target is far.",
  pca_spline:"The activation is first snapped to the start centroid, then replaced by points moving along the circle. Whatever h carried off the circle in the fitted coordinates is discarded.",
  ambient_replace:"The activation is projected onto the circle, then replaced by points moving along it. The off-circle part of h is discarded.",
  ambient_tangent:"Only the base point moves along the circle. The off-circle part r of h rides along, kept normal to the circle, so the path starts exactly at h.",
  tangent_flow:"The fixed linear vector v is projected onto the tangent at every step. As the path turns, less of v lies along the circle, and with the same budget as linear steering the path stops short.",
  graph_geodesic:"No circle is fitted. The path hops through natural activations and centroids along the shortest route in their neighbor graph, in straight segments.",
  discovered:"The ring of neighbors is recovered from the centroids alone (dashed). The path follows a spline through the centroids on the route, with r riding along."
};
const COLS = [
  ["coverage","Steps toward target, in order","higher",v=>v.toFixed(2)],
  ["end_correct","Reaches target","higher",v=>v.toFixed(2)],
  ["skips","Jumps between non-neighbors","lower",v=>v.toFixed(2)],
  ["max_step","Largest single jump","lower",v=>v.toFixed(3)],
  ["other_max","Peak off-concept probability","lower",v=>v.toFixed(3)],
  ["behavior_dev","Distance from behavior manifold","lower",v=>v.toFixed(3)],
  ["start_shift","Output change before steering","lower",v=>v.toFixed(3)],
  ["norm_min_ratio","Smallest norm along path","near 1",v=>v.toFixed(2)]
];
const TABLE_ORDER = ["end_correct","coverage","skips","max_step","other_max","behavior_dev","start_shift","norm_min_ratio"];
const UNIT = new Set(["coverage","end_correct","other_max"]);
const SHORTC = {week:"Z7 circle", month:"Z12 circle", line:"Interval", torus:"Torus", ball:"Sphere"};

const $ = id => document.getElementById(id);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const mcolor = m => css("--s" + (ALL.indexOf(m) + 1));
const isDark = () => { const t = document.documentElement.dataset.theme; return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches; };
const RAMP_L = ["#ffffff","#cce3fd","#84b9f3","#338ced","#1b64be","#0e3d7e"], RAMP_D = ["#191c22","#0e3d7e","#1757ac","#2370cd","#519ced","#b6d5f8"];
const hex = h => [1,3,5].map(i => parseInt(h.slice(i, i + 2), 16));
function rampRGB(x) { const R = isDark() ? RAMP_D : RAMP_L; const y = Math.max(0, Math.min(1, x)) * (R.length - 1); const i = Math.min(R.length - 2, Math.floor(y)), f = y - i; const a = hex(R[i]), b = hex(R[i + 1]); return a.map((v, k) => Math.round(v + (b[k] - v) * f)); }
const ramp = x => `rgb(${rampRGB(x).join(",")})`;
const seq = p => ramp(Math.sqrt(Math.max(0, p)));
const textOn = rgb => (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255 < 0.5 ? "#ffffff" : "#111318";
const el = (tag, props = {}, kids = []) => { const e = document.createElement(tag); for (const k in props) { if (k === "text") e.textContent = props[k]; else if (k === "html") e.innerHTML = props[k]; else e.setAttribute(k, props[k]); } kids.forEach(c => e.appendChild(c)); return e; };
const svg = (tag, props = {}, text) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in props) e.setAttribute(k, props[k]); if (text != null) e.textContent = text; return e; };
const avg = a => a.reduce((x, y) => x + y, 0) / a.length;
const tip = $("tip");
function showTip(ev, build) { tip.textContent = ""; build(tip); tip.style.display = "block"; const w = tip.offsetWidth, h = tip.offsetHeight; tip.style.left = Math.max(4, Math.min(innerWidth - w - 8, ev.clientX + 12)) + "px"; tip.style.top = Math.max(8, ev.clientY - h - 10) + "px"; }
const hideTip = () => tip.style.display = "none";
function tipRows(t, head, rows) { if (head) t.appendChild(el("div", {class: "h", text: head}));
  rows.forEach(r => { const k = el("i"); k.style.background = r.color || "transparent"; t.appendChild(el("div", {class: "r"}, [k, el("b", {text: r.value}), document.createTextNode(" " + r.label)])); }); }
function niceTicks(lo, hi, n) { const s0 = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(s0))), f = s0 / mag; const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag; const out = []; for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10)); return out; }
function niceMax(v) { if (!(v > 0)) return 1; const mag = Math.pow(10, Math.floor(Math.log10(v))), f = v / mag; return ([1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(x => f <= x + 1e-9)) * mag; }
const fmtAuto = hi => v => hi >= 10 ? v.toFixed(0) : hi >= 1 ? v.toFixed(1).replace(/\.0$/, "") : hi >= 0.1 ? v.toFixed(2) : v.toFixed(3);

let DATA, S = {run: 0, task: 0, pair: 0, t: 0, route: "all", found: true, metric: "coverage", scope: "all", seed: "both", gmode: "after",
  on: Object.fromEntries(ALL.map(m => [m, true]))};
const cur = () => { const run = DATA.runs[S.run], task = run.tasks[S.task], pair = task.viz.pairs[S.pair]; return {run, task, pair}; };
const methodsOf = task => ALL.filter(m => (task.methods || ALL).includes(m));
const mainRuns = () => DATA.runs.filter(r => r.kind === "main");
const shortName = t => SHORTC[t.task] || t.label;

/* ------------------------------------------------------------------ generic line chart */
function lineChart(host, o) {
  const W = o.W || 340, H = o.H || 210, m = {l: 44, r: 12, t: 12, b: o.xTitle ? 42 : 26};
  const x0 = Math.min(...o.xs), x1 = Math.max(...o.xs), [y0, y1] = o.yDomain;
  const sx = x => m.l + (x1 === x0 ? 0.5 : (x - x0) / (x1 - x0)) * (W - m.l - m.r);
  const sy = y => H - m.b - (Math.max(y0, Math.min(y1, y)) - y0) / (y1 - y0) * (H - m.t - m.b);
  const s = svg("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || ""});
  niceTicks(y0, y1, 4).forEach(v => { s.appendChild(svg("line", {x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v), style: "stroke:var(--rule)", "stroke-width": 1}));
    s.appendChild(svg("text", {x: m.l - 6, y: sy(v) + 3.5, "text-anchor": "end"}, o.yFmt(v))); });
  o.xTicks.forEach(k => s.appendChild(svg("text", {x: sx(k.x), y: H - m.b + 14, "text-anchor": "middle"}, k.label)));
  if (o.xTitle) s.appendChild(svg("text", {x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", class: "sub"}, o.xTitle));
  (o.refs || []).forEach(r => { s.appendChild(svg("line", {x1: m.l, x2: W - m.r, y1: sy(r.y), y2: sy(r.y), style: "stroke:var(--ink-2)", "stroke-width": 1.5}));
    if (r.label) s.appendChild(svg("text", {x: m.l + 4, y: sy(r.y) - 4, "text-anchor": "start", class: "sub"}, r.label)); });
  if (o.mark != null) { const ln = svg("line", {class: "tmark", x1: sx(o.mark), x2: sx(o.mark), y1: m.t, y2: H - m.b, style: "stroke:var(--ink)", "stroke-width": 1, opacity: 0.55}); ln.dataset.x0 = sx(0); ln.dataset.dx = sx(1) - sx(0); s.appendChild(ln); }
  o.series.forEach(se => { let d = "", pen = false; se.values.forEach((v, i) => { if (v == null) { pen = false; return; } d += (pen ? "L" : "M") + sx(o.xs[i]).toFixed(1) + " " + sy(v).toFixed(1); pen = true; });
    s.appendChild(svg("path", {d, fill: "none", style: `stroke:${se.color}`, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round"}));
    if (o.xs.length <= 14) se.values.forEach((v, i) => { if (v != null) s.appendChild(svg("circle", {cx: sx(o.xs[i]), cy: sy(v), r: 3, style: `fill:${se.color};stroke:var(--surface)`, "stroke-width": 1.5})); }); });
  const hair = svg("line", {y1: m.t, y2: H - m.b, style: "stroke:var(--ink-2)", "stroke-width": 1, visibility: "hidden"}); s.appendChild(hair);
  const dots = o.series.map(se => { const c = svg("circle", {r: 4.5, style: `fill:${se.color};stroke:var(--surface)`, "stroke-width": 2, visibility: "hidden"}); s.appendChild(c); return c; });
  const ov = svg("rect", {x: m.l - 6, y: m.t, width: W - m.l - m.r + 12, height: H - m.t - m.b, fill: "transparent"}); s.appendChild(ov);
  ov.addEventListener("pointermove", ev => { const r = s.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * W; let bi = 0, bd = 1e9;
    o.xs.forEach((x, i) => { const d = Math.abs(sx(x) - px); if (d < bd) { bd = d; bi = i; } });
    hair.setAttribute("x1", sx(o.xs[bi])); hair.setAttribute("x2", sx(o.xs[bi])); hair.setAttribute("visibility", "visible");
    dots.forEach((c, k) => { const v = o.series[k].values[bi]; if (v == null) { c.setAttribute("visibility", "hidden"); return; } c.setAttribute("cx", sx(o.xs[bi])); c.setAttribute("cy", sy(v)); c.setAttribute("visibility", "visible"); });
    showTip(ev, t => tipRows(t, o.head(bi), o.series.map(se => ({color: se.color, value: se.values[bi] == null ? "–" : (o.tipFmt || o.yFmt)(se.values[bi]), label: se.label})))); });
  ov.addEventListener("pointerleave", () => { hair.setAttribute("visibility", "hidden"); dots.forEach(c => c.setAttribute("visibility", "hidden")); hideTip(); });
  host.appendChild(s);
}
function tableToggle(host, label, build) { host.textContent = ""; const wrap = el("div", {class: "tablewrap"}); wrap.style.display = "none"; wrap.style.marginTop = "10px";
  const b = el("button", {class: "linkbtn", type: "button", "aria-expanded": "false", text: label}); b.style.marginTop = "10px";
  b.addEventListener("click", () => { const open = wrap.style.display === "none"; if (open) { wrap.textContent = ""; wrap.appendChild(build()); } wrap.style.display = open ? "block" : "none"; b.setAttribute("aria-expanded", open); b.textContent = open ? "Hide the table" : label; });
  host.appendChild(b); host.appendChild(wrap); }
function simpleTable(head, rows) { const t = el("table", {class: "small"}); t.appendChild(el("thead", {}, [el("tr", {}, head.map(h => el("th", {text: h})))]));
  const b = el("tbody"); rows.forEach(r => b.appendChild(el("tr", {}, r.map(c => el("td", {text: c}))))); t.appendChild(b); return t; }

/* ------------------------------------------------------------------ 3-D views of the explorer */
class View3D {
  constructor(cv, showFound) { this.cv = cv; this.showFound = showFound; this.yaw = 0.7; this.pitch = 0.45; this.scene = null;
    let drag = null;
    cv.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); cv.style.cursor = "grabbing"; });
    cv.addEventListener("pointerup", () => { drag = null; cv.style.cursor = "grab"; });
    cv.addEventListener("pointermove", e => {
      if (drag) { this.yaw += (e.clientX - drag[0]) * 0.01; this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + (e.clientY - drag[1]) * 0.01)); drag = [e.clientX, e.clientY]; this.draw(); hideTip(); return; }
      this.hover(e); });
    cv.addEventListener("pointerleave", hideTip);
  }
  rot(p) { const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const x = p[0] - this.c[0], y = p[1] - this.c[1], z = (p[2] || 0) - this.c[2];
    const x1 = cy * x + sy * z, z1 = -sy * x + cy * z; return [x1, cp * y - sp * z1, sp * y + cp * z1]; }
  px(p) { const r = this.rot(p); return [this.w / 2 + r[0] * this.s, this.h / 2 - r[1] * this.s, r[2]]; }
  setScene(sc) { this.scene = sc; const C = sc.centroids; this.c = [0, 1, 2].map(k => C.reduce((a, p) => a + (p[k] || 0), 0) / C.length);
    let R = 1e-9; const upd = p => { const d = Math.hypot(p[0] - this.c[0], p[1] - this.c[1], (p[2] || 0) - this.c[2]); if (d > R) R = d; };
    C.forEach(upd); sc.curves.forEach(c => c.forEach(upd)); sc.methods.forEach(m => sc.paths[m].forEach(upd));
    const rad = sc.points.map(p => Math.hypot(p[0] - this.c[0], p[1] - this.c[1], (p[2] || 0) - this.c[2])).sort((a, b) => a - b);
    const p90 = rad.length ? rad[Math.floor(0.9 * (rad.length - 1))] : 0; this.R = Math.max(R, Math.min(p90, 2.2 * R)); this.draw(); }
  draw() { if (!this.scene) return; const cv = this.cv, dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h); this.w = w; this.h = h; this.s = Math.min(w, h) * 0.44 / this.R;
    const sc = this.scene, ink = css("--ink"), ink2 = css("--ink-2"), surf = css("--surface"), acc = css("--accent");
    const depth = z => Math.max(0, Math.min(1, 0.5 + z / (2 * this.R)));
    g.fillStyle = ink2; g.globalAlpha = 0.28; sc.points.forEach(p => { const q = this.px(p); g.beginPath(); g.arc(q[0], q[1], 1.6, 0, 7); g.fill(); }); g.globalAlpha = 1;
    g.lineJoin = "round"; g.lineCap = "round"; g.strokeStyle = ink;
    const many = sc.curves.length > 1;
    const cs = sc.curves.map(c => { const q = c.map(p => this.px(p)); return [q, q.reduce((a, p) => a + p[2], 0) / q.length]; }).sort((a, b) => a[1] - b[1]);
    cs.forEach(([q, z]) => { g.globalAlpha = many ? 0.12 + 0.6 * depth(z) : 0.75; g.lineWidth = many ? 1.1 : 1.6; g.beginPath(); q.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); g.stroke(); });
    g.globalAlpha = 1;
    const cq = sc.centroids.map(p => this.px(p));
    if (this.showFound && S.found && sc.found) { g.strokeStyle = acc; g.lineWidth = 1.6; g.setLineDash([4, 4]);
      sc.found.forEach(([i, j]) => { g.globalAlpha = many ? 0.25 + 0.75 * depth((cq[i][2] + cq[j][2]) / 2) : 0.9; g.beginPath(); g.moveTo(cq[i][0], cq[i][1]); g.lineTo(cq[j][0], cq[j][1]); g.stroke(); });
      g.setLineDash([]); g.globalAlpha = 1; }
    const n = sc.centroids.length, every = n > 14 ? Math.ceil(n / 12) : 1; this.hits = [];
    g.font = `500 11px ${css("--font-mono")}`; g.textAlign = "center";
    cq.map((q, i) => [q, i]).sort((a, b) => a[0][2] - b[0][2]).forEach(([q, i]) => { const hot = i === sc.src || i === sc.tgt; const dz = many ? depth(q[2]) : 1;
      g.globalAlpha = hot ? 1 : 0.3 + 0.7 * dz; g.beginPath(); g.arc(q[0], q[1], hot ? 5 : 3.2, 0, 7); g.fillStyle = hot ? ink : surf; g.fill(); g.lineWidth = 1.4; g.strokeStyle = ink; g.stroke();
      if (hot || (i % every === 0 && n <= 40)) { g.fillStyle = hot ? ink : ink2; g.fillText(sc.names[i], q[0], q[1] - 9); }
      g.globalAlpha = 1; this.hits.push([q[0], q[1], sc.names[i] + (i === sc.src ? " (start)" : i === sc.tgt ? " (target)" : "")]); });
    sc.methods.forEach(m => { if (!S.on[m]) return; const P = sc.paths[m]; g.strokeStyle = mcolor(m); g.lineWidth = 2; g.beginPath();
      P.forEach((p, i) => { const q = this.px(p); i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); }); g.stroke(); });
    sc.methods.forEach(m => { if (!S.on[m]) return; const q = this.px(sc.paths[m][S.t]); g.beginPath(); g.arc(q[0], q[1], 5.5, 0, 7); g.fillStyle = mcolor(m); g.fill(); g.lineWidth = 2; g.strokeStyle = surf; g.stroke(); this.hits.push([q[0], q[1], LABEL[m]]); });
  }
  hover(e) { if (!this.hits) return; const r = this.cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let best = null, bd = 16;
    this.hits.forEach(h => { const d = Math.hypot(h[0] - x, h[1] - y); if (d < bd) { bd = d; best = h; } });
    if (best) showTip(e, t => t.appendChild(el("b", {text: best[2]}))); else hideTip(); }
}
let VA, VB;
function fillSelect(id, labels, value) { const s = $(id); s.textContent = ""; labels.forEach((l, i) => s.appendChild(el("option", {value: i, text: l}))); s.value = value; }

/* ------------------------------------------------------------------ Figure 1: results matrix */
function hardLabel(t) { const h = t.routes.filter(r => r.hard); return (h.length ? h[h.length - 1] : t.routes[t.routes.length - 1]).label; }
function cellValues(taskName, m, metric) { return mainRuns().filter(r => S.seed === "both" || String(r.seed) === S.seed).map(r => { const t = r.tasks.find(x => x.task === taskName);
  const src = S.scope === "all" ? {mean: t.metrics, se: t.metrics_se} : t.metrics_by_route[hardLabel(t)]; return {seed: r.seed, v: src.mean[m][metric], se: src.se[m][metric]}; }); }
function renderMatrix() {
  const col = COLS.find(c => c[0] === S.metric), tasks = mainRuns()[0].tasks, tb = $("matrix"); tb.textContent = "";
  $("mx-title").textContent = `${col[1]} (${col[2]} is better)`;
  const vals = {}; let hi = 0, lo = 1e9;
  ALL.forEach(m => tasks.forEach(t => { const c = cellValues(t.task, m, S.metric); vals[m + "|" + t.task] = c; const v = avg(c.map(x => x.v)); hi = Math.max(hi, v); lo = Math.min(lo, v); }));
  const top = UNIT.has(S.metric) ? Math.max(1, hi) : niceMax(hi), bot = UNIT.has(S.metric) || S.metric === "norm_min_ratio" ? Math.floor(lo * 10 + 1e-9) / 10 : 0;
  tb.appendChild(el("thead", {}, [el("tr", {}, [el("th", {text: "Method"}), ...tasks.map(t => el("th", {}, [document.createTextNode(shortName(t)), el("span", {class: "dir", text: S.scope === "all" ? `${t.routes.length} routes` : `route ${hardLabel(t)}`})]))])]));
  const body = el("tbody");
  ALL.forEach(m => { const sw = el("span", {class: "sw"}); sw.style.background = mcolor(m); const tr = el("tr", {}, [el("td", {}, [sw, document.createTextNode(LABEL[m])])]);
    tasks.forEach(t => { const c = vals[m + "|" + t.task], v = avg(c.map(x => x.v)), rgb = rampRGB((v - bot) / (top - bot || 1)); const td = el("td", {text: col[3](v), tabindex: "0"});
      td.style.background = `rgb(${rgb.join(",")})`; td.style.color = textOn(rgb);
      const show = ev => showTip(ev, tp => tipRows(tp, `${LABEL[m]} · ${shortName(t)}`, c.map(x => ({value: col[3](x.v), label: `seed ${x.seed}, ± ${x.se.toFixed(3)}`}))));
      td.addEventListener("pointermove", show); td.addEventListener("pointerleave", hideTip);
      td.addEventListener("focus", () => { const r = td.getBoundingClientRect(); show({clientX: r.left + r.width / 2, clientY: r.top}); }); td.addEventListener("blur", hideTip);
      tr.appendChild(td); });
    body.appendChild(tr); });
  tb.appendChild(body);
  const sc = $("mx-scale"); sc.textContent = ""; const bar = el("i"); bar.style.background = `linear-gradient(90deg, ${[0, 0.2, 0.4, 0.6, 0.8, 1].map(ramp).join(",")})`;
  sc.appendChild(document.createTextNode(col[3](bot))); sc.appendChild(bar); sc.appendChild(document.createTextNode(col[3](top)));
}

/* ------------------------------------------------------------------ Figure 2: distance sweep */
function sweepValue(ti, label, m, metric) { const runs = DATA.sweep.filter(r => S.seed === "both" || String(r.seed) === S.seed); return avg(runs.map(r => r.tasks[ti].metrics_by_route[label].mean[m][metric])); }
function renderSweep() {
  const host = $("sweep"); host.textContent = ""; if (!DATA.sweep || !DATA.sweep.length) return;
  const col = COLS.find(c => c[0] === S.metric), base = DATA.sweep[0].tasks, ms = ALL.filter(m => S.on[m]);
  $("sw-title").textContent = `${col[1]}, by distance to the target (${col[2]} is better)`;
  let hi = 0; const V = base.map((t, ti) => Object.fromEntries(ms.map(m => [m, t.routes.map(r => { const v = sweepValue(ti, r.label, m, S.metric); hi = Math.max(hi, v); return v; })])));
  const top = UNIT.has(S.metric) ? 1 : Math.max(niceMax(hi), S.metric === "norm_min_ratio" ? 1 : 0);
  base.forEach((t, ti) => { const card = el("div", {class: "card"}, [el("h3", {text: shortName(t)})]); card.firstChild.style.marginBottom = "6px";
    const n = t.routes.length, every = n > 8 ? 2 : 1;
    lineChart(card, {xs: t.routes.map((r, i) => i), xTicks: t.routes.map((r, i) => ({x: i, label: String(r.x)})).filter((k, i) => i % every === 0 || i === n - 1),
      xTitle: t.task === "torus" ? "diagonal steps to the target" : "steps to the target", yDomain: [0, top], yFmt: fmtAuto(top), tipFmt: col[3],
      series: ms.map(m => ({label: LABEL[m], color: mcolor(m), values: V[ti][m]})), head: i => `${shortName(t)}, target ${t.routes[i].label}`,
      aria: `${col[1]} against distance to the target for ${shortName(t)}`});
    host.appendChild(card); });
  tableToggle($("sweep-table"), "Show these values as a table", () => { const rows = [];
    base.forEach((t, ti) => t.routes.forEach((r, i) => rows.push([shortName(t), r.label, ...ms.map(m => col[3](V[ti][m][i]))])));
    return simpleTable(["Concept", "Target", ...ms.map(m => LABEL[m])], rows); });
}

/* ------------------------------------------------------------------ Figure 3: pipeline diagram */
function renderPipeline() {
  const {run, task} = cur(), host = $("pipeline"); host.textContent = "";
  const W = 1080, H = task.layer_scan ? 402 : 230, nL = task.n_layers || run.n_layers || 6, L = task.layer, n = task.class_names.length;
  const s = svg("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Forward pass through ${nL} blocks with the residual stream read and overwritten after block ${L + 1}`});
  s.style.color = css("--ink");
  const acc = "var(--accent)";
  const box = (x, y, w, h, title, sub, hot) => { s.appendChild(svg("rect", {x, y, width: w, height: h, rx: 7, style: `fill:var(--surface);stroke:${hot ? acc : "currentColor"}`, "stroke-width": hot ? 2.2 : 1.2}));
    s.appendChild(svg("text", {x: x + w / 2, y: y + (sub ? h / 2 - 3 : h / 2 + 4), "text-anchor": "middle", class: "lab"}, title));
    if (sub) s.appendChild(svg("text", {x: x + w / 2, y: y + h / 2 + 14, "text-anchor": "middle", class: "sub"}, sub)); };
  const arrow = (pts, color, label, lx, ly, anchor) => { const d = pts.map((p, i) => (i ? "L" : "M") + p[0] + " " + p[1]).join(""); const c = color || "currentColor";
    s.appendChild(svg("path", {d, fill: "none", style: `stroke:${c}`, "stroke-width": color ? 2 : 1.2}));
    const a = pts[pts.length - 2], b = pts[pts.length - 1], ang = Math.atan2(b[1] - a[1], b[0] - a[0]), k = 7;
    s.appendChild(svg("polygon", {points: [[b[0], b[1]], [b[0] - k * Math.cos(ang - 0.42), b[1] - k * Math.sin(ang - 0.42)], [b[0] - k * Math.cos(ang + 0.42), b[1] - k * Math.sin(ang + 0.42)]].map(p => p.map(v => v.toFixed(1)).join(",")).join(" "), style: `fill:${c}`}));
    if (label) s.appendChild(svg("text", {x: lx, y: ly, "text-anchor": anchor || "middle", class: "sub"}, label)); };
  const by = task.layer_scan ? 196 : 24, bh = 62, bw = 100, gap = 18, bx = i => 138 + i * (bw + gap);
  box(8, by, 112, bh, "Prompt", "TASK a k₁ k₂ =");
  arrow([[120, by + bh / 2], [bx(0) - 2, by + bh / 2]]);
  for (let i = 0; i < nL; i++) { box(bx(i), by, bw, bh, `Block ${i + 1}`, i < 2 ? "attention + MLP" : "MLP", i === L);
    arrow([[bx(i) + bw, by + bh / 2], [(i === nL - 1 ? bx(nL) : bx(i + 1)) - 2, by + bh / 2]]); }
  const ox = bx(nL); box(ox, by, W - ox - 8, bh, "Output distribution", `${n} answers + other tokens`);
  // two small bar rows above the blocks: centroid patching and between-class variance
  if (task.layer_scan) { const hmax = 46;
    [["Centroid patching", "classes produced", r => r.patch, by - 106], ["Between-class", "share of variance", r => r.between, by - 22]].forEach(([title, sub, get, base]) => {
      s.appendChild(svg("text", {x: 8, y: base - 26, class: "lab"}, title)); s.appendChild(svg("text", {x: 8, y: base - 10, class: "sub"}, sub));
      s.appendChild(svg("line", {x1: bx(0) - 6, x2: bx(nL - 1) + bw + 6, y1: base, y2: base, style: "stroke:var(--rule)", "stroke-width": 1}));
      task.layer_scan.forEach(r => { const v = get(r), h = Math.max(1.5, v * hmax), x = bx(r.layer) + bw / 2 - 11, rr = Math.min(4, h);
        const p = svg("path", {d: `M${x} ${base}V${base - h + rr}q0 ${-rr} ${rr} ${-rr}h${22 - 2 * rr}q${rr} 0 ${rr} ${rr}V${base}Z`, style: "fill:var(--s1)"});
        p.addEventListener("pointermove", ev => showTip(ev, t => tipRows(t, `Block ${r.layer + 1}`, [{value: r.patch.toFixed(2), label: "of class centroids produce their own class"}, {value: r.between.toFixed(2), label: "of the variance is between classes"}])));
        p.addEventListener("pointerleave", hideTip); s.appendChild(p);
        s.appendChild(svg("text", {x: x + 11, y: base - h - 5, "text-anchor": "middle", class: r.layer === L ? "em" : ""}, v.toFixed(2))); }); }); }
  // read / fit / write loop under the intervention block
  const cx = bx(L) + bw / 2, ly = by + 118, lh = 56, lw = 150, lg = 26;
  let x1 = Math.max(60, Math.min(W - 3 * lw - 2 * lg - 250, cx - lw * 1.5 - lg));
  const kind = {circle: "periodic cubic spline", line: "natural cubic spline", torus: "tensor-product spline", sphere: "kernel interpolant on S²"}[task.geometry] || "spline";
  box(x1, ly, lw, lh, "Class centroids", `${n} means of h`); box(x1 + lw + lg, ly, lw, lh, "Manifold γ(u)", kind); box(x1 + 2 * (lw + lg), ly, lw, lh, "Path point", "γ(u(t)) + r", true);
  arrow([[x1 + lw, ly + lh / 2], [x1 + lw + lg - 2, ly + lh / 2]]); arrow([[x1 + 2 * lw + lg, ly + lh / 2], [x1 + 2 * (lw + lg) - 2, ly + lh / 2]]);
  const rx = cx - 22, wx = cx + 22, mid = by + bh + 22;
  arrow([[rx, by + bh], [rx, mid], [x1 + lw / 2, mid], [x1 + lw / 2, ly - 2]], null, "read h at the last token", Math.min(rx, x1 + lw / 2) - 6, mid + 4, "end");
  arrow([[x1 + 2 * (lw + lg) + lw / 2, ly], [x1 + 2 * (lw + lg) + lw / 2, mid], [wx, mid], [wx, by + bh + 2]], acc, "write it back", Math.max(wx, x1 + 2 * (lw + lg) + lw / 2) + 8, mid + 4, "start");
  // scoring branch
  const sx0 = ox + (W - ox - 8) / 2; box(ox, ly, W - ox - 8, lh, "Behavior manifold", "scores on √p");
  arrow([[sx0, by + bh], [sx0, ly - 2]]);
  s.style.minWidth = "900px"; host.style.overflowX = "auto"; host.appendChild(s);
}

/* ------------------------------------------------------------------ Figure 4: method schematic */
const SCH = {focus: "ambient_tangent", timer: null, N: 60, n: 12, rho: 0.16, dl: 0.11};
function schPath(method, steps) {
  const {N, n, rho, dl} = SCH, e = a => [Math.sin(a), -Math.cos(a)], a1 = 2 * Math.PI * steps / n, cs = e(0), ct = e(a1), h = [(1 + rho) * Math.sin(dl), -(1 + rho) * Math.cos(dl)], pts = [];
  let info = {h, cs, ct, a0: dl, a1};
  if (method === "linear") for (let i = 0; i <= N; i++) pts.push([h[0] + i / N * (ct[0] - cs[0]), h[1] + i / N * (ct[1] - cs[1])]);
  else if (method === "pca_spline") for (let i = 0; i <= N; i++) pts.push(e(i / N * a1));
  else if (method === "ambient_replace") for (let i = 0; i <= N; i++) pts.push(e(dl + i / N * (a1 - dl)));
  else if (method === "ambient_tangent" || method === "discovered") for (let i = 0; i <= N; i++) { const p = e(dl + i / N * (a1 - dl)); pts.push([(1 + rho) * p[0], (1 + rho) * p[1]]); }
  else if (method === "tangent_flow") { const v = [ct[0] - cs[0], ct[1] - cs[1]]; let phi = dl; info.phis = [];
    for (let i = 0; i <= N; i++) { const p = e(phi); pts.push([(1 + rho) * p[0], (1 + rho) * p[1]]); info.phis.push(phi);
      for (let k = 0; k < 8; k++) phi += (v[0] * Math.cos(phi) + v[1] * Math.sin(phi)) / (8 * N); }
    info.v = v; info.cover = (info.phis[N] - dl) / (a1 - dl); }
  else { const way = [h]; for (let k = 1; k <= steps; k++) way.push(e(2 * Math.PI * k / n));
    const seg = way.slice(1).map((p, i) => Math.hypot(p[0] - way[i][0], p[1] - way[i][1])), tot = seg.reduce((a, b) => a + b, 0);
    for (let i = 0; i <= N; i++) { let d = i / N * tot, k = 0; while (k < seg.length - 1 && d > seg[k]) { d -= seg[k]; k++; } const f = Math.min(1, d / seg[k]); pts.push([way[k][0] + f * (way[k + 1][0] - way[k][0]), way[k][1] + f * (way[k + 1][1] - way[k][1])]); } }
  return {pts, info};
}
function renderSchematic() {
  const host = $("schematic"); host.textContent = ""; const steps = +$("sch-steps").value, ti = +$("sch-t").value, m = SCH.focus, {n, rho} = SCH;
  const W = 460, H = 400, cx = 228, cy = 205, R = 132, P = p => [cx + R * p[0], cy + R * p[1]], e = a => [Math.sin(a), -Math.cos(a)];
  const s = svg("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Schematic of the ${LABEL[m]} path on a circle of twelve class centroids`}); s.style.color = css("--ink");
  const poly = (pts, style, extra = {}) => s.appendChild(svg("polyline", Object.assign({points: pts.map(p => P(p).map(v => v.toFixed(1)).join(",")).join(" "), fill: "none", style}, extra)));
  const text = (p, dx, dy, str, cls, anchor) => s.appendChild(svg("text", {x: P(p)[0] + dx, y: P(p)[1] + dy, class: cls || "sub", "text-anchor": anchor || "middle"}, str));
  // natural activations scattered around the centroids (decorative context, fixed pattern)
  for (let k = 0; k < n; k++) for (let j = 0; j < 6; j++) { const a = 2 * Math.PI * k / n + 0.075 * Math.sin(7.3 * k + 2.1 * j), r = 1 + 0.085 * Math.cos(3.7 * k + 4.3 * j); const q = P([r * Math.sin(a), -r * Math.cos(a)]);
    s.appendChild(svg("circle", {cx: q[0], cy: q[1], r: 1.6, style: "fill:var(--ink-2)", opacity: 0.35})); }
  s.appendChild(svg("circle", {cx, cy, r: R, fill: "none", style: "stroke:currentColor", "stroke-width": 1.4, opacity: 0.8}));
  if (m === "discovered") { const ring = []; for (let k = 0; k <= n; k++) ring.push(e(2 * Math.PI * k / n)); poly(ring, "stroke:var(--accent)", {"stroke-width": 1.6, "stroke-dasharray": "4 4"}); }
  for (let k = 0; k < n; k++) { const q = P(e(2 * Math.PI * k / n)); s.appendChild(svg("circle", {cx: q[0], cy: q[1], r: k === 0 || k === steps ? 5 : 3.4, style: `fill:${k === 0 || k === steps ? "currentColor" : "var(--surface)"};stroke:currentColor`, "stroke-width": 1.3})); }
  const lin = schPath("linear", steps), pth = schPath(m, steps), I = pth.info;
  text(e(0), -12, -30, "start", "lab", "end"); const tp = e(I.a1); text(tp, tp[0] * 44, tp[1] * 44 + 4, "target", "lab", tp[0] > 0.3 ? "start" : tp[0] < -0.3 ? "end" : "middle");
  if (m !== "linear") poly(lin.pts, "stroke:var(--s1)", {"stroke-width": 1.6, opacity: 0.38});
  if (m === "pca_spline") { poly([I.h, I.cs], "stroke:currentColor", {"stroke-width": 1.2, "stroke-dasharray": "3 3"}); text(I.h, 34, -14, "snap to centroid", "sub", "start"); }
  if (m === "ambient_replace") { poly([I.h, e(I.a0)], "stroke:currentColor", {"stroke-width": 1.2, "stroke-dasharray": "3 3"}); text(I.h, 34, -14, "project onto the circle", "sub", "start"); }
  poly(pth.pts, `stroke:${mcolor(m)}`, {"stroke-width": 2.6, "stroke-linejoin": "round", "stroke-linecap": "round"});
  const pt = pth.pts[ti], q = P(pt);
  if (m === "ambient_tangent" || m === "discovered") { const a = I.a0 + ti / SCH.N * (I.a1 - I.a0), b = e(a); poly([b, pt], "stroke:currentColor", {"stroke-width": 1.6}); text(pt, b[0] * 16, b[1] * 16 + 4, "r", "lab"); }
  if (m === "tangent_flow") { const phi = I.phis[ti], tan = [Math.cos(phi), Math.sin(phi)], dot = I.v[0] * tan[0] + I.v[1] * tan[1], k = 0.42;
    const arr = (to, style) => { const A = q, B = P([pt[0] + to[0], pt[1] + to[1]]); s.appendChild(svg("line", {x1: A[0], y1: A[1], x2: B[0], y2: B[1], style, "stroke-width": 1.8}));
      const ang = Math.atan2(B[1] - A[1], B[0] - A[0]); s.appendChild(svg("polygon", {points: [[B[0], B[1]], [B[0] - 7 * Math.cos(ang - 0.42), B[1] - 7 * Math.sin(ang - 0.42)], [B[0] - 7 * Math.cos(ang + 0.42), B[1] - 7 * Math.sin(ang + 0.42)]].map(p => p.map(v => v.toFixed(1)).join(",")).join(" "), style: style.replace("stroke", "fill")})); return B; };
    const B1 = arr([k * I.v[0], k * I.v[1]], "stroke:var(--ink-2)"); s.appendChild(svg("text", {x: B1[0] + 8, y: B1[1] + 4, class: "sub", "text-anchor": "start"}, "v"));
    if (Math.abs(dot) > 0.05) { const B2 = arr([k * dot * tan[0], k * dot * tan[1]], "stroke:currentColor"); s.appendChild(svg("text", {x: B2[0] + 8, y: B2[1] + 12, class: "sub", "text-anchor": "start"}, "tangent part of v")); } }
  const hq = P(I.h); s.appendChild(svg("circle", {cx: hq[0], cy: hq[1], r: 4.2, style: "fill:currentColor;stroke:var(--surface)", "stroke-width": 1.5})); text(I.h, 12, -8, "h", "lab", "start");
  s.appendChild(svg("circle", {cx: q[0], cy: q[1], r: 6.5, style: `fill:${mcolor(m)};stroke:var(--surface)`, "stroke-width": 2}));
  host.appendChild(s);
  $("sch-steps-val").textContent = `${steps} of 12 steps away` + (steps === 6 ? " (opposite side)" : "");
  $("sch-tval").textContent = (ti / SCH.N).toFixed(2);
  const arc = I.a1 - SCH.dl, chord = 2 * Math.sin(I.a1 / 2), minR = Math.min(...lin.pts.map(p => Math.hypot(p[0], p[1]))), rd = $("sch-read"); rd.textContent = "";
  rd.appendChild(el("p", {text: SCH_NOTE[m]})); const add = (k, v) => rd.appendChild(el("div", {}, [document.createTextNode(k + " "), el("b", {text: v})]));
  add("Arc along the circle:", `${arc.toFixed(2)} R`); add("Chord of the linear path:", `${chord.toFixed(2)} R`);
  add("Linear path's closest approach to the center:", `${minR.toFixed(2)} R`);
  if (m === "tangent_flow") add("Share of the arc this path covers:", `${(100 * Math.max(0, pth.info.cover)).toFixed(0)}%`);
}
function buildSchChips() {
  const host = $("sch-methods"); host.textContent = ""; ALL.forEach(m => { const sw = el("i"); sw.style.background = mcolor(m); const b = el("button", {class: "chip", type: "button", role: "radio", "aria-checked": m === SCH.focus}, [sw, document.createTextNode(LABEL[m])]);
    b.addEventListener("click", () => { SCH.focus = m; host.querySelectorAll("button").forEach(x => x.setAttribute("aria-checked", x === b)); renderSchematic(); }); host.appendChild(b); });
}
function initSchematic() {
  $("sch-steps").addEventListener("input", renderSchematic); $("sch-t").addEventListener("input", renderSchematic);
  $("sch-play").addEventListener("click", () => { const b = $("sch-play"); if (SCH.timer) { clearInterval(SCH.timer); SCH.timer = null; b.textContent = "Play"; return; }
    b.textContent = "Pause"; SCH.timer = setInterval(() => { const t = $("sch-t"); t.value = (+t.value + 1) % (SCH.N + 1); renderSchematic(); }, 60); });
}

/* ------------------------------------------------------------------ Figure 5: the soccer-ball task */
const BALL = {yaw: 0.5, pitch: 0.3, start: 0, k1: 2, k2: 5, hits: []};
function ballWalk(start, k1, k2) { const c = DATA.c60; let v = start; const seq = [v]; c.words[k1].forEach(g => { v = c.gens[g][v]; seq.push(v); }); const mid = v; c.words[k2].forEach(g => { v = c.gens[g][v]; seq.push(v); }); return {seq, mid, end: v}; }
function ballFace(v) { let x = v[0], y = v[1], z = v[2]; BALL.yaw = Math.atan2(-x, z); const z1 = Math.hypot(x, z); BALL.pitch = Math.atan2(y, z1); }
function drawBall() {
  const cv = $("ball"), c = DATA.c60; if (!c) return; const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  const ink = css("--ink"), ink2 = css("--ink-2"), surf = css("--surface"), acc = css("--accent"), sc = Math.min(w, h) * 0.43;
  const cy = Math.cos(BALL.yaw), sy = Math.sin(BALL.yaw), cp = Math.cos(BALL.pitch), sp = Math.sin(BALL.pitch);
  const Q = c.verts.map(p => { const x1 = cy * p[0] + sy * p[2], z1 = -sy * p[0] + cy * p[2]; return [w / 2 + sc * x1, h / 2 - sc * (cp * p[1] - sp * z1), sp * p[1] + cp * z1]; });
  const al = z => 0.14 + 0.86 * Math.max(0, Math.min(1, 0.5 + z / 2));
  c.pent.forEach(f => { const z = avg(f.map(i => Q[i][2])); if (z <= 0.05) return; g.beginPath(); f.forEach((i, k) => k ? g.lineTo(Q[i][0], Q[i][1]) : g.moveTo(Q[i][0], Q[i][1])); g.closePath(); g.fillStyle = ink; g.globalAlpha = 0.09 * z + 0.02; g.fill(); });
  g.lineCap = "round"; g.strokeStyle = ink; g.lineWidth = 1.2;
  c.edges.map(e => [e, (Q[e[0]][2] + Q[e[1]][2]) / 2]).sort((a, b) => a[1] - b[1]).forEach(([e, z]) => { g.globalAlpha = 0.7 * al(z); g.beginPath(); g.moveTo(Q[e[0]][0], Q[e[0]][1]); g.lineTo(Q[e[1]][0], Q[e[1]][1]); g.stroke(); });
  const wk = ballWalk(BALL.start, BALL.k1, BALL.k2);
  g.strokeStyle = acc; g.lineWidth = 3.2; for (let i = 1; i < wk.seq.length; i++) { const a = Q[wk.seq[i - 1]], b = Q[wk.seq[i]]; g.globalAlpha = Math.max(0.3, al((a[2] + b[2]) / 2)); g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke(); }
  BALL.hits = [];
  Q.map((q, i) => [q, i]).sort((a, b) => a[0][2] - b[0][2]).forEach(([q, i]) => { g.globalAlpha = al(q[2]); g.beginPath(); g.arc(q[0], q[1], 2.6, 0, 7); g.fillStyle = ink; g.fill(); if (q[2] > -0.05) BALL.hits.push([q[0], q[1], i]); });
  const nb = c.edges.filter(e => e[0] === wk.end || e[1] === wk.end).map(e => e[0] === wk.end ? e[1] : e[0]);
  nb.forEach(i => { const q = Q[i]; g.globalAlpha = 0.42 * Math.max(0.45, al(q[2])); g.beginPath(); g.arc(q[0], q[1], 6, 0, 7); g.fillStyle = acc; g.fill(); });
  g.globalAlpha = 1; g.font = `500 12px ${css("--font-mono")}`; g.textAlign = "center";
  const mark = (i, kind) => { const q = Q[i]; g.globalAlpha = Math.max(0.5, al(q[2])); g.beginPath(); g.arc(q[0], q[1], kind === "mid" ? 4 : 7.5, 0, 7);
    if (kind === "start") { g.fillStyle = surf; g.fill(); g.lineWidth = 2.4; g.strokeStyle = ink; g.stroke(); } else if (kind === "mid") { g.fillStyle = ink2; g.fill(); } else { g.fillStyle = acc; g.fill(); g.lineWidth = 2; g.strokeStyle = surf; g.stroke(); }
    if (kind !== "mid") { g.globalAlpha = 1; g.fillStyle = ink; g.fillText(c.names[i], q[0], q[1] - 13); } };
  if (wk.mid !== BALL.start && wk.mid !== wk.end) mark(wk.mid, "mid"); mark(BALL.start, "start"); mark(wk.end, "end"); g.globalAlpha = 1;
  const sw = ballWalk(BALL.start, BALL.k2, BALL.k1), rd = $("ball-read"); rd.textContent = "";
  rd.appendChild(el("div", {}, [el("b", {text: `${c.names[BALL.start]} · ${c.labels[BALL.k1]} · ${c.labels[BALL.k2]} = ${c.names[wk.end]}`})]));
  rd.appendChild(el("div", {text: `The walk follows ${wk.seq.length - 1} edge${wk.seq.length === 2 ? "" : "s"}. ` + (sw.end === wk.end ? "Swapping the two moves gives the same answer here." : `Swapping the two moves gives ${c.names[sw.end]} instead.`)}));
}
function initBall() {
  const c = DATA.c60, cv = $("ball"); if (!c) return;
  fillSelect("ball-start", c.names, BALL.start); fillSelect("ball-k1", c.labels, BALL.k1); fillSelect("ball-k2", c.labels, BALL.k2);
  const upd = face => { BALL.start = +$("ball-start").value; BALL.k1 = +$("ball-k1").value; BALL.k2 = +$("ball-k2").value;
    if (face) { const wk = ballWalk(BALL.start, BALL.k1, BALL.k2), a = c.verts[BALL.start], b = c.verts[wk.end], m = [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; ballFace(Math.hypot(...m) > 0.2 ? m : a); } drawBall(); };
  ["ball-start", "ball-k1", "ball-k2"].forEach(id => $(id).addEventListener("change", () => upd(true)));
  $("ball-rand").addEventListener("click", () => { $("ball-start").value = Math.floor(Math.random() * 60); $("ball-k1").value = 1 + Math.floor(Math.random() * 11); $("ball-k2").value = 1 + Math.floor(Math.random() * 11); upd(true); });
  let drag = null, moved = 0;
  cv.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; moved = 0; cv.setPointerCapture(e.pointerId); cv.style.cursor = "grabbing"; });
  cv.addEventListener("pointermove", e => { if (!drag) return; const dx = e.clientX - drag[0], dy = e.clientY - drag[1]; moved += Math.abs(dx) + Math.abs(dy); BALL.yaw += dx * 0.01; BALL.pitch = Math.max(-1.5, Math.min(1.5, BALL.pitch + dy * 0.01)); drag = [e.clientX, e.clientY]; drawBall(); });
  cv.addEventListener("pointerup", e => { cv.style.cursor = "grab"; if (drag && moved < 5) { const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let best = -1, bd = 18;
      BALL.hits.forEach(h => { const d = Math.hypot(h[0] - x, h[1] - y); if (d < bd) { bd = d; best = h[2]; } }); if (best >= 0) { $("ball-start").value = best; upd(false); } } drag = null; });
  cv.addEventListener("keydown", e => { const k = {ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.12], ArrowDown: [0, 0.12]}[e.key]; if (!k) return; e.preventDefault(); BALL.yaw += k[0]; BALL.pitch = Math.max(-1.5, Math.min(1.5, BALL.pitch + k[1])); drawBall(); });
  upd(true);
}

/* ------------------------------------------------------------------ explorer: selections, heat strips, profiles */
function buildLegend(host, withFound) { host.textContent = "";
  ALL.forEach(m => { const sw = el("i"); sw.style.background = mcolor(m); const b = el("button", {class: "chip", type: "button", "aria-pressed": S.on[m], "data-m": m}, [sw, document.createTextNode(LABEL[m])]);
    b.addEventListener("click", () => { S.on[m] = !S.on[m]; document.querySelectorAll(`.chip[data-m="${m}"]`).forEach(x => x.setAttribute("aria-pressed", S.on[m])); renderHeat(); renderProfiles(); renderSweep(); VA.draw(); VB.draw(); }); host.appendChild(b); });
  if (withFound) { const fb = el("button", {class: "chip", type: "button", "aria-pressed": S.found}, [el("i", {class: "dash"}), document.createTextNode("Graph found from activations")]);
    fb.addEventListener("click", () => { S.found = !S.found; fb.setAttribute("aria-pressed", S.found); VA.draw(); }); host.appendChild(fb); } }
function refreshRun() { const run = DATA.runs[S.run]; S.task = Math.min(S.task, run.tasks.length - 1); fillSelect("sel-task", run.tasks.map(t => t.label), S.task); refreshTask(); }
function refreshTask() {
  const run = DATA.runs[S.run], task = run.tasks[S.task]; S.pair = Math.min(S.pair, task.viz.pairs.length - 1);
  fillSelect("sel-pair", task.viz.pairs.map(p => `${task.class_names[p.src]} → ${task.class_names[p.tgt]}  ·  ${p.route}${p.hard ? ", long" : ""}`), S.pair);
  const rs = $("sel-route"); rs.textContent = ""; rs.appendChild(el("option", {value: "all", text: `All routes (${task.n_eval_traj} runs)`}));
  task.routes.forEach(r => rs.appendChild(el("option", {value: r.label, text: `${r.label}${r.hard ? ", long" : ""} (${r.n} runs, ${r.graph_steps.toFixed(0)} steps)`})));
  if (S.route !== "all" && !task.routes.some(r => r.label === S.route)) S.route = "all"; rs.value = S.route;
  const T = task.T, sl = $("t"); sl.max = T - 1; S.t = Math.min(S.t, T - 1); sl.value = S.t;
  $("taskinfo").textContent = `${task.n_prompts} prompts, ${task.class_names.length} answers, ${task.d_model}-dimensional residual stream, intervention after block ${task.layer + 1} of ${task.n_layers || run.n_layers}. `
    + `The model answers ${(100 * task.accuracy).toFixed(task.accuracy > 0.9995 ? 0 : 1)}% of these prompts correctly. A natural activation sits ${task.offset_norm_over_spacing.toFixed(2)} neighbor spacings off the manifold on average. `
    + `${task.n_eval_traj} held-out steering runs per method.`;
  $("cap-act").textContent = `3 of ${task.d_model} dims, ${(100 * task.viz.var_act.reduce((a, b) => a + b, 0)).toFixed(0)}% of centroid variance`;
  $("cap-beh").textContent = `√p embedding, ${(100 * task.viz.var_beh.reduce((a, b) => a + b, 0)).toFixed(0)}% of centroid variance`;
  $("heatnote").textContent = "Each row is one answer token, each column one step along the path, and darker cells carry more probability. A clean steer is a staircase from the start row (●) to the target row (◆). The bottom row, other, is probability on tokens outside the concept."
    + (task.geometry === "torus" || task.geometry === "sphere" ? " Rows are ordered by graph distance from the start, and only answers that reach 6% are listed." : (task.class_names.length > 13 ? " Only answers that reach 6% are listed." : ""))
    + " The views and these strips show one held-out prompt.";
  renderPipeline(); renderScores(); renderFacts(); renderGraph(); renderScatter(); refreshPair();
}
function refreshPair() {
  const {task, pair} = cur(), v = task.viz, ms = methodsOf(task), paths = k => Object.fromEntries(ms.map(m => [m, pair.methods[m][k]]));
  VA.setScene({points: v.points_act, curves: v.curves_act, centroids: v.centroids_act, names: task.class_names, src: pair.src, tgt: pair.tgt, paths: paths("act"), methods: ms, found: v.found_edges});
  VB.setScene({points: v.points_beh, curves: v.curves_beh, centroids: v.centroids_beh, names: task.class_names, src: pair.src, tgt: pair.tgt, paths: paths("beh"), methods: ms});
  renderHeat(); renderProfiles(); refreshT();
}
function refreshT() { const {task} = cur(); $("tval").textContent = (S.t / (task.T - 1)).toFixed(2); VA.draw(); VB.draw();
  document.querySelectorAll(".heat .cursor").forEach(r => r.setAttribute("x", r.dataset.x0 * 1 + r.dataset.cw * S.t));
  document.querySelectorAll(".tmark").forEach(l => { const x = l.dataset.x0 * 1 + l.dataset.dx * S.t; l.setAttribute("x1", x); l.setAttribute("x2", x); }); }
function renderHeat() {
  const {task, pair} = cur(), box = $("heat"); box.textContent = ""; const n = task.class_names.length, T = task.T, rows = pair.rows.concat([n]);
  methodsOf(task).forEach(m => { if (!S.on[m]) return; const P = pair.methods[m].probs.map(r => r.map(x => x / 1000));
    const W = 330, lw = 64, rh = rows.length > 20 ? 12 : 15, cw = (W - lw - 4) / T, H = rows.length * rh + 22;
    const s = svg("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Probabilities along the ${LABEL[m]} path`});
    rows.forEach((j, r) => { const name = j === n ? "other" : task.class_names[j], y = r * rh + (j === n ? 4 : 0);
      const tx = svg("text", {x: lw - 6, y: y + rh - 4, "text-anchor": "end"}, name + (j === pair.src ? " ●" : j === pair.tgt ? " ◆" : "")); if (j === pair.src || j === pair.tgt) tx.setAttribute("class", "em"); s.appendChild(tx);
      for (let t = 0; t < T; t++) { const c = svg("rect", {x: lw + t * cw, y, width: cw - 1, height: rh - 1, rx: 1.5, fill: seq(P[t][r])});
        c.addEventListener("pointermove", ev => showTip(ev, tp => { tp.appendChild(el("b", {text: P[t][r].toFixed(3)})); tp.appendChild(document.createTextNode(`  ${name} at t = ${(t / (T - 1)).toFixed(2)}`)); }));
        c.addEventListener("pointerleave", hideTip); s.appendChild(c); } });
    const cr = svg("rect", {class: "cursor", x: lw + S.t * cw, y: -1, width: cw - 1, height: rows.length * rh + 4, fill: "none", style: "stroke:var(--ink)", "stroke-width": 1.5, rx: 2, "pointer-events": "none"}); cr.dataset.x0 = lw; cr.dataset.cw = cw; s.appendChild(cr);
    s.appendChild(svg("text", {x: lw, y: H - 2}, "t = 0")); s.appendChild(svg("text", {x: W - 4, y: H - 2, "text-anchor": "end"}, "t = 1"));
    const sw = el("i"); sw.style.background = mcolor(m); box.appendChild(el("div", {class: "card"}, [el("div", {class: "ttl"}, [sw, el("h3", {text: LABEL[m]})]), s])); });
}
function renderProfiles() {
  const {task, pair} = cur(), host = $("profiles"); host.textContent = ""; const C = task.curves && task.curves[pair.route]; $("prof-table").textContent = "";
  if (!C) { $("prof-title").textContent = ""; return; }
  const ms = methodsOf(task).filter(m => S.on[m]), T = task.T, nrun = (task.routes.find(r => r.label === pair.route) || {}).n;
  $("prof-title").textContent = `Along the path, route ${pair.route}: average of ${nrun} held-out runs`;
  const defs = [["Probability of the target answer", 0, v => v.toFixed(2), 1], ["Probability outside the concept", 1, v => v.toFixed(3), null], ["Distance from the behavior manifold", 2, v => v.toFixed(3), null]];
  defs.forEach(([title, k, f, fixed]) => { let hi = 0; ms.forEach(m => C[m].forEach(r => { hi = Math.max(hi, r[k]); })); if (k === 2) hi = Math.max(hi, task.behavior_dev_natural);
    const top = fixed || Math.max(niceMax(hi), 0.01), card = el("div", {class: "card"}, [el("h3", {text: title})]); card.firstChild.style.marginBottom = "6px";
    lineChart(card, {xs: [...Array(T).keys()], xTicks: [0, 0.5, 1].map(v => ({x: v * (T - 1), label: v === 0.5 ? "0.5" : String(v)})), xTitle: "position along the path", yDomain: [0, top], yFmt: fmtAuto(top), tipFmt: f, mark: S.t,
      series: ms.map(m => ({label: LABEL[m], color: mcolor(m), values: C[m].map(r => r[k])})), refs: k === 2 ? [{y: task.behavior_dev_natural}] : [],
      head: i => `t = ${(i / (T - 1)).toFixed(2)}`, aria: `${title} along the path for each method`});
    host.appendChild(card); });
  tableToggle($("prof-table"), "Show these values as a table", () => { const rows = []; [0, 5, 10, 15, 20].filter(i => i < T).forEach(i => ms.forEach(m => rows.push([(i / (T - 1)).toFixed(2), LABEL[m], C[m][i][0].toFixed(3), C[m][i][1].toFixed(3), C[m][i][2].toFixed(3)])));
    return simpleTable(["Position", "Method", "Target", "Outside concept", "Distance"], rows); });
}

/* ------------------------------------------------------------------ scores table and geometry facts */
function renderScores() {
  const {task} = cur(), tb = $("scores-table"); tb.textContent = ""; const ms = methodsOf(task);
  const src = S.route === "all" ? {mean: task.metrics, se: task.metrics_se} : task.metrics_by_route[S.route];
  const cols = TABLE_ORDER.map(k => COLS.find(c => c[0] === k)).filter(c => c[0] in src.mean[ms[0]]);
  tb.appendChild(el("thead", {}, [el("tr", {}, [el("th", {text: "Method"}), ...cols.map(c => el("th", {}, [document.createTextNode(c[1]), el("span", {class: "dir", text: c[2]})]))])]));
  const body = el("tbody"), best = {};
  cols.forEach(c => { const vals = ms.map(m => src.mean[m][c[0]]); best[c[0]] = c[2] === "higher" ? Math.max(...vals) : c[2] === "lower" ? Math.min(...vals) : vals.reduce((a, b) => Math.abs(b - 1) < Math.abs(a - 1) ? b : a); });
  ms.forEach(m => { const sw = el("span", {class: "sw"}); sw.style.background = mcolor(m); const tr = el("tr", {}, [el("td", {}, [sw, document.createTextNode(LABEL[m])])]);
    cols.forEach(c => { const v = src.mean[m][c[0]], se = src.se[m][c[0]], mx = Math.max(...ms.map(k => src.mean[k][c[0]]), 1e-9);
      const td = el("td", {title: `± ${se.toFixed(3)} standard error`}); td.appendChild(document.createTextNode(c[3](v)));
      const b = el("span", {class: "bar2"}); b.style.width = Math.max(2, 100 * v / mx) + "%"; td.appendChild(b); if (Math.abs(v - best[c[0]]) < 1e-9) td.className = "best"; tr.appendChild(td); });
    body.appendChild(tr); });
  tb.appendChild(body);
}
function renderFacts() {
  const {task} = cur(), fx = $("facts"); fx.textContent = "";
  const fact = (title, big, text) => fx.appendChild(el("div", {class: "fact card"}, [el("h3", {text: title}), el("div", {class: "big", text: big}), el("p", {text})]));
  const d = task.discovery.activation, hit = Math.round(d.recall * d.edges_true), raw = task.discovery.activation_raw, rawHit = Math.round(raw.recall * raw.edges_true);
  fact("Geometry found from activations", `${hit} of ${d.edges_true} edges`, `The recovered graph has ${d.edges_found} edges, ${d.edges_found - hit} of them not in the concept's true graph. Before the edge-length filter it had ${raw.edges_found} edges, ${raw.edges_found - rawHit} of them spurious.`);
  const g = task.geodesic_corr;
  fact("Shared geometry, distances", `r = ${g.manifold_r.toFixed(3)}`, `Correlation between path lengths on the activation manifold and on the behavior manifold, over all pairs of answers. Straight-line distances between centroids give r = ${g.linear_r.toFixed(3)}.`);
  const iso = task.isometry;
  fact("Shared geometry, local metric", `±${(100 * iso.scale_cv).toFixed(0)}%`, "Variation of the local length ratio between the two manifolds; 0% would be an exact isometry up to scale." + (iso.anisotropy_median ? ` Median anisotropy ${iso.anisotropy_median.toFixed(2)} (1 means the two metrics agree in every direction).` : ""));
}

/* ------------------------------------------------------------------ Figure 7: recovered graph */
function renderGraph() {
  const {task} = cur(), host = $("graph"), g = task.graph; host.textContent = ""; $("graph-keys").textContent = ""; if (!g) return;
  const geo = task.geometry, n = g.layout.length, W = 440, H = geo === "line" ? 230 : 400, pad = geo === "torus" ? 54 : 30;
  const xs = g.layout.map(p => p[0]), ys = g.layout.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sc = geo === "line" ? (W - 2 * pad) / (x1 - x0) : Math.min((W - 2 * pad) / (x1 - x0 || 1), (H - 2 * pad) / (y1 - y0 || 1));
  const X = i => geo === "line" ? pad + (xs[i] - x0) * sc : W / 2 + (xs[i] - (x0 + x1) / 2) * sc, Y = i => geo === "line" ? H - 46 : H / 2 + (ys[i] - (y0 + y1) / 2) * sc;
  const key = (i, j) => i < j ? i + "-" + j : j + "-" + i, T = new Set(g.true.map(e => key(e[0], e[1]))), U = new Set(g.used.map(e => key(e[0], e[1]))), ratio = {}; g.raw.forEach(e => { ratio[key(e[0], e[1])] = e[2]; });
  const s = svg("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Neighbor graph recovered from the class centroids for ${task.label}`}); s.style.color = css("--ink");
  const names = task.class_names, [n1, n2] = geo === "torus" ? task.shape : [0, 0];
  const pathFor = (i, j) => { const ax = X(i), ay = Y(i), bx = X(j), by = Y(j);
    if (geo === "line" && Math.abs(i - j) > 1) { const rx = Math.abs(bx - ax) / 2, ry = Math.min(H - 80, rx * 0.95); return `M${Math.min(ax, bx)} ${ay}A${rx} ${ry} 0 0 1 ${Math.max(ax, bx)} ${by}`; }
    if (geo === "torus") { const ri = Math.floor(i / n2), ci = i % n2, rj = Math.floor(j / n2), cj = j % n2;
      if (Math.abs(ri - rj) > 1 || Math.abs(ci - cj) > 1) { const st = 20;      // a wrap-around edge: two stubs leaving the grid
        return ri === rj ? `M${Math.min(ax, bx)} ${ay}h${-st}M${Math.max(ax, bx)} ${ay}h${st}` : `M${ax} ${Math.min(ay, by)}v${-st}M${ax} ${Math.max(ay, by)}v${st}`; } }
    return `M${ax} ${ay}L${bx} ${by}`; };
  const drawn = (S.gmode === "before" ? g.raw : g.used).map(e => [e[0], e[1]]), seen = new Set(drawn.map(e => key(e[0], e[1])));
  g.true.forEach(e => { if (!seen.has(key(e[0], e[1]))) s.appendChild(svg("path", {d: pathFor(e[0], e[1]), fill: "none", style: "stroke:var(--ink-2)", "stroke-width": 1.2, "stroke-dasharray": "2 4"})); });
  drawn.sort((a, b) => T.has(key(b[0], b[1])) - T.has(key(a[0], a[1]))).forEach(([i, j]) => { const k = key(i, j), ok = T.has(k), d = pathFor(i, j);
    s.appendChild(svg("path", {d, fill: "none", style: `stroke:${ok ? "currentColor" : "var(--bad)"}`, "stroke-width": ok ? 1.5 : 2, opacity: ok ? 0.8 : 1}));
    const hit = svg("path", {d, fill: "none", stroke: "transparent", "stroke-width": 12}); hit.addEventListener("pointermove", ev => showTip(ev, t => tipRows(t, `${names[i]} – ${names[j]}`, [{value: (ratio[k] || 0).toFixed(2) + "×", label: "the local spacing"}, {value: ok ? "yes" : "no", label: "in the concept's true graph"}, {value: U.has(k) ? "kept" : "dropped", label: "by the length filter"}])));
    hit.addEventListener("pointerleave", hideTip); s.appendChild(hit); });
  for (let i = 0; i < n; i++) { const c = svg("circle", {cx: X(i), cy: Y(i), r: n > 40 ? 3.4 : 4.2, style: "fill:var(--surface);stroke:currentColor", "stroke-width": 1.4});
    c.addEventListener("pointermove", ev => showTip(ev, t => t.appendChild(el("b", {text: names[i]})))); c.addEventListener("pointerleave", hideTip); s.appendChild(c);
    if (geo === "circle") { const dx = X(i) - W / 2, dy = Y(i) - H / 2, r = Math.hypot(dx, dy) || 1; s.appendChild(svg("text", {x: X(i) + 16 * dx / r, y: Y(i) + 16 * dy / r + 4, "text-anchor": "middle"}, names[i])); }
    else if (geo === "line" && i % 2 === 0) s.appendChild(svg("text", {x: X(i), y: Y(i) + 18, "text-anchor": "middle"}, names[i]));
    else if (geo === "torus" && (i < n2 || i % n2 === 0)) s.appendChild(svg("text", {x: X(i) + (i < n2 ? 0 : -28), y: Y(i) + (i < n2 ? -28 : 4), "text-anchor": i < n2 ? "middle" : "end"}, i < n2 ? String(i % n2) : String(Math.floor(i / n2)))); }
  host.appendChild(s);
  const nBad = drawn.filter(e => !T.has(key(e[0], e[1]))).length, keys = $("graph-keys"), k = (style, text) => { const i = el("i"); i.style.cssText = style; keys.appendChild(el("span", {}, [i, document.createTextNode(text)])); };
  k("background:var(--ink)", `${drawn.length - nBad} edges of the concept graph`); k("background:var(--bad)", `${nBad} edges not in it`);
  if (geo === "torus") keys.appendChild(el("span", {text: "Stubs leaving the grid are edges that wrap around the torus."}));
}

/* ------------------------------------------------------------------ Figure 8: distance scatter */
function renderScatter() {
  const {task} = cur(), host = $("scatter"), P = task.pair_dist; host.textContent = ""; $("scatter-keys").textContent = ""; if (!P) return;
  const W = 440, H = 400, m = {l: 50, r: 14, t: 12, b: 44}, xm = niceMax(Math.max(...P.map(p => Math.max(p[2], p[3])))), ym = niceMax(Math.max(...P.map(p => p[4])));
  const sx = x => m.l + x / xm * (W - m.l - m.r), sy = y => H - m.b - y / ym * (H - m.t - m.b), s = svg("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Behavior path length against activation-space distance for every pair of answers"});
  niceTicks(0, ym, 4).forEach(v => { s.appendChild(svg("line", {x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v), style: "stroke:var(--rule)", "stroke-width": 1})); s.appendChild(svg("text", {x: m.l - 6, y: sy(v) + 3.5, "text-anchor": "end"}, fmtAuto(ym)(v))); });
  niceTicks(0, xm, 5).forEach(v => s.appendChild(svg("text", {x: sx(v), y: H - m.b + 14, "text-anchor": "middle"}, fmtAuto(xm)(v))));
  s.appendChild(svg("text", {x: (m.l + W - m.r) / 2, y: H - 8, "text-anchor": "middle", class: "sub"}, "distance in activation space (neighbor spacings)"));
  s.appendChild(svg("text", {x: 13, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "sub", transform: `rotate(-90 13 ${(m.t + H - m.b) / 2})`}, "path length on the behavior manifold"));
  const dense = P.length > 400, r = dense ? 2.1 : 3.6, op = dense ? 0.55 : 0.85, c1 = mcolor("linear"), c3 = mcolor("ambient_replace");
  P.forEach(p => s.appendChild(svg("circle", {cx: sx(p[3]), cy: sy(p[4]), r, style: `fill:${c1}`, opacity: op})));
  P.forEach(p => s.appendChild(svg("circle", {cx: sx(p[2]), cy: sy(p[4]), r, style: `fill:${c3}`, opacity: op})));
  const h1 = svg("circle", {r: 6, fill: "none", style: `stroke:${css("--ink")}`, "stroke-width": 2, visibility: "hidden"}), h2 = h1.cloneNode(); s.appendChild(h1); s.appendChild(h2);
  const ov = svg("rect", {x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent"}); s.appendChild(ov);
  ov.addEventListener("pointermove", ev => { const b = s.getBoundingClientRect(), px = (ev.clientX - b.left) / b.width * W, py = (ev.clientY - b.top) / b.height * H; let best = null, bd = 400;
    P.forEach(p => { const y = sy(p[4]); [p[2], p[3]].forEach(x => { const d = (sx(x) - px) ** 2 + (y - py) ** 2; if (d < bd) { bd = d; best = p; } }); });
    if (!best) { h1.setAttribute("visibility", "hidden"); h2.setAttribute("visibility", "hidden"); hideTip(); return; }
    [[h1, best[2]], [h2, best[3]]].forEach(([c, x]) => { c.setAttribute("cx", sx(x)); c.setAttribute("cy", sy(best[4])); c.setAttribute("visibility", "visible"); });
    showTip(ev, t => tipRows(t, `${task.class_names[best[0]]} – ${task.class_names[best[1]]}`, [{color: c3, value: best[2].toFixed(2), label: "along the manifold"}, {color: c1, value: best[3].toFixed(2), label: "straight line"}, {value: best[4].toFixed(3), label: "behavior path length"}])); });
  ov.addEventListener("pointerleave", () => { h1.setAttribute("visibility", "hidden"); h2.setAttribute("visibility", "hidden"); hideTip(); });
  host.appendChild(s);
  const keys = $("scatter-keys"), k = (color, text) => { const i = el("i", {class: "dot"}); i.style.background = color; keys.appendChild(el("span", {}, [i, document.createTextNode(text)])); };
  k(c3, `along the fitted manifold, r = ${task.geodesic_corr.manifold_r.toFixed(3)}`); k(c1, `straight line between centroids, r = ${task.geodesic_corr.linear_r.toFixed(3)}`);
}

/* ------------------------------------------------------------------ static parts and wiring */
function seg(host, options, get, set) { host.textContent = ""; options.forEach(([v, label]) => { const b = el("button", {type: "button", "aria-pressed": get() === v, text: label});
  b.addEventListener("click", () => { set(v); host.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b)); }); host.appendChild(b); }); }
function renderStatic() {
  $("stamp").textContent = DATA.generated; $("lede").textContent = DATA.lede;
  const f = $("findings"); f.textContent = ""; DATA.findings.forEach((x, i) => f.appendChild(el("div", {class: "card"}, [el("div", {class: "num", text: String(i + 1).padStart(2, "0")}), el("h3", {text: x[0]}), el("p", {text: x[1]})])));
  const mt = $("methods-list"); mt.textContent = ""; ALL.forEach(m => { const sw = el("span", {class: "sw"}); sw.style.background = mcolor(m); mt.appendChild(el("div", {class: "card"}, [el("h3", {}, [sw, document.createTextNode(LABEL[m])]), el("p", {html: DESC[m]})])); });
  const lim = $("limits-list"); lim.textContent = ""; DATA.limits.forEach(x => lim.appendChild(el("li", {text: x})));
  const sm = $("sel-metric"); sm.textContent = ""; COLS.filter(c => c[0] !== "start_shift").forEach(c => sm.appendChild(el("option", {value: c[0], text: c[1]}))); sm.value = S.metric;
  seg($("seg-scope"), [["all", "All routes"], ["hard", "Longest route"]], () => S.scope, v => { S.scope = v; renderMatrix(); });
  seg($("seg-graph"), [["before", "Before length filter"], ["after", "After"]], () => S.gmode, v => { S.gmode = v; renderGraph(); });
  buildLegend($("legend"), true); buildLegend($("legend-sweep"), false);
  buildSchChips();
}
function renderAll() { renderStatic(); renderMatrix(); renderSweep(); renderSchematic(); drawBall(); refreshRun(); }
let timer = null;
function init() {
  VA = new View3D($("cv-act"), true); VB = new View3D($("cv-beh"), false);
  const start = DATA.start || {}; S.task = Math.min(start.task || 0, DATA.runs[0].tasks.length - 1); S.pair = start.pair || 0;
  S.t = Math.round((DATA.runs[0].tasks[S.task].T - 1) / 2);
  fillSelect("sel-run", DATA.runs.map(r => r.model), 0);
  renderStatic(); initSchematic(); renderMatrix(); renderSweep(); renderSchematic(); initBall(); refreshRun();
  $("sel-run").addEventListener("change", e => { S.run = +e.target.value; refreshRun(); });
  $("sel-task").addEventListener("change", e => { S.task = +e.target.value; S.pair = 0; S.route = "all"; refreshTask(); });
  $("sel-pair").addEventListener("change", e => { S.pair = +e.target.value; refreshPair(); });
  $("sel-route").addEventListener("change", e => { S.route = e.target.value; renderScores(); });
  $("sel-metric").addEventListener("change", e => { S.metric = e.target.value; renderMatrix(); renderSweep(); });
  $("sel-seed").addEventListener("change", e => { S.seed = e.target.value; renderMatrix(); renderSweep(); });
  $("t").addEventListener("input", e => { S.t = +e.target.value; refreshT(); });
  const play = $("play");
  play.addEventListener("click", () => { if (timer) { clearInterval(timer); timer = null; play.textContent = "Play"; return; }
    play.textContent = "Pause"; timer = setInterval(() => { const T = cur().task.T; S.t = (S.t + 1) % T; $("t").value = S.t; refreshT(); }, 220); });
  addEventListener("resize", () => { VA.draw(); VB.draw(); drawBall(); });
  new MutationObserver(renderAll).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderAll);
}
fetch("data.json").then(r => r.json()).then(d => { DATA = d; init(); }).catch(e => { $("lede").textContent = "Could not load data.json: " + e; });
