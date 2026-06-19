/* ============================================================
   Statistical Arbitrage showcase — rendering layer
   Dependency-free SVG charts driven by data.json (a real engine run).
   ============================================================ */
(() => {
  "use strict";

  const SVGNS = "http://www.w3.org/2000/svg";
  const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- number formatting ---------- */
  const nz = (s) => (parseFloat(s) === 0 ? s.replace("-", "") : s); // kill negative zero
  const fmt = {
    int: (v) => Math.round(v).toLocaleString("en-US"),
    num1: (v) => nz(v.toFixed(1)),
    num2: (v) => nz(v.toFixed(2)),
    num3: (v) => nz(v.toFixed(3)),
    num4: (v) => nz(v.toFixed(4)),
    pct2: (v) => nz((v * 100).toFixed(2)) + "%",
    pct3: (v) => nz((v * 100).toFixed(3)) + "%",
    compact: (v) => new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(v),
    money: (v) => "$" + Math.round(v).toLocaleString("en-US"),
    sci: (v) => {
      if (v === 0) return "0";
      const a = Math.abs(v);
      if (a >= 1e-3 && a < 1e4) return Number(v.toPrecision(3)).toString();
      return v.toExponential(1).replace("e", "e");
    },
  };

  /* ---------- tiny helpers ---------- */
  const resolve = (obj, path) => path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);
  const lin = (d0, d1, r0, r1) => (v) => (d1 === d0 ? (r0 + r1) / 2 : r0 + ((v - d0) / (d1 - d0)) * (r1 - r0));
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const ext = (arr) => [Math.min(...arr), Math.max(...arr)];

  function niceTicks(min, max, count) {
    if (min === max) return [min];
    const span = max - min;
    const step0 = span / count;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const norm = step0 / mag;
    const step = (norm >= 5 ? 5 : norm >= 2 ? 2 : 1) * mag;
    const start = Math.ceil(min / step) * step;
    const out = [];
    for (let t = start; t <= max + step * 1e-6; t += step) out.push(Math.round(t / step) * step);
    return out;
  }

  // string-builder SVG; returns markup, kept simple & fast
  const el = (tag, attrs, inner = "") => {
    let s = `<${tag}`;
    for (const k in attrs) if (attrs[k] != null) s += ` ${k}="${attrs[k]}"`;
    return s + `>${inner}</${tag}>`;
  };
  const path = (d, cls, extra = "") => `<path d="${d}" class="${cls}"${extra}/>`;
  const line = (x1, y1, x2, y2, cls, extra = "") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${cls}"${extra}/>`;
  const text = (x, y, cls, str, extra = "") => `<text x="${x}" y="${y}" class="${cls}"${extra}>${str}</text>`;
  const toPath = (xs, ys) => xs.map((x, i) => `${i ? "L" : "M"}${x.toFixed(2)} ${ys[i].toFixed(2)}`).join(" ");

  function svgOpen(w, h) {
    return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" width="100%" height="100%">`;
  }

  /* ---------- chart renderers ----------
     Each takes (node, w, h, data) and returns svg markup string. */

  function gridAndAxes(m, w, h, xd, yd, xfmt, yfmt, { xticks = 5, yticks = 5, yLabels = true } = {}) {
    const x = lin(xd[0], xd[1], m.l, w - m.r);
    const y = lin(yd[0], yd[1], h - m.b, m.t);
    let s = "";
    const yt = niceTicks(yd[0], yd[1], yticks);
    for (const t of yt) {
      const yy = y(t);
      s += line(m.l, yy, w - m.r, yy, "c-grid");
      if (yLabels) s += text(m.l - 6, yy + 3, "c-tick c-tick-y", yfmt(t));
    }
    const xt = niceTicks(xd[0], xd[1], xticks);
    for (const t of xt) {
      const xx = x(t);
      s += text(xx, h - m.b + 14, "c-tick c-tick-x", xfmt(t));
    }
    s += line(m.l, h - m.b, w - m.r, h - m.b, "c-axis");
    return { s, x, y };
  }

  const R = {
    hero(node, w, h, data) {
      const v = data.equity.values;
      const m = { t: 14, r: 14, b: 14, l: 14 };
      const [lo, hi] = ext(v);
      const pad = (hi - lo) * 0.12 || 1;
      const x = lin(0, v.length - 1, m.l, w - m.r);
      const y = lin(lo - pad, hi + pad, h - m.b, m.t);
      const xs = v.map((_, i) => x(i));
      const ys = v.map((d) => y(d));
      const base = y(v[0]);
      let s = svgOpen(w, h);
      s += line(m.l, base, w - m.r, base, "c-grid");
      s += path(toPath(xs, ys), "c-line draw", ` style="--len:1"`);
      s += `<circle cx="${xs[xs.length - 1].toFixed(2)}" cy="${ys[ys.length - 1].toFixed(2)}" r="3.2" class="c-dot-accent"/>`;
      return s + "</svg>";
    },

    scatter(node, w, h, data) {
      const sc = data.representative.scatter;
      const m = { t: 16, r: 18, b: 30, l: 52 };
      const xs0 = sc.points.map((p) => p[0]);
      const ys0 = sc.points.map((p) => p[1]);
      const xd = ext(xs0), yd = ext(ys0);
      const px = (xd[1] - xd[0]) * 0.04, py = (yd[1] - yd[0]) * 0.06;
      const X = [xd[0] - px, xd[1] + px], Y = [yd[0] - py, yd[1] + py];
      const { s: base, x, y } = gridAndAxes(m, w, h, X, Y, fmt.num2, fmt.num2, {});
      let s = svgOpen(w, h) + base;
      for (let i = 0; i < sc.points.length; i++)
        s += `<circle cx="${x(sc.points[i][0]).toFixed(2)}" cy="${y(sc.points[i][1]).toFixed(2)}" r="2.1" class="c-dot" fill-opacity="0.42"/>`;
      s += path(`M${x(sc.fit_x[0]).toFixed(2)} ${y(sc.fit_y[0]).toFixed(2)} L${x(sc.fit_x[1]).toFixed(2)} ${y(sc.fit_y[1]).toFixed(2)}`, "c-line c-line-accent");
      s += text(w - m.r, m.t + 4, "c-label", `${data.representative.x_symbol} →`, ` text-anchor="end"`);
      s += text(m.l, m.t - 2, "c-label", `↑ ${data.representative.y_symbol}`);
      return s + "</svg>";
    },

    zscore(node, w, h, data) {
      const z = data.representative.series.zscore;
      const th = data.representative.thresholds;
      const m = { t: 16, r: 46, b: 28, l: 40 };
      const zmax = Math.max(th.stop_z + 0.4, Math.max(...z.map(Math.abs)) * 1.05);
      const Y = [-zmax, zmax];
      const x = lin(0, z.length - 1, m.l, w - m.r);
      const y = lin(Y[0], Y[1], h - m.b, m.t);
      let s = svgOpen(w, h);
      // training shade
      const tx = m.l + (w - m.r - m.l) * data.representative.series.train_stop_frac;
      s += `<rect x="${m.l}" y="${m.t}" width="${(tx - m.l).toFixed(2)}" height="${h - m.b - m.t}" class="c-train"/>`;
      s += text(m.l + 6, m.t + 12, "c-label", "in-sample");
      // bands
      const band = (val, label, cls) => {
        let bs = line(m.l, y(val), w - m.r, y(val), cls) + line(m.l, y(-val), w - m.r, y(-val), cls);
        bs += text(w - m.r + 4, y(val) + 3, "c-tick", label);
        bs += text(w - m.r + 4, y(-val) + 3, "c-tick", "−" + label.replace(/[^0-9.]/g, ""));
        return bs;
      };
      s += line(m.l, y(0), w - m.r, y(0), "c-zline");
      s += band(th.entry_z, "+" + th.entry_z.toFixed(1), "c-band-accent");
      s += band(th.exit_z, "+" + th.exit_z.toFixed(1), "c-band");
      s += band(th.stop_z, "+" + th.stop_z.toFixed(1), "c-band");
      // y ticks
      for (const t of niceTicks(Y[0], Y[1], 4)) s += text(m.l - 6, y(t) + 3, "c-tick c-tick-y", t.toFixed(0));
      s += line(tx, m.t, tx, h - m.b, "c-axis");
      s += path(toPath(z.map((_, i) => x(i)), z.map((d) => y(d))), "c-line");
      s += line(m.l, h - m.b, w - m.r, h - m.b, "c-axis");
      return s + "</svg>";
    },

    mackinnon(node, w, h, data) {
      const c = data.mackinnon;
      const m = { t: 18, r: 18, b: 30, l: 44 };
      const stats = c.curve.map((p) => p.stat);
      const X = ext(stats), Y = [0, 1];
      const { s: base, x, y } = gridAndAxes(m, w, h, X, Y, (v) => v.toFixed(0), (v) => v.toFixed(1), {});
      let s = svgOpen(w, h) + base;
      // p = 0.05 reference
      s += line(m.l, y(0.05), w - m.r, y(0.05), "c-band");
      s += text(m.l + 4, y(0.05) - 4, "c-tick", "p = 0.05");
      // critical-value markers
      const crit = (stat, lbl) => line(x(stat), m.t, x(stat), h - m.b, "c-marker c-line-dash") + text(x(stat) + 4, m.t + 11, "c-marker-label", lbl);
      s += crit(c.crit_5pct, "5%");
      s += crit(c.crit_1pct, "1%");
      s += path(toPath(c.curve.map((p) => x(p.stat)), c.curve.map((p) => y(p.p))), "c-line c-line-accent");
      // pair stat annotation (off the left axis)
      s += text(m.l + 2, h - m.b - 8, "c-marker-label", `◂ pair stat ${c.pair_stat.toFixed(1)} (p≈${fmt.sci(c.pair_p)})`);
      s += text((m.l + w - m.r) / 2, h - 4, "c-label", "ADF statistic →", ` text-anchor="middle"`);
      return s + "</svg>";
    },

    bh(node, w, h, data) {
      const b = data.discovery.bh;
      const n = b.sorted_p.length;
      const m = { t: 18, r: 16, b: 32, l: 48 };
      const FLOOR = 1e-8;
      const logc = (v) => Math.log10(Math.max(v, FLOOR));
      const yd = [logc(FLOOR), 0]; // 1e-8 .. 1
      const x = lin(1, n, m.l, w - m.r);
      const y = lin(yd[0], yd[1], h - m.b, m.t);
      let s = svgOpen(w, h);
      // y grid at decades
      for (let e = 0; e >= -8; e -= 2) {
        s += line(m.l, y(e), w - m.r, y(e), "c-grid");
        s += text(m.l - 6, y(e) + 3, "c-tick c-tick-y", e === 0 ? "1" : "1e" + e);
      }
      // frontiers
      const frontier = (arr, cls) => path(toPath(arr.map((_, i) => x(i + 1)), arr.map((v) => y(logc(v)))), cls);
      s += frontier(b.bh_line, "c-line c-line-accent c-line-dash");
      s += frontier(b.bonferroni_line, "c-line c-line-data2 c-line-dash");
      // points
      for (let i = 0; i < n; i++) {
        const passed = b.sorted_p[i] <= b.bh_line[i] + 1e-12;
        s += `<circle cx="${x(i + 1).toFixed(2)}" cy="${y(logc(b.sorted_p[i])).toFixed(2)}" r="3" class="${passed ? "c-dot-accent" : "c-dot"}" ${passed ? "" : 'fill-opacity="0.45"'}/>`;
      }
      s += line(m.l, h - m.b, w - m.r, h - m.b, "c-axis");
      s += text((m.l + w - m.r) / 2, h - 4, "c-label", "rank (sorted by p-value) →", ` text-anchor="middle"`);
      // legend
      s += text(w - m.r - 4, m.t + 4, "c-legend", "— BH", ` text-anchor="end" fill="var(--accent)"`);
      s += text(w - m.r - 4, m.t + 18, "c-legend", "— Bonferroni", ` text-anchor="end" fill="var(--data2)"`);
      return s + "</svg>";
    },

    phantom(node, w, h, data) {
      const o = data.representative.oos;
      const m = { t: 18, r: 18, b: 28, l: 50 };
      const all = o.realistic.concat(o.frictionless);
      const [lo, hi] = ext(all);
      const pad = (hi - lo) * 0.12 || 0.01;
      const Y = [lo - pad, hi + pad];
      const x = lin(0, o.realistic.length - 1, m.l, w - m.r);
      const y = lin(Y[0], Y[1], h - m.b, m.t);
      // y-axis as cumulative return in bps (equity barely moves from 1.0).
      const { s: base } = gridAndAxes(m, w, h, [0, o.realistic.length - 1], Y, () => "", (v) => nz(((v - 1) * 1e4).toFixed(1)), { yLabels: true, xticks: 0 });
      let s = svgOpen(w, h) + base;
      s += text(m.l, m.t + 4, "c-label", "cum. return (bps)");
      s += line(m.l, y(1), w - m.r, y(1), "c-zline");
      s += path(toPath(o.frictionless.map((_, i) => x(i)), o.frictionless.map((d) => y(d))), "c-line c-line-data2 c-line-dash");
      s += path(toPath(o.realistic.map((_, i) => x(i)), o.realistic.map((d) => y(d))), "c-line c-line-accent");
      s += text(w - m.r - 4, m.t + 4, "c-legend", "— frictionless", ` text-anchor="end" fill="var(--data2)"`);
      s += text(w - m.r - 4, m.t + 18, "c-legend", "— realistic", ` text-anchor="end" fill="var(--accent)"`);
      s += text((m.l + w - m.r) / 2, h - 4, "c-label", "out-of-sample event →", ` text-anchor="middle"`);
      return s + "</svg>";
    },

    equity(node, w, h, data) {
      const v = data.equity.values, dd = data.equity.drawdown;
      const slices = data.meta.slices;
      const m = { t: 14, r: 16, b: 22, l: 60 };
      const split = m.t + (h - m.t - m.b) * 0.64;
      const x = lin(0, v.length - 1, m.l, w - m.r);
      // top: equity
      const [lo, hi] = ext(v);
      const pe = (hi - lo) * 0.1 || 1;
      const ye = lin(lo - pe, hi + pe, split - 8, m.t);
      // bottom: drawdown
      const ddmin = Math.min(...dd, -1e-6);
      const yd = lin(ddmin * 1.1, 0, h - m.b, split + 14);
      let s = svgOpen(w, h);
      // slice rules
      for (let k = 1; k < slices; k++) {
        const xx = x((v.length - 1) * (k / slices));
        s += line(xx, m.t, xx, h - m.b, "c-grid");
      }
      // equity grid + ticks
      // y-axis as cumulative return from the starting equity (the curve is
      // ~1,000,000 throughout, so absolute values all collapse to "1M").
      const v0 = v[0];
      for (const t of niceTicks(lo - pe, hi + pe, 3)) {
        s += line(m.l, ye(t), w - m.r, ye(t), "c-grid");
        s += text(m.l - 6, ye(t) + 3, "c-tick c-tick-y", nz(((t / v0 - 1) * 100).toFixed(2)) + "%");
      }
      s += path(toPath(v.map((_, i) => x(i)), v.map((d) => ye(d))), "c-line");
      s += text(m.l, m.t - 2 + 10, "c-label", "cum. return");
      // drawdown area
      const xs = dd.map((_, i) => x(i));
      const ys = dd.map((d) => yd(d));
      const area = `M${xs[0].toFixed(2)} ${yd(0).toFixed(2)} ` + xs.map((xx, i) => `L${xx.toFixed(2)} ${ys[i].toFixed(2)}`).join(" ") + ` L${xs[xs.length - 1].toFixed(2)} ${yd(0).toFixed(2)} Z`;
      s += path(area, "c-area-accent");
      s += path(toPath(xs, ys), "c-line c-line-accent");
      for (const t of niceTicks(ddmin * 1.1, 0, 2)) s += text(m.l - 6, yd(t) + 3, "c-tick c-tick-y", (t * 100).toFixed(2) + "%");
      s += text(m.l, split + 14 + 8, "c-label", "drawdown");
      s += line(m.l, h - m.b, w - m.r, h - m.b, "c-axis");
      return s + "</svg>";
    },

    hist(node, w, h, data) {
      const { counts, edges, var95, cvar95 } = data.returns_hist;
      const m = { t: 16, r: 16, b: 30, l: 44 };
      const X = [edges[0], edges[edges.length - 1]];
      // log y-axis: the return distribution is a tall spike at 0 (the engine is
      // flat most events) with a thin tail; a log count axis makes the tail and
      // the VaR markers legible without hiding the spike.
      const maxc = Math.max(...counts, 1);
      const lg = (c) => Math.log10(c + 1);
      const yMax = lg(maxc) * 1.06;
      const x = lin(X[0], X[1], m.l, w - m.r);
      const y = lin(0, yMax, h - m.b, m.t);
      const y0 = y(0);
      let s = svgOpen(w, h);
      for (let e = 0; Math.pow(10, e) <= maxc; e++) {
        s += line(m.l, y(e), w - m.r, y(e), "c-grid");
        s += text(m.l - 6, y(e) + 3, "c-tick c-tick-y", e === 0 ? "1" : "1e" + e);
      }
      for (let i = 0; i < counts.length; i++) {
        if (counts[i] <= 0) continue;
        const x0 = x(edges[i]), x1 = x(edges[i + 1]);
        const yy = y(lg(counts[i]));
        s += `<rect x="${(x0 + 0.4).toFixed(2)}" y="${yy.toFixed(2)}" width="${Math.max(0.6, x1 - x0 - 0.8).toFixed(2)}" height="${(y0 - yy).toFixed(2)}" class="c-bar"/>`;
      }
      const marker = (val, lbl, dy) => line(x(val), m.t, x(val), h - m.b, "c-marker") + text(clamp(x(val), m.l + 2, w - m.r - 60), m.t + dy, "c-marker-label", lbl);
      s += marker(var95, "VaR 95", 11);
      if (cvar95 < var95) s += marker(cvar95, "CVaR 95", 24);
      for (const t of niceTicks(X[0] * 1e4, X[1] * 1e4, 5)) s += text(x(t / 1e4), h - m.b + 14, "c-tick c-tick-x", t.toFixed(1));
      s += line(m.l, h - m.b, w - m.r, h - m.b, "c-axis");
      s += text((m.l + w - m.r) / 2, h - 3, "c-label", "per-event return (bps) →", ` text-anchor="middle"`);
      return s + "</svg>";
    },
  };

  /* ---------- tables ---------- */
  const T = {
    candidates(node, data) {
      const rows = [...data.discovery.candidates].sort((a, b) => a.pvalue - b.pvalue);
      let h = `<table><thead><tr>
        <th>Pair</th><th>ADF p</th><th>R²</th><th>Half-life</th><th>Score</th><th>Kept</th>
      </tr></thead><tbody>`;
      for (const r of rows) {
        h += `<tr class="${r.bh_pass ? "row-pass" : "row-fail"}">
          <td><span class="name ${r.is_pair ? "tag-pair" : ""}">${r.name}</span></td>
          <td class="num">${fmt.sci(r.pvalue)}</td>
          <td class="num">${r.r_squared.toFixed(3)}</td>
          <td class="num">${r.half_life.toFixed(1)}</td>
          <td class="num">${r.threshold_score.toFixed(3)}</td>
          <td class="num">${r.bh_pass ? "✓" : "—"}</td>
        </tr>`;
      }
      node.innerHTML = h + "</tbody></table>";
    },
    slices(node, data) {
      let h = `<table><thead><tr>
        <th>Window</th><th>Train</th><th>Test</th><th>Tested</th><th>Kept</th><th>Allocated</th><th>Gross</th>
      </tr></thead><tbody>`;
      for (const s of data.slices) {
        // abbreviate allocated pairs to their stem (PAIR2_Y/PAIR2_X -> PAIR2)
        // so each row stays one line and the table packs onto the page.
        const stems = [...new Set(s.selected.map((n) => n.split("/")[0].split("_")[0]))];
        h += `<tr>
          <td class="num">${String(s.index).padStart(2, "0")}</td>
          <td class="num">${s.train[0]}–${s.train[1]}</td>
          <td class="num">${s.test[0]}–${s.test[1]}</td>
          <td class="num">${s.tested}</td>
          <td class="num">${s.accepted}</td>
          <td><span class="name">${stems.join(" · ") || "—"}</span></td>
          <td class="num">${fmt.money(s.gross_exposure)}</td>
        </tr>`;
      }
      node.innerHTML = h + "</tbody></table>";
    },
    metrics(node, data) {
      const p = data.performance;
      const spec = [
        ["Total return", fmt.pct3(p.total_return)],
        ["Annualized return", fmt.pct2(p.annualized_return)],
        ["Sharpe ratio", fmt.num2(p.sharpe)],
        ["Sortino ratio", fmt.num2(p.sortino)],
        ["Max drawdown", fmt.pct3(p.max_drawdown)],
        ["Calmar ratio", fmt.num1(p.calmar)],
        ["Annualized volatility", fmt.pct2(p.volatility)],
        ["Trades", fmt.int(p.trades)],
        ["Win rate", fmt.pct2(p.win_rate)],
        ["Avg trade P&L", fmt.money(p.average_trade_pnl)],
        ["Turnover", fmt.money(p.turnover)],
        ["VaR 95% (per event)", fmt.pct3(p.value_at_risk_95)],
        ["CVaR 95% (per event)", fmt.pct3(p.conditional_value_at_risk_95)],
        ["Tail ratio", fmt.num2(p.tail_ratio)],
      ];
      let h = `<table><tbody>`;
      for (let i = 0; i < spec.length; i += 2) {
        h += `<tr>
          <td style="text-align:left">${spec[i][0]}</td><td class="num">${spec[i][1]}</td>
          <td style="text-align:left;padding-left:2rem">${spec[i + 1] ? spec[i + 1][0] : ""}</td>
          <td class="num">${spec[i + 1] ? spec[i + 1][1] : ""}</td>
        </tr>`;
      }
      node.innerHTML = h + "</tbody></table>";
    },
  };

  /* ---------- mount ---------- */
  let DATA = null;
  const chartNodes = () => document.querySelectorAll('.chart[data-chart], .data-table[data-chart]');

  function renderOne(node) {
    const kind = node.dataset.chart;
    if (T[kind]) { T[kind](node, DATA); return; }
    if (!R[kind]) return;
    const w = Math.max(320, Math.round(node.clientWidth));
    const hgt = Math.max(120, Math.round(node.clientHeight));
    node.innerHTML = R[kind](node, w, hgt, DATA);
  }

  function renderAll() { chartNodes().forEach(renderOne); }

  function bindStats() {
    document.querySelectorAll("[data-stat]").forEach((node) => {
      const val = resolve(DATA, node.dataset.stat);
      if (val == null) return;
      const f = node.dataset.fmt;
      node.textContent = f && fmt[f] ? fmt[f](val) : val;
    });
  }

  function setupMotion() {
    if (REDUCED) return;
    const targets = document.querySelectorAll("figure, .param-grid, .throughput, .pipeline, .abstract-stats, .toc, .hero-spark");
    targets.forEach((t) => t.classList.add("reveal"));
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
      }
    }, { threshold: 0.12, rootMargin: "0px 0px -8% 0px" });
    targets.forEach((t) => io.observe(t));
  }

  function drawHero() {
    if (REDUCED) return;
    const p = document.querySelector("#fig-hero .c-line.draw");
    if (!p) return;
    const len = p.getTotalLength();
    p.style.setProperty("--len", len);
    requestAnimationFrame(() => requestAnimationFrame(() => p.classList.add("in")));
  }

  function setupProgress() {
    const bar = document.getElementById("progress-bar");
    if (!bar) return;
    const onScroll = () => {
      const sc = document.documentElement.scrollTop;
      const max = document.documentElement.scrollHeight - innerHeight;
      bar.style.transform = `scaleX(${max > 0 ? clamp(sc / max, 0, 1) : 0})`;
    };
    addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  function typesetMath() {
    if (typeof renderMathInElement !== "function") { setTimeout(typesetMath, 80); return; }
    // Use KaTeX's built-in default delimiter set (handles both \(...\) inline
    // and \[...\] display) rather than a custom array.
    renderMathInElement(document.body, { throwOnError: false });
  }

  let rsz;
  function onResize() { clearTimeout(rsz); rsz = setTimeout(renderAll, 150); }

  async function init() {
    try {
      const res = await fetch("data.json", { cache: "no-cache" });
      DATA = await res.json();
    } catch (err) {
      console.error("Failed to load data.json", err);
      document.querySelectorAll(".chart, .data-table").forEach((n) => (n.textContent = "data unavailable — run: PYTHONPATH=src python3 site/export_data.py"));
      return;
    }
    bindStats();
    renderAll();
    typesetMath();
    setupMotion();
    drawHero();
    setupProgress();
    addEventListener("resize", onResize, { passive: true });
    // Re-render charts at the print layout's container sizes so PDF charts are
    // drawn crisply at their print heights (not scaled from the screen render).
    addEventListener("beforeprint", renderAll);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
