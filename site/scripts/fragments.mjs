// Build-time HTML fragments (SVG charts and tables) rendered from public/data/site.json,
// so the hero and the result charts work with no JavaScript.

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const pct1 = (x) => (x * 100).toFixed(1) + '%';
const pts2 = (x) => (x * 100).toFixed(2);
const int = (n) => Math.round(n).toLocaleString('en-US');

const BENCH = { mmlu: 'MMLU', hellaswag: 'HellaSwag', 'arc-challenge': 'ARC-Challenge', 'openai-evals': 'OpenAI evals', winogrande: 'Winogrande', mbpp: 'MBPP' };
export const benchName = (b) => BENCH[b] || b;

export function headlineTable(site) {
  const rows = site.headlineRows.map((r) => `<tr${r.key === 'lgbm/isotonic' ? ' class="is-default"' : ''}><th scope="row">${esc(r.label)}</th><td>${esc(r.saving)}</td><td>${esc(r.drop)}</td><td>${esc(r.random)}</td><td class="${r.gainNeg ? 'neg' : ''}">${esc(r.gain)}</td></tr>`).join('');
  return `<table class="results"><thead><tr><th scope="col">Router</th><th scope="col">Cost saved vs always-gpt-4</th><th scope="col">Accuracy drop (pts)</th><th scope="col">Random routing at the same cost: drop (pts)</th><th scope="col">Router minus random (pts)</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// One row per held-out benchmark: prompt count, cost saved, accuracy drop, margin over random.
function perBenchOne(site, W) {
  const small = W < 500;
  const rows = [...site.perBench['lgbm/isotonic']].sort((a, b) => b.n - a.n);
  const rowH = small ? 74 : 40, top = small ? 24 : 40;
  const H = top + rows.length * rowH + 30;
  const p = [];
  const maxN = Math.max(...rows.map((r) => r.n));
  if (small) {
    // stacked: name and n on one line, three mini scales below
    const cols = [
      { key: 'saving', label: 'saved', max: 0.3, fmt: pct1, x0: 0, w: (W - 16) / 3 },
      { key: 'drop', label: 'drop', max: 0.05, fmt: (v) => pts2(v) + ' pts', x0: (W - 16) / 3 + 8, w: (W - 16) / 3 },
      { key: 'gain', label: 'vs random', max: 0.01, fmt: (v) => '+' + pts2(v), x0: 2 * ((W - 16) / 3) + 16, w: (W - 16) / 3 },
    ];
    rows.forEach((r, i) => {
      const y = top + i * rowH;
      p.push(`<text x="0" y="${y}" class="row-l">${esc(benchName(r.b))} <tspan class="row-n">${int(r.n)} prompts</tspan></text>`);
      p.push(`<rect x="0" y="${y + 6}" width="${(r.n / maxN) * (W - 8)}" height="3" class="nbar"/>`);
      cols.forEach((c) => {
        const v = r[c.key];
        p.push(`<line x1="${c.x0}" x2="${c.x0 + c.w}" y1="${y + 28}" y2="${y + 28}" class="grid"/>`);
        p.push(`<circle cx="${c.x0 + Math.min(1, v / c.max) * c.w}" cy="${y + 28}" r="4" class="dot"/>`);
        p.push(`<text x="${c.x0}" y="${y + 46}" class="cell">${esc(c.label)} ${esc(c.fmt(v))}</text>`);
      });
    });
  } else {
    const nameW = 130, nW = 150, colW = (W - nameW - nW - 24) / 3;
    const cols = [
      { key: 'saving', label: 'cost saved', max: 0.3, fmt: pct1, ticks: [0, 0.1, 0.2, 0.3], tf: (v) => Math.round(v * 100) + '%' },
      { key: 'drop', label: 'accuracy drop (pts)', max: 0.05, fmt: pts2, ticks: [0, 0.01, 0.02, 0.03, 0.04, 0.05], tf: (v) => String(Math.round(v * 100)) },
      { key: 'gain', label: 'router minus random (pts)', max: 0.01, fmt: pts2, ticks: [0, 0.005, 0.01], tf: (v) => (v * 100).toFixed(1) },
    ];
    p.push(`<text x="0" y="16" class="col-h">held-out benchmark</text><text x="${nameW}" y="16" class="col-h">prompts</text>`);
    cols.forEach((c, j) => {
      const x0 = nameW + nW + 12 + j * colW;
      p.push(`<text x="${x0}" y="16" class="col-h">${esc(c.label)}</text>`);
      c.ticks.forEach((t) => {
        const x = x0 + (t / c.max) * (colW - 24);
        p.push(`<line x1="${x}" x2="${x}" y1="${top - 12}" y2="${H - 30}" class="grid"/>`);
        p.push(`<text x="${x}" y="${H - 12}" text-anchor="middle" class="tick">${c.tf(t)}</text>`);
      });
    });
    rows.forEach((r, i) => {
      const y = top + i * rowH;
      p.push(`<text x="0" y="${y + 4}" class="row-l">${esc(benchName(r.b))}</text>`);
      p.push(`<rect x="${nameW}" y="${y - 5}" width="${(r.n / maxN) * (nW - 60)}" height="10" class="nbar"/>`);
      p.push(`<text x="${nameW + (r.n / maxN) * (nW - 60) + 6}" y="${y + 4}" class="cell">${int(r.n)}</text>`);
      cols.forEach((c, j) => {
        const x0 = nameW + nW + 12 + j * colW;
        const v = r[c.key];
        const x = x0 + Math.min(1, v / c.max) * (colW - 24);
        p.push(`<circle cx="${x}" cy="${y}" r="5" class="dot"/>`);
        p.push(`<text x="${x + 9}" y="${y + 4}" class="cell">${esc(c.fmt(v))}</text>`);
      });
    });
  }
  return `<svg viewBox="0 0 ${W} ${H}" class="chart chart-${small ? 'm' : 'd'}" role="img" aria-labelledby="pb-${small ? 'm' : 'd'}"><title id="pb-${small ? 'm' : 'd'}">Default router per held-out benchmark: prompts, cost saved, accuracy drop and margin over random routing</title>${p.join('')}</svg>`;
}
export const perBench = (site) => perBenchOne(site, 760) + perBenchOne(site, 358);

export function perBenchTable(site) {
  const rows = [...site.perBench['lgbm/isotonic']].sort((a, b) => b.n - a.n);
  return `<table class="data"><thead><tr><th scope="col">Held-out benchmark</th><th scope="col">Prompts</th><th scope="col">Cost saved</th><th scope="col">Accuracy drop (pts)</th><th scope="col">Random at same cost: drop (pts)</th><th scope="col">Router minus random (pts)</th></tr></thead><tbody>${rows.map((r) => `<tr><th scope="row">${esc(benchName(r.b))}</th><td>${int(r.n)}</td><td>${pct1(r.saving)}</td><td>${pts2(r.drop)}</td><td>${pts2(r.random)}</td><td>${pts2(r.gain)}</td></tr>`).join('')}</tbody></table>`;
}

// Leakage experiment: best-threshold cost saved within 1 pt, with 95% intervals.
function leakOne(site, W) {
  const small = W < 500;
  const rows = site.leakRows;
  const labelW = 0, rowH = small ? 58 : 50, top = 12;
  const H = top + rows.length * rowH + 34;
  const x0 = labelW + 4, x1 = W - (small ? 60 : 70);
  const x = (v) => x0 + (v / 0.35) * (x1 - x0);
  const p = [];
  [0, 0.1, 0.2, 0.3].forEach((t) => {
    p.push(`<line x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H - 30}" class="grid"/>`);
    p.push(`<text x="${x(t)}" y="${H - 12}" text-anchor="middle" class="tick">${Math.round(t * 100)}%</text>`);
  });
  rows.forEach((r, i) => {
    const y = top + i * rowH + 34;
    const lobo = r.key === 'leave-one-benchmark-out';
    const bug = r.key.includes('before splitting');
    p.push(`<text x="${x0}" y="${y - 14}" class="row-l">${esc(small ? r.short : r.label)}</text>`);
    p.push(`<rect x="${x0}" y="${y - 7}" width="${x(r.est) - x0}" height="14" class="${lobo ? 'bar-lobo' : bug ? 'bar-bug' : 'bar'}"/>`);
    p.push(`<line x1="${x(r.lo)}" x2="${x(r.hi)}" y1="${y}" y2="${y}" class="whisk"/><line x1="${x(r.lo)}" x2="${x(r.lo)}" y1="${y - 5}" y2="${y + 5}" class="whisk"/><line x1="${x(r.hi)}" x2="${x(r.hi)}" y1="${y - 5}" y2="${y + 5}" class="whisk"/>`);
    p.push(`<text x="${x(r.hi) + 8}" y="${y + 4}" class="cell">${pct1(r.est)}</text>`);
  });
  const id = small ? 'm' : 'd';
  return `<svg viewBox="0 0 ${W} ${H}" class="chart chart-${id}" role="img" aria-labelledby="lk-${id}"><title id="lk-${id}">Cost saved within 1 point under five validation setups, with 95% intervals</title>${p.join('')}</svg>`;
}
export const leak = (site) => leakOne(site, 640) + leakOne(site, 358);

export function leakTable(site) {
  return `<table class="data"><thead><tr><th scope="col">Setup</th><th scope="col">AUC, mid tier</th><th scope="col">Cost saved within 1 pt</th><th scope="col">95% interval</th></tr></thead><tbody>${site.leakRows.map((r) => `<tr><th scope="row">${esc(r.label)}</th><td>${r.auc.toFixed(4)}</td><td>${pct1(r.est)}</td><td>[${(r.lo * 100).toFixed(1)}, ${(r.hi * 100).toFixed(1)}]</td></tr>`).join('')}</tbody></table>`;
}

// Leave-one-benchmark-out: six folds, column widths proportional to each benchmark's prompts.
function loboOne(site, W) {
  const small = W < 500;
  const rows = [...site.perBench['lgbm/isotonic']].sort((a, b) => b.n - a.n);
  const total = rows.reduce((a, r) => a + r.n, 0);
  const labelW = small ? 0 : 64, top = small ? 8 : 30, rowH = small ? 22 : 26;
  const H = top + rows.length * rowH + (small ? 64 : 30);
  const w = W - labelW;
  const p = [];
  let acc = 0;
  const xs = rows.map((r) => { const x = labelW + (acc / total) * w; acc += r.n; return [x, (r.n / total) * w]; });
  if (!small) rows.forEach((r, j) => { if (xs[j][1] > 56) p.push(`<text x="${xs[j][0] + 4}" y="${top - 10}" class="col-h">${esc(benchName(r.b))}</text>`); });
  rows.forEach((held, i) => {
    const y = top + i * rowH;
    if (!small) p.push(`<text x="0" y="${y + rowH / 2 + 4}" class="tick">fold ${i + 1}</text>`);
    rows.forEach((r, j) => {
      const [x, cw] = xs[j];
      p.push(`<rect x="${x + 0.5}" y="${y + 1}" width="${Math.max(1, cw - 1.5)}" height="${rowH - 4}" class="${i === j ? 'cell-test' : 'cell-train'}"/>`);
    });
  });
  if (small) {
    p.push(`<text x="0" y="${H - 40}" class="cell">Each row is one fold. Widths follow prompt counts;</text>`);
    p.push(`<text x="0" y="${H - 24}" class="cell">MMLU and HellaSwag are the two wide columns.</text>`);
  }
  const id = small ? 'm' : 'd';
  return `<svg viewBox="0 0 ${W} ${H}" class="chart chart-${id}" role="img" aria-labelledby="lobo-${id}"><title id="lobo-${id}">Leave-one-benchmark-out: in each of six folds one benchmark is held out for testing and the router trains on the other five; column widths follow prompt counts</title>${p.join('')}</svg>`;
}
export const loboDiagram = (site) => loboOne(site, 760) + loboOne(site, 358);

export const fragments = { headlineTable, perBench, perBenchTable, leak, leakTable, lobo: loboDiagram };
