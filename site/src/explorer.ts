// Operating-point explorer: a threshold slider along the committed LOBO curves, compared with
// random routing at the same cost. All values come from data/explorer.json.
import { frontierSvg, geo, pathOf, type Fixed, type Pt, type Tier } from './frontier-svg';

interface Est { estimate: number; lo: number; hi: number }
interface FixedFull extends Fixed { saving: Est; drop: Est; random: Est; gain: Est }
interface Bench { b: string; n: number; saving: number; drop: number; random: number; gain: number }
interface Data {
  curves: Record<string, Pt[]>;
  fixed: Record<string, FixedFull>;
  tiers: Record<string, Tier>;
  perBench: Record<string, Bench[]>;
  sources: { curves: string; headline: string };
}

const METHODS: [string, string][] = [
  ['lgbm/isotonic', 'LightGBM + isotonic (default)'],
  ['xgb/isotonic', 'XGBoost + isotonic'],
  ['hgb/isotonic', 'HistGradientBoosting + isotonic'],
  ['logreg/isotonic', 'Logistic regression + isotonic'],
  ['length_heuristic', 'Length heuristic'],
];
const BENCH: Record<string, string> = { mmlu: 'MMLU', hellaswag: 'HellaSwag', 'arc-challenge': 'ARC-Challenge', 'openai-evals': 'OpenAI evals', winogrande: 'Winogrande', mbpp: 'MBPP' };
const pct1 = (x: number) => (x * 100).toFixed(1) + '%';
const pts2 = (x: number) => (x * 100).toFixed(2);
const signed = (x: number) => (x >= 0 ? '+' : '−') + Math.abs(x * 100).toFixed(2);
const ci = (e: Est, f: (x: number) => string, g: (x: number) => string = f) => `${f(e.estimate)} [${g(e.lo)}, ${g(e.hi)}]`;
const pct1n = (x: number) => (x * 100).toFixed(1);

export async function mount(host: HTMLElement) {
  const res = await fetch(new URL(host.dataset.src || 'data/explorer.json', document.baseURI));
  if (!res.ok) throw new Error('explorer data');
  const data: Data = await res.json();
  const random = data.curves.random_mixture;
  const gpt4 = data.tiers.frontier.y;

  function randomAt(x: number): number {
    let lo = 0, hi = random.length - 1;
    if (x <= random[0][0]) return random[0][1];
    if (x >= random[hi][0]) return random[hi][1];
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (random[m][0] <= x) lo = m; else hi = m; }
    const a = random[lo], b = random[hi];
    const t = (x - a[0]) / (b[0] - a[0] || 1);
    return a[1] + t * (b[1] - a[1]);
  }

  host.innerHTML = `
    <div class="ex">
      <div class="ex-chart">
        <p class="ex-key"><span><svg width="26" height="10" aria-hidden="true"><line x1="0" x2="26" y1="5" y2="5" stroke="#0B7A75" stroke-width="3"/></svg>router</span><span><svg width="26" height="10" aria-hidden="true"><line x1="0" x2="26" y1="5" y2="5" stroke="#9AA5B1" stroke-width="2" stroke-dasharray="6 4"/></svg>random routing at the same cost</span><span><svg width="14" height="14" aria-hidden="true"><path d="M7 1l6 6-6 6-6-6z" fill="#fff" stroke="#1F2933" stroke-width="2"/></svg>threshold chosen in advance, with 95% box</span></p>
        <div class="ex-svg"></div>
        <dl class="ex-read">
          <div><dt>Cost, share of always-gpt-4</dt><dd data-k="cost"></dd></div>
          <div><dt>Accuracy (drop vs gpt-4, pts)</dt><dd data-k="acc"></dd></div>
          <div><dt>Random routing at the same cost</dt><dd data-k="rand"></dd></div>
          <div><dt>Router minus random (pts)</dt><dd data-k="gain"></dd></div>
        </dl>
        <p class="ex-live" aria-live="polite"></p>
        <details class="table-toggle ex-table"><summary>Show this router's curve as a table</summary><div class="scroll" tabindex="0" role="region" aria-label="Curve table"></div></details>
      </div>
      <div class="ex-ctl">
        <fieldset><legend>Router</legend>${METHODS.map(([k, l], i) => `<label class="radio"><input type="radio" name="ex-method" value="${k}"${i === 0 ? ' checked' : ''}>${l}</label>`).join('')}</fieldset>
        <label class="ctl-l" for="ex-th">Threshold</label>
        <div class="slider"><input id="ex-th" type="range" min="0" step="1"><div class="slider-row"><span>cheaper</span><output for="ex-th" class="ex-thv"></output><span>more gpt-4</span></div></div>
      </div>
      <div class="ex-side">
        <label class="ctl-l" for="ex-bench">Held-out benchmark</label>
        <select id="ex-bench"><option value="">All six, pooled</option>${data.perBench['lgbm/isotonic'].slice().sort((a, b) => b.n - a.n).map((b) => `<option value="${b.b}">${BENCH[b.b] || b.b} (${b.n.toLocaleString('en-US')} prompts)</option>`).join('')}</select>
        <div class="ex-bench"></div>
      </div>
    </div>`;

  const svgHost = host.querySelector<HTMLElement>('.ex-svg')!;
  const range = host.querySelector<HTMLInputElement>('#ex-th')!;
  const thv = host.querySelector<HTMLOutputElement>('.ex-thv')!;
  const benchSel = host.querySelector<HTMLSelectElement>('#ex-bench')!;
  const benchBox = host.querySelector<HTMLElement>('.ex-bench')!;
  const live = host.querySelector<HTMLElement>('.ex-live')!;
  const tableBox = host.querySelector<HTMLElement>('.ex-table .scroll')!;
  const dd = (k: string) => host.querySelector<HTMLElement>(`dd[data-k="${k}"]`)!;

  let method = 'lgbm/isotonic';
  let W = 0, H = 0;
  let g = geo(720, 440);
  let liveTimer = 0;

  const curve = () => data.curves[method];

  function frame() {
    const cw = Math.max(300, Math.min(820, svgHost.clientWidth || 700));
    if (cw === W) return;
    W = cw; H = W < 500 ? Math.round(W * 0.92) : Math.round(W * 0.6);
    g = geo(W, H);
    svgHost.innerHTML = frontierSvg({
      W, H, id: 'ex', random, router: curve(), fixed: data.fixed[method], tiers: data.tiers, interactive: true,
      title: 'Router accuracy against cost, with random routing at the same cost',
      desc: 'Move the threshold slider to move the selected point along the router curve.',
    });
  }

  function placeFixed() {
    const f = data.fixed[method];
    const rect = svgHost.querySelector<SVGRectElement>('.fixed .ci');
    const dia = svgHost.querySelector<SVGPathElement>('.fixed .diamond');
    if (!rect || !dia) return;
    rect.setAttribute('x', String(g.x(f.xlo)));
    rect.setAttribute('y', String(g.y(f.yhi)));
    rect.setAttribute('width', String(Math.max(3, g.x(f.xhi) - g.x(f.xlo))));
    rect.setAttribute('height', String(Math.max(3, g.y(f.ylo) - g.y(f.yhi))));
    dia.setAttribute('d', `M${g.x(f.x)} ${g.y(f.y) - 7}l7 7l-7 7l-7 -7z`);
  }

  function nearestToFixed(): number {
    const fx = data.fixed[method].x;
    let best = 0;
    curve().forEach((p, i) => { if (Math.abs(p[0] - fx) < Math.abs(curve()[best][0] - fx)) best = i; });
    return best;
  }

  function show(speak: boolean) {
    const i = Number(range.value);
    const p = curve()[i];
    const [x, y, th] = p;
    const ry = randomAt(x);
    const gain = y - ry;
    thv.textContent = th === null || th === undefined ? '' : `t = ${th.toFixed(3)}`;
    range.setAttribute('aria-valuetext', `threshold ${th?.toFixed(3)}, cost ${pct1(x)} of always-gpt-4`);
    dd('cost').textContent = pct1(x);
    dd('acc').textContent = `${pct1(y)} (${signed(y - gpt4)})`;
    dd('rand').textContent = pct1(ry);
    const gd = dd('gain');
    gd.textContent = signed(gain);
    gd.className = gain >= 0 ? 'pos' : 'neg';
    const sel = svgHost.querySelector('.sel');
    if (sel) {
      const sx = g.x(x);
      const l = sel.querySelector('.sel-line')!; l.setAttribute('x1', String(sx)); l.setAttribute('x2', String(sx));
      const gp = sel.querySelector('.sel-gap')!; gp.setAttribute('x1', String(sx)); gp.setAttribute('x2', String(sx)); gp.setAttribute('y1', String(g.y(y))); gp.setAttribute('y2', String(g.y(ry)));
      const a = sel.querySelector('.sel-router')!; a.setAttribute('cx', String(sx)); a.setAttribute('cy', String(g.y(y)));
      const b = sel.querySelector('.sel-random')!; b.setAttribute('cx', String(sx)); b.setAttribute('cy', String(g.y(ry)));
    }
    tableBox.querySelectorAll('tr.on').forEach((r) => r.classList.remove('on'));
    tableBox.querySelector(`tr[data-i="${i}"]`)?.classList.add('on');
    const say = () => { live.textContent = `${METHODS.find((m) => m[0] === method)![1]}, threshold ${th?.toFixed(3)}: cost ${pct1(x)} of always-gpt-4, accuracy ${pct1(y)}. Random routing at the same cost: ${pct1(ry)}. Router minus random ${signed(gain)} points.`; };
    clearTimeout(liveTimer);
    if (speak) liveTimer = window.setTimeout(say, 250); else say();
  }

  function table() {
    const rows = curve().map((p, i) => {
      const ry = randomAt(p[0]);
      return `<tr data-i="${i}"><td>${p[2] === null || p[2] === undefined ? '' : p[2].toFixed(3)}</td><td>${pct1(p[0])}</td><td>${pct1(p[1])}</td><td>${pct1(ry)}</td><td>${signed(p[1] - ry)}</td></tr>`;
    }).join('');
    tableBox.innerHTML = `<table class="data"><thead><tr><th scope="col">Threshold</th><th scope="col">Cost, share of gpt-4</th><th scope="col">Accuracy</th><th scope="col">Random at same cost</th><th scope="col">Router minus random (pts)</th></tr></thead><tbody>${rows}</tbody></table><p class="note">Every point of <a href="${data.sources.curves}">results/lobo_curves.csv</a> for this router, pooled over the six held-out benchmarks. Random routing is interpolated along its committed curve at the same cost.</p>`;
  }

  function bench() {
    const b = benchSel.value;
    const f = data.fixed[method];
    const list = data.perBench[method];
    let html = '';
    if (!b) {
      html = `<h3>Threshold chosen in advance, pooled</h3><dl><dt>Cost saved</dt><dd>${ci(f.saving, pct1, pct1n)}</dd><dt>Accuracy drop (pts)</dt><dd>${ci(f.drop, pts2)}</dd><dt>Random at same cost: drop</dt><dd>${ci(f.random, pts2)}</dd><dt>Router minus random</dt><dd>${ci(f.gain, pts2)}</dd></dl>`;
    } else {
      const r = list.find((x) => x.b === b)!;
      html = `<h3>Threshold chosen in advance, ${BENCH[b] || b} held out</h3><dl><dt>Prompts</dt><dd>${r.n.toLocaleString('en-US')}</dd><dt>Cost saved</dt><dd>${pct1(r.saving)}</dd><dt>Accuracy drop (pts)</dt><dd>${pts2(r.drop)}</dd><dt>Random at same cost: drop</dt><dd>${pts2(r.random)}</dd><dt>Router minus random</dt><dd>${signed(r.gain)}</dd></dl>`;
    }
    // per-benchmark scatter: cost saved against accuracy drop, at the pre-registered threshold
    const Ws = 300, Hs = 150, l = 34, rr = 8, t = 10, bb = 28;
    const mx = Math.max(0.1, ...list.map((x) => x.saving)) * 1.08, my = Math.max(0.01, ...list.map((x) => x.drop)) * 1.15;
    const X = (v: number) => l + (v / mx) * (Ws - l - rr), Y = (v: number) => t + (1 - v / my) * (Hs - t - bb);
    const dots = list.map((x) => `<circle cx="${X(x.saving)}" cy="${Y(x.drop)}" r="${4 + Math.sqrt(x.n / 14042) * 6}" class="dot-b${x.b === b ? ' on' : ''}"><title>${BENCH[x.b] || x.b}: saved ${pct1(x.saving)}, drop ${pts2(x.drop)} pts</title></circle>`).join('');
    const sel = list.find((x) => x.b === b);
    const lab = sel ? `<text x="${Math.min(Ws - 70, X(sel.saving) + 10)}" y="${Math.max(12, Y(sel.drop) - 8)}" style="fill:#1F2933;font-weight:500">${BENCH[b] || b}</text>` : '';
    html += `<svg class="ex-strip" viewBox="0 0 ${Ws} ${Hs}" role="img" aria-label="Each held-out benchmark's cost saved against accuracy drop for this router; circle size follows prompt count"><line x1="${l}" x2="${Ws - rr}" y1="${Hs - bb}" y2="${Hs - bb}" stroke="#DDE2E7"/><line x1="${l}" x2="${l}" y1="${t}" y2="${Hs - bb}" stroke="#DDE2E7"/>${dots}${lab}<text x="${Ws - rr}" y="${Hs - 8}" text-anchor="end">cost saved → ${pct1(mx / 1.08)}</text><text x="2" y="${t + 8}">drop</text><text x="2" y="${t + 20}">${pts2(my / 1.15)}</text></svg>`;
    html += `<p>The diamond sits off the pooled curve because each fold applied the threshold its own training benchmarks chose. The curves are pooled over all six held-out benchmarks. Per benchmark, the committed results record only the operating point at the threshold chosen in advance. Source: <a href="${data.sources.headline}">results/headline.json</a>.</p>`;
    benchBox.innerHTML = html;
  }

  function setMethod(m: string, keepNear = true) {
    method = m;
    range.max = String(curve().length - 1);
    if (keepNear) range.value = String(nearestToFixed());
    svgHost.querySelector('#ex-router')?.setAttribute('d', pathOf(g, curve()));
    placeFixed();
    table();
    bench();
    show(true);
  }

  host.querySelectorAll<HTMLInputElement>('input[name="ex-method"]').forEach((r) => r.addEventListener('change', () => r.checked && setMethod(r.value)));
  range.addEventListener('input', () => show(true));
  benchSel.addEventListener('change', bench);
  let rz = 0;
  window.addEventListener('resize', () => { clearTimeout(rz); rz = window.setTimeout(() => { const before = W; frame(); if (W !== before) { placeFixed(); show(false); } }, 150); });

  frame();
  setMethod(method);
}
