// Reads the committed results/ files and writes trimmed JSON for the page into public/data/.
// Every number the page shows comes from here. A missing source file fails the build.
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { execSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, '..', '..');
const out = join(here, '..', 'public', 'data');
const REPO = 'wi-fi2/routecal';

function read(rel) {
  const p = join(repo, rel);
  if (!existsSync(p)) {
    console.error(`build-data: missing source file ${rel}`);
    process.exit(1);
  }
  return readFileSync(p, 'utf8');
}
const load = (rel) => JSON.parse(read(rel));
function csv(rel) {
  const [head, ...lines] = read(rel).trim().split('\n');
  const keys = head.split(',');
  return lines.map((l) => Object.fromEntries(l.split(',').map((v, i) => [keys[i], v])));
}

const SHA = process.env.GITHUB_SHA || execSync('git rev-parse HEAD', { cwd: repo }).toString().trim();
const blob = (rel) => `https://github.com/${REPO}/blob/${SHA}/${rel}`;

const HL = 'results/headline.json', LO = 'results/lobo.json', CV = 'results/lobo_curves.csv';
const LK = 'results/leakage.json', GR = 'results/grouped.json', MF = 'results/manifest.json';
const MO = 'results/models.csv', AB = 'results/ablation.json';
const headline = load(HL);
const lobo = load(LO);
const curves = csv(CV);
const leakage = load(LK);
const grouped = load(GR);
const manifest = load(MF);
const models = csv(MO);
const ablation = load(AB);
load('results/lobo_params.json'); // linked from the page; must exist

const values = {};
const put = (key, v, src) => { values[key] = { v: String(v), src }; };
const pct1 = (x) => (x * 100).toFixed(1) + '%';
const pts2 = (x) => (x * 100).toFixed(2);
const int = (n) => Math.round(n).toLocaleString('en-US');
const ci = (o, f) => `[${f(o.lo)}, ${f(o.hi)}]`;
const pct1n = (x) => (x * 100).toFixed(1);

// ---------- headline ----------
const M = headline.methods;
const def = M['lgbm/isotonic'].pooled;
put('saving', pct1(def.saving.estimate), HL);
put('savingCI', ci(def.saving, pct1n), HL);
put('drop', pts2(def.drop.estimate), HL);
put('dropCI', ci(def.drop, pts2), HL);
put('randomDrop', pts2(def.random_drop.estimate), HL);
put('randomDropCI', ci(def.random_drop, pts2), HL);
put('gain', pts2(def.gain_over_random.estimate), HL);
put('gainCI', ci(def.gain_over_random, pts2), HL);
put('targetPts', (headline.max_drop * 100).toFixed(0), HL);
put('nStudy', int(headline.n), HL);
put('nBoot', int(headline.n_boot), HL);

const label = {
  'lgbm/isotonic': 'LightGBM + isotonic (the default, fixed in advance)',
  'xgb/isotonic': 'XGBoost + isotonic',
  'hgb/isotonic': 'HistGradientBoosting + isotonic',
  'logreg/platt': 'Logistic regression + Platt, same features',
  length_heuristic: 'Length heuristic (short prompts to Yi-34B)',
};
const headlineRows = Object.keys(label).map((k) => {
  const p = M[k].pooled;
  return {
    key: k, label: label[k],
    saving: `${pct1(p.saving.estimate)} ${ci(p.saving, pct1n)}`,
    drop: `${pts2(p.drop.estimate)} ${ci(p.drop, pts2)}`,
    random: `${pts2(p.random_drop.estimate)} ${ci(p.random_drop, pts2)}`,
    gain: `${pts2(p.gain_over_random.estimate)} ${ci(p.gain_over_random, pts2)}`,
    gainNeg: p.gain_over_random.estimate < 0,
  };
});

const gbm = ['lgbm', 'xgb', 'hgb'].flatMap((m) => ['raw', 'platt', 'isotonic'].map((c) => `${m}/${c}`));
const gbmDrops = gbm.map((k) => M[k].pooled.drop.estimate);
put('gbmDropMin', pts2(Math.min(...gbmDrops)), HL);
put('gbmDropMax', pts2(Math.max(...gbmDrops)), HL);
const gbmGains = gbm.map((k) => M[k].pooled.gain_over_random.estimate);
put('gbmGainMin', pts2(Math.min(...gbmGains)), HL);
put('gbmGainMax', pts2(Math.max(...gbmGains)), HL);
put('gbmAllAbove', gbm.every((k) => M[k].pooled.gain_over_random.lo > 0) ? 'every interval above zero' : 'not every interval above zero', HL);
const lrGains = ['raw', 'platt', 'isotonic'].map((c) => M[`logreg/${c}`].pooled.gain_over_random.estimate);
put('lrGainMax', pts2(Math.max(...lrGains)), HL);
put('lrGainMin', pts2(Math.min(...lrGains)), HL);

const ab = M['lgbm/isotonic'].across_benchmarks;
put('benchSavingMin', pct1(ab.saving.min), HL);
put('benchSavingMed', pct1(ab.saving.median), HL);
put('benchSavingMax', pct1(ab.saving.max), HL);
put('benchDropMax', pts2(ab.drop.max), HL);
put('benchSavingMacro', pct1(ab.saving.macro_mean), HL);

// ---------- singles and study ----------
const singles = lobo.singles;
put('gpt4Acc', (singles.frontier.accuracy * 100).toFixed(2) + '%', LO);
put('gpt4Cost', '$' + singles.frontier.mean_cost_usd.toFixed(5), LO);
const byName = Object.fromEntries(models.map((m) => [m.model, m]));
const cheapName = models.find((m) => Math.abs(+m.accuracy - singles.cheap.accuracy) < 1e-5)?.model;
const midName = models.find((m) => Math.abs(+m.accuracy - singles.mid.accuracy) < 1e-5)?.model;
const frontName = models.find((m) => Math.abs(+m.accuracy - singles.frontier.accuracy) < 1e-5)?.model;
if (!cheapName || !midName || !frontName || !byName[cheapName]) throw new Error('tier models not found in models.csv');
const short = (n) => n.split('/').pop().replace(/-Chat$|-V1\.2$/, '').replace('-1106-preview', '');
put('cheapModel', short(cheapName), MO);
put('midModel', short(midName), MO);
put('frontModel', short(frontName), MO);
put('nModels', models.length, MO);
put('srcPrompts', int(manifest.source.prompts), MF);
put('excluded', int(manifest.excluded.prompts), MF);
const bb = manifest.study.by_benchmark;
put('nMMLU', int(bb.mmlu), MF);
put('nHellaSwag', int(bb.hellaswag), MF);
put('nBenchmarks', Object.keys(bb).length, MF);
put('nearDupPrompts', int(manifest.near_duplicates.prompts_in_them), MF);

// ---------- calibration ----------
put('eceInRaw', grouped.calibration.lgbm.raw.mid.ece.toFixed(4), GR);
put('eceInIso', grouped.calibration.lgbm.isotonic.mid.ece.toFixed(4), GR);
put('eceOutRaw', lobo.calibration.lgbm.raw.mid.ece.toFixed(4), LO);
put('eceOutIso', lobo.calibration.lgbm.isotonic.mid.ece.toFixed(4), LO);
const gbmCal = ['hgb', 'lgbm', 'xgb'].flatMap((m) => ['raw', 'platt', 'isotonic'].map((c) => lobo.calibration[m][c]));
put('aucCheapMin', Math.min(...gbmCal.map((x) => x.cheap.auc)).toFixed(2), LO);
put('aucCheapMax', Math.max(...gbmCal.map((x) => x.cheap.auc)).toFixed(2), LO);
put('aucMidMin', Math.min(...gbmCal.map((x) => x.mid.auc)).toFixed(2), LO);
put('aucMidMax', Math.max(...gbmCal.map((x) => x.mid.auc)).toFixed(2), LO);
const bestDef = lobo.operating_points['lgbm/isotonic'].best_threshold_on_test_curve.saving_at_drop;
put('bestSaving', pct1(bestDef.estimate), LO);
put('bestSavingCI', ci(bestDef, pct1n), LO);
const inDist = grouped.operating_points['lgbm/isotonic'].best_threshold_on_test_curve.saving_at_drop;
put('inDistSaving', pct1(inDist.estimate), GR);

// ---------- leakage ----------
const leakRows = [
  ['random + neighbour feature computed before splitting', 'Random KFold, neighbour feature computed on all rows before splitting (the bug)', 'Random split, leaky feature (the bug)'],
  ['random', 'Random KFold, feature computed out-of-fold', 'Random split, feature out-of-fold'],
  ['random + neighbour feature in-sample on training rows only', 'Random KFold, only training rows see their own label (subtler bug)', 'Random split, subtler leak'],
  ['grouped by near-duplicate cluster', 'GroupKFold by near-duplicate cluster', 'Grouped by near-duplicate'],
  ['leave-one-benchmark-out', 'Leave-one-benchmark-out', 'Leave-one-benchmark-out'],
].map(([k, lab, shortLab]) => {
  const r = leakage[k];
  if (!r) throw new Error(`leakage row missing: ${k}`);
  return { key: k, label: lab, short: shortLab, auc: r.classifier.mid.auc, est: r.router.saving_at_drop.estimate, lo: r.router.saving_at_drop.lo, hi: r.router.saving_at_drop.hi };
});
put('leakBug', pct1(leakRows[0].est), LK);
put('leakOOF', pct1(leakRows[1].est), LK);
put('leakSubtle', pct1(leakRows[2].est), LK);
put('leakLOBO', pct1(leakRows[4].est), LK);
put('leakRatio', (leakRows[1].est / leakRows[4].est).toFixed(1), LK);
put('abStruct', pct1(ablation.structural.router.saving_at_drop.estimate), AB);
put('abEmb', pct1(ablation['+ tfidf + embeddings'].router.saving_at_drop.estimate), AB);

// ---------- per benchmark ----------
const perBench = {};
for (const k of ['lgbm/isotonic', 'xgb/isotonic', 'hgb/isotonic', 'logreg/isotonic', 'length_heuristic']) {
  perBench[k] = M[k].per_benchmark.map((b) => ({ b: b.benchmark, n: b.n, saving: b.saving, drop: b.drop, random: b.random_drop, gain: b.gain_over_random }));
}

// ---------- curves (trimmed) ----------
// x = cost as a share of always-gpt-4's mean cost, y = accuracy. Random routing is piecewise
// linear, so collinear points are dropped; method curves keep every committed threshold.
const fc = singles.frontier.mean_cost_usd;
const by = {};
for (const r of curves) (by[r.method] ||= []).push(r);
const r5 = (x) => +(+x).toFixed(5);
function trimLinear(pts, eps = 5e-5) {
  // Ramer-Douglas-Peucker on accuracy: drops points within eps (0.005 pt) of the straight line
  const keep = new Uint8Array(pts.length);
  keep[0] = keep[pts.length - 1] = 1;
  const stack = [[0, pts.length - 1]];
  while (stack.length) {
    const [i, j] = stack.pop();
    let worst = -1, at = -1;
    for (let k = i + 1; k < j; k++) {
      const t = (pts[k][0] - pts[i][0]) / (pts[j][0] - pts[i][0] || 1);
      const dev = Math.abs(pts[i][1] + t * (pts[j][1] - pts[i][1]) - pts[k][1]);
      if (dev > worst) { worst = dev; at = k; }
    }
    if (worst > eps) { keep[at] = 1; stack.push([i, at], [at, j]); }
  }
  return pts.filter((_, k) => keep[k]);
}
// random_mixture holds three straight mixtures in file order: cheap-mid, cheap-frontier and
// mid-frontier. "Random routing at the same cost" mixes neighbouring tiers, so the page uses
// cheap-mid then mid-frontier, every committed point.
function neighbourMixture(pts) {
  const segs = [[pts[0]]];
  for (let i = 1; i < pts.length; i++) {
    if (pts[i][0] < pts[i - 1][0]) segs.push([]);
    segs[segs.length - 1].push(pts[i]);
  }
  const cx = singles.cheap.mean_cost_usd / fc, mx = singles.mid.mean_cost_usd / fc;
  const near = (a, b) => Math.abs(a - b) < 1e-3;
  const a = segs.find((g) => near(g[0][0], cx) && near(g[g.length - 1][0], mx));
  const b = segs.find((g) => near(g[0][0], mx) && near(g[g.length - 1][0], 1));
  if (segs.length !== 3 || !a || !b) throw new Error('random_mixture no longer has the expected three segments');
  return a.concat(b.slice(1)).map(([x, y]) => [x, y]);
}
const curveOut = {};
for (const [m, rows] of Object.entries(by)) {
  const pts = rows.map((r) => [r5(+r.cost / fc), r5(+r.accuracy), r.threshold === '' ? null : r5(+r.threshold)]);
  curveOut[m] = m === 'random_mixture' ? neighbourMixture(pts) : pts;
}
for (const need of ['lgbm/isotonic', 'xgb/isotonic', 'hgb/isotonic', 'logreg/isotonic', 'length_heuristic', 'random_mixture']) {
  if (!curveOut[need]) throw new Error(`curve missing: ${need}`);
}
// the pre-registered operating point per method (threshold chosen on the training benchmarks)
const fixed = {};
for (const k of ['lgbm/isotonic', 'xgb/isotonic', 'hgb/isotonic', 'logreg/isotonic', 'length_heuristic']) {
  const p = M[k].pooled;
  fixed[k] = {
    x: 1 - p.saving.estimate, xlo: 1 - p.saving.hi, xhi: 1 - p.saving.lo,
    y: p.accuracy.estimate, ylo: p.accuracy.lo, yhi: p.accuracy.hi,
    saving: p.saving, drop: p.drop, random: p.random_drop, gain: p.gain_over_random,
  };
}

const tiers = {
  cheap: { name: short(cheapName), x: singles.cheap.mean_cost_usd / fc, y: singles.cheap.accuracy },
  mid: { name: short(midName), x: singles.mid.mean_cost_usd / fc, y: singles.mid.accuracy },
  frontier: { name: short(frontName), x: 1, y: singles.frontier.accuracy },
};

mkdirSync(out, { recursive: true });
for (const k of Object.keys(values)) values[k].href = blob(values[k].src);
const meta = { repo: REPO, sha: SHA, short: SHA.slice(0, 7), blob: `https://github.com/${REPO}/blob/${SHA}/` };
writeFileSync(join(out, 'site.json'), JSON.stringify({ meta, values, headlineRows, leakRows, perBench, tiers, fixed, heroCurves: { router: curveOut['lgbm/isotonic'], random: trimLinear(curveOut.random_mixture, 5e-4) } }));
writeFileSync(join(out, 'explorer.json'), JSON.stringify({ meta, curves: curveOut, fixed, tiers, perBench, sources: { curves: blob(CV), headline: blob(HL) } }));
console.log(`build-data: ${Object.keys(values).length} values, ${Object.keys(curveOut).length} curves (random ${curveOut.random_mixture.length} pts), sha ${SHA.slice(0, 7)}`);
