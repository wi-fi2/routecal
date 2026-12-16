// The cost-vs-accuracy frontier, drawn as an SVG string. Used at build time for the static hero
// chart and at runtime as the explorer's fixed frame. Axes never change between methods.

export type Pt = [number, number, (number | null)?];
export interface Fixed { x: number; xlo: number; xhi: number; y: number; ylo: number; yhi: number }
export interface Tier { name: string; x: number; y: number }

export interface Geo {
  W: number; H: number; l: number; r: number; t: number; b: number;
  x: (v: number) => number; y: (v: number) => number;
}

export const X0 = 0, X1 = 1, Y0 = 0.38, Y1 = 0.84;

export function geo(W: number, H: number): Geo {
  const small = W < 500;
  const l = small ? 40 : 52, r = small ? 20 : 20, t = 18, b = small ? 44 : 48;
  return {
    W, H, l, r, t, b,
    x: (v) => l + ((v - X0) / (X1 - X0)) * (W - l - r),
    y: (v) => t + (1 - (v - Y0) / (Y1 - Y0)) * (H - t - b),
  };
}

export function pathOf(g: Geo, pts: Pt[]): string {
  let d = '';
  for (let i = 0; i < pts.length; i++) d += (i ? 'L' : 'M') + g.x(pts[i][0]).toFixed(1) + ' ' + g.y(pts[i][1]).toFixed(1);
  return d;
}

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

export interface FrameOpts {
  W: number; H: number; id: string;
  random: Pt[]; router?: Pt[]; fixed?: Fixed; tiers: Record<string, Tier>;
  title: string; desc: string; routerLabel?: string; interactive?: boolean;
}

export function frontierSvg(o: FrameOpts): string {
  const g = geo(o.W, o.H);
  const small = o.W < 500;
  const p: string[] = [];
  p.push(`<defs><pattern id="${o.id}-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="#9AA5B1" stroke-width="2"/></pattern></defs>`);
  // grid
  for (let v = 0.4; v <= Y1 + 1e-9; v += 0.1) {
    const y = g.y(v);
    p.push(`<line x1="${g.l}" x2="${o.W - g.r}" y1="${y}" y2="${y}" class="grid"/>`);
    p.push(`<text x="${g.l - 8}" y="${y + 4}" text-anchor="end" class="tick">${Math.round(v * 100)}%</text>`);
  }
  for (let v = 0; v <= 1 + 1e-9; v += small ? 0.25 : 0.2) {
    const x = g.x(v);
    p.push(`<line x1="${x}" x2="${x}" y1="${g.t}" y2="${o.H - g.b}" class="grid"/>`);
    p.push(`<text x="${x}" y="${o.H - g.b + 18}" text-anchor="middle" class="tick">${Math.round(v * 100)}%</text>`);
  }
  p.push(`<text x="${o.W - g.r}" y="${o.H - 6}" text-anchor="end" class="axis-label">cost per prompt, as a share of always-gpt-4</text>`);
  p.push(`<text x="${g.l}" y="${g.t - 6}" class="axis-label">accuracy</text>`);
  // random routing: grey, dashed, labelled
  p.push(`<path d="${pathOf(g, o.random)}" class="c-random"/>`);
  const ri = o.random.findIndex((q) => q[0] >= 0.5);
  if (ri > 0) {
    const a = o.random[ri - 1], q = o.random[ri];
    const ry = a[1] + ((0.5 - a[0]) / (q[0] - a[0] || 1)) * (q[1] - a[1]);
    p.push(`<text x="${g.x(0.5)}" y="${g.y(ry) + (small ? 30 : 26)}" class="lab lab-random" text-anchor="middle">random routing</text>`);
  }
  // fixed point: CI box plus diamond
  if (o.fixed) {
    const f = o.fixed;
    p.push(`<g class="fixed" id="${o.id}-fixed">`);
    p.push(`<rect class="ci" x="${g.x(f.xlo)}" y="${g.y(f.yhi)}" width="${Math.max(3, g.x(f.xhi) - g.x(f.xlo))}" height="${Math.max(3, g.y(f.ylo) - g.y(f.yhi))}"/>`);
    p.push(`<path class="diamond" d="M${g.x(f.x)} ${g.y(f.y) - 7}l7 7l-7 7l-7 -7z"/>`);
    p.push(`</g>`);
  }
  // router curve
  if (o.router) p.push(`<path d="${pathOf(g, o.router)}" class="c-router" id="${o.id}-router"/>`);
  else p.push(`<path d="" class="c-router" id="${o.id}-router"/>`);
  // tiers
  const tierPos: Record<string, [number, number, string]> = {
    cheap: [10, 16, 'start'], mid: [10, 4, 'start'], frontier: [-10, -12, 'end'],
  };
  for (const [k, t] of Object.entries(o.tiers)) {
    const [dx, dy, anchor] = tierPos[k] || [8, 0, 'start'];
    const cls = k === 'frontier' ? 'tier tier-gpt4' : 'tier';
    p.push(`<circle cx="${g.x(t.x)}" cy="${g.y(t.y)}" r="5" class="${cls}"/>`);
    p.push(`<text x="${g.x(t.x) + dx}" y="${g.y(t.y) + dy}" text-anchor="${anchor}" class="lab ${k === 'frontier' ? 'lab-gpt4' : ''}">${esc(k === 'frontier' ? `always ${t.name}` : `always ${t.name}`)}</text>`);
  }
  if (o.fixed && o.routerLabel) {
    const f = o.fixed;
    // leader line down into the empty lower-right of the chart, clear of both curves
    const ly = g.y(small ? 0.6 : 0.64);
    p.push(`<line x1="${g.x(f.x)}" x2="${g.x(f.x)}" y1="${g.y(f.y) + 9}" y2="${ly - 12}" class="leader"/>`);
    p.push(`<text x="${g.x(f.x) + 6}" y="${ly}" text-anchor="end" class="lab lab-router">${esc(o.routerLabel)}</text>`);
  }
  if (o.interactive) {
    p.push(`<g id="${o.id}-sel" class="sel"><line class="sel-line" x1="0" x2="0" y1="${g.t}" y2="${o.H - g.b}"/><line class="sel-gap" x1="0" x2="0" y1="0" y2="0"/><circle class="sel-random" r="5.5"/><circle class="sel-router" r="6.5"/></g>`);
  }
  return `<svg viewBox="0 0 ${o.W} ${o.H}" class="frontier" role="img" aria-labelledby="${o.id}-t ${o.id}-d"><title id="${o.id}-t">${esc(o.title)}</title><desc id="${o.id}-d">${esc(o.desc)}</desc>${p.join('')}</svg>`;
}
