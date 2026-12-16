import { defineConfig, type Plugin } from 'vite';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
// @ts-expect-error plain ESM helper without types
import { fragments } from './scripts/fragments.mjs';
import { frontierSvg } from './src/frontier-svg.ts';

const dataFile = fileURLToPath(new URL('./public/data/site.json', import.meta.url));
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

function hero(site: any): string {
  const v = site.values;
  const common = {
    random: site.heroCurves.random, router: site.heroCurves.router, fixed: site.fixed['lgbm/isotonic'], tiers: site.tiers,
    title: 'Accuracy against cost for the default router and for random routing, pooled over six held-out benchmarks',
    desc: `The router's curve sits a little above random routing over most costs. At the threshold chosen in advance it saves ${v.saving.v} of always-gpt-4's cost and loses ${v.drop.v} points of accuracy; random routing at the same cost loses ${v.randomDrop.v}.`,
    routerLabel: 'threshold chosen in advance',
  };
  return frontierSvg({ ...common, W: 720, H: 460, id: 'hero-d' }).replace('class="frontier"', 'class="frontier chart-d"')
    + frontierSvg({ ...common, W: 358, H: 330, id: 'hero-m' }).replace('class="frontier"', 'class="frontier chart-m"');
}

// Fills {{key}} (plain value), {{#key}} (value linked to its source file at the commit),
// {{meta.x}} and {{frag:name}} from public/data/site.json. An unknown key fails the build.
function numbers(): Plugin {
  return {
    name: 'numbers-from-results',
    transformIndexHtml: {
      order: 'pre',
      handler(html) {
        const site = JSON.parse(readFileSync(dataFile, 'utf8'));
        const frags: Record<string, (s: any) => string> = { ...fragments, hero };
        return html.replace(/\{\{\s*([#]?)([\w.:]+)\s*\}\}/g, (_m, hash: string, key: string) => {
          if (key.startsWith('frag:')) {
            const f = frags[key.slice(5)];
            if (!f) throw new Error(`unknown fragment ${key}`);
            return f(site);
          }
          if (key.startsWith('meta.')) {
            const v = site.meta[key.slice(5)];
            if (v === undefined) throw new Error(`unknown meta ${key}`);
            return esc(String(v));
          }
          const v = site.values[key];
          if (!v) throw new Error(`unknown value {{${hash}${key}}}`);
          if (hash) return `<a class="num" href="${esc(v.href)}" title="Source: ${esc(v.src)}">${esc(v.v)}</a>`;
          return esc(v.v);
        });
      },
    },
  };
}

export default defineConfig({
  base: '/routecal/',
  plugins: [numbers()],
  build: { target: 'es2020', assetsInlineLimit: 0 },
});
