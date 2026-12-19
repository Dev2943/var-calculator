import { $, $$, fmt, pct, usd, slider, seg, chart, legend, setStatus, rng, normInv, normPdf, quantile } from './kit.js';
import { kupiec, christoffersen, conditionalCoverage, basel } from './tests.js';

const NOTIONAL = 100000, DAILY_VOL = 0.0994 / Math.sqrt(252);
const CONFS = [0.95, 0.975, 0.99, 0.995];
let seed = 7;

// ───────── VaR & ES on simulated fat-tailed days ─────────
const DF = slider('df', { fmt: (v) => (v > 30 ? '∞ (normal)' : String(v)), onInput: drawVar });
const CONF = slider('conf', { fmt: (v) => pct(CONFS[v], 1), onInput: drawVar });
let days = null, daysKey = '';
function simulateDays(df) {
  const r = rng(seed), n = 5000, out = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    let x = r.n();
    if (df <= 30) { let c = 0; for (let j = 0; j < df; j++) { const z = r.n(); c += z * z; } x = x / Math.sqrt(c / df) * Math.sqrt((df - 2) / df); }
    out[k] = x * DAILY_VOL * NOTIONAL;
  }
  return out;
}
function drawVar() {
  const df = DF.get(), conf = CONFS[CONF.get()], alpha = 1 - conf;
  const key = `${df}|${seed}`; if (key !== daysKey) { days = simulateDays(df); daysKey = key; }
  const sorted = Float64Array.from(days).sort();
  const thr = quantile(sorted, alpha), hVar = -thr;
  let s = 0, c = 0; for (const v of sorted) { if (v <= thr) { s += v; c++; } else break; }
  const hEs = -s / c;
  let m = 0; for (const v of days) m += v; m /= days.length;
  let v2 = 0; for (const v of days) v2 += (v - m) ** 2; const sd = Math.sqrt(v2 / (days.length - 1));
  const z = normInv(alpha), gVar = -z * sd, gEs = sd * normPdf(z) / alpha;
  // histogram
  const lo = -4.5 * DAILY_VOL * NOTIONAL * (df < 6 ? 1.6 : 1.2), hi = -lo, bins = 70, w = (hi - lo) / bins, cnt = new Array(bins).fill(0);
  for (const v of days) { const b = Math.floor((v - lo) / w); if (b >= 0 && b < bins) cnt[b]++; }
  const xs = cnt.map((_, b) => lo + (b + 0.5) * w);
  const normal = xs.map((x) => days.length * w * normPdf((x - m) / sd) / sd);
  chart($('dist'), {
    title: 'Distribution of simulated daily profit and loss', x: { label: 'daily profit / loss ($)', fmt: (v) => usd(v) }, y: { fmt: (v) => fmt(v), min: 0 },
    series: [
      { type: 'bars', x: xs, y: cnt, color: xs.map((x) => (x <= thr ? 'var(--dn)' : 'rgba(191,227,255,.35)')), gap: 0.9 },
      { x: xs, y: normal, color: 'var(--amber)', width: 1.8, dash: '5 4' },
    ],
    vlines: [{ x: -hVar, color: 'var(--dn)', label: `historical VaR ${usd(hVar)}`, right: true }, { x: -gVar, color: 'var(--amber)', label: `normal VaR ${usd(gVar)}`, dy: 16, right: hVar < gVar }],
    hover: (x) => { const b = Math.min(bins - 1, Math.max(0, Math.floor((x - lo) / w))); return { x: xs[b], html: `<b>${fmt(cnt[b])}</b> days near <b>${usd(xs[b])}</b>` }; },
  });
  $('dist-legend').innerHTML = legend([['var(--dn)', `worst ${pct(alpha, 1)} of days`], ['var(--amber)', 'normal curve with the same volatility', true]]);
  const gap = hVar / gVar - 1;
  $('var-kpis').innerHTML = `
    <div><dt>Historical VaR</dt><dd>${usd(hVar)}</dd><span>from the actual worst days</span></div>
    <div><dt>Normal-curve VaR</dt><dd>${usd(gVar)}</dd><span>${gap >= 0 ? `${pct(gap, 0)} too low` : `${pct(-gap, 0)} higher`}</span></div>
    <div><dt>Historical ES</dt><dd>${usd(hEs)}</dd><span>ES / VaR ${(hEs / hVar).toFixed(2)}</span></div>
    <div><dt>Normal ES</dt><dd>${usd(gEs)}</dd><span>ES / VaR ${(gEs / gVar).toFixed(3)}, theory ${(normPdf(z) / alpha / -z).toFixed(3)}</span></div>`;
}
$('resample').addEventListener('click', () => { seed++; drawVar(); });

// ───────── diversification ─────────
const VOL = [0.19, 0.146, 0.181];
const RHO = [[1, -0.301, 0.061], [-0.301, 1, 0.157], [0.061, 0.157, 1]];
const BREAK = [[1, 0.6, 0.6], [0.6, 1, 0.6], [0.6, 0.6, 1]];
let corrMode = 'real';
const W = ['wS', 'wT', 'wG'].map((id) => slider(id, { fmt: (v) => `${v}%`, onInput: drawDiv }));
seg('corr', (v) => { corrMode = v; drawDiv(); });
function portVol(w, R) { let v = 0; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) v += w[a] * w[b] * VOL[a] * VOL[b] * R[a][b]; return Math.sqrt(Math.max(v, 0)); }
function drawDiv() {
  const raw = W.map((s) => s.get()), tot = raw.reduce((a, b) => a + b, 0) || 1, w = raw.map((v) => v / tot);
  const R = corrMode === 'real' ? RHO : BREAK, pv = portVol(w, R), avg = w.reduce((s, x, k) => s + x * VOL[k], 0);
  const z = -normInv(0.01), var99 = (pv / Math.sqrt(252)) * z * NOTIONAL;
  $('div-kpis').innerHTML = `
    <div><dt>Mix</dt><dd style="font-size:1rem">${w.map((x) => fmt(x * 100)).join(' / ')}</dd><span>SPY / TLT / GLD, %</span></div>
    <div><dt>Portfolio volatility</dt><dd>${pct(pv, 2)}</dd><span>per year</span></div>
    <div><dt>Diversification benefit</dt><dd>${pct(1 - pv / avg, 0)}</dd><span>below the ${pct(avg, 1)} weighted average</span></div>
    <div><dt>Normal 1-day 99% VaR</dt><dd>${usd(var99)}</dd><span>on $100K</span></div>`;
  const rest = w[1] + w[2] || 1, sh = [w[1] / rest || 0.5, w[2] / rest || 0.5];
  const xs = Array.from({ length: 51 }, (_, k) => k / 50);
  const curve = (Rm) => xs.map((s) => (portVol([s, (1 - s) * sh[0], (1 - s) * sh[1]], Rm) / Math.sqrt(252)) * z * NOTIONAL);
  chart($('div-chart'), {
    title: 'One-day 99% VaR against the share in stocks', x: { label: 'share of the portfolio in stocks', fmt: (v) => pct(v, 0) }, y: { fmt: (v) => usd(v), min: 0 },
    series: [{ x: xs, y: curve(RHO), color: 'var(--ice)', width: 2.2 }, { x: xs, y: curve(BREAK), color: 'var(--dn)', width: 2, dash: '6 4' }],
    marks: [{ x: w[0], y: var99, color: corrMode === 'real' ? 'var(--ice)' : 'var(--dn)' }],
    hover: (s) => { const k = Math.round(s * 50); return { x: xs[k], html: `${pct(xs[k], 0)} stocks · measured <b>${usd(curve(RHO)[k])}</b> · breakdown <b>${usd(curve(BREAK)[k])}</b>` }; },
  });
  $('div-legend').innerHTML = legend([['var(--ice)', 'measured correlations'], ['var(--dn)', 'correlation breakdown', true]]) + `<p class="note">Bonds and gold keep the ratio you set (${pct(sh[0], 0)} / ${pct(sh[1], 0)}). At the real 40/30/30 mix the measured volatility is 9.94%, matching the project's Day 1 output.</p>`;
}

// ───────── backtesting ─────────
const NX = slider('nx', { fmt: (v) => `${v} (${pct(v / 4884, 2)})`, onInput: drawBt });
const CLU = slider('clu', { fmt: (v) => pct(v, 0), onInput: drawBt });
let btSeed = 11;
function history(x, c, T = 4884) {
  const pi = x / T, p01 = Math.min(0.9, (pi * (1 - c)) / (1 - pi)), r = rng(btSeed), e = new Uint8Array(T);
  for (let t = 0; t < T; t++) e[t] = r.u() < (t && e[t - 1] ? Math.max(c, pi) : p01) ? 1 : 0;
  // nudge to the exact count so presets reproduce the real Kupiec result
  let have = e.reduce((s, v) => s + v, 0);
  while (have > x) { const k = Math.floor(r.u() * T); if (e[k]) { e[k] = 0; have--; } }
  while (have < x) { const k = Math.floor(r.u() * T); if (!e[k]) { e[k] = 1; have++; } }
  return e;
}
function drawBt() {
  const e = history(NX.get(), CLU.get());
  const cc = conditionalCoverage(e), b = basel(e);
  const c = $('timeline'), dpr = Math.min(2, devicePixelRatio || 1), w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr; c.height = h * dpr; const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = 'rgba(255,107,107,.9)';
  for (let t = 0; t < e.length; t++) if (e[t]) g.fillRect(6 + (t / e.length) * (w - 12), 10, Math.max(1.2, w / 1400), h - 30);
  g.fillStyle = 'rgba(162,167,177,.9)'; g.font = '11px system-ui'; g.fillText('day 1', 6, h - 6); g.textAlign = 'right'; g.fillText('day 4,884', w - 6, h - 6);
  g.fillStyle = 'rgba(191,227,255,.25)'; g.fillRect(6 + ((e.length - 250) / e.length) * (w - 12), h - 18, (250 / e.length) * (w - 12), 4);
  const verdict = (p) => (p >= 0.05 ? '<span class="pass">pass</span>' : '<span class="fail">fail</span>');
  $('verdict').innerHTML = `
    <div><dt>Kupiec: right number?</dt><dd>p = ${cc.kupiec.p.toFixed(3)} ${verdict(cc.kupiec.p)}</dd><span>${cc.kupiec.x} exceptions vs 48.8 expected</span></div>
    <div><dt>Christoffersen: bunched?</dt><dd>p = ${cc.ind.p.toFixed(3)} ${verdict(cc.ind.p)}</dd><span>after an exception, next day ${pct(cc.ind.pi11 || 0, 1)} vs ${pct(cc.ind.pi01 || 0, 2)} otherwise</span></div>
    <div><dt>Basel traffic light</dt><dd><span class="zone ${b.zone}">${b.zone}</span></dd><span>${b.count} exception${b.count === 1 ? "" : "s"} in the last 250 days (shaded)</span></div>`;
}
$$('#bt-presets button').forEach((bt) => bt.addEventListener('click', () => { NX.set(+bt.dataset.x); CLU.set(+bt.dataset.c); drawBt(); }));
$('bt-redraw').addEventListener('click', () => { btSeed++; drawBt(); });

// ───────── stress ─────────
const HOLD = [40000, 30000, 30000], NAMES = ['SPY', 'TLT', 'GLD'], VAR_HS = 2015;
const SH = ['sS', 'sT', 'sG'].map((id) => slider(id, { fmt: (v) => `${v > 0 ? '+' : ''}${v}%`, onInput: drawStress }));
function drawStress() {
  const pnl = SH.map((s, k) => HOLD[k] * s.get() / 100), loss = -pnl.reduce((a, b) => a + b, 0);
  $('st-loss').innerHTML = `<span class="${loss > 0 ? 'dn-t' : 'up-t'}">${loss >= 0 ? '' : '+'}${usd(Math.abs(loss))}</span>`;
  $('st-mult').textContent = loss > 0 ? `${(loss / VAR_HS).toFixed(1)}×` : '–';
  chart($('st-chart'), {
    title: 'Profit and loss by asset', x: { min: 0.4, max: 4.6, ticks: [1, 2, 3, 4], fmt: (v) => [...NAMES, 'Total'][v - 1] || '' },
    y: { fmt: (v) => usd(v), min: Math.min(-20000, -loss - 1000, ...pnl) * 1.05, max: Math.max(8000, ...pnl) * 1.1 },
    series: [{ type: 'bars', x: [1, 2, 3, 4], y: [...pnl, -loss], base: 0, bw: 46, color: [...pnl, -loss].map((v, k) => (k === 3 ? (v < 0 ? 'var(--dn)' : 'var(--up)') : v < 0 ? 'rgba(255,107,107,.55)' : 'rgba(88,214,141,.55)')) }],
    hlines: [{ y: 0, color: 'var(--line-2)', dash: false }, { y: -VAR_HS, color: 'var(--amber)', label: '−1× VaR' }, { y: -5 * VAR_HS, color: 'var(--amber)', label: '−5× VaR (typical capital)' }],
  });
  $('st-note').textContent = loss > 5 * VAR_HS ? 'This scenario would burn through a typical 5× VaR capital buffer.' : loss > VAR_HS ? 'A loss several times what VaR calls a 1-in-100 day.' : 'Within what a one-day VaR anticipates.';
}
$$('#st-presets button').forEach((b) => b.addEventListener('click', () => { b.dataset.s.split(',').forEach((v, k) => SH[k].set(+v)); drawStress(); }));

try {
  drawVar(); drawDiv(); drawBt(); drawStress();
  window.addEventListener('resize', () => drawBt());
  setStatus('Calculating in your browser · same tests as the Python code');
} catch (e) { console.error(e); setStatus('Something went wrong loading the calculator.', false); }
