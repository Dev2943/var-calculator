// Port of backtest.py: Kupiec POF, Christoffersen independence and conditional coverage, Basel traffic light.
import { chi2Sf } from './kit.js';

export function kupiec(e, alpha = 0.01) {
  const T = e.length; let x = 0; for (const v of e) x += v;
  if (x === 0 || x === T) return { lr: 0, p: 1, x, T };
  const pi = x / T;
  const lr = -2 * ((x * Math.log(alpha) + (T - x) * Math.log(1 - alpha)) - (x * Math.log(pi) + (T - x) * Math.log(1 - pi)));
  return { lr, p: chi2Sf(lr, 1), x, T };
}
export function christoffersen(e) {
  const T = e.length; if (T < 2) return { lr: 0, p: 1 };
  let n00 = 0, n01 = 0, n10 = 0, n11 = 0;
  for (let k = 1; k < T; k++) { const a = e[k - 1], b = e[k]; if (!a && !b) n00++; else if (!a && b) n01++; else if (a && !b) n10++; else n11++; }
  const pi01 = n00 + n01 ? n01 / (n00 + n01) : 0, pi11 = n10 + n11 ? n11 / (n10 + n11) : 0;
  const tot = n01 + n11, totNo = n00 + n10, pi = tot + totNo ? tot / (tot + totNo) : 0;
  const counts = { n00, n01, n10, n11, pi01, pi11 };
  if (pi01 === 0 || pi01 === 1 || pi11 === 0 || pi11 === 1 || pi === 0 || pi === 1) return { lr: 0, p: 1, ...counts };
  const l0 = (n00 + n10) * Math.log(1 - pi) + (n01 + n11) * Math.log(pi);
  const l1 = n00 * Math.log(1 - pi01) + n01 * Math.log(pi01) + n10 * Math.log(1 - pi11) + n11 * Math.log(pi11);
  const lr = -2 * (l0 - l1);
  return { lr, p: chi2Sf(lr, 1), ...counts };
}
export function conditionalCoverage(e, alpha = 0.01) {
  const k = kupiec(e, alpha), c = christoffersen(e), lr = k.lr + c.lr;
  return { kupiec: k, ind: c, lr, p: chi2Sf(lr, 2) };
}
export function basel(e, window = 250) {
  if (e.length < window) return { count: e.reduce((s, v) => s + v, 0), zone: 'insufficient data' };
  let c = 0; for (let k = e.length - window; k < e.length; k++) c += e[k];
  return { count: c, zone: c <= 4 ? 'green' : c <= 9 ? 'yellow' : 'red' };
}
