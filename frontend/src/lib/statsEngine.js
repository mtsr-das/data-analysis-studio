/**
 * Data Analysis Studio v2.0 — Exact Offline JavaScript Statistical Engine
 */
export function lnGamma(z) {
  const g = 7;
  const p = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lnGamma(1 - z);
  z -= 1;
  let x = p[0];
  for (let i = 1; i < g + 2; i++) x += p[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function betacf(a, b, x) {
  const MAXIT = 200, EPS = 3e-12, FPMIN = 1e-30;
  let qab = a + b, qap = a + 1, qam = a - 1;
  let c = 1, d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d; h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

export function betainc(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(lnGamma(a + b) - lnGamma(a) - lnGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  if (x < (a + 1) / (a + b + 2)) return (bt * betacf(a, b, x)) / a;
  return 1 - (bt * betacf(b, a, 1 - x)) / b;
}

export function gammaincLower(a, x) {
  if (x <= 0) return 0;
  if (x < a + 1) {
    let ap = a, sum = 1 / a, del = sum;
    for (let n = 1; n <= 200; n++) {
      ap += 1; del *= x / ap; sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-12) break;
    }
    return sum * Math.exp(-x + a * Math.log(x) - lnGamma(a));
  }
  let b = x + 1 - a, c = 1 / 1e-30, d = 1 / b, h = d;
  for (let i = 1; i <= 200; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b; if (Math.abs(d) < 1e-30) d = 1e-30;
    c = b + an / c; if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-12) break;
  }
  return 1 - Math.exp(-x + a * Math.log(x) - lnGamma(a)) * h;
}

export function normCDF(z) {
  const s = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.SQRT2;
  return 0.5 * (1 + s * gammaincLower(0.5, x * x));
}

export function normInv(p) {
  if (!Number.isFinite(p) || p < 0 || p > 1) return NaN;
  if (p === 0) return -Infinity;
  if (p === 1) return Infinity;
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const pLow = 0.02425, pHigh = 1 - pLow;
  if (p < pLow) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
  }
  if (p <= pHigh) {
    const q = p - 0.5, r = q * q;
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);
  }
  const q = Math.sqrt(-2 * Math.log(1 - p));
  return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
}

export function tCDF(t, df) {
  if (df <= 0 || !Number.isFinite(t)) return NaN;
  const p = 0.5 * betainc(df / (df + t * t), df / 2, 0.5);
  return t >= 0 ? 1 - p : p;
}

export function tTwoTailP(t, df) {
  if (df <= 0 || !Number.isFinite(t)) return NaN;
  return betainc(df / (df + t * t), df / 2, 0.5);
}

export function tInv(p, df) {
  if (!Number.isFinite(p) || !Number.isFinite(df) || df <= 0 || p < 0 || p > 1) return NaN;
  if (p === 0) return -Infinity;
  if (p === 1) return Infinity;
  if (p === 0.5) return 0;
  if (p < 0.5) return -tInv(1 - p, df);
  let lo = 0, hi = Math.max(4, normInv(p) * 2 + 10);
  while (tCDF(hi, df) < p && hi < 1e12) hi *= 2;
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (tCDF(mid, df) < p) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

export function fUpperP(F, df1, df2) {
  if (F <= 0) return 1;
  return betainc(df2 / (df2 + df1 * F), df2 / 2, df1 / 2);
}

export function chi2UpperP(chi2, df) {
  if (chi2 <= 0) return 1;
  return 1 - gammaincLower(df / 2, chi2 / 2);
}

export function averageRanks(arr) {
  const indexed = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array(arr.length);
  const tieCounts = [];
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j < indexed.length && indexed[j].v === indexed[i].v) j++;
    const avgRank = 0.5 * (i + 1 + j);
    for (let k = i; k < j; k++) ranks[indexed[k].i] = avgRank;
    if (j - i > 1) tieCounts.push(j - i);
    i = j;
  }
  return { ranks, tieCounts };
}

function mean(arr) { return arr.reduce((s, x) => s + x, 0) / arr.length; }
function variance(arr) { const m = mean(arr); return arr.reduce((s, x) => s + (x - m) ** 2, 0) / (arr.length - 1); }
function percentile(sorted, p) {
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

export function descriptiveNumeric(values, alpha = 0.05) {
  const vals = values.map(Number).filter((v) => Number.isFinite(v));
  const n = vals.length;
  if (n === 0) return { error: "No valid numeric values." };
  const sorted = [...vals].sort((a, b) => a - b);
  const m = mean(vals), v = n > 1 ? variance(vals) : 0, sd = Math.sqrt(v), se = sd / Math.sqrt(n);
  const tCrit = n > 1 ? tInv(1 - alpha / 2, n - 1) : 0;
  const q1 = percentile(sorted, 25), med = percentile(sorted, 50), q3 = percentile(sorted, 75);
  return { n, mean: m, sd, se, variance: v, ci95: [m - tCrit * se, m + tCrit * se], min: sorted[0], q1, median: med, q3, iqr: q3 - q1, max: sorted[n - 1] };
}

export function twoSampleTTest(g1, g2, equalVar = false, alpha = 0.05) {
  const n1 = g1.length, n2 = g2.length;
  if (n1 < 2 || n2 < 2) return { error: "Each group requires at least 2 values." };
  const m1 = mean(g1), m2 = mean(g2), v1 = variance(g1), v2 = variance(g2), diff = m1 - m2;
  let df, se;
  if (equalVar) {
    df = n1 + n2 - 2;
    const sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / df;
    se = Math.sqrt(sp2 * (1 / n1 + 1 / n2));
  } else {
    const num = (v1 / n1 + v2 / n2) ** 2;
    const den = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1);
    df = den > 0 ? num / den : n1 + n2 - 2;
    se = Math.sqrt(v1 / n1 + v2 / n2);
  }
  const tStat = se > 0 ? diff / se : 0;
  const pValue = tTwoTailP(tStat, df);
  const tCrit = tInv(1 - alpha / 2, df);
  const sp = Math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2));
  return { n1, n2, m1, m2, sd1: Math.sqrt(v1), sd2: Math.sqrt(v2), diff, se, df, tStat, pValue, ci95: [diff - tCrit * se, diff + tCrit * se], cohensD: sp > 0 ? diff / sp : 0 };
}

export function pairedTTest(before, after, alpha = 0.05) {
  if (before.length !== after.length || before.length < 2) return { error: "Requires at least 2 paired values." };
  const diffs = after.map((v, i) => v - before[i]);
  const n = diffs.length, md = mean(diffs), sdd = Math.sqrt(variance(diffs));
  if (sdd === 0) return { error: "All paired differences are identical (SD=0)." };
  const se = sdd / Math.sqrt(n), df = n - 1, tStat = md / se, pValue = tTwoTailP(tStat, df), tCrit = tInv(1 - alpha / 2, df);
  return { n, meanDiff: md, sdDiff: sdd, tStat, df, pValue, ci95: [md - tCrit * se, md + tCrit * se], cohensDz: md / sdd };
}

export function mannWhitneyU(g1, g2, useContinuity = true) {
  const n1 = g1.length, n2 = g2.length, N = n1 + n2;
  if (n1 < 1 || n2 < 1) return { error: "Both groups must be non-empty." };
  const { ranks, tieCounts } = averageRanks([...g1, ...g2]);
  const r1 = ranks.slice(0, n1).reduce((s, v) => s + v, 0);
  const u1 = r1 - (n1 * (n1 + 1)) / 2, u2 = n1 * n2 - u1, uStat = Math.min(u1, u2);
  const tieSum = tieCounts.reduce((s, t) => s + (t ** 3 - t), 0);
  const tieCorr = N > 1 ? tieSum / (N * (N - 1)) : 0;
  const meanU = (n1 * n2) / 2, sdU = Math.sqrt((n1 * n2 / 12) * (N + 1 - tieCorr));
  const z = sdU > 0 ? Math.max(0, Math.abs(u1 - meanU) - (useContinuity ? 0.5 : 0)) / sdU : 0;
  return { u1, u2, uStat, z, pValue: Math.min(1, Math.max(0, 2 * (1 - normCDF(z)))), tieCorrection: tieCorr, rbc: (2 * u1) / (n1 * n2) - 1 };
}

export function wilcoxonSignedRank(before, after, useContinuity = true) {
  const diffs = after.map((v, i) => v - before[i]).filter((d) => d !== 0);
  const n = diffs.length;
  if (n === 0) return { error: "All paired differences are zero." };
  const { ranks, tieCounts } = averageRanks(diffs.map(Math.abs));
  let wPlus = 0, wMinus = 0;
  for (let i = 0; i < n; i++) { if (diffs[i] > 0) wPlus += ranks[i]; else wMinus += ranks[i]; }
  const wStat = Math.min(wPlus, wMinus), meanW = (n * (n + 1)) / 4;
  const tieSum = tieCounts.reduce((s, t) => s + (t ** 3 - t), 0);
  const sdW = Math.sqrt(Math.max((n * (n + 1) * (2 * n + 1) - 0.5 * tieSum) / 24, 0));
  const z = sdW > 0 ? Math.max(0, Math.abs(wStat - meanW) - (useContinuity ? 0.5 : 0)) / sdW : 0;
  return { wStat, wPlus, wMinus, nNonZero: n, z, pValue: Math.min(1, Math.max(0, 2 * (1 - normCDF(z)))), effectR: z / Math.sqrt(n) };
}

export function oneWayAnova(groups) {
  const k = groups.length;
  if (k < 2 || groups.some((g) => g.length < 2)) return { error: "Need >=2 groups with >=2 observations each." };
  const all = groups.flat(), N = all.length, gm = mean(all);
  const ssB = groups.reduce((s, g) => s + g.length * (mean(g) - gm) ** 2, 0);
  const ssW = groups.reduce((s, g) => s + g.reduce((a, v) => a + (v - mean(g)) ** 2, 0), 0);
  const df1 = k - 1, df2 = N - k, fStat = (ssW / df2) > 0 ? (ssB / df1) / (ssW / df2) : 0;
  return { fStat, df1, df2, pValue: fUpperP(fStat, df1, df2), etaSq: (ssB + ssW) > 0 ? ssB / (ssB + ssW) : 0 };
}

export function kruskalWallis(groups) {
  const k = groups.length;
  if (k < 2) return { error: "Need >=2 groups." };
  const all = groups.flat(), N = all.length;
  const { ranks, tieCounts } = averageRanks(all);
  let pos = 0, sumR2n = 0;
  for (const g of groups) {
    const rSum = ranks.slice(pos, pos + g.length).reduce((s, x) => s + x, 0);
    sumR2n += (rSum * rSum) / g.length; pos += g.length;
  }
  const tieSum = tieCounts.reduce((s, t) => s + (t ** 3 - t), 0);
  const tieDiv = N > 1 ? 1 - tieSum / (N ** 3 - N) : 1;
  const hRaw = (12 / (N * (N + 1))) * sumR2n - 3 * (N + 1);
  const hStat = tieDiv > 0 ? hRaw / tieDiv : hRaw;
  return { hStat, df: k - 1, pValue: chi2UpperP(hStat, k - 1), epsilonSq: N > k ? Math.max(0, (hStat - k + 1) / (N - k)) : 0 };
}

export function chiSquareTest(matrix, yates = true) {
  const R = matrix.length, C = matrix[0].length;
  const rowSums = matrix.map((r) => r.reduce((s, v) => s + v, 0));
  const colSums = Array.from({ length: C }, (_, j) => matrix.reduce((s, r) => s + r[j], 0));
  const N = rowSums.reduce((s, v) => s + v, 0);
  const applyYates = yates && R === 2 && C === 2;
  let chi2 = 0, minExp = Infinity;
  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      const exp = (rowSums[i] * colSums[j]) / N;
      minExp = Math.min(minExp, exp);
      const d = Math.abs(matrix[i][j] - exp) - (applyYates ? 0.5 : 0);
      chi2 += (Math.max(0, d) ** 2) / exp;
    }
  }
  const df = (R - 1) * (C - 1);
  return { chi2, df, pValue: chi2UpperP(chi2, df), cramersV: Math.sqrt(chi2 / (N * Math.min(R - 1, C - 1))), minExpected: minExp, yatesApplied: applyYates };
}

export function fisherExact2x2(a, b, c, d) {
  const n = a + b + c + d, r1 = a + b, r2 = c + d, c1 = a + c;
  const lnFact = (k) => lnGamma(k + 1);
  const hyperPMF = (x) => Math.exp(lnFact(r1) + lnFact(r2) + lnFact(c1) + lnFact(n - c1) - (lnFact(x) + lnFact(r1 - x) + lnFact(c1 - x) + lnFact(r2 - c1 + x) + lnFact(n)));
  const pObs = hyperPMF(a), tol = pObs * (1 + 1e-7);
  let pSum = 0;
  for (let x = Math.max(0, c1 - r2); x <= Math.min(r1, c1); x++) {
    const px = hyperPMF(x);
    if (px <= tol) pSum += px;
  }
  return { pValue: Math.min(1, pSum), oddsRatio: (b * c > 0) ? (a * d) / (b * c) : Infinity };
}

export function pearsonCorrelation(x, y) {
  const n = Math.min(x.length, y.length);
  if (n < 3) return { error: "Requires at least 3 paired observations." };
  const mx = mean(x), my = mean(y);
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) { const dx = x[i] - mx, dy = y[i] - my; sxy += dx * dy; sxx += dx * dx; syy += dy * dy; }
  const r = sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : 0;
  const tStat = Math.abs(r) < 1 ? r * Math.sqrt((n - 2) / (1 - r * r)) : Infinity;
  return { n, r, rSquared: r * r, tStat, df: n - 2, pValue: Math.abs(r) < 1 ? tTwoTailP(tStat, n - 2) : 0 };
}

export function spearmanCorrelation(x, y) {
  const res = pearsonCorrelation(averageRanks(x).ranks, averageRanks(y).ranks);
  return { ...res, rho: res.r };
}

export function wilsonCI(k, n, alpha = 0.05) {
  if (n <= 0) return [0, 0];
  const z = normInv(1 - alpha / 2), p = k / n, denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

export function epi2x2Measures(a, b, c, d, alpha = 0.05) {
  const z = normInv(1 - alpha / 2), corr = Math.min(a, b, c, d) === 0;
  const [aa, bb, cc, dd] = corr ? [a + 0.5, b + 0.5, c + 0.5, d + 0.5] : [a, b, c, d];
  const r1 = aa / (aa + bb), r0 = cc / (cc + dd), rr = r1 / r0;
  const seLnRR = Math.sqrt(1 / aa - 1 / (aa + bb) + 1 / cc - 1 / (cc + dd));
  const orVal = (aa * dd) / (bb * cc), seLnOR = Math.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd);
  const rd = a / (a + b) - c / (c + d);
  return { corrected: corr, riskRatio: rr, rrCI: [Math.exp(Math.log(rr) - z * seLnRR), Math.exp(Math.log(rr) + z * seLnRR)], oddsRatio: orVal, orCI: [Math.exp(Math.log(orVal) - z * seLnOR), Math.exp(Math.log(orVal) + z * seLnOR)], riskDifference: rd, nnt: Math.abs(rd) > 1e-12 ? 1 / Math.abs(rd) : null };
}

export function diagnostic2x2(tp, fp, fn, tn) {
  const sens = tp / Math.max(tp + fn, 1), spec = tn / Math.max(tn + fp, 1);
  const ppv = tp / Math.max(tp + fp, 1), npv = tn / Math.max(tn + fn, 1);
  const acc = (tp + tn) / Math.max(tp + fp + fn + tn, 1);
  return { sensitivity: sens, sensCI: wilsonCI(tp, tp + fn), specificity: spec, specCI: wilsonCI(tn, tn + fp), ppv, ppvCI: wilsonCI(tp, tp + fp), npv, npvCI: wilsonCI(tn, tn + fn), accuracy: acc, accCI: wilsonCI(tp + tn, tp + fp + fn + tn), lrPositive: spec < 1 ? sens / (1 - spec) : null, lrNegative: spec > 0 ? (1 - sens) / spec : null, youdenJ: sens + spec - 1 };
}

export function benjaminiHochberg(pvals) {
  const m = pvals.length, idx = pvals.map((p, i) => ({ p, i })).sort((a, b) => a.p - b.p), adj = new Array(m);
  let minSoFar = 1;
  for (let k = m - 1; k >= 0; k--) { minSoFar = Math.min(minSoFar, (idx[k].p * m) / (k + 1)); adj[idx[k].i] = Math.min(1, minSoFar); }
  return adj;
}
