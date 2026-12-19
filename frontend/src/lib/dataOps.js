/**
 * Offline browser-side data engine (mirrors backend data_engine.py semantics)
 * Powers instant client-side parsing, profiling, quality scoring, cleaning replay,
 * missingness summary, and local deterministic interpretation when backend is offline.
 */
import * as XLSX from "xlsx";
import {
  descriptiveNumeric, twoSampleTTest, pairedTTest, mannWhitneyU,
  wilcoxonSignedRank, oneWayAnova, kruskalWallis, chiSquareTest,
  fisherExact2x2, pearsonCorrelation, spearmanCorrelation,
  epi2x2Measures, diagnostic2x2,
} from "./statsEngine.js";

const MISSING_TOKENS = new Set(["", "na", "n/a", "null", "none", "nan", ".", "-"]);

export function normalizeCell(v) {
  if (v === null || v === undefined) return null;
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  const s = String(v);
  if (MISSING_TOKENS.has(s.trim().toLowerCase())) return null;
  return v;
}

export async function parseWorkbookMeta(file) {
  const buf = await file.arrayBuffer();
  const ext = file.name.split(".").pop().toLowerCase();
  if (ext === "xlsx" || ext === "xls") {
    const wb = XLSX.read(buf, { type: "array" });
    return { workbook: wb, sheets: wb.SheetNames, isExcel: true };
  }
  const text = new TextDecoder("utf-8").decode(buf);
  const sep = ext === "tsv" ? "\t" : ",";
  const wb = XLSX.read(text, { type: "string", FS: sep });
  return { workbook: wb, sheets: wb.SheetNames, isExcel: false };
}

export function extractSheetRows(wb, sheetName) {
  const ws = wb.Sheets[sheetName || wb.SheetNames[0]];
  const raw = XLSX.utils.sheet_to_json(ws, { defval: null, raw: false });
  return raw.map((row) => {
    const out = {};
    for (const [k, v] of Object.entries(row)) {
      const nv = normalizeCell(v);
      if (nv !== null && typeof nv === "string" && /^-?\d+(\.\d+)?$/.test(nv.trim())) {
        out[k] = Number(nv.trim());
      } else {
        out[k] = nv;
      }
    }
    return out;
  });
}

export function getColumns(rows) {
  if (!rows || rows.length === 0) return [];
  return Object.keys(rows[0]);
}

export function inferColumnType(rows, col) {
  const nonNull = rows.map((r) => r[col]).filter((v) => v !== null && v !== undefined && v !== "");
  if (nonNull.length === 0) return "empty";
  const uniq = new Set(nonNull.map((v) => String(v)));
  if (uniq.size === 1) return "constant";
  const numCount = nonNull.filter((v) => typeof v === "number" || (typeof v === "string" && /^-?\d+(\.\d+)?$/.test(v.trim()))).length;
  if (numCount / nonNull.length >= 0.85) {
    if (uniq.size === 2) return "binary";
    return "numeric";
  }
  if (uniq.size === 2) return "binary";
  const dateCount = nonNull.filter((v) => typeof v === "string" && /^\d{4}-\d{2}-\d{2}/.test(v.trim()) && !Number.isNaN(Date.parse(v.trim()))).length;
  if (dateCount / nonNull.length >= 0.8) return "datetime";
  if (uniq.size === nonNull.length && /id$/i.test(col)) return "identifier";
  if (uniq.size <= Math.max(12, nonNull.length * 0.15)) return "categorical";
  return "text";
}

export function profileRows(rows) {
  const cols = getColumns(rows);
  const nRows = rows.length;
  const colProfiles = cols.map((col) => {
    const type = inferColumnType(rows, col);
    const nonNull = rows.map((r) => r[col]).filter((v) => v !== null && v !== undefined && v !== "");
    const missing = nRows - nonNull.length;
    const uniq = new Set(nonNull.map(String)).size;
    return {
      name: col,
      type,
      non_null: nonNull.length,
      missing,
      missing_pct: nRows ? Math.round((missing / nRows) * 10000) / 100 : 0,
      unique: uniq,
    };
  });
  const totalCells = Math.max(1, nRows * cols.length);
  const totalMissing = colProfiles.reduce((s, c) => s + c.missing, 0);
  const seen = new Set();
  let dups = 0;
  for (const r of rows) {
    const k = JSON.stringify(r);
    if (seen.has(k)) dups++; else seen.add(k);
  }
  return {
    n_rows: nRows,
    n_cols: cols.length,
    total_missing_cells: totalMissing,
    missing_pct: Math.round((totalMissing / totalCells) * 10000) / 100,
    duplicate_rows: dups,
    columns: colProfiles,
    summary_text: `Dataset contains ${nRows.toLocaleString()} observations across ${cols.length} variables (${(totalMissing / totalCells * 100).toFixed(2)}% missing, ${dups} exact duplicates).`,
  };
}

export function assessQualityOffline(rows) {
  const prof = profileRows(rows);
  const issues = [];
  let compPen = Math.min(25, prof.missing_pct * 0.9);
  let uniqPen = prof.n_rows ? Math.min(20, (prof.duplicate_rows / prof.n_rows) * 200) : 0;
  let valPen = 0, consPen = 0, structPen = 0;

  if (prof.duplicate_rows > 0) {
    issues.push({ issue_type: "Duplicate Observations", column: "ALL", affected_count: prof.duplicate_rows, severity: "HIGH", recommended_action: "Run Drop Duplicates cleaning step." });
  }
  for (const c of prof.columns) {
    if (c.missing > 0) {
      issues.push({ issue_type: "Missing Values", column: c.name, affected_count: c.missing, severity: c.missing_pct >= 20 ? "HIGH" : c.missing_pct >= 5 ? "MEDIUM" : "LOW", recommended_action: `${c.missing_pct}% missing. Inspect before imputing.` });
    }
    if (c.type === "constant") {
      structPen += 2.5;
      issues.push({ issue_type: "Constant Variable", column: c.name, affected_count: rows.length, severity: "LOW", recommended_action: "Zero variance; provides no signal for modeling." });
    }
    if (/age/i.test(c.name) && c.type === "numeric") {
      const bad = rows.filter((r) => typeof r[c.name] === "number" && (r[c.name] < 0 || r[c.name] > 125)).length;
      if (bad > 0) {
        valPen += 15;
        issues.push({ issue_type: "Impossible Numerical Value", column: c.name, affected_count: bad, severity: "HIGH", recommended_action: "Age < 0 or > 125 detected." });
      }
    }
    if (c.type === "categorical" || c.type === "binary" || c.type === "text") {
      const ws = rows.filter((r) => typeof r[c.name] === "string" && r[c.name] !== r[c.name].trim()).length;
      if (ws > 0) {
        consPen += 4;
        issues.push({ issue_type: "Leading/Trailing Whitespace", column: c.name, affected_count: ws, severity: "MEDIUM", recommended_action: "Apply Trim Whitespace step." });
      }
      const rawSet = new Set(rows.map((r) => r[c.name]).filter((v) => typeof v === "string").map((v) => v.trim()));
      const lowSet = new Set([...rawSet].map((v) => v.toLowerCase()));
      if (rawSet.size > lowSet.size) {
        consPen += 8;
        issues.push({ issue_type: "Inconsistent Category Labels", column: c.name, affected_count: rawSet.size - lowSet.size, severity: "MEDIUM", recommended_action: "Standardize Casing to Title Case." });
      }
    }
  }
  const sbpCol = prof.columns.find((c) => /sbp/i.test(c.name) && /base/i.test(c.name))?.name;
  const dbpCol = prof.columns.find((c) => /dbp/i.test(c.name) && /base/i.test(c.name))?.name;
  if (sbpCol && dbpCol) {
    const swapped = rows.filter((r) => typeof r[sbpCol] === "number" && typeof r[dbpCol] === "number" && r[dbpCol] >= r[sbpCol]).length;
    if (swapped > 0) {
      valPen += 10;
      issues.push({ issue_type: "Impossible Cross-Column Value (DBP >= SBP)", column: `${dbpCol} vs ${sbpCol}`, affected_count: swapped, severity: "HIGH", recommended_action: "Verify swapped BP entries." });
    }
  }
  const score = Math.max(0, Math.min(100, Math.round((100 - compPen - uniqPen - valPen - consPen - structPen) * 10) / 10));
  const grade = score >= 90 ? "Excellent" : score >= 75 ? "Good" : score >= 55 ? "Fair" : "Poor";
  return { score, grade, issues_count: issues.length, issues };
}

export function replayPipelineOffline(rawRows, steps) {
  let rows = rawRows.map((r) => ({ ...r }));
  const log = [];
  for (const step of steps) {
    const before = rows.length;
    const { op, column: col, params: p = {} } = step;
    if (op === "drop_duplicates") {
      const seen = new Set();
      rows = rows.filter((r) => {
        const k = JSON.stringify(r);
        if (seen.has(k)) return false;
        seen.add(k);
        return true;
      });
    } else if (op === "drop_column") {
      rows = rows.map((r) => { const c = { ...r }; delete c[col]; return c; });
    } else if (op === "trim_whitespace") {
      rows = rows.map((r) => ({ ...r, [col]: typeof r[col] === "string" ? r[col].trim() : r[col] }));
    } else if (op === "standardize_case") {
      const fn = (s) => p.case === "lower" ? s.toLowerCase() : p.case === "upper" ? s.toUpperCase() : s.replace(/\w\S*/g, (w) => w[0].toUpperCase() + w.slice(1).toLowerCase());
      rows = rows.map((r) => ({ ...r, [col]: typeof r[col] === "string" ? fn(r[col].trim()) : r[col] }));
    } else if (op === "impute") {
      const numVals = rows.map((r) => Number(r[col])).filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
      if (p.strategy === "drop_rows") {
        rows = rows.filter((r) => r[col] !== null && r[col] !== undefined && r[col] !== "");
      } else {
        let fillVal = p.value;
        if (p.strategy === "mean" && numVals.length) fillVal = numVals.reduce((s, v) => s + v, 0) / numVals.length;
        if (p.strategy === "median" && numVals.length) fillVal = numVals[Math.floor(numVals.length / 2)];
        if (p.strategy === "mode") {
          const counts = {};
          for (const r of rows) if (r[col] != null) counts[r[col]] = (counts[r[col]] || 0) + 1;
          fillVal = Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;
        }
        rows = rows.map((r) => (r[col] === null || r[col] === undefined || r[col] === "") ? { ...r, [col]: fillVal } : r);
      }
    } else if (op === "filter_range") {
      rows = rows.filter((r) => {
        const v = Number(r[col]);
        if (!Number.isFinite(v)) return false;
        if (p.min !== undefined && p.min !== null && p.min !== "" && v < Number(p.min)) return false;
        if (p.max !== undefined && p.max !== null && p.max !== "" && v > Number(p.max)) return false;
        return true;
      });
    } else if (op === "listwise_delete") {
      rows = rows.filter((r) => Object.values(r).every((v) => v !== null && v !== undefined && v !== ""));
    }
    log.push({ op, column: col, params: p, rows_before: before, rows_after: rows.length });
  }
  return { rows, log };
}

export function runOfflineStatTest(rows, testType, params) {
  const num = (r, c) => {
    const v = Number(r[c]);
    return r[c] !== null && r[c] !== "" && Number.isFinite(v) ? v : null;
  };
  if (testType === "descriptive") {
    const vals = rows.map((r) => num(r, params.column)).filter((v) => v !== null);
    const d = descriptiveNumeric(vals);
    if (d.error) throw new Error(d.error);
    return { test_name: `Descriptive Statistics (${params.column})`, ...d, ci_95: d.ci95.map((x) => +x.toFixed(4)), mean: +d.mean.toFixed(4), sd: +d.sd.toFixed(4), median: +d.median.toFixed(4), iqr: +d.iqr.toFixed(4), min: +d.min.toFixed(4), max: +d.max.toFixed(4), validation_status: "OFFLINE_JS_EXACT" };
  }
  if (testType === "welch_t" || testType === "student_t") {
    const groups = {};
    for (const r of rows) {
      const y = num(r, params.outcome), g = r[params.group];
      if (y !== null && g !== null && g !== "") {
        groups[String(g)] = groups[String(g)] || [];
        groups[String(g)].push(y);
      }
    }
    const keys = Object.keys(groups).sort();
    if (keys.length !== 2) throw new Error(`Group column requires exactly 2 levels (found ${keys.length}).`);
    const res = twoSampleTTest(groups[keys[0]], groups[keys[1]], testType === "student_t");
    if (res.error) throw new Error(res.error);
    return {
      test_name: testType === "student_t" ? "Independent Student's t-test" : "Welch's Two-Sample t-test",
      groups: { [keys[0]]: { n: res.n1, mean: +res.m1.toFixed(4), sd: +res.sd1.toFixed(4) }, [keys[1]]: { n: res.n2, mean: +res.m2.toFixed(4), sd: +res.sd2.toFixed(4) } },
      mean_difference: +res.diff.toFixed(4),
      ci_95_diff: res.ci95.map((x) => +x.toFixed(4)),
      t_statistic: +res.tStat.toFixed(6),
      df: +res.df.toFixed(4),
      p_value: +res.pValue.toFixed(8),
      cohens_d: +res.cohensD.toFixed(4),
      validation_status: "OFFLINE_JS_EXACT",
    };
  }
  if (testType === "paired_t") {
    const pairs = rows.map((r) => [num(r, params.before), num(r, params.after)]).filter(([a, b]) => a !== null && b !== null);
    const res = pairedTTest(pairs.map((p) => p[0]), pairs.map((p) => p[1]));
    if (res.error) throw new Error(res.error);
    return { test_name: "Paired Samples t-test", n_pairs: res.n, mean_difference_after_minus_before: +res.meanDiff.toFixed(4), ci_95_diff: res.ci95.map((x) => +x.toFixed(4)), t_statistic: +res.tStat.toFixed(6), df: res.df, p_value: +res.pValue.toFixed(8), cohens_dz: +res.cohensDz.toFixed(4), validation_status: "OFFLINE_JS_EXACT" };
  }
  if (testType === "mann_whitney") {
    const groups = {};
    for (const r of rows) {
      const y = num(r, params.outcome), g = r[params.group];
      if (y !== null && g !== null && g !== "") {
        groups[String(g)] = groups[String(g)] || [];
        groups[String(g)].push(y);
      }
    }
    const keys = Object.keys(groups).sort();
    if (keys.length !== 2) throw new Error(`Group column requires exactly 2 levels (found ${keys.length}).`);
    const res = mannWhitneyU(groups[keys[0]], groups[keys[1]], params.continuity !== false);
    if (res.error) throw new Error(res.error);
    return { test_name: "Mann-Whitney U Test (Tie & Continuity Corrected)", u_statistic: +res.uStat.toFixed(4), p_value: +res.pValue.toFixed(8), rank_biserial_r: +res.rbc.toFixed(4), tie_correction_factor: +res.tieCorrection.toFixed(6), validation_status: "OFFLINE_JS_EXACT" };
  }
  if (testType === "wilcoxon") {
    const pairs = rows.map((r) => [num(r, params.before), num(r, params.after)]).filter(([a, b]) => a !== null && b !== null);
    const res = wilcoxonSignedRank(pairs.map((p) => p[0]), pairs.map((p) => p[1]), params.continuity !== false);
    if (res.error) throw new Error(res.error);
    return { test_name: "Wilcoxon Signed-Rank Test", n_non_zero_pairs: res.nNonZero, w_statistic: +res.wStat.toFixed(4), p_value: +res.pValue.toFixed(8), effect_size_r: +res.effectR.toFixed(4), validation_status: "OFFLINE_JS_EXACT" };
  }
  if (testType === "anova" || testType === "kruskal") {
    const groups = {};
    for (const r of rows) {
      const y = num(r, params.outcome), g = r[params.group];
      if (y !== null && g !== null && g !== "") {
        groups[String(g)] = groups[String(g)] || [];
        groups[String(g)].push(y);
      }
    }
    const arrs = Object.values(groups);
    if (testType === "anova") {
      const res = oneWayAnova(arrs);
      if (res.error) throw new Error(res.error);
      return { test_name: "One-Way ANOVA", f_statistic: +res.fStat.toFixed(6), df_between: res.df1, df_within: res.df2, p_value: +res.pValue.toFixed(8), eta_squared: +res.etaSq.toFixed(4), validation_status: "OFFLINE_JS_EXACT" };
    }
    const res = kruskalWallis(arrs);
    if (res.error) throw new Error(res.error);
    return { test_name: "Kruskal-Wallis H Test", h_statistic: +res.hStat.toFixed(6), df: res.df, p_value: +res.pValue.toFixed(8), epsilon_squared: +res.epsilonSq.toFixed(4), validation_status: "OFFLINE_JS_EXACT" };
  }
  if (testType === "chi_square") {
    const rVals = [...new Set(rows.map((r) => r[params.row]).filter((v) => v != null))].sort();
    const cVals = [...new Set(rows.map((r) => r[params.col]).filter((v) => v != null))].sort();
    if (rVals.length < 2 || cVals.length < 2) throw new Error("Requires at least a 2x2 table.");
    const mat = rVals.map((rv) => cVals.map((cv) => rows.filter((r) => r[params.row] === rv && r[params.col] === cv).length));
    const res = chiSquareTest(mat, params.yates !== false);
    return { test_name: `Pearson Chi-Square (Yates=${res.yatesApplied})`, chi2_statistic: +res.chi2.toFixed(6), df: res.df, p_value: +res.pValue.toFixed(8), cramers_v: +res.cramersV.toFixed(4), min_expected_count: +res.minExpected.toFixed(3), validation_status: "OFFLINE_JS_EXACT" };
  }
  if (testType === "correlation") {
    const pairs = rows.map((r) => [num(r, params.x), num(r, params.y)]).filter(([a, b]) => a !== null && b !== null);
    const x = pairs.map((p) => p[0]), y = pairs.map((p) => p[1]);
    const res = params.method === "spearman" ? spearmanCorrelation(x, y) : pearsonCorrelation(x, y);
    if (res.error) throw new Error(res.error);
    return params.method === "spearman"
      ? { test_name: "Spearman Rank Correlation", n: res.n, rho: +res.rho.toFixed(6), p_value: +res.pValue.toFixed(8), validation_status: "OFFLINE_JS_EXACT" }
      : { test_name: "Pearson Correlation", n: res.n, r: +res.r.toFixed(6), r_squared: +res.rSquared.toFixed(4), t_statistic: +res.tStat.toFixed(4), df: res.df, p_value: +res.pValue.toFixed(8), validation_status: "OFFLINE_JS_EXACT" };
  }
  if (testType === "fisher") {
    const res = fisherExact2x2(+params.a, +params.b, +params.c, +params.d);
    return { test_name: "Fisher's Exact Test (2x2)", odds_ratio_conditional_mle: Number.isFinite(res.oddsRatio) ? +res.oddsRatio.toFixed(4) : null, p_value: +res.pValue.toFixed(8), validation_status: "OFFLINE_JS_EXACT" };
  }
  if (testType === "epi_2x2") {
    const res = epi2x2Measures(+params.a, +params.b, +params.c, +params.d);
    return { test_name: "Epidemiological 2x2 Measures", haldane_anscombe_correction_applied: res.corrected, risk_ratio: +res.riskRatio.toFixed(4), risk_ratio_ci_95: res.rrCI.map((x) => +x.toFixed(4)), odds_ratio: +res.oddsRatio.toFixed(4), odds_ratio_ci_95: res.orCI.map((x) => +x.toFixed(4)), risk_difference: +res.riskDifference.toFixed(4), nnt_or_nnh: res.nnt ? +res.nnt.toFixed(2) : null, validation_status: "OFFLINE_JS_EXACT" };
  }
  if (testType === "diagnostic_2x2") {
    const res = diagnostic2x2(+params.tp, +params.fp, +params.fn, +params.tn);
    return { test_name: "Diagnostic 2x2 Accuracy", sensitivity: +res.sensitivity.toFixed(4), specificity: +res.specificity.toFixed(4), ppv: +res.ppv.toFixed(4), npv: +res.npv.toFixed(4), accuracy: +res.accuracy.toFixed(4), lr_positive: res.lrPositive ? +res.lrPositive.toFixed(4) : null, lr_negative: res.lrNegative ? +res.lrNegative.toFixed(4) : null, youden_j: +res.youdenJ.toFixed(4), validation_status: "OFFLINE_JS_EXACT" };
  }
  throw new Error(`Test '${testType}' requires the FastAPI/SciPy backend (OLS, Logistic, ROC, Kaplan-Meier, Normality).`);
}

export function offlineAIInterpret(question, profile, quality, analyses) {
  const q = question.toLowerCase();
  const lines = [`**Local Deterministic Analysis** (No data left your browser)`];
  if (q.includes("quality") || q.includes("clean") || q.includes("issue")) {
    lines.push(`Data Quality Score: **${quality.score}/100 (${quality.grade})** with **${quality.issues_count}** detected issue(s).`);
    quality.issues.slice(0, 5).forEach((i) => lines.push(`• [${i.severity}] ${i.issue_type} (${i.column}): ${i.affected_count} affected — ${i.recommended_action}`));
  } else if (q.includes("missing") || q.includes("null")) {
    lines.push(`Overall missingness: **${profile.missing_pct}%** (${profile.total_missing_cells} missing cells across ${profile.n_rows} rows).`);
    profile.columns.filter((c) => c.missing > 0).forEach((c) => lines.push(`• ${c.name}: ${c.missing} missing (${c.missing_pct}%)`));
  } else if (q.includes("result") || q.includes("test") || q.includes("p-value") || q.includes("significant")) {
    if (!analyses.length) lines.push("No statistical tests have been executed yet. Run a test in the Statistical Testing tab first.");
    analyses.slice(-3).forEach((a) => lines.push(`• ${a.result.test_name}: p = ${a.result.p_value ?? "N/A"}`));
  } else {
    lines.push(profile.summary_text);
    lines.push(`Quality Score: **${quality.score}/100 (${quality.grade})**. Completed tests: **${analyses.length}**.`);
    lines.push("Tip: Ask specifically about *data quality*, *missing values*, or *test results* — or connect the FastAPI backend with explicit consent for optional LLM narration.");
  }
  return { mode: "local_deterministic", external_data_sent: false, answer: lines.join("\n") };
}
