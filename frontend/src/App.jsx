import React, { useEffect, useMemo, useState } from "react";
import {
  Activity, AlertTriangle, BarChart3, Bot, CheckCircle2, Code2,
  Database, Download, FileSpreadsheet, FileText, FolderPlus, Layers, ListChecks, Menu,
  RefreshCw, ShieldCheck, Sparkles, Trash2, Undo2, Upload, Wifi, WifiOff, X,
} from "lucide-react";
import { api } from "./lib/api.js";
import { deleteProjectById as idbDeleteProject, loadAllProjects as idbListProjects, saveProject as idbSaveProject } from "./lib/db.js";
import {
  assessQualityOffline, extractSheetRows, getColumns, offlineAIInterpret,
  parseWorkbookMeta, profileRows, replayPipelineOffline, runOfflineStatTest,
} from "./lib/dataOps.js";
import { benjaminiHochberg } from "./lib/statsEngine.js";
import { BarCountChart, CorrelationHeatmap, HistogramChart, ScatterPlot } from "./components/Charts.jsx";

const TABS = [
  { id: "import", label: "Import", icon: Upload },
  { id: "overview", label: "Inspect & Quality", icon: Database },
  { id: "steps", label: "Cleaning Steps", icon: ListChecks },
  { id: "clean", label: "Clean Pipeline", icon: Layers },
  { id: "missing", label: "Missing Data", icon: AlertTriangle },
  { id: "eda", label: "EDA & Plots", icon: BarChart3 },
  { id: "stats", label: "Statistical Tests", icon: Activity },
  { id: "ai", label: "AI Analyst", icon: Bot },
  { id: "code", label: "Python / R Code", icon: Code2 },
  { id: "report", label: "Reports & Export", icon: FileText },
];

const TEST_OPTIONS = [
  { value: "descriptive", label: "Descriptive Statistics (Mean/SD/Median/IQR)" },
  { value: "welch_t", label: "Welch's Two-Sample t-test (Default)" },
  { value: "student_t", label: "Student's t-test (Equal Variance)" },
  { value: "paired_t", label: "Paired Samples t-test" },
  { value: "mann_whitney", label: "Mann-Whitney U Test" },
  { value: "wilcoxon", label: "Wilcoxon Signed-Rank Test" },
  { value: "anova", label: "One-Way ANOVA (+ Tukey HSD)" },
  { value: "kruskal", label: "Kruskal-Wallis H Test" },
  { value: "chi_square", label: "Pearson Chi-Square (+ Yates)" },
  { value: "fisher", label: "Fisher's Exact Test (2x2)" },
  { value: "correlation", label: "Correlation (Pearson / Spearman / Kendall)" },
  { value: "normality", label: "Normality (Shapiro-Wilk) [Backend]" },
  { value: "ols", label: "Multiple Linear Regression (OLS) [Backend]" },
  { value: "logit", label: "Binary Logistic Regression [Backend]" },
  { value: "epi_2x2", label: "Epidemiological 2x2 (RR, OR, RD, NNT)" },
  { value: "diagnostic_2x2", label: "Diagnostic 2x2 (Sens, Spec, PPV, NPV, LR)" },
  { value: "roc", label: "ROC / AUC Analysis [Backend]" },
  { value: "kaplan_meier", label: "Kaplan-Meier Survival + Log-Rank [Backend]" },
  { value: "cox_ph", label: "Cox Proportional Hazards (adjusted HR) [Backend]" },
  { value: "outliers", label: "Outliers (IQR / Z-score / Modified Z) [Backend]" },
];

const missingCells = (p) => (p ? p.total_missing ?? p.total_missing_cells ?? 0 : 0);
const missingPct = (p) => (p ? p.overall_missing_pct ?? p.missing_pct ?? 0 : 0);

const VARIABLE_TYPE_LABELS = {
  continuous: "numeric (continuous)",
  discrete: "numeric (discrete)",
  binary: "binary",
  nominal: "category",
  ordinal: "ordered category",
  datetime: "date",
  identifier: "identifier",
  text: "free text",
  empty: "empty column",
  invalid_numeric: "numeric with bad values",
  numeric_with_text: "numeric (with text cells)",
};

function fmtNum(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) return "NA";
  return typeof value === "number" ? value.toFixed(digits) : String(value);
}

function NumericSummary({ rows, column }) {
  const all = rows
    .map((r) => r[column])
    .filter((v) => v !== null && v !== undefined && String(v).trim() !== "");
  const vals = all
    .map((v) => Number(String(v).replace(/,/g, "")))
    .filter((v) => Number.isFinite(v))
    .sort((a, b) => a - b);
  if (!vals.length) return null;
  const n = vals.length;
  const sum = vals.reduce((a, b) => a + b, 0);
  const mean = sum / n;
  const median = n % 2 ? vals[(n - 1) / 2] : (vals[n / 2 - 1] + vals[n / 2]) / 2;
  const quant = (p) => {
    const i = (n - 1) * p;
    const lo = Math.floor(i), hi = Math.ceil(i);
    return vals[lo] + (vals[hi] - vals[lo]) * (i - lo);
  };
  const fmt = (x) => x.toLocaleString(undefined, { maximumFractionDigits: 2 });
  const cards = [
    ["Filled cells", all.length],
    ["Numbers used", n],
    ["Total", fmt(sum)],
    ["Mean", fmt(mean)],
    ["Median", fmt(median)],
    ["Smallest", fmt(vals[0])],
    ["Largest", fmt(vals[n - 1])],
    ["Middle 50%", `${fmt(quant(0.25))} to ${fmt(quant(0.75))}`],
  ];
  return (
    <div className="mt-3 space-y-2">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs">
        {cards.map(([k, v]) => (
          <div key={k} className="bg-slate-50 border border-slate-200 rounded p-2">
            <div className="text-slate-500">{k}</div>
            <div className="font-mono font-semibold text-slate-900 break-words">{v}</div>
          </div>
        ))}
      </div>
      {all.length > n && (
        <p className="text-[11px] text-amber-700">
          {all.length - n} filled cell(s) here are text, not numbers, so they are left out of every figure above.
        </p>
      )}
      {median > 0 && mean > median * 3 && (
        <p className="text-[11px] text-amber-700">
          The mean is more than three times the median: a few very large values pull the average up. Quote the median for a typical value.
        </p>
      )}
    </div>
  );
}

function CoxResultTable({ result }) {
  const coefs = result.coefficients || [];
  const ph = result.proportional_hazards || {};
  return (
    <div className="space-y-3">
      <p className="text-xs text-slate-600">
        Cox proportional hazards ({result.ties} ties) · n = {result.n} · events = {result.events} · censored ={" "}
        {result.censored} · Harrell C = {fmtNum(result.concordance_index, 3)} · likelihood-ratio chi2 ={" "}
        {fmtNum(result.llr_statistic, 3)} on {result.llr_df} df (p = {fmtNum(result.llr_p_value, 4)})
      </p>
      <table className="w-full text-xs border-collapse">
        <thead>
          <tr className="bg-slate-100 text-slate-700">
            <th className="text-left p-2 border border-slate-200">Term</th>
            <th className="text-right p-2 border border-slate-200">HR</th>
            <th className="text-right p-2 border border-slate-200">95% CI</th>
            <th className="text-right p-2 border border-slate-200">SE (log HR)</th>
            <th className="text-right p-2 border border-slate-200">z</th>
            <th className="text-right p-2 border border-slate-200">p</th>
          </tr>
        </thead>
        <tbody>
          {coefs.map((c) => (
            <tr key={c.term}>
              <td className="p-2 border border-slate-200 font-mono">{c.term}</td>
              <td className="p-2 border border-slate-200 text-right">{fmtNum(c.hazard_ratio, 4)}</td>
              <td className="p-2 border border-slate-200 text-right">
                [{fmtNum(c.hr_ci_95_low, 4)}, {fmtNum(c.hr_ci_95_high, 4)}]
              </td>
              <td className="p-2 border border-slate-200 text-right">{fmtNum(c.se, 4)}</td>
              <td className="p-2 border border-slate-200 text-right">{fmtNum(c.z_stat, 3)}</td>
              <td className="p-2 border border-slate-200 text-right">{fmtNum(c.p_value, 4)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {ph.performed ? (
        <p className="text-xs text-slate-600">
          Proportional hazards check (scaled Schoenfeld residuals): global chi2 = {fmtNum(ph.global_chi2, 3)} on{" "}
          {ph.global_df} df, p = {fmtNum(ph.global_p_value, 4)}. {ph.caveat}
        </p>
      ) : (
        <p className="text-xs text-amber-700">Proportional hazards diagnostic not performed: {ph.reason || "not available"}.</p>
      )}
      <p className="text-xs text-slate-500">
        Adjusted hazard ratios from the Cox model; use Kaplan-Meier for unadjusted survival curves and the log-rank
        test for an unadjusted comparison between groups.
      </p>
    </div>
  );
}

function downloadBlob(content, filename, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function rowsToCsv(rows) {
  if (!rows.length) return "";
  const cols = Object.keys(rows[0]);
  const esc = (v) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [cols.join(","), ...rows.map((r) => cols.map((c) => esc(r[c])).join(","))].join("\n");
}

function buildClientPythonCode(filename, steps, analyses) {
  const lines = [
    "# Data Analysis Studio v2.3 - Offline Generated Python Script",
    "import pandas as pd, numpy as np",
    "from scipy import stats",
    `df = pd.read_csv(${JSON.stringify(filename || "dataset.csv")})`,
    "raw_df = df.copy(deep=True)",
    "",
  ];
  steps.forEach((s, i) => {
    lines.push(`# Step ${i + 1}: ${s.op}${s.column ? ` on ${s.column}` : ""}`);
    if (s.op === "drop_duplicates") lines.push("df = df.drop_duplicates().reset_index(drop=True)");
    if (s.op === "drop_column") lines.push(`df = df.drop(columns=[${JSON.stringify(s.column)}], errors='ignore')`);
    if (s.op === "trim_whitespace") lines.push(`df[${JSON.stringify(s.column)}] = df[${JSON.stringify(s.column)}].astype(str).str.strip()`);
    if (s.op === "standardize_case") lines.push(`df[${JSON.stringify(s.column)}] = df[${JSON.stringify(s.column)}].astype(str).str.strip().str.title()`);
    if (s.op === "impute" && s.params?.strategy === "median") lines.push(`df[${JSON.stringify(s.column)}] = pd.to_numeric(df[${JSON.stringify(s.column)}], errors='coerce').fillna(pd.to_numeric(df[${JSON.stringify(s.column)}], errors='coerce').median())`);
    if (s.op === "impute" && s.params?.strategy === "mean") lines.push(`df[${JSON.stringify(s.column)}] = pd.to_numeric(df[${JSON.stringify(s.column)}], errors='coerce').fillna(pd.to_numeric(df[${JSON.stringify(s.column)}], errors='coerce').mean())`);
    if (s.op === "filter_range") {
      if (s.params?.min !== undefined && s.params?.min !== "") lines.push(`df = df[pd.to_numeric(df[${JSON.stringify(s.column)}], errors='coerce') >= ${Number(s.params.min)}]`);
      if (s.params?.max !== undefined && s.params?.max !== "") lines.push(`df = df[pd.to_numeric(df[${JSON.stringify(s.column)}], errors='coerce') <= ${Number(s.params.max)}]`);
    }
  });
  lines.push("", "df.to_csv('cleaned_dataset.csv', index=False)");
  lines.push("print(df.describe(include='all'))");
  lines.push(`# Completed analyses in session: ${analyses.length}`);
  return lines.join("\n") + "\n";
}

export default function App() {
  const [backendOnline, setBackendOnline] = useState(false);
  const [extAiReady, setExtAiReady] = useState(false);
  const [activeTab, setActiveTab] = useState("import");
  const [navOpen, setNavOpen] = useState(false);
  const [projects, setProjects] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [newProjName, setNewProjName] = useState("");
  const [statusMsg, setStatusMsg] = useState({ type: "", text: "" });
  const [busy, setBusy] = useState(false);

  // Active dataset state (works seamlessly in both modes)
  const [rawRows, setRawRows] = useState([]);
  const [filename, setFilename] = useState("");
  const [pendingFile, setPendingFile] = useState(null);
  const [excelSheets, setExcelSheets] = useState([]);
  const [selectedSheet, setSelectedSheet] = useState("");
  const [steps, setSteps] = useState([]);
  const [backendOverview, setBackendOverview] = useState(null);
  const [analyses, setAnalyses] = useState([]);

  // Cleaning form
  const [cleanOp, setCleanOp] = useState("drop_duplicates");
  const [cleanCol, setCleanCol] = useState("");
  const [cleanParamA, setCleanParamA] = useState("median");
  const [cleanParamB, setCleanParamB] = useState("");

  // EDA form
  const [edaCol, setEdaCol] = useState("");
  const [scatterX, setScatterX] = useState("");
  const [scatterY, setScatterY] = useState("");
  const [scatterG, setScatterG] = useState("");

  // Stats form
  const [testType, setTestType] = useState("welch_t");
  const [statParams, setStatParams] = useState({
    column: "", outcome: "", group: "", before: "", after: "",
    row: "", col: "", x: "", y: "", method: "pearson",
    predictors: [], time: "", event: "", score: "", target: "",
    a: 20, b: 80, c: 10, d: 90, tp: 45, fp: 5, fn: 8, tn: 62,
    continuity: true, yates: true,
  });
  const [latestResult, setLatestResult] = useState(null);
  const [fdrResult, setFdrResult] = useState(null);

  // AI form
  const [aiQuestion, setAiQuestion] = useState("");
  const [useExtAi, setUseExtAi] = useState(false);
  const [userConsent, setUserConsent] = useState(false);
  const [aiHistory, setAiHistory] = useState([]);

  // Codegen
  const [codeLang, setCodeLang] = useState("python");
  const [codeText, setCodeText] = useState("");

  // MICE preview
  const [miceResult, setMiceResult] = useState(null);

  // Label standardisation proposals
  const [labelReport, setLabelReport] = useState(null);
  const [labelAccepted, setLabelAccepted] = useState([]);
  const [cleanTool, setCleanTool] = useState("standard");
  const [mapCol, setMapCol] = useState("");
  const [mapValues, setMapValues] = useState(null);
  const [mapPairs, setMapPairs] = useState("");
  const [mapIgnoreCase, setMapIgnoreCase] = useState(false);
  const [dateCol, setDateCol] = useState("");
  const [dateReport, setDateReport] = useState(null);
  const [dateDash, setDateDash] = useState("flag");
  const [dateSlash, setDateSlash] = useState("flag");
  const [dateNewCol, setDateNewCol] = useState("");
  const [rangeSuggestions, setRangeSuggestions] = useState([]);
  const [rangeRules, setRangeRules] = useState([]);
  const [rangePreview, setRangePreview] = useState(null);
  const [checklist, setChecklist] = useState(null);
  const [numbersPreview, setNumbersPreview] = useState(null);
  const [crossOutput, setCrossOutput] = useState("");
  const [crossQty, setCrossQty] = useState("");
  const [crossPrice, setCrossPrice] = useState("");
  const [crossDiscount, setCrossDiscount] = useState("");
  const [crossTolerance, setCrossTolerance] = useState("0.01");
  const [crossAction, setCrossAction] = useState("flag");
  const [crossPreview, setCrossPreview] = useState(null);
  const [recipeSteps, setRecipeSteps] = useState(null);
  const [recipePreview, setRecipePreview] = useState(null);
  const [recipeName, setRecipeName] = useState("");

  const notify = (text, type = "info") => {
    setStatusMsg({ type, text });
    if (type !== "error") setTimeout(() => setStatusMsg((m) => (m.text === text ? { type: "", text: "" } : m)), 4500);
  };

  useEffect(() => {
    (async () => {
      try {
        const h = await api.health();
        setBackendOnline(true);
        setExtAiReady(!!h.external_ai_configured);
        const list = await api.listProjects();
        setProjects(list.projects || []);
      } catch {
        setBackendOnline(false);
        const local = await idbListProjects();
        setProjects(local);
      }
    })();
  }, []);

  const offlinePipeline = useMemo(() => replayPipelineOffline(rawRows, steps), [rawRows, steps]);
  const workingRows = offlinePipeline.rows;
  const cols = useMemo(() => getColumns(workingRows), [workingRows]);
  const localProfile = useMemo(() => (workingRows.length ? profileRows(workingRows) : null), [workingRows]);
  const localQuality = useMemo(() => (workingRows.length ? assessQualityOffline(workingRows) : null), [workingRows]);

  const profile = backendOnline && backendOverview ? backendOverview.profile : localProfile;
  // One screen, one audit. With the backend up the findings come from the server
  // or not at all: never fall back to the browser-side audit while the server
  // answer is still on its way, because that shows a second set of findings with
  // its own count and its own rules under the same heading.
  const quality = backendOnline ? (backendOverview ? backendOverview.quality : null) : localQuality;
  const numericCols = useMemo(() => {
    const info = profile?.columns || [];
    const declared = info
      .filter((c) => ["continuous", "discrete", "binary", "numeric_with_text"].includes(c.variable_type || c.type))
      .map((c) => c.name);
    // A column stored as text that is mostly numbers (an amount with a few
    // "undisclosed" cells, say) is still a number column for charts and tests.
    const numericLike = info
      .filter((c) => !declared.includes(c.name) && !["datetime", "identifier"].includes(c.variable_type))
      .filter((c) => {
        const vals = workingRows
          .map((r) => r[c.name])
          .filter((v) => v !== null && v !== undefined && String(v).trim() !== "");
        if (vals.length < 3) return false;
        const ok = vals.filter((v) => Number.isFinite(Number(String(v).replace(/,/g, "")))).length;
        return ok / vals.length >= 0.5;
      })
      .map((c) => c.name);
    return [...new Set([...declared, ...numericLike])];
  }, [profile, workingRows]);

  const labelCols = useMemo(
    () => (profile?.columns || []).filter((c) => !["continuous", "discrete", "datetime", "empty"].includes(c.variable_type)).map((c) => c.name),
    [profile]
  );
  const dateOutcome = useMemo(() => {
    if (!dateReport) return null;
    const total = dateReport.n_non_null || 0;
    const unparsed = (dateReport.unparsed || []).reduce((sum, u) => sum + u.count, 0);
    const ambDash = dateReport.ambiguous?.num_dash || 0;
    const ambSlash = dateReport.ambiguous?.num_slash || 0;
    const stillFlagged = (dateDash === "flag" ? ambDash : 0) + (dateSlash === "flag" ? ambSlash : 0);
    return { total, parsed: total - unparsed - stillFlagged, stillFlagged, unparsed, ambDash, ambSlash };
  }, [dateReport, dateDash, dateSlash]);

  const defaultEdaCol = useMemo(() => {
    const info = profile?.columns || [];
    const categorical = info.find(
      (c) => ["nominal", "ordinal", "binary"].includes(c.variable_type) && c.unique > 1 && c.unique <= 60
    );
    return categorical?.name || numericCols[0] || (info[0]?.name ?? "");
  }, [profile, numericCols]);


  useEffect(() => {
    if (activeTab === "steps" && backendOnline && activeId) loadChecklist();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab, activeId, backendOnline, steps.length]);

  useEffect(() => {
    if (cols.length && !cleanCol) setCleanCol(cols[0]);
    if (numericCols.length >= 2 && !scatterX) {
      setScatterX(numericCols[0]);
      setScatterY(numericCols[1]);
    }
  }, [cols, numericCols]);

  async function refreshBackendOverview(pid) {
    const ov = await api.getOverview(pid);
    setBackendOverview(ov);
    setFilename(ov.project?.raw_filename || "");
    const an = await api.listAnalyses(pid);
    setAnalyses(an.analyses || []);
    setSteps((ov.cleaning_log || []).map((l) => ({ op: l.op, column: l.column, params: l.params })));
  }

  async function handleCreateProject(e) {
    e.preventDefault();
    const name = newProjName.trim() || `Study_${projects.length + 1}`;
    try {
      if (backendOnline) {
        const p = await api.createProject(name);
        const list = await api.listProjects();
        setProjects(list.projects || []);
        setActiveId(p.id);
        setBackendOverview(null);
      } else {
        const p = { id: crypto.randomUUID(), name, rawRows: [], filename: "", steps: [], analyses: [] };
        await idbSaveProject(p);
        setProjects(await idbListProjects());
        setActiveId(p.id);
      }
      setRawRows([]); setSteps([]); setAnalyses([]); setLatestResult(null); setNewProjName("");
      notify(`Created project "${name}".`, "success");
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleSelectProject(p) {
    setActiveId(p.id);
    if (backendOnline) setBackendOverview(null); // show the loading line, not the previous project's audit
    setLatestResult(null);
    setMiceResult(null);
    setAiHistory([]);
    if (backendOnline) {
      try {
        await refreshBackendOverview(p.id);
        // Reload the working rows so charts survive a page reload
        try {
          const rowPayload = await api.getRows(p.id);
          setRawRows(rowPayload.rows || []);
        } catch {
          setRawRows([]);
        }
      } catch {
        setBackendOverview(null);
        setFilename("");
        setSteps([]);
        setAnalyses([]);
      }
    } else {
      setRawRows(p.rawRows || []);
      setFilename(p.filename || "");
      setSteps(p.steps || []);
      setAnalyses(p.analyses || []);
    }
  }

  async function handleDeleteProject(id) {
    if (backendOnline) {
      await api.deleteProject(id);
      setProjects((await api.listProjects()).projects || []);
    } else {
      await idbDeleteProject(id);
      setProjects(await idbListProjects());
    }
    if (activeId === id) {
      setActiveId(null); setRawRows([]); setBackendOverview(null); setAnalyses([]);
    }
    notify("Project deleted.", "info");
  }

  async function handleFileSelect(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setPendingFile(file);
    setExcelSheets([]);
    setSelectedSheet("");
    try {
      const ext = file.name.split(".").pop().toLowerCase();
      if (ext === "xlsx" || ext === "xls") {
        if (backendOnline) {
          const res = await api.listExcelSheets(file);
          setExcelSheets(res.sheets || []);
          setSelectedSheet(res.sheets?.[0] || "");
        } else {
          const meta = await parseWorkbookMeta(file);
          setExcelSheets(meta.sheets);
          setSelectedSheet(meta.sheets[0] || "");
        }
        notify("Excel workbook detected — choose a sheet then click Import Dataset.", "info");
      } else {
        await performImport(file, null);
      }
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function performImport(fileToLoad = pendingFile, sheet = selectedSheet || null) {
    if (!fileToLoad) return;
    setBusy(true);
    try {
      let pid = activeId;
      if (!pid) {
        const autoName = fileToLoad.name.replace(/\.[^.]+$/, "");
        if (backendOnline) {
          const p = await api.createProject(autoName);
          pid = p.id;
          setProjects((await api.listProjects()).projects || []);
        } else {
          pid = crypto.randomUUID();
          await idbSaveProject({ id: pid, name: autoName, rawRows: [], filename: "", steps: [], analyses: [] });
          setProjects(await idbListProjects());
        }
        setActiveId(pid);
      }

      // Always parse client-side rows so SVG EDA plots work instantaneously
      const meta = await parseWorkbookMeta(fileToLoad);
      const parsedRows = extractSheetRows(meta.workbook, sheet || meta.sheets[0]);
      setRawRows(parsedRows);
      setFilename(fileToLoad.name);
      setSteps([]);

      if (backendOnline) {
        await api.importDataset(pid, fileToLoad, sheet);
        await refreshBackendOverview(pid);
      } else {
        const proj = { id: pid, name: projects.find((x) => x.id === pid)?.name || fileToLoad.name, rawRows: parsedRows, filename: fileToLoad.name, steps: [], analyses: [] };
        await idbSaveProject(proj);
        setProjects(await idbListProjects());
      }
      setPendingFile(null);
      setExcelSheets([]);
      setActiveTab("overview");
      notify(`Imported ${parsedRows.length} rows from ${fileToLoad.name}${sheet ? ` [${sheet}]` : ""}.`, "success");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function persistOffline(nextSteps = steps, nextAnalyses = analyses) {
    if (backendOnline || !activeId) return;
    const p = projects.find((x) => x.id === activeId);
    if (!p) return;
    const updated = { ...p, rawRows, filename, steps: nextSteps, analyses: nextAnalyses };
    await idbSaveProject(updated);
    setProjects(await idbListProjects());
  }

  async function handleAddCleaningStep() {
    if (!activeId) return notify("Import a dataset first.", "error");
    const step = { op: cleanOp, column: cleanOp === "drop_duplicates" || cleanOp === "listwise_delete" ? null : cleanCol, params: {} };
    if (cleanOp === "standardize_case") step.params.case = cleanParamA || "title";
    if (cleanOp === "impute") {
      step.params.strategy = cleanParamA || "median";
      if (step.params.strategy === "constant") step.params.value = cleanParamB;
    }
    if (cleanOp === "filter_range") {
      if (cleanParamA !== "") step.params.min = Number(cleanParamA);
      if (cleanParamB !== "") step.params.max = Number(cleanParamB);
    }
    if (cleanOp === "transform") {
      step.params.method = cleanParamA || "log1p";
      if (cleanParamB) step.params.new_column = cleanParamB;
    }
    setBusy(true);
    try {
      const next = [...steps, step];
      setSteps(next);
      if (backendOnline) {
        await api.addCleaningStep(activeId, step);
        await refreshBackendOverview(activeId);
      } else {
        await persistOffline(next, analyses);
      }
      notify(`Applied cleaning step: ${cleanOp}`, "success");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleFindLabelGroups() {
    if (!backendOnline || !activeId) return notify("Label suggestions need the connected backend and a project.", "error");
    setBusy(true);
    try {
      const res = await api.getLabelSuggestions(activeId, cleanCol);
      const all = res.columns || [];
      const first = all.find((c) => c.column === cleanCol) || all[0] || null;
      setLabelReport(first);
      setLabelAccepted(first ? first.groups.map((_, i) => i) : []);
      notify(
        first
          ? `${first.groups.length} group(s) of duplicate labels proposed for "${first.column}". Nothing is merged until you apply.`
          : "No duplicate labels found in this column.",
        "info"
      );
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleApplyLabelMerges() {
    if (!labelReport) return;
    const mapping = {};
    labelReport.groups.forEach((g, i) => {
      if (!labelAccepted.includes(i)) return;
      g.members.forEach((m) => {
        if (m.label !== g.canonical) mapping[m.label] = g.canonical;
      });
    });
    if (!Object.keys(mapping).length) return notify("No merges selected.", "error");
    const step = { op: "standardize_labels", column: labelReport.column, params: { mapping } };
    setBusy(true);
    try {
      setSteps((prev) => [...prev, step]);
      await api.addCleaningStep(activeId, step);
      await refreshBackendOverview(activeId);
      setLabelReport(null);
      setLabelAccepted([]);
      notify(`Merged ${Object.keys(mapping).length} label(s). The quality score and charts update below.`, "success");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  function parseMappingPairs(text) {
    const pairs = [];
    String(text || "")
      .split("\n")
      .forEach((line) => {
        const cut = line.indexOf("=");
        if (cut < 0) return;
        const left = line.slice(0, cut).trim();
        const right = line.slice(cut + 1).trim();
        if (left) pairs.push([left, right]);
      });
    return pairs;
  }

  const mapPreview = useMemo(() => {
    if (!mapValues) return null;
    const buckets = new Map();
    mapValues.values.forEach((v) => {
      const key = mapIgnoreCase ? v.value.trim().toLowerCase() : v.value;
      buckets.set(key, (buckets.get(key) || 0) + v.count);
    });
    const pairs = parseMappingPairs(mapPairs);
    const rows = [];
    const unmatched = [];
    const seen = new Set();
    let changed = 0;
    pairs.forEach(([left, right]) => {
      const key = mapIgnoreCase ? left.trim().toLowerCase() : left;
      if (seen.has(key)) return;
      seen.add(key);
      const count = buckets.get(key) || 0;
      if (!count) unmatched.push(left);
      if (right !== left) changed += count;
      rows.push({ left, right, rows: count });
    });
    return { rows, unmatched, changed, pairs: pairs.length };
  }, [mapValues, mapPairs, mapIgnoreCase]);

  async function handleLoadColumnValues() {
    if (!backendOnline || !activeId) return notify("The value list needs the connected backend and a project.", "error");
    if (!mapCol) return notify("Choose a column first.", "error");
    setBusy(true);
    try {
      const res = await api.getColumnValues(activeId, mapCol);
      setMapValues(res);
      notify(
        `${res.n_distinct} distinct value(s) in "${res.column}"${res.missing ? `, ${res.missing} empty` : ""}. Nothing has changed yet.`,
        "info"
      );
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleApplyMapping() {
    if (!backendOnline || !activeId) return notify("Applying a mapping needs the connected backend.", "error");
    if (!mapPreview || !mapPreview.pairs) return notify("Write at least one pair, like CC = Credit Card.", "error");
    const mapping = {};
    mapPreview.rows.forEach((r) => {
      mapping[r.left] = r.right;
    });
    const step = { op: "label_mapping", column: mapCol, params: { mapping, ignore_case: mapIgnoreCase } };
    setBusy(true);
    try {
      const res = await api.addCleaningStep(activeId, step);
      await refreshBackendOverview(activeId);
      const applied = res.cleaning_log?.[res.cleaning_log.length - 1]?.affected ?? 0;
      notify(`Applied custom label mapping: ${applied} row(s) changed, ${Object.keys(mapping).length} pair(s).`, "success");
      setMapValues(null);
      setMapPairs("");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleAnalyseDates() {
    if (!backendOnline || !activeId) return notify("The date preview needs the connected backend and a project.", "error");
    if (!dateCol) return notify("Choose a column first.", "error");
    setBusy(true);
    try {
      const res = await api.getDatePreview(activeId, dateCol);
      setDateReport(res);
      setDateNewCol(res.defaults?.new_column || `${dateCol}_parsed`);
      setDateDash(res.suggested_resolutions?.num_dash || "flag");
      setDateSlash(res.suggested_resolutions?.num_slash || "flag");
      notify(`${res.formats.length} format(s) found in "${res.column}". ${res.ambiguous.total} ambiguous value(s). Nothing written yet.`, "info");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleApplyDates() {
    if (!backendOnline || !activeId) return notify("Parsing dates needs the connected backend.", "error");
    if (!dateReport) return notify("Analyse the column first so you can see what will be written.", "error");
    const newCol = (dateNewCol || `${dateCol}_parsed`).trim();
    const step = {
      op: "parse_dates",
      column: dateCol,
      params: {
        resolutions: { num_dash: dateDash, num_slash: dateSlash },
        new_column: newCol,
        flag_column: newCol === `${dateCol}_parsed` ? `${dateCol}_flag` : `${newCol}_flag`,
      },
    };
    setBusy(true);
    try {
      const res = await api.addCleaningStep(activeId, step);
      await refreshBackendOverview(activeId);
      const applied = res.cleaning_log?.[res.cleaning_log.length - 1]?.affected ?? 0;
      notify(`Parsed ${applied} row(s) into "${newCol}". Ambiguous rows follow your choice.`, "success");
      setDateReport(null);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleLoadRangeSuggestions() {
    if (!backendOnline || !activeId) return notify("Range suggestions need the connected backend and a project.", "error");
    setBusy(true);
    try {
      const res = await api.getRangeSuggestions(activeId);
      setRangeSuggestions(res.suggestions || []);
      if (!(res.suggestions || []).length) notify("No numeric column with an obvious range was found. Add a rule by hand.", "info");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  function addRangeRule(suggestion) {
    setRangeRules((prev) => [
      ...prev.filter((r) => r.column !== suggestion.column),
      { column: suggestion.column, min: suggestion.min ?? "", max: suggestion.max ?? "", action: "flag" },
    ]);
    setRangePreview(null);
  }

  function updateRangeRule(index, patch) {
    setRangeRules((prev) => prev.map((r, i) => (i === index ? { ...r, ...patch } : r)));
    setRangePreview(null);
  }

  function removeRangeRule(index) {
    setRangeRules((prev) => prev.filter((_, i) => i !== index));
    setRangePreview(null);
  }

  async function handlePreviewRanges() {
    if (!backendOnline || !activeId) return notify("The range preview needs the connected backend.", "error");
    if (!rangeRules.length) return notify("Add at least one rule first.", "error");
    const rules = rangeRules.map((r) => ({
      column: r.column,
      min: r.min === "" || r.min === null ? null : Number(r.min),
      max: r.max === "" || r.max === null ? null : Number(r.max),
      action: r.action,
    }));
    setBusy(true);
    try {
      const res = await api.previewRangeRules(activeId, rules);
      setRangePreview(res);
      notify(`${res.cells_out_of_range} cell(s) outside the range, ${res.rows_deleted} row(s) would be deleted. Nothing applied yet.`, "info");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleApplyRanges() {
    if (!backendOnline || !activeId) return notify("Range rules need the connected backend.", "error");
    if (!rangePreview) return notify("Preview the counts first so you can see what will change.", "error");
    const rules = rangeRules.map((r) => ({
      column: r.column,
      min: r.min === "" || r.min === null ? null : Number(r.min),
      max: r.max === "" || r.max === null ? null : Number(r.max),
      action: r.action,
    }));
    const step = { op: "range_rules", column: null, params: { rules } };
    setBusy(true);
    try {
      const res = await api.addCleaningStep(activeId, step);
      await refreshBackendOverview(activeId);
      const applied = res.cleaning_log?.[res.cleaning_log.length - 1]?.affected ?? 0;
      notify(`Applied ${rules.length} range rule(s): ${applied} row(s) affected.`, "success");
      setRangePreview(null);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function loadChecklist() {
    if (!backendOnline || !activeId) return;
    setBusy(true);
    try {
      const res = await api.getCleaningChecklist(activeId);
      setChecklist(res);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  function goToStep(control, column, range, crossSpecHint) {
    if (!control || !control.tab) return;
    if (control.tab === "clean") {
      const tool = control.tool || "standard";
      setCleanTool(tool);
      if (tool === "cross" && crossSpecHint) {
        setCrossOutput(crossSpecHint.output || "");
        setCrossQty(crossSpecHint.quantity || "");
        setCrossPrice(crossSpecHint.price || "");
        setCrossDiscount(crossSpecHint.discount || "");
        setCrossTolerance(String(crossSpecHint.tolerance ?? 0.01));
        setCrossAction("flag");
        setCrossPreview(null);
      }
      if (column) {
        if (tool === "labels") {
          setMapCol(column);
          setMapValues(null);
        } else if (tool === "dates") {
          setDateCol(column);
          setDateReport(null);
        } else if (tool === "numbers") {
          setNumbersPreview(null);
          handleLoadNumbers();
        } else if (tool === "ranges" && range && range.column === column) {
          setRangeRules((prev) => [
            ...prev.filter((r) => r.column !== column),
            { column, min: range.min ?? "", max: range.max ?? "", action: "flag" },
          ]);
          setRangePreview(null);
        } else {
          setCleanCol(column);
        }
      }
    }
    if (control.tab === "stats") {
      if (control.test) setTestType(control.test);
      if (column) setStatParams((prev) => ({ ...prev, column, outcome: column }));
    }
    setActiveTab(control.tab);
    setNavOpen(false);
  }

  async function handleLoadNumbers() {
    if (!backendOnline || !activeId) return notify("This needs the connected backend and a project.", "error");
    setBusy(true);
    try {
      const res = await api.getNumbersPreview(activeId);
      setNumbersPreview(res.columns || []);
      if (!(res.columns || []).length) notify("Every number column is already stored as a number.", "info");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleConvertNumbers(item) {
    const step = { op: "cast_type", column: item.column, params: { target_type: "numeric", strip_currency: true } };
    setBusy(true);
    try {
      const res = await api.addCleaningStep(activeId, step);
      await refreshBackendOverview(activeId);
      const applied = res.cleaning_log?.[res.cleaning_log.length - 1]?.affected ?? 0;
      notify(`Converted "${item.column}": ${applied} cell(s) are now real numbers.`, "success");
      const again = await api.getNumbersPreview(activeId);
      setNumbersPreview(again.columns || []);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  function crossSpec() {
    return {
      output: crossOutput,
      quantity: crossQty,
      price: crossPrice,
      discount: crossDiscount || null,
      tolerance: Number(crossTolerance) || 0.01,
      action: crossAction,
    };
  }

  async function handlePreviewCross() {
    if (!backendOnline || !activeId) return notify("This needs the connected backend and a project.", "error");
    if (!crossOutput || !crossQty || !crossPrice) return notify("Choose the dependent column, the quantity column and the price column.", "error");
    setBusy(true);
    try {
      const res = await api.previewCrossCheck(activeId, crossSpec());
      setCrossPreview(res);
      notify(`${res.mismatch_rows} of ${res.checked_rows} checked rows disagree with the rule. Nothing written yet.`, "info");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleApplyCross() {
    if (!backendOnline || !activeId) return notify("This needs the connected backend.", "error");
    if (!crossPreview) return notify("Preview the mismatches first so you can see what will change.", "error");
    const step = { op: "cross_check", column: null, params: crossSpec() };
    setBusy(true);
    try {
      const res = await api.addCleaningStep(activeId, step);
      await refreshBackendOverview(activeId);
      const applied = res.cleaning_log?.[res.cleaning_log.length - 1]?.affected ?? 0;
      notify(
        crossAction === "recompute"
          ? `Recomputed ${applied} row(s) of ${crossOutput}.`
          : `Flagged ${applied} row(s) in ${crossOutput}_check_flag.`,
        "success"
      );
      setCrossPreview(null);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleRecipeFile(e) {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    setBusy(true);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const steps = Array.isArray(parsed) ? parsed : parsed.steps;
      if (!Array.isArray(steps) || !steps.length) throw new Error("That file has no cleaning steps in it.");
      setRecipeSteps(steps);
      setRecipeName(file.name);
      const preview = await api.previewRecipe(activeId, steps);
      setRecipePreview(preview);
      notify(`${preview.will_apply.length} step(s) can run on this file, ${preview.will_skip.length} will be skipped. Nothing applied yet.`, "info");
    } catch (err) {
      setRecipeSteps(null);
      setRecipePreview(null);
      notify(err.message, "error");
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  }

  async function handleApplyRecipe() {
    if (!recipePreview || !recipeSteps) return;
    setBusy(true);
    try {
      const res = await api.applyRecipe(activeId, recipeSteps);
      await refreshBackendOverview(activeId);
      notify(`Applied ${res.applied} step(s) from the recipe${res.skipped.length ? `, skipped ${res.skipped.length}` : ""}.`, "success");
      setRecipePreview(null);
      setRecipeSteps(null);
      setRecipeName("");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleUndoStep() {
    if (!steps.length) return;
    setBusy(true);
    try {
      const next = steps.slice(0, -1);
      setSteps(next);
      if (backendOnline) {
        await api.undoCleaningStep(activeId);
        await refreshBackendOverview(activeId);
      } else {
        await persistOffline(next, analyses);
      }
      notify("Reverted last cleaning step.", "info");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleResetPipeline() {
    setBusy(true);
    try {
      setSteps([]);
      if (backendOnline) {
        await api.resetCleaning(activeId);
        await refreshBackendOverview(activeId);
      } else {
        await persistOffline([], analyses);
      }
      notify("Reset working dataset to original immutable raw upload.", "info");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleRunMice() {
    if (!backendOnline) return notify("MICE IterativeImputer requires the FastAPI/scikit-learn backend.", "error");
    setBusy(true);
    try {
      const res = await api.runMice(activeId);
      setMiceResult(res);
      notify(`MICE completed: ${res.cells_imputed} missing cell(s) imputed (preview).`, "success");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleRunTest() {
    if (!activeId) return notify("Import a dataset first.", "error");
    const p = {};
    if (["descriptive", "normality"].includes(testType)) p.column = statParams.column || cols[0];
    if (["welch_t", "student_t", "mann_whitney", "anova", "kruskal"].includes(testType)) {
      p.outcome = statParams.outcome || numericCols[0];
      p.group = statParams.group || cols[0];
      if (testType === "mann_whitney") p.continuity = !!statParams.continuity;
    }
    if (["paired_t", "wilcoxon"].includes(testType)) {
      p.before = statParams.before || numericCols[0];
      p.after = statParams.after || numericCols[1] || numericCols[0];
      if (testType === "wilcoxon") p.continuity = !!statParams.continuity;
    }
    if (testType === "outliers") {
      p.column = statParams.column || numericCols[0];
      p.method = statParams.method || "iqr";
    }
    if (testType === "chi_square") {
      p.row = statParams.row || cols[0];
      p.col = statParams.col || cols[1] || cols[0];
      p.yates = !!statParams.yates;
    }
    if (testType === "correlation") {
      p.x = statParams.x || numericCols[0];
      p.y = statParams.y || numericCols[1] || numericCols[0];
      p.method = statParams.method || "pearson";
    }
    if (["ols", "logit"].includes(testType)) {
      p.outcome = statParams.outcome || numericCols[0];
      p.predictors = statParams.predictors.length ? statParams.predictors : numericCols.slice(0, 2);
    }
    if (["fisher", "epi_2x2"].includes(testType)) {
      Object.assign(p, { a: +statParams.a, b: +statParams.b, c: +statParams.c, d: +statParams.d });
    }
    if (testType === "diagnostic_2x2") {
      Object.assign(p, { tp: +statParams.tp, fp: +statParams.fp, fn: +statParams.fn, tn: +statParams.tn });
    }
    if (testType === "roc") {
      p.score = statParams.score || numericCols[0];
      p.target = statParams.target || cols[0];
    }
    if (testType === "kaplan_meier") {
      p.time = statParams.time || numericCols[0];
      p.event = statParams.event || numericCols[1] || cols[0];
      p.group = statParams.group || null;
    }
    if (testType === "cox_ph") {
      p.time = statParams.time || numericCols[0];
      p.event = statParams.event || numericCols[1] || cols[0];
      p.predictors = statParams.predictors?.length ? statParams.predictors : numericCols.filter((c) => c !== p.time && c !== p.event).slice(0, 2);
      p.ties = statParams.ties || "breslow";
    }

    setBusy(true);
    try {
      let res;
      if (backendOnline) {
        res = await api.runStats(activeId, testType, p);
        const an = await api.listAnalyses(activeId);
        setAnalyses(an.analyses || []);
      } else {
        res = runOfflineStatTest(workingRows, testType, p);
        const next = [...analyses, { test_type: testType, params: p, result: res }];
        setAnalyses(next);
        await persistOffline(steps, next);
      }
      setLatestResult(res);
      notify(`Executed ${res.test_name || testType}.`, "success");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleFdrAdjust() {
    const pList = analyses.map((a) => a.result?.p_value ?? a.result?.f_p_value ?? a.result?.llr_p_value).filter((v) => typeof v === "number");
    if (!pList.length) return notify("No p-values recorded yet.", "error");
    if (backendOnline) {
      setFdrResult(await api.adjustPvalues(pList, "fdr_bh"));
    } else {
      const adj = benjaminiHochberg(pList);
      setFdrResult({ method: "fdr_bh", raw_pvalues: pList, adjusted_pvalues: adj.map((x) => +x.toFixed(8)), reject_alpha05: adj.map((x) => x < 0.05) });
    }
  }

  async function handleAskAI(e) {
    e.preventDefault();
    if (!aiQuestion.trim() || !activeId) return;
    if (useExtAi && !userConsent) {
      return notify("Explicit consent is required before sending aggregated summaries to an external LLM.", "error");
    }
    setBusy(true);
    try {
      const res = backendOnline
        ? await api.askAI(activeId, aiQuestion, useExtAi, userConsent)
        : offlineAIInterpret(aiQuestion, profile, quality, analyses);
      setAiHistory((h) => [...h, { q: aiQuestion, ...res }]);
      setAiQuestion("");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleLoadCode(lang = codeLang) {
    setCodeLang(lang);
    if (!activeId) return;
    try {
      if (backendOnline) {
        setCodeText(await api.getCodegen(activeId, lang));
      } else {
        setCodeText(lang === "python" ? buildClientPythonCode(filename, steps, analyses) : "# Full R codegen requires connecting the FastAPI backend.");
      }
    } catch (err) {
      notify(err.message, "error");
    }
  }

  const gradeBadge = (g) => {
    const cls = g === "Excellent" ? "bg-emerald-100 text-emerald-800" : g === "Good" ? "bg-blue-100 text-blue-800" : g === "Fair" ? "bg-amber-100 text-amber-800" : "bg-red-100 text-red-800";
    return <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold ${cls}`}>{g}</span>;
  };

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Sidebar: off-canvas below md, fixed column from md up */}
      {navOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/50 md:hidden"
          onClick={() => setNavOpen(false)}
          aria-hidden="true"
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 shrink-0 bg-brand-900 text-slate-100 flex flex-col transform transition-transform duration-200 md:static md:z-auto md:translate-x-0 ${
          navOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="p-4 border-b border-white/10">
          <div className="flex items-center gap-2">
            <Sparkles className="w-5 h-5 text-blue-400" />
            <span className="font-bold tracking-tight text-base">Data Analysis Studio</span>
            <button
              type="button"
              onClick={() => setNavOpen(false)}
              className="md:hidden ml-auto p-1.5 rounded text-slate-300 hover:bg-white/10"
              aria-label="Close menu"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <p className="text-[11px] text-slate-300 mt-0.5">v2.3 · Validated Biostats Suite</p>
          <div className="mt-3 inline-flex items-center gap-1.5 text-[11px] px-2 py-0.5 rounded-full bg-white/10">
            {backendOnline ? <Wifi className="w-3 h-3 text-emerald-400" /> : <WifiOff className="w-3 h-3 text-amber-300" />}
            {backendOnline ? "SciPy / FastAPI Connected" : "Offline Browser Mode"}
          </div>
        </div>

        {/* Navigation */}
        <nav className="p-2 space-y-0.5 border-b border-white/10">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => {
                setActiveTab(id);
                setNavOpen(false);
                if (id === "code" && activeId) handleLoadCode(codeLang);
              }}
              className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition ${
                activeTab === id ? "bg-blue-600 text-white font-medium" : "text-slate-300 hover:bg-white/10 hover:text-white"
              }`}
            >
              <Icon className="w-4 h-4" />
              {label}
            </button>
          ))}
        </nav>

        {/* Project Manager */}
        <div className="p-3 flex-1 overflow-y-auto">
          <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold mb-2">Projects</div>
          <form onSubmit={handleCreateProject} className="flex gap-1.5 mb-2">
            <input
              value={newProjName}
              onChange={(e) => setNewProjName(e.target.value)}
              placeholder="New project..."
              className="flex-1 min-w-0 bg-white/10 border border-white/15 rounded px-2 py-1 text-xs placeholder:text-slate-400 focus:outline-none focus:ring-1 focus:ring-blue-400"
            />
            <button type="submit" className="p-1.5 bg-blue-600 hover:bg-blue-500 rounded" title="Create project">
              <FolderPlus className="w-3.5 h-3.5" />
            </button>
          </form>
          <div className="space-y-1">
            {projects.map((p) => (
              <div
                key={p.id}
                className={`group flex items-center justify-between px-2.5 py-1.5 rounded text-xs cursor-pointer ${
                  activeId === p.id ? "bg-white/15 text-white font-medium" : "text-slate-300 hover:bg-white/5"
                }`}
                onClick={() => { setNavOpen(false); handleSelectProject(p); }}
              >
                <span className="truncate">{p.name}</span>
                <button
                  onClick={(e) => { e.stopPropagation(); handleDeleteProject(p.id); }}
                  className="opacity-0 group-hover:opacity-100 text-slate-400 hover:text-red-400"
                  title="Delete project"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
            {!projects.length && <p className="text-xs text-slate-400 italic">No projects yet. Upload a file to begin.</p>}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 overflow-y-auto">
        <header className="bg-white border-b border-slate-200 px-4 md:px-6 py-3 flex flex-wrap items-center gap-x-3 gap-y-1 sticky top-0 z-10">
          <button
            type="button"
            onClick={() => setNavOpen(true)}
            className="md:hidden -ml-1 p-2 -my-1 rounded-lg text-slate-700 hover:bg-slate-100"
            aria-label="Open menu"
          >
            <Menu className="w-5 h-5" />
          </button>
          <div className="min-w-0 flex-1 overflow-hidden">
            <h1 className="font-semibold text-slate-900 truncate">
              {TABS.find((t) => t.id === activeTab)?.label}
            </h1>
            {filename && (
              <p className="text-xs text-slate-500 truncate">
                <span className="hidden sm:inline">Active dataset: </span>
                <span className="font-mono">{filename}</span>
                {profile ? ` · ${profile.n_rows.toLocaleString()} rows × ${profile.n_cols} cols` : ""}
              </p>
            )}
          </div>
          {quality && (
            <div className="flex shrink-0 items-center gap-1.5 text-xs">
              <span className="text-slate-500 hidden sm:inline">Data Quality:</span>
              <span className="font-bold text-slate-900 whitespace-nowrap">{quality.score}/100</span>
              {gradeBadge(quality.grade)}
            </div>
          )}
        </header>

        {statusMsg.text && (
          <div className={`mx-4 md:mx-6 mt-4 px-4 py-2.5 rounded-lg text-sm flex items-center gap-2 ${
            statusMsg.type === "error" ? "bg-red-50 text-red-700 border border-red-200" :
            statusMsg.type === "success" ? "bg-emerald-50 text-emerald-700 border border-emerald-200" :
            "bg-blue-50 text-blue-700 border border-blue-200"
          }`}>
            {statusMsg.type === "error" ? <AlertTriangle className="w-4 h-4 shrink-0" /> : <CheckCircle2 className="w-4 h-4 shrink-0" />}
            <span>{statusMsg.text}</span>
          </div>
        )}

        <div className="p-4 md:p-6 max-w-6xl space-y-6">
          {/* STAGE 1: IMPORT */}
          {activeTab === "import" && (
            <section className="bg-white rounded-xl border border-slate-200 p-8 text-center shadow-sm">
              <FileSpreadsheet className="w-12 h-12 mx-auto text-blue-600 mb-3" />
              <h2 className="text-xl font-bold text-slate-900">Import Dataset</h2>
              <p className="text-sm text-slate-500 mt-1 max-w-lg mx-auto">
                Supports CSV, TSV, and multi-sheet Excel workbooks (.xlsx, .xls). Original raw data stays immutable; all cleaning runs on a reproducible working copy.
              </p>
              <label className="mt-6 inline-flex items-center gap-2 px-5 py-2.5 bg-blue-600 hover:bg-blue-700 text-white rounded-lg text-sm font-medium cursor-pointer shadow-sm">
                <Upload className="w-4 h-4" />
                Choose Dataset File
                <input type="file" accept=".csv,.tsv,.xlsx,.xls" className="hidden" onChange={handleFileSelect} />
              </label>

              {excelSheets.length > 0 && (
                <div className="mt-6 max-w-md mx-auto bg-slate-50 border border-slate-200 rounded-lg p-4 text-left space-y-3">
                  <div className="text-xs font-semibold text-slate-700">Select Excel Worksheet</div>
                  <select
                    value={selectedSheet}
                    onChange={(e) => setSelectedSheet(e.target.value)}
                    className="w-full border border-slate-300 rounded px-3 py-2 text-sm"
                  >
                    {excelSheets.map((s) => <option key={s} value={s}>{s}</option>)}
                  </select>
                  <button
                    onClick={() => performImport(pendingFile, selectedSheet)}
                    disabled={busy}
                    className="w-full py-2 bg-brand-900 hover:bg-slate-800 text-white rounded text-sm font-medium"
                  >
                    {busy ? "Importing..." : `Import Sheet "${selectedSheet}"`}
                  </button>
                </div>
              )}
            </section>
          )}

          {/* STAGE 2: INSPECT & QUALITY */}
          {activeTab === "steps" && (
            <div className="space-y-4">
              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0">
                    <h2 className="text-lg font-semibold text-slate-900">Cleaning Steps</h2>
                    <p className="text-xs text-slate-500 max-w-3xl">
                      The order that stops you redoing work. Each step checks the file loaded right now, shows the real count, and
                      takes you to the control that fixes it. Nothing on this page changes your data.
                    </p>
                  </div>
                  <button onClick={loadChecklist} disabled={busy || !backendOnline || !activeId} className="px-3 py-1.5 bg-slate-100 hover:bg-slate-200 disabled:opacity-40 rounded-lg text-xs">
                    Re-check this file
                  </button>
                </div>
                {!activeId && <p className="text-sm text-slate-500 mt-3">Import a dataset to see the checklist for your file.</p>}
                {checklist && (
                  <div className="flex flex-wrap gap-2 mt-3 text-xs">
                    <span className="px-2 py-1 rounded bg-slate-100 text-slate-700">{checklist.n_rows.toLocaleString()} rows</span>
                    <span className="px-2 py-1 rounded bg-slate-100 text-slate-700">{checklist.n_cols} columns</span>
                    <span className={`px-2 py-1 rounded ${checklist.problems_found ? "bg-amber-100 text-amber-900" : "bg-emerald-100 text-emerald-800"}`}>
                      {checklist.problems_found ? `${checklist.problems_found} step(s) need attention` : "No problems found"}
                    </span>
                    {checklist.manual_steps > 0 && <span className="px-2 py-1 rounded bg-slate-100 text-slate-600">{checklist.manual_steps} manual step</span>}
                    <span className="px-2 py-1 rounded bg-slate-100 text-slate-600">{checklist.n_steps_applied} cleaning step(s) applied so far</span>
                  </div>
                )}
              </div>

              {checklist && checklist.steps.map((s) => (
                <div key={s.id} className={`bg-white rounded-xl border p-4 shadow-sm ${s.status === "problem" ? "border-amber-300" : "border-slate-200"}`}>
                  <div className="flex items-start gap-3">
                    <span className={`w-7 h-7 shrink-0 rounded-full flex items-center justify-center text-xs font-semibold ${s.status === "problem" ? "bg-amber-100 text-amber-900" : s.status === "clear" ? "bg-emerald-100 text-emerald-800" : "bg-slate-100 text-slate-600"}`}>
                      {s.number}
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="font-semibold text-slate-900">{s.title}</h3>
                        <span className={`text-[11px] px-2 py-0.5 rounded-full font-medium ${s.status === "problem" ? "bg-amber-100 text-amber-900" : s.status === "clear" ? "bg-emerald-100 text-emerald-800" : "bg-slate-100 text-slate-600"}`}>
                          {s.status === "problem" ? "Found in this file" : s.status === "clear" ? "Not found" : s.status === "manual" ? "Manual check" : "Reference"}
                        </span>
                      </div>
                      <p className="text-sm text-slate-700 mt-1">{s.summary}</p>
                      {s.details && s.details.length > 0 && (
                        <div className="flex flex-wrap gap-1.5 mt-2">
                          {s.details.slice(0, 8).map((d, i) => (
                            <span key={i} className="text-[11px] bg-slate-50 border border-slate-200 rounded px-1.5 py-0.5 font-mono text-slate-700">
                              {d.text ? d.text : `${d.label}: ${d.count}`}
                            </span>
                          ))}
                        </div>
                      )}
                      <div className="grid md:grid-cols-2 gap-3 mt-3 text-xs">
                        <p><span className="font-semibold text-slate-800">What the problem is: </span><span className="text-slate-600">{s.problem}</span></p>
                        <p><span className="font-semibold text-slate-800">Why it comes at this point: </span><span className="text-slate-600">{s.why_order}</span></p>
                      </div>
                      <div className="mt-3 flex flex-wrap items-center gap-2">
                        {s.control && s.control.tab ? (
                          <button onClick={() => goToStep(s.control, s.column, s.range, s.cross_spec)} className="px-3 py-1.5 bg-blue-600 hover:bg-blue-700 text-white rounded-lg text-xs font-medium">
                            Go to {s.control.label}{s.column ? ` \u00b7 ${s.column}` : ""}
                          </button>
                        ) : (
                          <span className="text-[11px] font-semibold text-slate-500 uppercase tracking-wide">Manual step</span>
                        )}
                        {s.control && s.control.name && <span className="text-[11px] text-slate-500">{s.control.name}</span>}
                      </div>
                      {s.manual && s.manual_help && (
                        <ul className="mt-2 text-xs text-slate-600 list-disc pl-5 space-y-1">
                          {s.manual_help.map((line, i) => <li key={i}>{line}</li>)}
                        </ul>
                      )}
                      {s.status !== "problem" && s.if_clear && <p className="mt-2 text-xs text-emerald-700">{s.if_clear}</p>}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}

          {activeTab === "overview" && profile && (
            <div className="space-y-6">
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                {[
                  { label: "Observations", val: profile.n_rows.toLocaleString() },
                  { label: "Variables", val: profile.n_cols },
                  { label: "Missing Cells", val: `${missingCells(profile)} (${missingPct(profile)}%)` },
                  { label: "Exact Duplicates", val: profile.duplicate_rows },
                ].map((k) => (
                  <div key={k.label} className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
                    <div className="text-xs text-slate-500">{k.label}</div>
                    <div className="text-2xl font-bold text-slate-900 mt-1">{k.val}</div>
                  </div>
                ))}
              </div>

              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                {!quality ? (
                  <>
                    <h3 className="font-semibold text-slate-900">Quality Audit Findings</h3>
                    <p className="text-sm text-slate-500 mt-2">Loading the quality audit from the server…</p>
                  </>
                ) : (
                <>
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <h3 className="font-semibold text-slate-900">Quality Audit Findings ({quality.issues_count})</h3>
                  <div className="flex items-center gap-2 text-xs">
                    {backendOverview?.quality_raw && backendOverview.quality_raw.score !== quality.score && (
                      <span className={`px-2 py-0.5 rounded font-medium ${quality.score > backendOverview.quality_raw.score ? "bg-emerald-100 text-emerald-800" : "bg-amber-100 text-amber-800"}`}>
                        {quality.score > backendOverview.quality_raw.score ? "up from" : "down from"} {backendOverview.quality_raw.score} before cleaning
                      </span>
                    )}
                    {gradeBadge(quality.grade)}
                  </div>
                </div>
                {quality.formula_breakdown && (
                  <p className="text-[11px] text-slate-500 mb-3">
                    Score = 100
                    {["completeness_penalty", "uniqueness_penalty", "validity_penalty", "consistency_penalty", "structural_penalty"].map((k) => (
                      <span key={k}> {quality.formula_breakdown[k]} ({k.replace("_penalty", "")})</span>
                    ))}
                    {" "}= {quality.score}
                  </p>
                )}
                {quality.issues.length === 0 ? (
                  <p className="text-sm text-emerald-700">No data quality issues detected.</p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left">
                      <thead className="bg-slate-50 text-slate-600 uppercase">
                        <tr><th className="p-2">Severity</th><th className="p-2">Issue</th><th className="p-2">Column</th><th className="p-2">Count</th><th className="p-2">Recommendation</th></tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {quality.issues.map((it, i) => (
                          <tr key={i}>
                            <td className="p-2 font-semibold">{it.severity}</td>
                            <td className="p-2">{it.issue_type}</td>
                            <td className="p-2 font-mono">{it.column}</td>
                            <td className="p-2">{it.affected_count}</td>
                            <td className="p-2 text-slate-600">{it.recommended_action}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                </>
                )}
              </div>

              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                <h3 className="font-semibold text-slate-900 mb-3">Schema & Variable Profile</h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-slate-50 text-slate-600 uppercase">
                      <tr><th className="p-2">Variable</th><th className="p-2">Inferred Type</th><th className="p-2">Non-Null</th><th className="p-2">Missing</th><th className="p-2">Unique</th></tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {profile.columns.map((c) => (
                        <tr key={c.name}>
                          <td className="p-2 font-mono font-medium">{c.name}</td>
                          <td className="p-2"><span className="px-2 py-0.5 rounded bg-slate-100 text-slate-700">{VARIABLE_TYPE_LABELS[c.variable_type] || c.variable_type || c.type || "unknown"}</span></td>
                          <td className="p-2">{c.non_null}</td>
                          <td className="p-2">{c.missing} ({c.missing_pct}%)</td>
                          <td className="p-2">{c.unique}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* STAGE 3: CLEANING PIPELINE */}
          {activeTab === "clean" && profile && (
            <div className="space-y-5">
              <div className="flex flex-wrap gap-2">
                {[
                  { id: "standard", label: "Standard steps" },
                  { id: "labels", label: "Custom label mapping" },
                  { id: "dates", label: "Date parser" },
                  { id: "ranges", label: "Range rules" },
                  { id: "numbers", label: "Numbers as text" },
                  { id: "cross", label: "Cross-column check" },
                  { id: "recipe", label: "Saved recipe" },
                ].map((t) => (
                  <button
                    key={t.id}
                    onClick={() => setCleanTool(t.id)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border ${cleanTool === t.id ? "bg-slate-900 text-white border-slate-900" : "bg-white text-slate-700 border-slate-300 hover:border-slate-400"}`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
              {cleanTool === "standard" && (
              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
                <h3 className="font-semibold text-slate-900">Add Reproducible Cleaning Step</h3>
                <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
                  <select
                    value={cleanOp}
                    onChange={(e) => {
                      setCleanOp(e.target.value);
                      setCleanParamA("");
                      setCleanParamB("");
                      setLabelReport(null);
                      setLabelAccepted([]);
                    }}
                    className="border border-slate-300 rounded-lg px-3 py-2 text-sm"
                  >
                    <option value="drop_duplicates">Drop Exact Duplicates</option>
                    <option value="trim_whitespace">Trim Whitespace</option>
                    <option value="standardize_case">Standardize Casing</option>
                    <option value="standardize_labels">Standardize Labels (merge synonyms)</option>
                    <option value="impute">Impute / Drop Missing</option>
                    <option value="filter_range">Filter Numeric Range</option>
                    <option value="drop_column">Drop Column</option>
                    <option value="listwise_delete">Listwise Delete Missing</option>
                    <option value="transform">Transform (log1p / sqrt / zscore)</option>
                  </select>
                  {!["drop_duplicates", "listwise_delete"].includes(cleanOp) && (
                    <select value={cleanCol} onChange={(e) => setCleanCol(e.target.value)} className="border border-slate-300 rounded-lg px-3 py-2 text-sm">
                      {cols.map((c) => <option key={c} value={c}>{c}</option>)}
                    </select>
                  )}
                  {["standardize_case", "impute", "transform", "filter_range"].includes(cleanOp) && (
                    <input
                      value={cleanParamA}
                      onChange={(e) => setCleanParamA(e.target.value)}
                      placeholder={cleanOp === "filter_range" ? "Min value" : cleanOp === "impute" ? "median|mean|mode|constant|drop_rows" : cleanOp === "transform" ? "log1p|sqrt|zscore|minmax" : "title|lower|upper"}
                      className="border border-slate-300 rounded-lg px-3 py-2 text-sm"
                    />
                  )}
                  {["filter_range", "impute", "transform"].includes(cleanOp) && (
                    <input
                      value={cleanParamB}
                      onChange={(e) => setCleanParamB(e.target.value)}
                      placeholder={cleanOp === "filter_range" ? "Max value" : cleanOp === "impute" ? "Constant value (optional)" : "New column name"}
                      className="border border-slate-300 rounded-lg px-3 py-2 text-sm"
                    />
                  )}
                </div>
                {cleanOp === "standardize_labels" && (
                  <div className="border border-slate-200 rounded-lg p-3 space-y-3 bg-slate-50">
                    <div className="flex flex-wrap items-center gap-2">
                      <button onClick={handleFindLabelGroups} disabled={busy || !backendOnline} className="px-3 py-1.5 bg-slate-800 hover:bg-slate-900 text-white rounded text-xs font-medium">
                        Find label groups in "{cleanCol}"
                      </button>
                      <span className="text-xs text-slate-500">Proposes merges only. Nothing changes until you accept and apply.</span>
                    </div>
                    {labelReport && (
                      <div className="space-y-2">
                        <p className="text-xs text-slate-600">
                          {labelReport.n_labels} distinct labels in "{labelReport.column}" &middot; {labelReport.groups.length} group(s) look like the same thing.
                        </p>
                        <div className="max-h-72 overflow-y-auto space-y-1.5">
                          {labelReport.groups.map((g, i) => (
                            <label key={i} className="flex items-start gap-2 bg-white border border-slate-200 rounded px-2.5 py-1.5 text-xs cursor-pointer">
                              <input
                                type="checkbox"
                                className="mt-0.5"
                                checked={labelAccepted.includes(i)}
                                onChange={(e) => setLabelAccepted((prev) => (e.target.checked ? [...prev, i] : prev.filter((x) => x !== i)))}
                              />
                              <span className="min-w-0">
                                <span className="font-semibold text-slate-900">Merge into "{g.canonical}"</span>
                                <span className="text-slate-600"> &larr; {g.members.map((m) => `${m.label} (${m.count})`).join(", ")}</span>
                                <span className="block text-[11px] text-slate-400">{g.reason}</span>
                              </span>
                            </label>
                          ))}
                        </div>
                        {labelReport.multi_value_labels?.length > 0 && (
                          <p className="text-[11px] text-slate-500">
                            Left alone because they describe more than one place: {labelReport.multi_value_labels.join(", ")}.
                          </p>
                        )}
                        <button onClick={handleApplyLabelMerges} disabled={busy || !labelAccepted.length} className="px-3 py-1.5 bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white rounded text-xs font-medium">
                          Apply {labelAccepted.length} accepted merge(s)
                        </button>
                      </div>
                    )}
                  </div>
                )}

                <div className="flex flex-wrap gap-2">
                  <button onClick={handleAddCleaningStep} disabled={busy} className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg text-sm font-medium">
                    Apply Step
                  </button>
                </div>
              </div>

              )}
              {cleanTool === "labels" && (
                <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
                  <div>
                    <h3 className="font-semibold text-slate-900">Custom label mapping</h3>
                    <p className="text-xs text-slate-500">
                      Write your own pairs, one per line, left = right. List the column first to see every value and its count.
                      Nothing is written until you press Apply.
                    </p>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
                    <div>
                      <label className="text-xs text-slate-500">Column</label>
                      <select
                        value={mapCol || labelCols[0] || ""}
                        onChange={(e) => {
                          setMapCol(e.target.value);
                          setMapValues(null);
                        }}
                        className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm"
                      >
                        {labelCols.map((c) => (
                          <option key={c} value={c}>{c}</option>
                        ))}
                      </select>
                    </div>
                    <button onClick={handleLoadColumnValues} disabled={busy || !backendOnline} className="px-3 py-2 bg-slate-800 hover:bg-slate-900 disabled:opacity-40 text-white rounded-lg text-xs font-medium">
                      List values and counts
                    </button>
                    <label className="flex items-center gap-2 text-xs text-slate-600">
                      <input type="checkbox" checked={mapIgnoreCase} onChange={(e) => setMapIgnoreCase(e.target.checked)} />
                      Ignore case and surrounding spaces when matching
                    </label>
                  </div>
                  {mapValues && (
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                      <div className="border border-slate-200 rounded-lg overflow-hidden">
                        <div className="max-h-64 overflow-y-auto">
                          <table className="w-full text-xs">
                            <thead className="bg-slate-50 text-slate-600 sticky top-0">
                              <tr>
                                <th className="p-2 text-left">Value</th>
                                <th className="p-2 text-right">Rows</th>
                                <th className="p-2"></th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100">
                              {mapValues.values.map((v, i) => (
                                <tr key={i}>
                                  <td className="p-2 font-mono">
                                    {v.is_null || v.value === "" ? <span className="text-slate-400">(blank)</span> : v.value}
                                  </td>
                                  <td className="p-2 text-right">{v.count}</td>
                                  <td className="p-2 text-right">
                                    <button
                                      onClick={() => setMapPairs((prev) => (prev ? `${prev}\n${v.value} = ` : `${v.value} = `))}
                                      className="text-blue-600 hover:underline"
                                    >
                                      use
                                    </button>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                        <p className="text-[11px] text-slate-500 p-2 border-t">
                          {mapValues.n_distinct} distinct value(s) &middot; {mapValues.missing} empty cell(s) &middot; {mapValues.n_rows} rows
                          {mapValues.truncated ? " · list truncated" : ""}
                        </p>
                      </div>
                      <div className="space-y-2">
                        <label className="text-xs text-slate-500">Your pairs (left = right)</label>
                        <textarea
                          rows={8}
                          value={mapPairs}
                          onChange={(e) => setMapPairs(e.target.value)}
                          placeholder={"CC = Credit Card\nCOD = Cash on Delivery\nM-Money = Mobile Money\nCreadit Card = Credit Card"}
                          className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono"
                        />
                        {mapPreview && (
                          <div className="text-xs space-y-1">
                            <p className="text-slate-700">
                              <b>{mapPreview.changed}</b> row(s) will change out of {mapValues.n_rows}.
                            </p>
                            {mapPreview.unmatched.length > 0 && (
                              <p className="text-amber-700">Not found in this column: {mapPreview.unmatched.join(", ")}</p>
                            )}
                            <div className="max-h-32 overflow-y-auto border border-slate-100 rounded">
                              <table className="w-full text-[11px]">
                                <tbody className="divide-y divide-slate-100">
                                  {mapPreview.rows.map((r, i) => (
                                    <tr key={i}>
                                      <td className="p-1.5 font-mono">{r.left}</td>
                                      <td className="p-1.5 text-slate-400">to</td>
                                      <td className="p-1.5 font-mono">{r.right || "(blank)"}</td>
                                      <td className="p-1.5 text-right">{r.rows}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          </div>
                        )}
                        <button
                          onClick={handleApplyMapping}
                          disabled={busy || !backendOnline || !mapPreview || !mapPreview.pairs}
                          className="px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white rounded-lg text-sm font-medium"
                        >
                          Apply mapping to {mapPreview ? mapPreview.changed : 0} row(s)
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {cleanTool === "dates" && (
                <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
                  <div>
                    <h3 className="font-semibold text-slate-900">Date parser</h3>
                    <p className="text-xs text-slate-500">
                      Reads the formats actually present and shows how each one will be read. An ambiguous date is never guessed:
                      you choose a reading, or those rows stay flagged with no date.
                    </p>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
                    <div>
                      <label className="text-xs text-slate-500">Column</label>
                      <select
                        value={dateCol || cols[0] || ""}
                        onChange={(e) => {
                          setDateCol(e.target.value);
                          setDateReport(null);
                        }}
                        className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm"
                      >
                        {cols.map((c) => (
                          <option key={c} value={c}>{c}</option>
                        ))}
                      </select>
                    </div>
                    <button onClick={handleAnalyseDates} disabled={busy || !backendOnline} className="px-3 py-2 bg-slate-800 hover:bg-slate-900 disabled:opacity-40 text-white rounded-lg text-xs font-medium">
                      Analyse formats
                    </button>
                    <span className="text-xs text-slate-500">Nothing is written until you press Apply.</span>
                  </div>
                  {dateReport && (
                    <div className="space-y-3">
                      <div className="border border-slate-200 rounded-lg overflow-hidden">
                        <table className="w-full text-xs">
                          <thead className="bg-slate-50 text-slate-600">
                            <tr>
                              <th className="p-2 text-left">Format</th>
                              <th className="p-2 text-right">Rows</th>
                              <th className="p-2 text-left">Example</th>
                              <th className="p-2 text-left">Read as</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {dateReport.formats.map((f, i) => (
                              <tr key={i}>
                                <td className="p-2 font-mono">{f.label}</td>
                                <td className="p-2 text-right">{f.count}</td>
                                <td className="p-2 font-mono text-slate-600">{f.example_raw}</td>
                                <td className="p-2">{f.example_parsed || <span className="text-amber-700">left flagged</span>}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      {dateReport.ambiguous.total > 0 && (
                        <div className="border border-amber-200 bg-amber-50 rounded-lg p-3 space-y-2">
                          <p className="text-sm text-amber-900">
                            <b>{dateReport.ambiguous.total}</b> value(s) can be read two ways and cannot be settled from the text alone
                            ({dateReport.ambiguous.num_dash} dash, {dateReport.ambiguous.num_slash} slash, {dateReport.ambiguous.n_distinct} distinct).
                          </p>
                          <div className="flex flex-wrap gap-1.5 text-[11px]">
                            {dateReport.ambiguous.values.slice(0, 12).map((a, i) => (
                              <span key={i} className="bg-white border border-amber-200 rounded px-1.5 py-0.5 font-mono">
                                {a.value} ({a.count})
                              </span>
                            ))}
                            {dateReport.ambiguous.values.length > 12 && <span className="text-amber-800">and {dateReport.ambiguous.values.length - 12} more</span>}
                          </div>
                          {dateReport.ambiguous.num_dash > 0 && (
                            <div className="text-xs text-amber-900">
                              <span className="font-semibold">Dash dates (DD-MM vs MM-DD): </span>
                              {[["flag", "leave flagged"], ["mdy", "read as MM-DD-YYYY"], ["dmy", "read as DD-MM-YYYY"]].map(([v, label]) => (
                                <label key={v} className="inline-flex items-center gap-1 mr-3">
                                  <input type="radio" name="dashres" checked={dateDash === v} onChange={() => setDateDash(v)} />
                                  {label}
                                </label>
                              ))}
                            </div>
                          )}
                          {dateReport.ambiguous.num_slash > 0 && (
                            <div className="text-xs text-amber-900">
                              <span className="font-semibold">Slash dates (DD/MM vs MM/DD): </span>
                              {[["flag", "leave flagged"], ["dmy", "read as DD/MM/YYYY"], ["mdy", "read as MM/DD/YYYY"]].map(([v, label]) => (
                                <label key={v} className="inline-flex items-center gap-1 mr-3">
                                  <input type="radio" name="slashres" checked={dateSlash === v} onChange={() => setDateSlash(v)} />
                                  {label}
                                </label>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                      {dateOutcome && (
                        <div className="text-xs text-slate-700">
                          <p>
                            Result: <b>{dateOutcome.parsed}</b> row(s) get a real date, <b>{dateOutcome.stillFlagged}</b> stay flagged without a date,
                            {" "}<b>{dateOutcome.unparsed}</b> not recognised. The original text stays in &quot;{dateReport.column}&quot;.
                          </p>
                          <div className="flex flex-wrap items-end gap-3 mt-2">
                            <div>
                              <label className="text-xs text-slate-500 block">New date column</label>
                              <input value={dateNewCol} onChange={(e) => setDateNewCol(e.target.value)} className="border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                            </div>
                            <button onClick={handleApplyDates} disabled={busy || !backendOnline || !dateNewCol.trim()} className="px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white rounded-lg text-sm font-medium">
                              Apply date parser
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}

              {cleanTool === "cross" && (
                <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
                  <div>
                    <h3 className="font-semibold text-slate-900">Cross-column check</h3>
                    <p className="text-xs text-slate-500">
                      Compare one column with a formula built from others: dependent = quantity x price x (1 - discount/100).
                      The count comes first; nothing is written until you press Apply.
                    </p>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-4 gap-2">
                    <div>
                      <label className="text-[11px] text-slate-500">Dependent column (to check)</label>
                      <select value={crossOutput || cols[0] || ""} onChange={(e) => { setCrossOutput(e.target.value); setCrossPreview(null); }} className="w-full border border-slate-300 rounded-lg px-2 py-1.5 text-xs">
                        {cols.map((c) => <option key={c} value={c}>{c}</option>)}
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] text-slate-500">Quantity</label>
                      <select value={crossQty || numericCols[0] || ""} onChange={(e) => { setCrossQty(e.target.value); setCrossPreview(null); }} className="w-full border border-slate-300 rounded-lg px-2 py-1.5 text-xs">
                        {numericCols.map((c) => <option key={c} value={c}>{c}</option>)}
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] text-slate-500">Unit price</label>
                      <select value={crossPrice || numericCols[1] || numericCols[0] || ""} onChange={(e) => { setCrossPrice(e.target.value); setCrossPreview(null); }} className="w-full border border-slate-300 rounded-lg px-2 py-1.5 text-xs">
                        {numericCols.map((c) => <option key={c} value={c}>{c}</option>)}
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] text-slate-500">Discount (optional)</label>
                      <select value={crossDiscount} onChange={(e) => { setCrossDiscount(e.target.value); setCrossPreview(null); }} className="w-full border border-slate-300 rounded-lg px-2 py-1.5 text-xs">
                        <option value="">(no discount column)</option>
                        {numericCols.map((c) => <option key={c} value={c}>{c}</option>)}
                      </select>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-end gap-3 text-xs">
                    <label className="flex items-center gap-1">
                      Tolerance
                      <input value={crossTolerance} onChange={(e) => { setCrossTolerance(e.target.value); setCrossPreview(null); }} className="w-16 border border-slate-300 rounded px-2 py-1" />
                      (share of the expected amount, 0.01 = 1%)
                    </label>
                    <label className="inline-flex items-center gap-1">
                      <input type="radio" checked={crossAction === "flag"} onChange={() => { setCrossAction("flag"); setCrossPreview(null); }} />
                      Flag only
                    </label>
                    <label className="inline-flex items-center gap-1">
                      <input type="radio" checked={crossAction === "recompute"} onChange={() => { setCrossAction("recompute"); setCrossPreview(null); }} />
                      Recompute {crossOutput || "the dependent column"}
                    </label>
                  </div>
                  {crossPreview && (
                    <div className="space-y-2">
                      <p className="text-xs text-slate-700">
                        <b>{crossPreview.mismatch_rows}</b> of <b>{crossPreview.checked_rows}</b> checked rows disagree with the rule
                        (tolerance {crossPreview.tolerance} of the expected amount).
                        {crossAction === "recompute" ? ` Applying will overwrite ${crossPreview.mismatch_rows} cell(s) of ${crossPreview.output}.` : ""}
                      </p>
                      {crossPreview.warning && <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded p-2">{crossPreview.warning}</p>}
                      <div className="border border-slate-200 rounded-lg overflow-hidden">
                        <table className="w-full text-xs">
                          <thead className="bg-slate-50 text-slate-600">
                            <tr><th className="p-2 text-left">Row</th><th className="p-2 text-right">Stored</th><th className="p-2 text-right">Expected</th><th className="p-2 text-right">Difference</th></tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {crossPreview.examples.map((x, i) => (
                              <tr key={i}><td className="p-2">{x.row}</td><td className="p-2 text-right font-mono">{x.stored}</td><td className="p-2 text-right font-mono">{x.expected}</td><td className="p-2 text-right font-mono">{x.difference}</td></tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                  <div className="flex flex-wrap gap-2">
                    <button onClick={handlePreviewCross} disabled={busy || !backendOnline} className="px-3 py-2 bg-slate-100 hover:bg-slate-200 disabled:opacity-40 rounded-lg text-sm">
                      Preview mismatches
                    </button>
                    <button onClick={handleApplyCross} disabled={busy || !crossPreview} className="px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white rounded-lg text-sm font-medium">
                      {crossAction === "recompute" ? `Recompute ${crossPreview ? crossPreview.mismatch_rows : 0} row(s)` : `Flag ${crossPreview ? crossPreview.mismatch_rows : 0} row(s)`}
                    </button>
                  </div>
                </div>
              )}

              {cleanTool === "recipe" && (
                <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
                  <div>
                    <h3 className="font-semibold text-slate-900">Saved cleaning recipe</h3>
                    <p className="text-xs text-slate-500">
                      Download the steps you have applied here as a small JSON file, then load that file onto another dataset to
                      replay them. Steps whose column is missing in the new file are skipped and listed, never applied by guess.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-3">
                    {activeId && steps.length > 0 ? (
                      <a href={api.recipeUrl(activeId)} download className="inline-flex items-center gap-1.5 px-3 py-2 bg-slate-800 hover:bg-slate-900 text-white rounded-lg text-xs font-medium">
                        <Download className="w-4 h-4" /> Download recipe ({steps.length} step(s))
                      </a>
                    ) : recipePreview ? null : (
                      <span className="text-xs text-slate-500">Apply at least one cleaning step to have something to save.</span>
                    )}
                    <label className="inline-flex items-center gap-1.5 px-3 py-2 bg-slate-100 hover:bg-slate-200 rounded-lg text-xs cursor-pointer">
                      <Upload className="w-4 h-4" /> Load a recipe file
                      <input type="file" accept=".json,application/json" onChange={handleRecipeFile} className="hidden" />
                    </label>
                    {recipeName && <span className="text-xs text-slate-500 font-mono">{recipeName}</span>}
                  </div>
                  {recipePreview && (
                    <div className="space-y-2 text-xs">
                      <p className="text-slate-700">
                        <b>{recipePreview.will_apply.length}</b> of {recipePreview.n_steps} step(s) fit this file
                        {recipePreview.will_skip.length ? `, ${recipePreview.will_skip.length} will be skipped` : ""}.
                      </p>
                      <div className="max-h-48 overflow-y-auto border border-slate-200 rounded">
                        <table className="w-full">
                          <tbody className="divide-y divide-slate-100">
                            {recipePreview.will_apply.map((w) => (
                              <tr key={`a${w.index}`}>
                                <td className="p-1.5 font-mono text-emerald-700">apply</td>
                                <td className="p-1.5 font-mono">{w.op}</td>
                                <td className="p-1.5 text-slate-600">{w.column || ""}</td>
                                <td className="p-1.5"></td>
                              </tr>
                            ))}
                            {recipePreview.will_skip.map((w, i) => (
                              <tr key={`s${i}`}>
                                <td className="p-1.5 font-mono text-amber-700">skip</td>
                                <td className="p-1.5 font-mono">{w.op}</td>
                                <td className="p-1.5 text-slate-600">{w.column || ""}</td>
                                <td className="p-1.5 text-slate-500">{w.reason}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <button onClick={handleApplyRecipe} disabled={busy || !recipePreview.will_apply.length} className="px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white rounded-lg text-sm font-medium">
                        Apply recipe
                      </button>
                    </div>
                  )}
                </div>
              )}

              {cleanTool === "numbers" && (
                <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
                  <div>
                    <h3 className="font-semibold text-slate-900">Numbers stored as text</h3>
                    <p className="text-xs text-slate-500">
                      A currency sign, a thousands separator or one stray word keeps a whole column as text, so means, charts and
                      tests skip it. This finds those columns and converts only the ones you pick.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <button onClick={handleLoadNumbers} disabled={busy || !backendOnline} className="px-3 py-2 bg-slate-800 hover:bg-slate-900 disabled:opacity-40 text-white rounded-lg text-xs font-medium">
                      Find numbers stored as text
                    </button>
                    <span className="text-xs text-slate-500">Nothing is converted until you press the button for that column.</span>
                  </div>
                  {numbersPreview && (
                    numbersPreview.length === 0 ? (
                      <p className="text-sm text-emerald-700">Every number column is already stored as a number.</p>
                    ) : (
                      <div className="space-y-2">
                        {numbersPreview.map((n) => (
                          <div key={n.column} className="border border-slate-200 rounded-lg p-3 flex flex-wrap items-center justify-between gap-3">
                            <div className="text-xs min-w-0">
                              <p className="font-mono font-semibold text-slate-900">{n.column}</p>
                              <p className="text-slate-600">
                                {n.cells} non-empty cell(s) &middot; {n.convertible} become numbers
                                {n.blank_after ? ` \u00b7 ${n.blank_after} stay blank (not a number)` : ""}
                                {n.currency_or_separator_cells ? ` \u00b7 ${n.currency_or_separator_cells} with a currency sign or separator` : ""}
                              </p>
                              <p className="text-slate-400 font-mono truncate">
                                {n.samples.map((s) => `${s.before} -> ${s.after}`).join("   ")}
                              </p>
                            </div>
                            <button onClick={() => handleConvertNumbers(n)} disabled={busy} className="px-3 py-1.5 bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white rounded text-xs font-medium">
                              Convert {n.column}
                            </button>
                          </div>
                        ))}
                      </div>
                    )
                  )}
                </div>
              )}

              {cleanTool === "ranges" && (
                <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
                  <div>
                    <h3 className="font-semibold text-slate-900">Range rules</h3>
                    <p className="text-xs text-slate-500">
                      Per column, an acceptable minimum and maximum and what happens outside it. Counts are shown before anything runs.
                      Suggested ranges are offered, never applied automatically.
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <button onClick={handleLoadRangeSuggestions} disabled={busy || !backendOnline} className="px-3 py-2 bg-slate-800 hover:bg-slate-900 disabled:opacity-40 text-white rounded-lg text-xs font-medium">
                      Show suggested ranges
                    </button>
                  </div>
                  {rangeSuggestions.length > 0 && (
                    <div className="border border-slate-200 rounded-lg p-3 bg-slate-50">
                      <p className="text-xs text-slate-600 mb-2">Suggested only. Press one to add it as a rule.</p>
                      <div className="flex flex-wrap gap-2">
                        {rangeSuggestions.map((s) => (
                          <button key={s.column} onClick={() => addRangeRule(s)} className="text-xs bg-white border border-slate-300 rounded-full px-3 py-1 hover:border-blue-400">
                            {s.column}: {s.min === null ? "no min" : s.min} to {s.max === null ? "no max" : s.max} &middot; {s.violating} outside
                            <span className="text-blue-600"> + Add</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                  <div className="space-y-2">
                    {rangeRules.map((r, i) => (
                      <div key={i} className="grid grid-cols-1 md:grid-cols-5 gap-2 items-center">
                        <select value={r.column} onChange={(e) => updateRangeRule(i, { column: e.target.value })} className="border border-slate-300 rounded-lg px-2 py-1.5 text-xs">
                          {(numericCols.includes(r.column) ? numericCols : [r.column, ...numericCols]).map((c) => (
                            <option key={c} value={c}>{c}</option>
                          ))}
                        </select>
                        <input value={r.min} onChange={(e) => updateRangeRule(i, { min: e.target.value })} placeholder="Min" className="border border-slate-300 rounded-lg px-2 py-1.5 text-xs" />
                        <input value={r.max} onChange={(e) => updateRangeRule(i, { max: e.target.value })} placeholder="Max" className="border border-slate-300 rounded-lg px-2 py-1.5 text-xs" />
                        <select value={r.action} onChange={(e) => updateRangeRule(i, { action: e.target.value })} className="border border-slate-300 rounded-lg px-2 py-1.5 text-xs">
                          <option value="flag">Flag only</option>
                          <option value="blank">Set to blank</option>
                          <option value="delete">Delete row</option>
                        </select>
                        <button onClick={() => removeRangeRule(i)} className="text-xs text-red-600 hover:underline text-left">Remove</button>
                      </div>
                    ))}
                    <button
                      onClick={() => setRangeRules((prev) => [...prev, { column: numericCols[0] || cols[0], min: "", max: "", action: "flag" }])}
                      className="text-xs text-blue-600 hover:underline"
                    >
                      + Add a rule by hand
                    </button>
                  </div>
                  {rangePreview && (
                    <div className="space-y-2">
                      <div className="border border-slate-200 rounded-lg overflow-hidden">
                        <table className="w-full text-xs">
                          <thead className="bg-slate-50 text-slate-600">
                            <tr>
                              <th className="p-2 text-left">Column</th>
                              <th className="p-2 text-right">Below min</th>
                              <th className="p-2 text-right">Above max</th>
                              <th className="p-2 text-left">Action</th>
                              <th className="p-2 text-left">First example</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {rangePreview.rules.map((r, i) => (
                              <tr key={i}>
                                <td className="p-2 font-mono">{r.column}</td>
                                <td className="p-2 text-right">{r.below}</td>
                                <td className="p-2 text-right">{r.above}</td>
                                <td className="p-2">{r.action}</td>
                                <td className="p-2 font-mono text-slate-600">{r.samples[0] ? `row ${r.samples[0].row}: ${r.samples[0].raw}` : "-"}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <p className="text-xs text-slate-700">
                        <b>{rangePreview.cells_out_of_range}</b> cell(s) outside the range &middot; <b>{rangePreview.rows_deleted}</b> row(s) would be deleted &middot;
                        {" "}<b>{rangePreview.n_after}</b> row(s) after applying.
                      </p>
                    </div>
                  )}
                  <div className="flex flex-wrap gap-2">
                    <button onClick={handlePreviewRanges} disabled={busy || !rangeRules.length} className="px-3 py-2 bg-slate-100 hover:bg-slate-200 disabled:opacity-40 rounded-lg text-sm">
                      Preview counts
                    </button>
                    <button onClick={handleApplyRanges} disabled={busy || !rangePreview} className="px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white rounded-lg text-sm font-medium">
                      Apply {rangeRules.length} rule(s)
                    </button>
                  </div>
                </div>
              )}
              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <h3 className="font-semibold text-slate-900">Transformation History ({steps.length})</h3>
                  <div className="flex flex-wrap gap-2">
                    <button onClick={handleUndoStep} disabled={busy || !steps.length} className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-slate-100 hover:bg-slate-200 disabled:opacity-40 rounded-lg text-xs">
                      <Undo2 className="w-4 h-4" /> Undo Last
                    </button>
                    <button onClick={handleResetPipeline} disabled={busy || !steps.length} className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-red-50 hover:bg-red-100 text-red-700 disabled:opacity-40 rounded-lg text-xs">
                      <RefreshCw className="w-4 h-4" /> Reset to Raw
                    </button>
                  </div>
                </div>
                {!steps.length ? (
                  <p className="text-sm text-slate-400">No steps applied yet. Raw upload remains untouched.</p>
                ) : (
                  <ol className="space-y-2 text-sm">
                    {steps.map((s, i) => (
                      <li key={i} className="flex items-center justify-between bg-slate-50 border border-slate-200 rounded-lg px-3 py-2">
                        <span><b>#{i + 1}</b> · <span className="font-mono">{s.op}</span>{s.column ? ` on "${s.column}"` : ""} {Object.keys(s.params || {}).length ? JSON.stringify(s.params) : ""}</span>
                      </li>
                    ))}
                  </ol>
                )}
              </div>
            </div>
          )}

          {/* STAGE 4: MISSING DATA */}
          {activeTab === "missing" && profile && (
            <div className="space-y-5">
              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                <div className="flex items-center justify-between mb-3">
                  <div>
                    <h3 className="font-semibold text-slate-900">Missingness Breakdown</h3>
                    <p className="text-xs text-slate-500">Overall: {missingPct(profile)}% ({missingCells(profile)} missing cells)</p>
                  </div>
                  <button onClick={handleRunMice} disabled={busy || !backendOnline} className="px-3 py-1.5 bg-brand-900 hover:bg-slate-800 disabled:opacity-40 text-white rounded-lg text-xs font-medium">
                    Run MICE Imputation Preview [Backend]
                  </button>
                </div>
                <div className="space-y-2">
                  {profile.columns.filter((c) => c.missing > 0).map((c) => (
                    <div key={c.name} className="flex items-center gap-3 text-xs">
                      <span className="w-36 font-mono text-right truncate">{c.name}</span>
                      <div className="flex-1 bg-slate-100 h-4 rounded overflow-hidden">
                        <div className="bg-amber-500 h-full" style={{ width: `${Math.min(100, c.missing_pct)}%` }} />
                      </div>
                      <span className="w-24 font-mono">{c.missing} ({c.missing_pct}%)</span>
                    </div>
                  ))}
                  {missingCells(profile) === 0 && <p className="text-sm text-emerald-700">Zero missing values in current working dataset.</p>}
                </div>
              </div>

              {backendOverview?.missing?.littles_mcar && (
                <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                  <h3 className="font-semibold text-slate-900 mb-1">Little&apos;s MCAR Test</h3>
                  {backendOverview.missing.littles_mcar.performed ? (
                    <p className="text-sm text-slate-700">
                      chi² = <b>{backendOverview.missing.littles_mcar.chi_square}</b>, df = {backendOverview.missing.littles_mcar.df}, p = <b>{backendOverview.missing.littles_mcar.p_value}</b> — {backendOverview.missing.littles_mcar.interpretation}
                    </p>
                  ) : (
                    <p className="text-sm text-slate-500">Not executed: {backendOverview.missing.littles_mcar.reason}</p>
                  )}
                </div>
              )}

              {miceResult && (
                <div className="bg-emerald-50 border border-emerald-200 rounded-xl p-4 text-sm text-emerald-900 space-y-2">
                  <p>
                    Imputation preview: missing cells go from <b>{miceResult.missing_before}</b> to <b>{miceResult.missing_after}</b> ({miceResult.cells_imputed} filled).
                  </p>
                  {miceResult.imputed_by_column && Object.keys(miceResult.imputed_by_column).length > 0 && (
                    <p className="text-xs">
                      Filled: {Object.entries(miceResult.imputed_by_column).map(([k, v]) => `${k} (${v})`).join(", ")}.
                    </p>
                  )}
                  {miceResult.skipped_columns?.length > 0 && (
                    <p className="text-xs text-amber-800">
                      Not filled: {miceResult.skipped_columns.map((c) => `${c.column} — ${c.reason}`).join("; ")}.
                    </p>
                  )}
                  {miceResult.method && <p className="text-[11px] text-emerald-800">{miceResult.method}. This is a preview; it is not written into the dataset.</p>}
                </div>
              )}
            </div>
          )}

          {/* STAGE 5: EDA & PLOTS */}
          {activeTab === "eda" && workingRows.length === 0 && (
            <div className="bg-white rounded-xl border border-dashed border-slate-300 p-10 text-center text-sm text-slate-500">
              {profile ? "Loading the working rows for this project..." : "No dataset loaded yet. Go to Import to upload a file."}
            </div>
          )}
          {activeTab === "eda" && workingRows.length > 0 && (
            <div className="space-y-6">
              {backendOverview?.dominance?.findings?.length > 0 && (
                <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 text-sm text-amber-900 space-y-2">
                  <div className="font-semibold flex items-center gap-2"><AlertTriangle className="w-4 h-4" /> A single value dominates this file</div>
                  {backendOverview.dominance.findings.map((f) => (
                    <p key={f.column + f.label}>{f.message}</p>
                  ))}
                  <p className="text-xs text-amber-800">Check the source record before quoting any total that includes it.</p>
                </div>
              )}
              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <h3 className="font-semibold text-slate-900">Distribution Explorer</h3>
                  <select value={edaCol || defaultEdaCol} onChange={(e) => setEdaCol(e.target.value)} className="border border-slate-300 rounded px-2.5 py-1 text-sm max-w-full">
                    {cols.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                </div>
                {numericCols.includes(edaCol || defaultEdaCol) ? (
                  <>
                    <HistogramChart rows={workingRows} column={edaCol || defaultEdaCol} />
                    <NumericSummary rows={workingRows} column={edaCol || defaultEdaCol} />
                  </>
                ) : (
                  <BarCountChart rows={workingRows} column={edaCol || defaultEdaCol} />
                )}
              </div>

              {numericCols.length >= 2 && (
                <>
                  <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                      <h3 className="font-semibold text-slate-900">Scatter Plot</h3>
                      <div className="flex gap-2 text-xs">
                        <select value={scatterX} onChange={(e) => setScatterX(e.target.value)} className="border border-slate-300 rounded px-2 py-1">{numericCols.map((c) => <option key={c} value={c}>X: {c}</option>)}</select>
                        <select value={scatterY} onChange={(e) => setScatterY(e.target.value)} className="border border-slate-300 rounded px-2 py-1">{numericCols.map((c) => <option key={c} value={c}>Y: {c}</option>)}</select>
                        <select value={scatterG} onChange={(e) => setScatterG(e.target.value)} className="border border-slate-300 rounded px-2 py-1">
                          <option value="">No Grouping</option>
                          {cols.map((c) => <option key={c} value={c}>Color: {c}</option>)}
                        </select>
                      </div>
                    </div>
                    <ScatterPlot rows={workingRows} xCol={scatterX} yCol={scatterY} colorCol={scatterG || null} />
                  </div>

                  <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                    <h3 className="font-semibold text-slate-900 mb-3">Pearson Correlation Heatmap</h3>
                    <CorrelationHeatmap rows={workingRows} numericCols={numericCols} />
                  </div>
                </>
              )}
            </div>
          )}

          {/* STAGE 6: STATISTICAL TESTING */}
          {activeTab === "stats" && profile && (
            <div className="space-y-5">
              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
                <h3 className="font-semibold text-slate-900">Run Validated Statistical Procedure</h3>
                <select value={testType} onChange={(e) => setTestType(e.target.value)} className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm">
                  {TEST_OPTIONS.map((t) => <option key={t.value} value={t.value}>{t.label}</option>)}
                </select>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-sm">
                  {["descriptive", "normality"].includes(testType) && (
                    <select value={statParams.column} onChange={(e) => setStatParams({ ...statParams, column: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                      {cols.map((c) => <option key={c} value={c}>Column: {c}</option>)}
                    </select>
                  )}
                  {["welch_t", "student_t", "mann_whitney", "anova", "kruskal"].includes(testType) && (
                    <>
                      <select value={statParams.outcome} onChange={(e) => setStatParams({ ...statParams, outcome: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {numericCols.map((c) => <option key={c} value={c}>Outcome: {c}</option>)}
                      </select>
                      <select value={statParams.group} onChange={(e) => setStatParams({ ...statParams, group: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {cols.map((c) => <option key={c} value={c}>Group: {c}</option>)}
                      </select>
                    </>
                  )}
                  {["paired_t", "wilcoxon"].includes(testType) && (
                    <>
                      <select value={statParams.before} onChange={(e) => setStatParams({ ...statParams, before: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {numericCols.map((c) => <option key={c} value={c}>Before: {c}</option>)}
                      </select>
                      <select value={statParams.after} onChange={(e) => setStatParams({ ...statParams, after: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {numericCols.map((c) => <option key={c} value={c}>After: {c}</option>)}
                      </select>
                    </>
                  )}
                  {testType === "outliers" && (
                    <>
                      <select value={statParams.column} onChange={(e) => setStatParams({ ...statParams, column: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {numericCols.map((c) => <option key={c} value={c}>Column: {c}</option>)}
                      </select>
                      <select value={statParams.method || "iqr"} onChange={(e) => setStatParams({ ...statParams, method: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        <option value="iqr">IQR rule (1.5x)</option>
                        <option value="zscore">Z-score (3.0)</option>
                        <option value="modified_z">Modified Z / MAD (3.5)</option>
                      </select>
                    </>
                  )}
                  {testType === "chi_square" && (
                    <>
                      <select value={statParams.row} onChange={(e) => setStatParams({ ...statParams, row: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {cols.map((c) => <option key={c} value={c}>Row: {c}</option>)}
                      </select>
                      <select value={statParams.col} onChange={(e) => setStatParams({ ...statParams, col: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {cols.map((c) => <option key={c} value={c}>Col: {c}</option>)}
                      </select>
                    </>
                  )}
                  {testType === "correlation" && (
                    <>
                      <select value={statParams.x} onChange={(e) => setStatParams({ ...statParams, x: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {numericCols.map((c) => <option key={c} value={c}>X: {c}</option>)}
                      </select>
                      <select value={statParams.y} onChange={(e) => setStatParams({ ...statParams, y: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {numericCols.map((c) => <option key={c} value={c}>Y: {c}</option>)}
                      </select>
                      <select value={statParams.method} onChange={(e) => setStatParams({ ...statParams, method: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        <option value="pearson">Pearson r</option>
                        <option value="spearman">Spearman rho</option>
                        <option value="kendall">Kendall tau-b</option>
                      </select>
                    </>
                  )}
                  {["fisher", "epi_2x2"].includes(testType) && (
                    ["a", "b", "c", "d"].map((k) => (
                      <input key={k} type="number" min="0" value={statParams[k]} onChange={(e) => setStatParams({ ...statParams, [k]: e.target.value })} placeholder={k.toUpperCase()} className="border border-slate-300 rounded px-3 py-2" />
                    ))
                  )}
                  {testType === "diagnostic_2x2" && (
                    ["tp", "fp", "fn", "tn"].map((k) => (
                      <input key={k} type="number" min="0" value={statParams[k]} onChange={(e) => setStatParams({ ...statParams, [k]: e.target.value })} placeholder={k.toUpperCase()} className="border border-slate-300 rounded px-3 py-2" />
                    ))
                  )}
                  {testType === "roc" && (
                    <>
                      <select value={statParams.score} onChange={(e) => setStatParams({ ...statParams, score: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {numericCols.map((c) => <option key={c} value={c}>Score: {c}</option>)}
                      </select>
                      <select value={statParams.target} onChange={(e) => setStatParams({ ...statParams, target: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {cols.map((c) => <option key={c} value={c}>Binary Target: {c}</option>)}
                      </select>
                    </>
                  )}
                  {testType === "kaplan_meier" && (
                    <>
                      <select value={statParams.time} onChange={(e) => setStatParams({ ...statParams, time: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {numericCols.map((c) => <option key={c} value={c}>Time: {c}</option>)}
                      </select>
                      <select value={statParams.event} onChange={(e) => setStatParams({ ...statParams, event: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        {cols.map((c) => <option key={c} value={c}>Event (0/1): {c}</option>)}
                      </select>
                      <select value={statParams.group} onChange={(e) => setStatParams({ ...statParams, group: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                        <option value="">Overall (No Group)</option>
                        {cols.map((c) => <option key={c} value={c}>Group: {c}</option>)}
                      </select>
                    </>
                  )}
                  {testType === "cox_ph" && (
                    <div className="space-y-2">
                      <div className="flex flex-wrap gap-2">
                        <select value={statParams.time} onChange={(e) => setStatParams({ ...statParams, time: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                          {numericCols.map((c) => <option key={c} value={c}>Time: {c}</option>)}
                        </select>
                        <select value={statParams.event} onChange={(e) => setStatParams({ ...statParams, event: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                          {cols.map((c) => <option key={c} value={c}>Event (0/1): {c}</option>)}
                        </select>
                        <select value={statParams.ties || "breslow"} onChange={(e) => setStatParams({ ...statParams, ties: e.target.value })} className="border border-slate-300 rounded px-3 py-2">
                          <option value="breslow">Ties: Breslow</option>
                          <option value="efron">Ties: Efron</option>
                        </select>
                      </div>
                      <div className="text-xs text-slate-600">Covariates (adjusted hazard ratios):</div>
                      <div className="flex flex-wrap gap-2">
                        {cols.filter((c) => c !== statParams.time && c !== statParams.event).map((c) => {
                          const checked = (statParams.predictors || []).includes(c);
                          return (
                            <button
                              key={c}
                              type="button"
                              onClick={() => setStatParams({
                                ...statParams,
                                predictors: checked ? statParams.predictors.filter((x) => x !== c) : [...(statParams.predictors || []), c],
                              })}
                              className={`px-2.5 py-1 rounded border text-xs ${checked ? "bg-blue-600 text-white border-blue-600" : "bg-slate-50 border-slate-300 text-slate-700"}`}
                            >
                              {c}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>

                {["ols", "logit"].includes(testType) && (
                  <div className="space-y-2 text-xs">
                    <select value={statParams.outcome} onChange={(e) => setStatParams({ ...statParams, outcome: e.target.value })} className="border border-slate-300 rounded px-3 py-2 text-sm">
                      {cols.map((c) => <option key={c} value={c}>Outcome: {c}</option>)}
                    </select>
                    <div className="flex flex-wrap gap-2 mt-1">
                      {cols.filter((c) => c !== statParams.outcome).map((c) => {
                        const checked = statParams.predictors.includes(c);
                        return (
                          <button
                            key={c}
                            type="button"
                            onClick={() => setStatParams({
                              ...statParams,
                              predictors: checked ? statParams.predictors.filter((x) => x !== c) : [...statParams.predictors, c],
                            })}
                            className={`px-2.5 py-1 rounded border ${checked ? "bg-blue-600 text-white border-blue-600" : "bg-slate-50 border-slate-300 text-slate-700"}`}
                          >
                            {c}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div className="flex gap-2">
                  <button onClick={handleRunTest} disabled={busy} className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg text-sm font-medium">
                    Run Analysis
                  </button>
                  <button onClick={handleFdrAdjust} className="px-3 py-2 bg-slate-100 hover:bg-slate-200 rounded-lg text-sm">
                    Adjust Recorded p-values (BH-FDR)
                  </button>
                </div>
              </div>

              {latestResult && (
                <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                  <h3 className="font-semibold text-slate-900 mb-2">{latestResult.test_name || "Analysis Output"}</h3>
                  {String(latestResult.test_name || "").includes("Cox") ? (
                    <CoxResultTable result={latestResult} />
                  ) : (
                    <pre className="bg-slate-900 text-slate-100 rounded-lg p-4 text-xs overflow-x-auto max-h-80">{JSON.stringify(latestResult, null, 2)}</pre>
                  )}
                </div>
              )}

              {fdrResult && (
                <div className="bg-blue-50 border border-blue-200 rounded-xl p-4 text-xs">
                  <b>Benjamini-Hochberg FDR Adjustment:</b>
                  <pre className="mt-1 overflow-x-auto">{JSON.stringify(fdrResult, null, 2)}</pre>
                </div>
              )}

              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
                <h3 className="font-semibold text-slate-900 mb-2">Session Analysis Log ({analyses.length})</h3>
                {!analyses.length ? (
                  <p className="text-sm text-slate-400">No tests recorded yet.</p>
                ) : (
                  <ul className="divide-y divide-slate-100 text-xs">
                    {analyses.map((a, i) => (
                      <li key={i} className="py-2 flex items-center justify-between">
                        <span><b>{a.result?.test_name || a.test_type}</b> · p = {a.result?.p_value ?? a.result?.f_p_value ?? a.result?.llr_p_value ?? "N/A"}</span>
                        <span className="text-slate-400 font-mono">{a.result?.validation_status || ""}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          )}

          {/* STAGE 7: AI ANALYST */}
          {activeTab === "ai" && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <h3 className="font-semibold text-slate-900 flex items-center gap-2"><ShieldCheck className="w-5 h-5 text-emerald-600" /> AI Data Analyst (Privacy-First)</h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Default mode runs 100% locally with deterministic Python/JS narration. External Gemini calls send aggregated summaries only and require explicit consent.
                  </p>
                </div>
              </div>
              <form onSubmit={handleAskAI} className="space-y-3">
                <textarea
                  value={aiQuestion}
                  onChange={(e) => setAiQuestion(e.target.value)}
                  rows={2}
                  placeholder="Ask about data quality, missingness mechanisms, or interpreting your completed test results..."
                  className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
                {backendOnline && extAiReady && (
                  <div className="flex flex-wrap gap-4 text-xs text-slate-600 bg-slate-50 p-3 rounded-lg border border-slate-200">
                    <label className="inline-flex items-center gap-2">
                      <input type="checkbox" checked={useExtAi} onChange={(e) => setUseExtAi(e.target.checked)} />
                      Use server-side Gemini proxy
                    </label>
                    {useExtAi && (
                      <label className="inline-flex items-center gap-2 text-amber-800 font-medium">
                        <input type="checkbox" checked={userConsent} onChange={(e) => setUserConsent(e.target.checked)} />
                        I consent to sending aggregated summary metrics (no raw rows).
                      </label>
                    )}
                  </div>
                )}
                <button type="submit" disabled={busy || !activeId} className="px-4 py-2 bg-brand-900 hover:bg-slate-800 text-white rounded-lg text-sm font-medium">
                  Interpret
                </button>
              </form>
              <div className="space-y-3">
                {aiHistory.map((m, i) => (
                  <div key={i} className="border border-slate-200 rounded-lg p-3.5 text-sm space-y-1.5 bg-slate-50">
                    <div className="font-semibold text-slate-900">Q: {m.q}</div>
                    <div className={`whitespace-pre-wrap ${m.answered === false ? "text-amber-800" : "text-slate-700"}`}>{m.answer}</div>
                    <div className="text-[11px] text-slate-400">
                      Mode: {m.mode} · External data sent: {String(m.external_data_sent)}
                      {m.intent ? ` · Answered from: ${m.intent.replace(/_/g, " ")}` : ""}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* STAGE 8: PYTHON / R CODEGEN */}
          {activeTab === "code" && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex gap-2">
                  <button onClick={() => handleLoadCode("python")} className={`px-3 py-1.5 rounded-lg text-sm font-medium ${codeLang === "python" ? "bg-blue-600 text-white" : "bg-slate-100 text-slate-700"}`}>Python Script</button>
                  <button onClick={() => handleLoadCode("r")} className={`px-3 py-1.5 rounded-lg text-sm font-medium ${codeLang === "r" ? "bg-blue-600 text-white" : "bg-slate-100 text-slate-700"}`}>R Script</button>
                </div>
                <button
                  onClick={() => downloadBlob(codeText, codeLang === "python" ? "analysis_pipeline.py" : "analysis_pipeline.R")}
                  disabled={!codeText}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-brand-900 text-white rounded-lg text-xs font-medium disabled:opacity-40"
                >
                  <Download className="w-3.5 h-3.5" /> Download Script
                </button>
              </div>
              <pre className="bg-slate-900 text-emerald-300 rounded-lg p-4 text-xs overflow-x-auto max-h-[520px] font-mono">{codeText || "Select a project and click Python or R to generate reproducible code."}</pre>
            </div>
          )}

          {/* STAGE 9: REPORTS & EXPORT */}
          {activeTab === "report" && (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-3">
                <FileText className="w-8 h-8 text-red-600" />
                <h3 className="font-semibold text-slate-900">PDF Scientific Report</h3>
                <p className="text-xs text-slate-500">ReportLab PDF with quality breakdown, missingness chart, correlation heatmap, descriptives, and test tables.</p>
                {backendOnline && activeId ? (
                  <a href={api.reportUrl(activeId, "pdf")} className="inline-flex items-center gap-1.5 px-4 py-2 bg-red-600 hover:bg-red-700 text-white rounded-lg text-sm font-medium">
                    <Download className="w-4 h-4" /> Download PDF
                  </a>
                ) : (
                  <span className="text-xs text-amber-700 block">Requires connected FastAPI backend.</span>
                )}
              </div>

              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-3">
                <FileText className="w-8 h-8 text-blue-700" />
                <h3 className="font-semibold text-slate-900">Word (.docx) Report</h3>
                <p className="text-xs text-slate-500">Editable manuscript-ready DOCX report generated by python-docx with embedded diagnostic charts.</p>
                {backendOnline && activeId ? (
                  <a href={api.reportUrl(activeId, "docx")} className="inline-flex items-center gap-1.5 px-4 py-2 bg-blue-700 hover:bg-blue-800 text-white rounded-lg text-sm font-medium">
                    <Download className="w-4 h-4" /> Download DOCX
                  </a>
                ) : (
                  <span className="text-xs text-amber-700 block">Requires connected FastAPI backend.</span>
                )}
              </div>

              <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-3">
                <FileSpreadsheet className="w-8 h-8 text-emerald-600" />
                <h3 className="font-semibold text-slate-900">Cleaned Dataset CSV</h3>
                <p className="text-xs text-slate-500">Export the transformed working copy while preserving your immutable original upload.</p>
                {backendOnline && activeId ? (
                  <a href={api.exportCsvUrl(activeId)} className="inline-flex items-center gap-1.5 px-4 py-2 bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg text-sm font-medium">
                    <Download className="w-4 h-4" /> Download CSV
                  </a>
                ) : (
                  <button
                    onClick={() => downloadBlob(rowsToCsv(workingRows), "cleaned_dataset.csv", "text/csv")}
                    disabled={!workingRows.length}
                    className="inline-flex items-center gap-1.5 px-4 py-2 bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg text-sm font-medium disabled:opacity-40"
                  >
                    <Download className="w-4 h-4" /> Export Offline CSV
                  </button>
                )}
                {activeId && (
                  <>
                    <a href={api.changedCellsUrl(activeId)} download className="inline-flex items-center gap-1.5 px-4 py-2 bg-slate-700 hover:bg-slate-800 text-white rounded-lg text-sm font-medium">
                      <Download className="w-4 h-4" /> Changed cells log (CSV)
                    </a>
                    <a href={api.qualityReportUrl(activeId)} download className="inline-flex items-center gap-1.5 px-4 py-2 bg-slate-700 hover:bg-slate-800 text-white rounded-lg text-sm font-medium">
                      <Download className="w-4 h-4" /> Quality report (CSV)
                    </a>
                  </>
                )}
              </div>
            </div>
          )}

          {!profile && activeTab !== "import" && activeTab !== "ai" && activeTab !== "code" && activeTab !== "report" && (
            <div className="bg-white rounded-xl border border-dashed border-slate-300 p-10 text-center text-sm text-slate-500">
              No dataset loaded yet. Go to <b>Import</b> to upload a CSV, TSV, or Excel file.
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
