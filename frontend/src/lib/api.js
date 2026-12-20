/**
 * Data Analysis Studio v2.3 - FastAPI Backend Client
 * Automatically resolves base URL from VITE_API_URL or Vite /api proxy.
 */
const BASE = (import.meta.env?.VITE_API_URL || "").replace(/\/$/, "");

async function req(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore parse failure
    }
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return res;
}

export const api = {
  async health() {
    const r = await req("/api/health");
    return r.json();
  },
  async listExcelSheets(file) {
    const fd = new FormData();
    fd.append("file", file);
    const r = await req("/api/excel/sheets", { method: "POST", body: fd });
    return r.json();
  },
  async listProjects() {
    const r = await req("/api/projects");
    return r.json();
  },
  async createProject(name, description = "") {
    const r = await req("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description }),
    });
    return r.json();
  },
  async renameProject(id, name, description = "") {
    const r = await req(`/api/projects/${id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description }),
    });
    return r.json();
  },
  async duplicateProject(id) {
    const r = await req(`/api/projects/${id}/duplicate`, { method: "POST" });
    return r.json();
  },
  async deleteProject(id) {
    const r = await req(`/api/projects/${id}`, { method: "DELETE" });
    return r.json();
  },
  async importDataset(id, file, sheetName = null) {
    const fd = new FormData();
    fd.append("file", file);
    if (sheetName) fd.append("sheet_name", sheetName);
    const r = await req(`/api/projects/${id}/import`, { method: "POST", body: fd });
    return r.json();
  },
  async getRows(id, limit = 5000) {
    const r = await req(`/api/projects/${id}/rows?limit=${limit}`);
    return r.json();
  },
  async getLabelSuggestions(id, column = null) {
    const q = column ? `?column=${encodeURIComponent(column)}` : "";
    const r = await req(`/api/projects/${id}/standardize/suggestions${q}`);
    return r.json();
  },
  async getOverview(id) {
    const r = await req(`/api/projects/${id}/overview`);
    return r.json();
  },
  async addCleaningStep(id, step) {
    const r = await req(`/api/projects/${id}/clean`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(step),
    });
    return r.json();
  },
  async undoCleaningStep(id) {
    const r = await req(`/api/projects/${id}/clean/undo`, { method: "POST" });
    return r.json();
  },
  async resetCleaning(id) {
    const r = await req(`/api/projects/${id}/clean/reset`, { method: "POST" });
    return r.json();
  },
  async runMice(id, columns = null) {
    const r = await req(`/api/projects/${id}/impute/mice`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ columns }),
    });
    return r.json();
  },
  async runStats(id, test_type, params) {
    const r = await req(`/api/projects/${id}/stats`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ test_type, params }),
    });
    return r.json();
  },
  async listAnalyses(id) {
    const r = await req(`/api/projects/${id}/analyses`);
    return r.json();
  },
  async deleteAnalysis(id, index) {
    const r = await req(`/api/projects/${id}/analyses/${index}`, { method: "DELETE" });
    return r.json();
  },
  async adjustPvalues(pvalues, method = "fdr_bh") {
    const r = await req("/api/stats/adjust-pvalues", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pvalues, method }),
    });
    return r.json();
  },
  async getCodegen(id, lang) {
    const r = await req(`/api/projects/${id}/codegen/${lang}`);
    return r.text();
  },
  async askAI(id, question, use_external_llm = false, user_consented = false) {
    const r = await req(`/api/projects/${id}/ai`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, use_external_llm, user_consented }),
    });
    return r.json();
  },
  async previewCrossCheck(id, spec) {
    const r = await req(`/api/projects/${id}/cross/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec),
    });
    return r.json();
  },
  async previewRecipe(id, steps) {
    const r = await req(`/api/projects/${id}/recipe/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ steps }),
    });
    return r.json();
  },
  async applyRecipe(id, steps) {
    const r = await req(`/api/projects/${id}/recipe/apply`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ steps }),
    });
    return r.json();
  },
  recipeUrl(id) {
    return `${BASE}/api/projects/${id}/recipe`;
  },
  async getCleaningChecklist(id) {
    const r = await req(`/api/projects/${id}/cleaning-checklist`);
    return r.json();
  },
  async getNumbersPreview(id) {
    const r = await req(`/api/projects/${id}/numbers/preview`);
    return r.json();
  },
  async getColumnValues(id, column, limit = 300) {
    const r = await req(`/api/projects/${id}/values?column=${encodeURIComponent(column)}&limit=${limit}`);
    return r.json();
  },
  async previewLabelMapping(id, column, mapping, ignore_case = false) {
    const r = await req(`/api/projects/${id}/label-mapping/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ column, mapping, ignore_case }),
    });
    return r.json();
  },
  async getDatePreview(id, column) {
    const r = await req(`/api/projects/${id}/dates/preview?column=${encodeURIComponent(column)}`);
    return r.json();
  },
  async getRangeSuggestions(id) {
    const r = await req(`/api/projects/${id}/range/suggestions`);
    return r.json();
  },
  async previewRangeRules(id, rules) {
    const r = await req(`/api/projects/${id}/range/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rules }),
    });
    return r.json();
  },
  reportUrl(id, fmt) {
    return `${BASE}/api/projects/${id}/report/${fmt}`;
  },
  exportCsvUrl(id) {
    return `${BASE}/api/projects/${id}/export/csv`;
  },
  changedCellsUrl(id) {
    return `${BASE}/api/projects/${id}/export/changes.csv`;
  },
  qualityReportUrl(id) {
    return `${BASE}/api/projects/${id}/export/quality.csv`;
  },
};
