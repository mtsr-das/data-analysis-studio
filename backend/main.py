"""
Data Analysis Studio v2.2 - FastAPI Backend Server
22 REST endpoints covering Excel sheet discovery, file import, profiling,
quality scoring, reproducible cleaning with undo/reset, Little's MCAR & MICE,
SciPy/statsmodels testing, p-value adjustment, Python/R codegen,
ReportLab PDF / python-docx DOCX exports with temp-file cleanup, SQLite persistence, and secure AI proxy.
"""
from __future__ import annotations
import io
import os
import re
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from .data_engine import (
    MAX_UPLOAD_BYTES, import_dataset, list_excel_sheets, profile_dataset,
    assess_data_quality, detect_outliers, run_pipeline,
)
from .missing_data import analyze_missing_data, mice_impute
from .stats_engine import (
    descriptive_numeric, frequency_table, crosstab_table, test_normality,
    two_sample_ttest, paired_ttest, mann_whitney_u, wilcoxon_signed_rank,
    one_way_anova, kruskal_wallis, chi_square_test, fisher_exact_2x2,
    correlation_analysis, linear_regression, logistic_regression,
    epi_2x2_measures, diagnostic_2x2, roc_analysis, kaplan_meier, cox_ph_regression,
    adjust_pvalues, recommend_statistical_test,
)
from .codegen_engine import generate_python_script, generate_r_script
from .report_engine import generate_pdf_report, generate_docx_report
from .database import StudioDatabase
from .ai_proxy import local_deterministic_interpret, call_external_llm_proxy

app = FastAPI(title="Data Analysis Studio v2.2 API", version="2.2.0")
ALLOWED_ORIGINS = os.environ.get("DAS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOWED_ORIGINS if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)

DB = StudioDatabase(os.environ.get("DAS_DB_PATH", "data_analysis_studio.db"))


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")[:60] or "Report"


async def _read_upload_bounded(file: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read UploadFile in 1 MB chunks, enforcing max_bytes before exhausting memory."""
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _cleanup_file(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _load_working_df(project_id: str) -> tuple[Dict[str, Any], pd.DataFrame, List[Dict[str, Any]]]:
    proj = DB.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    if not proj["raw_csv"]:
        raise HTTPException(status_code=400, detail="Project has no dataset uploaded.")
    raw_df = pd.read_csv(io.StringIO(proj["raw_csv"]))
    working_df, log = run_pipeline(raw_df, proj["cleaning_steps"])
    return proj, working_df, log


def build_analyses_spec(analyses_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    analyses_spec: List[Dict[str, Any]] = []
    for rec in analyses_records:
        tt = rec.get("test_type")
        pr = dict(rec.get("params", {}))
        if tt in {"student_t", "welch_t"}:
            analyses_spec.append({"type": "ttest", "outcome": pr["outcome"], "group": pr["group"], "equal_var": tt == "student_t"})
        elif tt == "paired_t":
            analyses_spec.append({"type": "paired_ttest", "before": pr["before"], "after": pr["after"]})
        elif tt in {
            "descriptive", "frequency", "crosstab", "normality",
            "mann_whitney", "wilcoxon", "anova", "kruskal", "chi_square",
            "fisher", "correlation", "ols", "logit", "epi_2x2",
            "diagnostic_2x2", "roc", "kaplan_meier", "cox_ph",
        }:
            analyses_spec.append({"type": tt, **pr})
    return analyses_spec


class ProjectCreate(BaseModel):
    name: str
    description: str = ""


class ProjectRename(BaseModel):
    name: str
    description: str = ""


class OverridesPayload(BaseModel):
    overrides: Dict[str, str]


class CleaningStepPayload(BaseModel):
    op: str
    column: Optional[str] = None
    params: Dict[str, Any] = {}


class TestPayload(BaseModel):
    test_type: str
    params: Dict[str, Any] = {}


class PAdjustPayload(BaseModel):
    pvalues: List[float]
    method: str = "fdr_bh"


class MicePayload(BaseModel):
    columns: Optional[List[str]] = None
    random_state: int = 42
    max_iter: int = 10


class AIQuestionPayload(BaseModel):
    question: str
    use_external_llm: bool = False
    user_consented: bool = False


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "version": "2.2.0", "external_ai_configured": bool(os.environ.get("GEMINI_API_KEY"))}


@app.post("/api/excel/sheets")
async def get_excel_sheets(file: UploadFile = File(...)):
    content = await _read_upload_bounded(file)
    safe_name = os.path.basename(file.filename or "workbook.xlsx")
    _, ext = os.path.splitext(safe_name.lower())
    if ext not in {".xlsx", ".xls"}:
        raise HTTPException(status_code=400, detail="Only .xlsx and .xls workbooks support sheet listing.")
    try:
        return {"filename": safe_name, "sheets": list_excel_sheets(content, ext)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/projects")
def list_projects():
    return {"projects": DB.list_projects()}


@app.post("/api/projects")
def create_project(payload: ProjectCreate):
    return DB.create_project(payload.name, payload.description)


@app.put("/api/projects/{project_id}")
def rename_project(project_id: str, payload: ProjectRename):
    if not DB.get_project(project_id):
        raise HTTPException(status_code=404, detail="Project not found.")
    DB.rename_project(project_id, payload.name, payload.description)
    return DB.get_project(project_id)


@app.post("/api/projects/{project_id}/duplicate")
def duplicate_project(project_id: str):
    try:
        return DB.duplicate_project(project_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Project not found.")


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str):
    if not DB.delete_project(project_id):
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"deleted": True}


@app.put("/api/projects/{project_id}/overrides")
def update_overrides(project_id: str, payload: OverridesPayload):
    if not DB.get_project(project_id):
        raise HTTPException(status_code=404, detail="Project not found.")
    DB.update_overrides(project_id, payload.overrides)
    return {"overrides": payload.overrides}


@app.post("/api/projects/{project_id}/import")
async def upload_dataset(project_id: str, file: UploadFile = File(...), sheet_name: Optional[str] = Form(None)):
    proj = DB.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    content = await _read_upload_bounded(file)
    try:
        df, meta = import_dataset(content, file.filename or "dataset.csv", sheet_name=sheet_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    DB.save_raw_dataset(project_id, meta["filename"], df.to_csv(index=False), selected_sheet=meta.get("selected_sheet"))
    return {"meta": meta, "profile": profile_dataset(df), "quality": assess_data_quality(df)}


@app.get("/api/projects/{project_id}/overview")
def project_overview(project_id: str):
    proj, df, log = _load_working_df(project_id)
    return {
        "project": {
            "id": proj["id"], "name": proj["name"], "description": proj["description"],
            "raw_filename": proj["raw_filename"], "analysis_count": len(proj["analyses"]),
            "report_count": len(proj["reports"]),
        },
        "profile": profile_dataset(df, proj["overrides"]),
        "quality": assess_data_quality(df),
        "missing": analyze_missing_data(df),
        "cleaning_log": log,
    }


@app.get("/api/projects/{project_id}/export/csv")
def export_clean_csv(project_id: str):
    proj, df, _ = _load_working_df(project_id)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    fname = f"{_safe_filename(proj['name'])}_cleaned.csv"
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.post("/api/projects/{project_id}/clean")
def add_cleaning_step(project_id: str, step: CleaningStepPayload):
    proj = DB.get_project(project_id)
    if not proj or not proj["raw_csv"]:
        raise HTTPException(status_code=404, detail="Project or dataset not found.")
    steps = proj["cleaning_steps"] + [step.model_dump()]
    raw_df = pd.read_csv(io.StringIO(proj["raw_csv"]))
    try:
        working_df, log = run_pipeline(raw_df, steps)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    DB.update_pipeline(project_id, steps)
    return {"cleaning_log": log, "n_rows": len(working_df), "n_cols": len(working_df.columns)}


@app.post("/api/projects/{project_id}/clean/undo")
def undo_cleaning_step(project_id: str):
    proj = DB.get_project(project_id)
    if not proj or not proj["raw_csv"]:
        raise HTTPException(status_code=404, detail="Project or dataset not found.")
    steps = list(proj["cleaning_steps"])
    if not steps:
        raise HTTPException(status_code=400, detail="No cleaning steps to undo.")
    removed = steps.pop()
    raw_df = pd.read_csv(io.StringIO(proj["raw_csv"]))
    working_df, log = run_pipeline(raw_df, steps)
    DB.update_pipeline(project_id, steps)
    return {"removed_step": removed, "cleaning_log": log, "n_rows": len(working_df), "n_cols": len(working_df.columns)}


@app.post("/api/projects/{project_id}/clean/reset")
def reset_cleaning_pipeline(project_id: str):
    proj = DB.get_project(project_id)
    if not proj or not proj["raw_csv"]:
        raise HTTPException(status_code=404, detail="Project or dataset not found.")
    raw_df = pd.read_csv(io.StringIO(proj["raw_csv"]))
    DB.update_pipeline(project_id, [])
    return {"cleaning_log": [], "n_rows": len(raw_df), "n_cols": len(raw_df.columns)}


@app.post("/api/projects/{project_id}/impute/mice")
def run_mice_imputation(project_id: str, payload: MicePayload):
    proj, df, _ = _load_working_df(project_id)
    try:
        imputed_df = mice_impute(df, columns=payload.columns, random_state=payload.random_state, max_iter=payload.max_iter)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    before_miss = int(df.isna().sum().sum())
    after_miss = int(imputed_df.isna().sum().sum())
    return {
        "missing_before": before_miss, "missing_after": after_miss,
        "cells_imputed": before_miss - after_miss,
        "preview": imputed_df.head(20).where(pd.notna(imputed_df.head(20)), None).to_dict(orient="records"),
    }


@app.get("/api/projects/{project_id}/analyses")
def list_analyses(project_id: str):
    proj = DB.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"analyses": proj["analyses"], "reports": proj["reports"]}


@app.delete("/api/projects/{project_id}/analyses/{index}")
def delete_analysis(project_id: str, index: int):
    try:
        DB.delete_analysis(project_id, index)
        return {"deleted": index}
    except KeyError:
        raise HTTPException(status_code=404, detail="Project not found.")
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/stats/adjust-pvalues")
def multiple_comparison_adjust(payload: PAdjustPayload):
    if not payload.pvalues:
        raise HTTPException(status_code=400, detail="Provide at least one p-value.")
    try:
        return adjust_pvalues(payload.pvalues, method=payload.method)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/projects/{project_id}/stats")
def run_stat_test(project_id: str, payload: TestPayload):
    proj, df, _ = _load_working_df(project_id)
    tt, p = payload.test_type, payload.params
    dispatch = {
        "descriptive": lambda: descriptive_numeric(df, p["column"]),
        "frequency": lambda: frequency_table(df, p["column"]),
        "crosstab": lambda: crosstab_table(df, p["row"], p["col"]),
        "normality": lambda: test_normality(df, p["column"]),
        "student_t": lambda: two_sample_ttest(df, p["outcome"], p["group"], equal_var=True),
        "welch_t": lambda: two_sample_ttest(df, p["outcome"], p["group"], equal_var=False),
        "paired_t": lambda: paired_ttest(df, p["before"], p["after"]),
        "mann_whitney": lambda: mann_whitney_u(df, p["outcome"], p["group"], bool(p.get("continuity", True))),
        "wilcoxon": lambda: wilcoxon_signed_rank(df, p["before"], p["after"], bool(p.get("continuity", True))),
        "anova": lambda: one_way_anova(df, p["outcome"], p["group"]),
        "kruskal": lambda: kruskal_wallis(df, p["outcome"], p["group"]),
        "chi_square": lambda: chi_square_test(df, p["row"], p["col"], bool(p.get("yates", True))),
        "fisher": lambda: fisher_exact_2x2(int(p["a"]), int(p["b"]), int(p["c"]), int(p["d"])),
        "correlation": lambda: correlation_analysis(df, p["x"], p["y"], p.get("method", "pearson")),
        "ols": lambda: linear_regression(df, p["outcome"], p["predictors"]),
        "logit": lambda: logistic_regression(df, p["outcome"], p["predictors"]),
        "epi_2x2": lambda: epi_2x2_measures(int(p["a"]), int(p["b"]), int(p["c"]), int(p["d"])),
        "diagnostic_2x2": lambda: diagnostic_2x2(int(p["tp"]), int(p["fp"]), int(p["fn"]), int(p["tn"])),
        "roc": lambda: roc_analysis(df, p["score"], p["target"]),
        "kaplan_meier": lambda: kaplan_meier(df, p["time"], p["event"], p.get("group")),
        "cox_ph": lambda: cox_ph_regression(df, p["time"], p["event"], p["predictors"], ties=p.get("ties", "breslow")),
        "outliers": lambda: detect_outliers(df, p["column"], p.get("method", "iqr"), p.get("threshold")),
        "recommend": lambda: recommend_statistical_test(**p),
    }
    if tt not in dispatch:
        raise HTTPException(status_code=400, detail=f"Unsupported test_type '{tt}'.")
    try:
        res = dispatch[tt]()
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    DB.append_analysis(project_id, {"test_type": tt, "params": p, "result": res})
    return res


@app.get("/api/projects/{project_id}/codegen/{lang}")
def codegen(project_id: str, lang: str):
    proj = DB.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    fn = proj["raw_filename"] or "dataset.csv"
    analyses_spec = build_analyses_spec(proj["analyses"])
    if lang == "python":
        return PlainTextResponse(generate_python_script(fn, proj["cleaning_steps"], analyses_spec, sheet_name=proj.get("selected_sheet")))
    if lang == "r":
        return PlainTextResponse(generate_r_script(fn, proj["cleaning_steps"], analyses_spec, sheet_name=proj.get("selected_sheet")))
    raise HTTPException(status_code=400, detail="lang must be 'python' or 'r'.")


@app.post("/api/projects/{project_id}/ai")
def ai_interpret(project_id: str, payload: AIQuestionPayload):
    proj, df, _ = _load_working_df(project_id)
    profile = profile_dataset(df, proj["overrides"])
    quality = assess_data_quality(df)
    missing = analyze_missing_data(df)
    completed = [a["result"] for a in proj["analyses"]]
    if payload.use_external_llm:
        try:
            agg = {
                "profile": {
                    **profile,
                    "columns": [
                        {k: v for k, v in c.items() if k != "mode" or c.get("variable_type") in {"continuous", "discrete"}}
                        for c in profile.get("columns", [])
                    ],
                },
                "quality": quality,
                "missing_summary": {"overall_pct": missing["overall_missing_pct"], "mcar": missing["littles_mcar"]},
                "completed_analyses": completed[-6:],
            }
            return call_external_llm_proxy(payload.question, agg, payload.user_consented)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
    return local_deterministic_interpret(payload.question, profile, quality, missing, completed)


@app.get("/api/projects/{project_id}/report/{fmt}")
def export_report(project_id: str, fmt: str, background_tasks: BackgroundTasks):
    if fmt not in {"pdf", "docx"}:
        raise HTTPException(status_code=400, detail="fmt must be 'pdf' or 'docx'.")
    proj, df, log = _load_working_df(project_id)
    profile = profile_dataset(df, proj["overrides"])
    quality = assess_data_quality(df)
    missing = analyze_missing_data(df)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    descriptives = [descriptive_numeric(df, c) for c in num_cols[:12]]
    stat_results = [a["result"] for a in proj["analyses"]]
    plot_col = num_cols[0] if num_cols else None
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f".{fmt}")
    tmp.close()
    background_tasks.add_task(_cleanup_file, tmp.name)
    safe_base = _safe_filename(proj["name"])
    try:
        if fmt == "pdf":
            generate_pdf_report(tmp.name, proj["name"], "Medical Research", df, profile, quality, missing, log, descriptives, stat_results, plot_col)
            DB.append_report(project_id, {"format": fmt, "generated_at": datetime.now(timezone.utc).isoformat()})
            return FileResponse(tmp.name, media_type="application/pdf", filename=f"{safe_base}_Report.pdf")
        generate_docx_report(tmp.name, proj["name"], "Medical Research", df, profile, quality, missing, log, descriptives, stat_results, plot_col)
        DB.append_report(project_id, {"format": fmt, "generated_at": datetime.now(timezone.utc).isoformat()})
        return FileResponse(tmp.name, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document", filename=f"{safe_base}_Report.docx")
    except Exception:
        _cleanup_file(tmp.name)
        raise


# --- Deployment: serve the built frontend from the same service ---
# Added for single-service hosting (Render). No API behaviour changes.
from fastapi.staticfiles import StaticFiles  # noqa: E402

_DIST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend", "dist"
)
if os.path.isdir(_DIST_DIR):
    app.mount("/", StaticFiles(directory=_DIST_DIR, html=True), name="frontend")
