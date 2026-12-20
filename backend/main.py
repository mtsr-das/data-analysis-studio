"""
Data Analysis Studio v2.3 - FastAPI Backend Server
22 REST endpoints covering Excel sheet discovery, file import, profiling,
quality scoring, reproducible cleaning with undo/reset, Little's MCAR & MICE,
SciPy/statsmodels testing, p-value adjustment, Python/R codegen,
ReportLab PDF / python-docx DOCX exports with temp-file cleanup, SQLite persistence, and secure AI proxy.
"""
from __future__ import annotations
import csv
import io
import json
import os
import re
import secrets
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import pandas as pd
from contextvars import ContextVar
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from .data_engine import (
    MAX_UPLOAD_BYTES, import_dataset, list_excel_sheets, profile_dataset,
    assess_data_quality, detect_outliers, detect_dominant_values, run_pipeline,
    column_value_counts, detect_date_formats, preview_label_mapping,
    preview_range_rules, suggest_range_rules,
)
from .labels import suggest_label_merges, build_mapping
from .missing_data import analyze_missing_data, mice_impute, mice_impute_detailed
from .stats_engine import (
    descriptive_numeric, frequency_table, crosstab_table, test_normality,
    two_sample_ttest, paired_ttest, mann_whitney_u, wilcoxon_signed_rank,
    one_way_anova, kruskal_wallis, chi_square_test, fisher_exact_2x2,
    correlation_analysis, linear_regression, logistic_regression,
    epi_2x2_measures, diagnostic_2x2, roc_analysis, kaplan_meier, cox_ph_regression,
    adjust_pvalues, recommend_statistical_test,
)
from .checklist import build_cleaning_checklist, preview_numbers
from .data_engine import cross_check_frame, diff_frames, preview_cross_check
from .codegen_engine import generate_python_script, generate_r_script
from .report_engine import generate_pdf_report, generate_docx_report
from .database import StudioDatabase
from .ai_proxy import local_deterministic_interpret, call_external_llm_proxy

app = FastAPI(title="Data Analysis Studio v2.3 API", version="2.3.0")
ALLOWED_ORIGINS = os.environ.get("DAS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOWED_ORIGINS if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)

OWNER_COOKIE = "das_owner"
_VALID_OWNER = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
_owner_ctx: ContextVar[str] = ContextVar("das_owner", default="")


class _ScopedDatabase(StudioDatabase):
    """StudioDatabase that always acts as the caller's own owner token.

    A visitor only ever sees, opens, changes or deletes the projects created in
    their own browser. Nothing is shared between visitors.
    """

    def list_projects(self, owner=None):  # type: ignore[override]
        return super().list_projects(_owner_ctx.get())

    def get_project(self, pid, owner=None):  # type: ignore[override]
        return super().get_project(pid, _owner_ctx.get())

    def create_project(self, name, description="", owner=None):  # type: ignore[override]
        return super().create_project(name, description, _owner_ctx.get())

    def delete_project(self, pid, owner=None):  # type: ignore[override]
        return super().delete_project(pid, _owner_ctx.get())

    def duplicate_project(self, pid, new_name=None, owner=None):  # type: ignore[override]
        return super().duplicate_project(pid, new_name, _owner_ctx.get())


DB = _ScopedDatabase(os.environ.get("DAS_DB_PATH", "data_analysis_studio.db"))


@app.middleware("http")
async def _owner_middleware(request: Request, call_next):
    """Give every browser a private owner token; never reuse someone else's."""
    token = request.cookies.get(OWNER_COOKIE, "")
    issue_new = not bool(_VALID_OWNER.match(token or ""))
    if issue_new:
        token = secrets.token_urlsafe(24)
    _owner_ctx.set(token)
    response = await call_next(request)
    if issue_new:
        response.set_cookie(
            OWNER_COOKIE, token, max_age=60 * 60 * 24 * 365, httponly=True,
            samesite="lax", path="/",
        )
    return response


def _records_json(frame: pd.DataFrame, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """DataFrame -> JSON-safe records (NaN becomes null, timestamps become ISO strings)."""
    head = frame.head(limit) if limit else frame
    clean: List[Dict[str, Any]] = []
    for rec in head.to_dict(orient="records"):
        row: Dict[str, Any] = {}
        for k, v in rec.items():
            if v is None or (isinstance(v, float) and pd.isna(v)) or (not isinstance(v, (str, int, float, bool)) and pd.isna(v)):
                row[str(k)] = None
            elif isinstance(v, (pd.Timestamp, datetime)):
                row[str(k)] = v.isoformat()
            elif isinstance(v, (int, float, str, bool)):
                row[str(k)] = v
            else:
                row[str(k)] = str(v)
        clean.append(row)
    return clean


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


def _report_numeric_columns(df: pd.DataFrame) -> List[str]:
    """Numeric columns that actually hold numbers.

    An all-empty column is stored as float64 by pandas but has nothing to
    summarise; asking for its mean raised a ValueError and took the whole
    report down with an HTTP 500.
    """
    out: List[str] = []
    for c in df.select_dtypes(include=["number"]).columns:
        if int(df[c].notna().sum()) >= 2:
            out.append(c)
    return out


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


class CrossCheckPayload(BaseModel):
    output: str
    quantity: str
    price: str
    discount: Optional[str] = None
    tolerance: float = 0.01
    action: str = "flag"


class RecipePayload(BaseModel):
    steps: List[Dict[str, Any]] = []


class LabelMappingPreviewPayload(BaseModel):
    column: str
    mapping: Dict[str, Any] = {}
    ignore_case: bool = False


class RangePreviewPayload(BaseModel):
    rules: List[Dict[str, Any]] = []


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
    return {"status": "ok", "version": "2.3.0", "external_ai_configured": bool(os.environ.get("GEMINI_API_KEY"))}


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
async def upload_dataset(project_id: str, background: BackgroundTasks, file: UploadFile = File(...), sheet_name: Optional[str] = Form(None)):
    proj = DB.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    content = await _read_upload_bounded(file)
    try:
        df, meta = import_dataset(content, file.filename or "dataset.csv", sheet_name=sheet_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    DB.save_raw_dataset(project_id, meta["filename"], df.to_csv(index=False), selected_sheet=meta.get("selected_sheet"))
    DB.clear_changed_cells(project_id)
    DB.clear_overview_cache(project_id)
    background.add_task(_warm_overview, project_id)
    return {"meta": meta, "profile": profile_dataset(df), "quality": assess_data_quality(df)}


_RAW_QUALITY_CACHE: Dict[str, Any] = {}


def _pipeline_signature(steps: List[Dict[str, Any]]) -> str:
    import hashlib
    return hashlib.sha1(json.dumps(steps, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _warm_overview(project_id: str) -> None:
    """Build and store the overview payload in the background after a change.

    The first screen after an import or a cleaning step should not pay for the
    analysis, and on a slow instance that cost is tens of seconds.
    """
    try:
        proj = DB.get_project(project_id)
        if not proj or not proj["raw_csv"]:
            return
        signature = _pipeline_signature(proj["cleaning_steps"])
        cached_hash, cached_json = DB.get_overview_cache(project_id)
        if cached_hash == signature and cached_json:
            return
        _load_and_cache_overview(project_id, signature)
    except Exception:
        pass


def _load_and_cache_overview(project_id: str, signature: str) -> Optional[Dict[str, Any]]:
    proj, df, log = _load_working_df(project_id)
    quality = assess_data_quality(df)
    raw_quality = quality
    if proj["cleaning_steps"] and proj["raw_csv"]:
        import hashlib
        raw_key = hashlib.sha1(proj["raw_csv"].encode("utf-8")).hexdigest()
        cached_raw = _RAW_QUALITY_CACHE.get(raw_key)
        if cached_raw is not None:
            raw_quality = cached_raw
        else:
            try:
                raw_df = pd.read_csv(io.StringIO(proj["raw_csv"]))
                raw_quality = assess_data_quality(raw_df)
            except Exception:
                raw_quality = quality
            if len(_RAW_QUALITY_CACHE) > 16:
                _RAW_QUALITY_CACHE.clear()
            _RAW_QUALITY_CACHE[raw_key] = raw_quality
    payload = {
        "project": {
            "id": proj["id"], "name": proj["name"], "description": proj["description"],
            "raw_filename": proj["raw_filename"], "analysis_count": len(proj["analyses"]),
            "report_count": len(proj["reports"]), "cleaning_step_count": len(proj["cleaning_steps"]),
        },
        "profile": profile_dataset(df, proj["overrides"]),
        "quality": quality,
        "quality_raw": raw_quality,
        "dominance": detect_dominant_values(df),
        "missing": analyze_missing_data(df),
        "cleaning_log": log,
    }
    try:
        DB.set_overview_cache(project_id, signature, json.dumps(jsonable_encoder(payload), default=str))
    except Exception:
        pass
    return payload


@app.get("/api/projects/{project_id}/overview")
def project_overview(project_id: str):
    # Opening a project is the most repeated call in the app. The whole payload is
    # derived from (raw data + cleaning steps), so keep it and only recompute when
    # the pipeline actually changes. Apply, undo, reset and import invalidate it and
    # warm it again in the background.
    proj_row = DB.get_project(project_id)
    if not proj_row:
        raise HTTPException(status_code=404, detail="Project not found.")
    signature = _pipeline_signature(proj_row["cleaning_steps"])
    cached_hash, cached_json = DB.get_overview_cache(project_id)
    if cached_hash == signature and cached_json:
        try:
            return json.loads(cached_json)
        except ValueError:
            pass
    payload = _load_and_cache_overview(project_id, signature)
    if payload is None:
        raise HTTPException(status_code=404, detail="Project or dataset not found.")
    return payload


@app.get("/api/projects/{project_id}/rows")
def project_rows(project_id: str, limit: int = 5000):
    """Working dataset as JSON rows so a reopened project can draw its charts."""
    proj, df, _ = _load_working_df(project_id)
    limit = max(1, min(limit, 50000))
    clean = _records_json(df, limit)
    return {"rows": clean, "columns": [str(c) for c in df.columns], "n_rows": int(len(df)), "truncated": bool(len(df) > limit)}


@app.get("/api/projects/{project_id}/standardize/suggestions")
def standardization_suggestions(project_id: str, column: Optional[str] = None, max_groups: int = 40):
    """Propose label merges. Nothing is changed until the user accepts a group."""
    proj, df, _ = _load_working_df(project_id)
    columns = [column] if column and column in df.columns else [
        c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
    ]
    reports = []
    for col in columns:
        rep = suggest_label_merges(df[col], col)
        if rep["groups"] or rep["multi_value_labels"]:
            reports.append(rep)
    return {"columns": reports, "note": "Nothing is merged until you accept a group."}


@app.get("/api/projects/{project_id}/numbers/preview")
def numbers_preview(project_id: str):
    """Columns that hold numbers as text, and what converting them would do."""
    proj, df, _ = _load_working_df(project_id)
    return {"columns": preview_numbers(df),
            "note": "Nothing is converted until you press the button for that column."}


@app.get("/api/projects/{project_id}/cleaning-checklist")
def cleaning_checklist(project_id: str):
    """The twelve ordered cleaning steps, diagnosed against this project.

    Read-only: it never adds a cleaning step. Every count comes from the
    current working dataset, so it works on any file the user loads.
    """
    proj, df, _ = _load_working_df(project_id)
    raw_df = None
    if proj.get("raw_csv"):
        try:
            raw_df = pd.read_csv(io.StringIO(proj["raw_csv"]))
        except Exception:
            raw_df = None
    return build_cleaning_checklist(df, raw_df, proj)


@app.post("/api/projects/{project_id}/cross/preview")
def cross_preview(project_id: str, payload: CrossCheckPayload):
    """Count the rows where a dependent column disagrees with its formula."""
    proj, df, _ = _load_working_df(project_id)
    spec = payload.model_dump()
    try:
        return preview_cross_check(df, spec)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


RECIPE_OPS = {
    "drop_duplicates", "drop_column", "rename_column", "trim_whitespace", "standardize_case",
    "standardize_labels", "label_mapping", "parse_dates", "replace_value", "impute",
    "listwise_delete", "filter_range", "exclude_rows", "transform", "recode", "cast_type",
    "sort", "range_rules", "cross_check",
}


def _recipe_split(df: pd.DataFrame, steps: List[Dict[str, Any]]):
    """Split a saved recipe into the steps this file can run and the ones it cannot."""
    will: List[Dict[str, Any]] = []
    skip: List[Dict[str, Any]] = []
    for idx, step in enumerate(steps):
        op = step.get("op")
        col = step.get("column")
        params = dict(step.get("params") or {})
        reason = None
        if op not in RECIPE_OPS:
            reason = "unknown step type"
        elif col and col not in df.columns:
            reason = "column '%s' is not in this file" % col
        elif op == "range_rules":
            rules = [r for r in params.get("rules", []) if r.get("column") in df.columns]
            dropped = [r.get("column") for r in params.get("rules", []) if r.get("column") not in df.columns]
            if not rules:
                reason = "none of its columns are in this file"
            else:
                params["rules"] = rules
                if dropped:
                    step = dict(step, params=params)
                    skip.append({"index": idx, "op": op, "column": None,
                                 "reason": "partly skipped: no column %s" % ", ".join(str(d) for d in dropped)})
        elif op == "cross_check":
            missing = [k for k in (params.get("output"), params.get("quantity"), params.get("price"), params.get("discount"))
                       if k and k not in df.columns]
            if missing:
                reason = "column(s) missing: %s" % ", ".join(missing)
        if reason:
            skip.append({"index": idx, "op": op, "column": col, "reason": reason})
        else:
            will.append({"index": idx, "op": op, "column": col, "params": params})
    return will, skip


@app.get("/api/projects/{project_id}/recipe")
def export_recipe(project_id: str):
    """Download the cleaning steps as a small JSON file that can be replayed on another dataset."""
    proj = DB.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    recipe = {
        "app": "Data Analysis Studio",
        "recipe_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_file": proj.get("raw_filename") or "",
        "steps": proj.get("cleaning_steps") or [],
    }
    body = json.dumps(recipe, indent=2, default=str)
    fname = "%s_recipe.json" % _safe_filename(proj.get("name") or "project")
    return StreamingResponse(iter([body]), media_type="application/json",
                             headers={"Content-Disposition": 'attachment; filename="%s"' % fname})


@app.post("/api/projects/{project_id}/recipe/preview")
def preview_recipe(project_id: str, payload: RecipePayload):
    """Which steps of a saved recipe this dataset can run, and which will be skipped."""
    proj, df, _ = _load_working_df(project_id)
    will, skip = _recipe_split(df, payload.steps)
    return {"will_apply": will, "will_skip": skip, "n_steps": len(payload.steps),
            "note": "Nothing is applied until you press Apply recipe."}


@app.post("/api/projects/{project_id}/recipe/apply")
def apply_recipe(project_id: str, payload: RecipePayload):
    """Append the recipe's steps to the pipeline, skipping the ones this file cannot take."""
    proj = DB.get_project(project_id)
    if not proj or not proj["raw_csv"]:
        raise HTTPException(status_code=404, detail="Project or dataset not found.")
    raw_df = pd.read_csv(io.StringIO(proj["raw_csv"]))
    will, skip = _recipe_split(raw_df, payload.steps)
    if not will:
        return {"applied": 0, "skipped": skip, "cleaning_log": proj["cleaning_steps"], "n_rows": len(raw_df),
                "n_cols": len(raw_df.columns),
                "note": "None of the recipe's steps fit this file. Nothing was changed."}
    steps = list(proj["cleaning_steps"]) + [{"op": w["op"], "column": w["column"], "params": w["params"]} for w in will]
    try:
        working_df, log = run_pipeline(raw_df, steps)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    DB.update_pipeline(project_id, steps)
    return {"applied": len(will), "skipped": skip, "cleaning_log": log,
            "n_rows": len(working_df), "n_cols": len(working_df.columns)}


@app.get("/api/projects/{project_id}/values")
def column_values(project_id: str, column: str, limit: int = 300):
    """Every distinct value in one column with its row count. Read-only."""
    proj, df, _ = _load_working_df(project_id)
    try:
        return column_value_counts(df, column, limit=max(1, min(limit, 2000)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/projects/{project_id}/label-mapping/preview")
def label_mapping_preview(project_id: str, payload: LabelMappingPreviewPayload):
    """Row count a custom mapping would change, before anything is written."""
    proj, df, _ = _load_working_df(project_id)
    try:
        return preview_label_mapping(df, payload.column, payload.mapping, bool(payload.ignore_case))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/projects/{project_id}/dates/preview")
def date_preview(project_id: str, column: str):
    """How each date format present would be read, and what stays ambiguous."""
    proj, df, _ = _load_working_df(project_id)
    if column not in df.columns:
        raise HTTPException(status_code=400, detail="Column '%s' not found." % column)
    return detect_date_formats(df[column], column)


@app.get("/api/projects/{project_id}/range/suggestions")
def range_suggestions(project_id: str):
    """Range defaults for the obvious columns. Offered, never applied."""
    proj, df, _ = _load_working_df(project_id)
    return {
        "suggestions": suggest_range_rules(df),
        "note": "Suggestions only. Nothing changes until you add a rule and press Apply.",
    }


@app.post("/api/projects/{project_id}/range/preview")
def range_preview(project_id: str, payload: RangePreviewPayload):
    """Exact counts each range rule would flag, blank or delete."""
    proj, df, _ = _load_working_df(project_id)
    try:
        return preview_range_rules(df, payload.rules)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/projects/{project_id}/export/changes.csv")
def export_changed_cells(project_id: str):
    """Every cell a cleaning step altered: step, operation, column, row, before and after."""
    proj = DB.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    records = DB.get_changed_cells(project_id)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["step", "operation", "column", "row", "row_key", "value_before", "value_after"])
    for r in records:
        writer.writerow([r["step_number"], r["op"], r["column_name"], r["row_number"],
                         r["row_key"], r["value_before"], r["value_after"]])
    return StreamingResponse(
        io.BytesIO(buf.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="changed_cells.csv"'},
    )


@app.get("/api/projects/{project_id}/export/quality.csv")
def export_quality_report(project_id: str):
    """The quality score, its dimension breakdown and every finding, on its own."""
    proj, df, log = _load_working_df(project_id)
    quality = assess_data_quality(df)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "item", "dimension", "severity", "count", "location", "detail"])
    writer.writerow(["summary", "quality score", "", "", quality["score"], "whole dataset", quality["grade"]])
    writer.writerow(["summary", "rows", "", "", len(df), "whole dataset", ""])
    writer.writerow(["summary", "columns", "", "", len(df.columns), "whole dataset", ""])
    writer.writerow(["summary", "cleaning steps applied", "", "", len(log), "whole dataset", ""])
    for name, penalty in quality["formula_breakdown"].items():
        if name == "base":
            continue
        dimension = name.replace("_penalty", "")
        writer.writerow(["breakdown", f"{dimension} penalty", dimension, "", abs(penalty),
                         "whole dataset", "points deducted from 100"])
    for issue in quality["issues"]:
        writer.writerow(["finding", issue["issue_type"], issue["issue_type"].split()[0].lower(),
                         issue.get("severity", ""), issue.get("affected_count", ""), issue.get("column", ""),
                         issue.get("recommended_action", "")])
    missing = df.isna().sum()
    for col in df.columns:
        blanks = int(missing[col])
        if blanks:
            writer.writerow(["missing", "blank cells", "completeness", "MEDIUM", blanks, str(col),
                             f"{blanks / max(len(df), 1) * 100:.2f}% of rows"])
    return StreamingResponse(
        io.BytesIO(buf.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="quality_report.csv"'},
    )


@app.get("/api/projects/{project_id}/export/csv")
def export_clean_csv(project_id: str):
    proj, df, _ = _load_working_df(project_id)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    fname = f"{_safe_filename(proj['name'])}_cleaned.csv"
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.post("/api/projects/{project_id}/clean")
def add_cleaning_step(project_id: str, step: CleaningStepPayload, background: BackgroundTasks):
    proj = DB.get_project(project_id)
    if not proj or not proj["raw_csv"]:
        raise HTTPException(status_code=404, detail="Project or dataset not found.")
    previous_steps = list(proj["cleaning_steps"])
    steps = previous_steps + [step.model_dump()]
    raw_df = pd.read_csv(io.StringIO(proj["raw_csv"]))
    try:
        working_df, log = run_pipeline(raw_df, steps)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    try:
        previous_df, _ = run_pipeline(raw_df, previous_steps)
    except ValueError:
        previous_df = raw_df
    changed = diff_frames(previous_df, working_df, len(steps), step.op)
    DB.add_changed_cells(project_id, changed)
    DB.update_pipeline(project_id, steps)
    DB.clear_overview_cache(project_id)
    background.add_task(_warm_overview, project_id)
    return {"cleaning_log": log, "n_rows": len(working_df), "n_cols": len(working_df.columns)}


@app.post("/api/projects/{project_id}/clean/undo")
def undo_cleaning_step(project_id: str, background: BackgroundTasks):
    proj = DB.get_project(project_id)
    if not proj or not proj["raw_csv"]:
        raise HTTPException(status_code=404, detail="Project or dataset not found.")
    steps = list(proj["cleaning_steps"])
    if not steps:
        raise HTTPException(status_code=400, detail="No cleaning steps to undo.")
    removed = steps.pop()
    raw_df = pd.read_csv(io.StringIO(proj["raw_csv"]))
    working_df, log = run_pipeline(raw_df, steps)
    DB.delete_changed_cells_from(project_id, len(steps) + 1)
    DB.update_pipeline(project_id, steps)
    DB.clear_overview_cache(project_id)
    background.add_task(_warm_overview, project_id)
    return {"removed_step": removed, "cleaning_log": log, "n_rows": len(working_df), "n_cols": len(working_df.columns)}


@app.post("/api/projects/{project_id}/clean/reset")
def reset_cleaning_pipeline(project_id: str, background: BackgroundTasks):
    proj = DB.get_project(project_id)
    if not proj or not proj["raw_csv"]:
        raise HTTPException(status_code=404, detail="Project or dataset not found.")
    raw_df = pd.read_csv(io.StringIO(proj["raw_csv"]))
    DB.update_pipeline(project_id, [])
    DB.clear_changed_cells(project_id)
    DB.clear_overview_cache(project_id)
    background.add_task(_warm_overview, project_id)
    return {"cleaning_log": [], "n_rows": len(raw_df), "n_cols": len(raw_df.columns)}


@app.post("/api/projects/{project_id}/impute/mice")
def run_mice_imputation(project_id: str, payload: MicePayload):
    proj, df, _ = _load_working_df(project_id)
    try:
        detail = mice_impute_detailed(df, columns=payload.columns, random_state=payload.random_state, max_iter=payload.max_iter)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    imputed_df = detail["data"]
    before_miss = int(df.isna().sum().sum())
    after_miss = int(imputed_df.isna().sum().sum())
    return {
        "missing_before": before_miss, "missing_after": after_miss,
        "cells_imputed": detail["cells_imputed"],
        "imputed_by_column": detail["imputed_by_column"],
        "skipped_columns": detail["skipped_columns"],
        "method": detail["method"],
        "preview": _records_json(imputed_df, 20),
    }


@app.get("/api/projects/{project_id}/analyses")
def list_analyses(project_id: str):
    proj = DB.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"analyses": proj["analyses"], "reports": proj["reports"]}


@app.delete("/api/projects/{project_id}/analyses/{index}")
def delete_analysis(project_id: str, index: int):
    if not DB.get_project(project_id):
        raise HTTPException(status_code=404, detail="Project not found.")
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
    return local_deterministic_interpret(
        payload.question, profile, quality, missing, completed,
        df=df, dominance=detect_dominant_values(df),
    )


@app.get("/api/projects/{project_id}/report/{fmt}")
def export_report(project_id: str, fmt: str, background_tasks: BackgroundTasks):
    if fmt not in {"pdf", "docx"}:
        raise HTTPException(status_code=400, detail="fmt must be 'pdf' or 'docx'.")
    proj, df, log = _load_working_df(project_id)
    profile = profile_dataset(df, proj["overrides"])
    quality = assess_data_quality(df)
    missing = analyze_missing_data(df)
    num_cols = _report_numeric_columns(df)
    descriptives = []
    for c in num_cols[:12]:
        try:
            descriptives.append(descriptive_numeric(df, c))
        except (ValueError, KeyError):
            continue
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
