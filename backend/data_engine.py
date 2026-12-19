"""
Data Analysis Studio v2.1 — Data Import, Profiling, Quality & Cleaning Engine
Preserves immutable raw datasets and records every transformation reproducibly.
"""
from __future__ import annotations
import csv
import io
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .labels import near_duplicate_groups

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls", ".txt"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB default safeguard


def detect_encoding(raw_bytes: bytes) -> str:
    """Detect common text encodings safely without external dependency."""
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    try:
        raw_bytes[:65536].decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        pass
    try:
        raw_bytes[:65536].decode("cp1252")
        return "cp1252"
    except UnicodeDecodeError:
        return "latin-1"


def detect_delimiter(sample_text: str) -> str:
    """Automatically detect CSV/TSV delimiter using csv.Sniffer with fallback."""
    candidates = [",", "\t", ";", "|"]
    lines = [ln for ln in sample_text.splitlines()[:25] if ln.strip()]
    if not lines:
        return ","
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines), delimiters="".join(candidates))
        return dialect.delimiter
    except Exception:
        counts = {d: sum(ln.count(d) for ln in lines) for d in candidates}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def list_excel_sheets(file_bytes: bytes, ext: str) -> List[str]:
    """Return worksheet names from an Excel workbook."""
    engine = "openpyxl" if ext == ".xlsx" else None
    with pd.ExcelFile(io.BytesIO(file_bytes), engine=engine) as xl:
        return list(xl.sheet_names)


def import_dataset(
    file_bytes: bytes,
    filename: str,
    sheet_name: Optional[str] = None,
    delimiter: Optional[str] = None,
    header_row: int = 0,
    encoding: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Safely import CSV, TSV, XLSX, or XLS into a DataFrame with full metadata & validation.
    """
    if len(file_bytes) == 0:
        raise ValueError("Uploaded file is empty (0 bytes).")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024*1024)} MB.")

    safe_name = os.path.basename(filename)
    _, ext = os.path.splitext(safe_name.lower())
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    warnings: List[str] = []
    detected_enc = None
    detected_delim = None
    sheets: List[str] = []

    if ext in {".xlsx", ".xls"}:
        try:
            sheets = list_excel_sheets(file_bytes, ext)
            chosen_sheet = sheet_name if (sheet_name and sheet_name in sheets) else sheets[0]
            engine = "openpyxl" if ext == ".xlsx" else None
            df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=chosen_sheet, header=header_row, engine=engine)
            sheet_name = chosen_sheet
        except Exception as exc:
            raise ValueError(f"Failed to parse Excel workbook '{safe_name}': {exc}") from exc
    else:
        detected_enc = encoding or detect_encoding(file_bytes)
        text = file_bytes.decode(detected_enc, errors="replace")
        if ext == ".tsv" and delimiter is None:
            detected_delim = "\t"
        else:
            detected_delim = delimiter or detect_delimiter(text)
        try:
            df = pd.read_csv(
                io.StringIO(text),
                sep=detected_delim,
                header=header_row,
                na_values=["", "NA", "N/A", "na", "null", "NULL", "None", "nan", "NaN", ".", "-"],
                keep_default_na=True,
                low_memory=False,
            )
        except Exception as exc:
            raise ValueError(f"Failed to parse delimited file '{safe_name}': {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise ValueError("Dataset contains no rows or columns after parsing.")

    # Validate / clean duplicate or unnamed column headers without silently dropping data
    new_cols: List[str] = []
    seen: Dict[str, int] = {}
    for idx, col in enumerate(df.columns):
        raw_col = str(col).strip()
        if not raw_col or raw_col.startswith("Unnamed:"):
            raw_col = f"col_{idx + 1}"
            warnings.append(f"Unnamed column at position {idx + 1} renamed to '{raw_col}'.")
        if raw_col in seen:
            seen[raw_col] += 1
            unique_col = f"{raw_col}_{seen[raw_col]}"
            warnings.append(f"Duplicate column header '{raw_col}' renamed to '{unique_col}'.")
            new_cols.append(unique_col)
        else:
            seen[raw_col] = 0
            new_cols.append(raw_col)
    df.columns = new_cols

    meta = {
        "filename": safe_name,
        "format": ext.lstrip("."),
        "file_size_bytes": len(file_bytes),
        "encoding": detected_enc,
        "delimiter": detected_delim,
        "sheets": sheets,
        "selected_sheet": sheet_name,
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_cells": int(df.isna().sum().sum()),
        "warnings": warnings,
    }
    return df, meta


def classify_variable(series: pd.Series, col_name: str) -> str:
    """Classify variable into continuous, discrete, binary, nominal, ordinal, datetime, identifier, or text."""
    non_null = series.dropna()
    n = len(non_null)
    if n == 0:
        return "empty"

    col_low = col_name.lower()
    unique_vals = non_null.nunique(dropna=True)
    unique_ratio = unique_vals / max(n, 1)

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # Row counters and keys are identifiers whatever their dtype: Sr No, ID, index, code
    id_tokens = ("id", "uuid", "key", "code", "index", "no.", "no ", "number", "sr")
    if unique_ratio >= 0.95 and n >= 10 and any(col_low.strip().startswith(t) or col_low.strip().endswith(t) or f" {t}" in f" {col_low}" for t in id_tokens):
        return "identifier"

    # Binary check first
    if unique_vals == 2:
        return "binary"

    # Numeric check
    if pd.api.types.is_numeric_dtype(series):
        clean_num = non_null.replace([np.inf, -np.inf], np.nan).dropna()
        if len(clean_num) == 0:
            return "invalid_numeric"
        is_all_int = bool(np.all(np.isclose(clean_num % 1, 0, atol=1e-9)))
        if is_all_int and unique_vals <= 15 and not any(k in col_low for k in ["age", "sbp", "dbp", "score", "dose", "bp"]):
            return "discrete"
        return "continuous"

    # Attempt date parsing only if string resembles ISO / slash dates
    sample = non_null.astype(str).str.strip().head(50)
    date_like = sample.str.match(r"^(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})$").mean()
    if date_like >= 0.7 or "date" in col_low:
        return "datetime"

    # Identifier check
    if (unique_ratio >= 0.95 and n >= 10) and any(k in col_low for k in ["id", "code", "mrn", "uuid", "serial", "key"]):
        return "identifier"
    if unique_ratio >= 0.98 and n >= 20:
        return "identifier"

    # A text column that is almost all numbers is a number column with a few bad
    # cells (an amount column containing "undisclosed", for example).
    numeric_share = float(
        pd.to_numeric(non_null.astype(str).str.replace(",", "", regex=False), errors="coerce").notna().mean()
    )
    if numeric_share >= 0.8:
        return "numeric_with_text"

    # Ordinal heuristic on common clinical/education scales
    str_vals = set(non_null.astype(str).str.strip().str.lower().unique())
    ordinal_sets = [
        {"low", "medium", "high"},
        {"mild", "moderate", "severe"},
        {"primary", "secondary", "university"},
        {"none", "mild", "moderate", "severe"},
        {"never", "former", "current"},
        {"stage i", "stage ii", "stage iii", "stage iv"},
    ]
    if any(str_vals.issubset(oset) for oset in ordinal_sets):
        return "ordinal"

    if unique_vals <= 25 or unique_ratio < 0.35:
        return "nominal"
    return "text"


def profile_dataset(df: pd.DataFrame, overrides: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Generate rich column-level summary & auto-classification."""
    overrides = overrides or {}
    columns_info: List[Dict[str, Any]] = []
    n_rows = int(len(df))

    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        missing = int(s.isna().sum())
        miss_pct = round((missing / n_rows * 100.0) if n_rows else 0.0, 2)
        unique = int(non_null.nunique(dropna=True))
        vtype = overrides.get(col) or classify_variable(s, col)

        info: Dict[str, Any] = {
            "name": col,
            "dtype": str(s.dtype),
            "variable_type": vtype,
            "overridden": col in overrides,
            "non_null": int(len(non_null)),
            "missing": missing,
            "missing_pct": miss_pct,
            "unique": unique,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "mode": None,
        }
        if pd.api.types.is_numeric_dtype(s) and len(non_null) > 0:
            finite = non_null.replace([np.inf, -np.inf], np.nan).dropna()
            if len(finite) > 0:
                info["min"] = round(float(finite.min()), 4)
                info["max"] = round(float(finite.max()), 4)
                info["mean"] = round(float(finite.mean()), 4)
                info["median"] = round(float(finite.median()), 4)
                info["std"] = round(float(finite.std(ddof=1)), 4) if len(finite) > 1 else 0.0
                modes = finite.mode()
                info["mode"] = float(modes.iloc[0]) if len(modes) > 0 else None
        elif len(non_null) > 0:
            modes = non_null.astype(str).mode()
            info["mode"] = str(modes.iloc[0]) if len(modes) > 0 else None

        columns_info.append(info)

    type_counts: Dict[str, int] = {}
    for c in columns_info:
        type_counts[c["variable_type"]] = type_counts.get(c["variable_type"], 0) + 1

    total_cells = max(n_rows * len(df.columns), 1)
    total_missing = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())

    summary_text = (
        f"Dataset contains {n_rows:,} observations across {len(df.columns)} variables "
        f"({total_missing:,} missing cells, {round(total_missing/total_cells*100, 2)}% overall; "
        f"{dup_rows:,} exact duplicate rows). Variable composition: "
        + ", ".join(f"{v} {k}" for k, v in sorted(type_counts.items())) + "."
    )

    return {
        "n_rows": n_rows,
        "n_cols": int(len(df.columns)),
        "duplicate_rows": dup_rows,
        "total_missing": total_missing,
        "overall_missing_pct": round(total_missing / total_cells * 100.0, 2),
        "type_counts": type_counts,
        "columns": columns_info,
        "summary_text": summary_text,
    }


def numeric_parse_report(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    """How many non-empty cells in a column actually parse as numbers."""
    s = df[column]
    non_null = s.dropna()
    if non_null.empty:
        return {"column": column, "non_empty": 0, "parsed": 0, "failed": 0, "failed_labels": []}
    parsed = pd.to_numeric(non_null.astype(str).str.replace(",", "", regex=False), errors="coerce")
    failed = non_null[parsed.isna()].astype(str).str.strip()
    counts = failed.value_counts()
    return {
        "column": column,
        "non_empty": int(len(non_null)),
        "parsed": int(parsed.notna().sum()),
        "failed": int(parsed.isna().sum()),
        "failed_labels": [{"label": str(k), "count": int(v)} for k, v in counts.head(10).items()],
    }


_NAME_HINTS = ("name", "startup", "company", "firm", "title", "label", "entity", "investor", "person", "patient")
_DATE_LIKE = re.compile(r"^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\s*\d{1,2}[-/]\d{1,2}[-/]\d{2,4}")


def _row_label(row: pd.Series, df: pd.DataFrame) -> str:
    """Best human label for a row: a name-like text column, never a date or an id."""
    def usable(col: str) -> bool:
        if col not in row.index or pd.isna(row[col]):
            return False
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col]):
            return False
        text = str(row[col]).strip()
        if not text or _DATE_LIKE.match(text):
            return False
        return True

    for col in df.columns:
        if any(h in col.lower() for h in _NAME_HINTS) and usable(col):
            return str(row[col]).strip()
    for col in df.columns:
        if col not in row.index:
            continue
        if pd.api.types.is_object_dtype(df[col]) and df[col].nunique(dropna=True) >= max(5, int(0.5 * len(df))) and usable(col):
            return str(row[col]).strip()
    return "row %s" % (row.name,)


def detect_dominant_values(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    share_threshold: float = 0.25,
    ratio_threshold: float = 20.0,
) -> Dict[str, Any]:
    """
    Flag single values that dominate a magnitude column: a large share of the column
    total and a large multiple of the median of the rest. Plain language, no jargon.
    """
    findings: List[Dict[str, Any]] = []
    checked: List[str] = []
    for col in (columns or list(df.columns)):
        num = pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
        vals = num.dropna()
        if len(vals) < 10 or (vals < 0).any():
            continue
        total = float(vals.sum())
        if total <= 0:
            continue
        checked.append(col)
        top_idx = vals.idxmax()
        top = float(vals.max())
        share = top / total
        rest = vals.drop(top_idx)
        rest_median = float(rest.median()) if len(rest) else 0.0
        ratio = (top / rest_median) if rest_median > 0 else None
        if share < share_threshold:
            continue
        if ratio is not None and ratio < ratio_threshold:
            continue
        row = df.loc[top_idx]
        label = _row_label(row, df)
        ratio_txt = (
            "%.0fx the median of the other %d values (%s)" % (ratio, len(rest), "{:,.0f}".format(rest_median))
            if ratio else "far above every other value"
        )
        findings.append({
            "column": col,
            "row_index": int(top_idx) if isinstance(top_idx, (int, np.integer)) else str(top_idx),
            "label": label,
            "value": top,
            "share_of_total": round(share * 100.0, 2),
            "total": total,
            "total_without": total - top,
            "median_of_rest": rest_median,
            "ratio_to_rest_median": round(ratio, 2) if ratio else None,
            "message": (
                "%s holds %s in '%s', which is %.1f%% of the column total of %s. It is %s. "
                "Either this is a genuine value that dominates the file, or the figure was entered wrong - "
                "check the source before quoting any total." % (label, "{:,.0f}".format(top), col, share * 100, "{:,.0f}".format(total), ratio_txt)
            ),
        })
    findings.sort(key=lambda f: -f["share_of_total"])
    return {
        "checked_columns": checked,
        "findings": findings,
        "note": "Dominance is a prompt to check the source record, not proof of an error.",
    }


def assess_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Comprehensive Data Quality Assessment returning structured issues and transparent weighted score (0-100).
    Formula:
      Start at 100. Deductions (capped per dimension):
        - Completeness (missing cells): up to -30 pts  (= min(30, overall_missing_pct * 1.5))
        - Uniqueness (duplicate rows):  up to -20 pts  (= min(20, dup_row_pct * 2.0))
        - Validity (impossible/inf/bad dates): up to -25 pts (5 pts per high-severity issue, max 25)
        - Consistency (case/whitespace/mixed types): up to -15 pts (3 pts per issue, max 15)
        - Structural (constant/duplicate cols): up to -10 pts (2.5 pts per issue, max 10)
    """
    issues: List[Dict[str, Any]] = []
    n_rows = max(len(df), 1)

    # 1. Duplicate rows
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        issues.append({
            "issue_type": "Duplicate Observations",
            "column": "ALL",
            "affected_count": dup_count,
            "severity": "HIGH" if dup_count / n_rows >= 0.02 else "MEDIUM",
            "recommended_action": "Inspect and remove exact duplicate rows in Data Cleaning.",
        })

    # 2. Duplicate columns
    seen_sigs: Dict[Tuple[Any, ...], str] = {}
    dup_cols = 0
    for col in df.columns:
        sig = tuple(df[col].astype(str).tolist())
        if sig in seen_sigs:
            dup_cols += 1
            issues.append({
                "issue_type": "Duplicate Column",
                "column": col,
                "affected_count": n_rows,
                "severity": "MEDIUM",
                "recommended_action": f"Matches '{seen_sigs[sig]}'. Consider dropping redundant column.",
            })
        else:
            seen_sigs[sig] = col

    validity_issues = 0
    consistency_issues = 0
    structural_issues = 0

    for col in df.columns:
        s = df[col]
        col_low = col.lower()
        miss = int(s.isna().sum())
        if miss > 0:
            pct = miss / n_rows * 100
            issues.append({
                "issue_type": "Missing Values",
                "column": col,
                "affected_count": miss,
                "severity": "HIGH" if pct >= 20 else ("MEDIUM" if pct >= 5 else "LOW"),
                "recommended_action": f"{pct:.1f}% missing. Analyze mechanism in Missing Data module before imputing.",
            })

        # Constant column
        if s.dropna().nunique() <= 1:
            structural_issues += 1
            issues.append({
                "issue_type": "Constant Variable",
                "column": col,
                "affected_count": int(s.notna().sum()),
                "severity": "LOW",
                "recommended_action": "Zero variance; provides no discriminatory signal for modeling.",
            })

        # Numeric checks
        if pd.api.types.is_numeric_dtype(s):
            inf_cnt = int(np.isinf(s.replace([np.nan], 0.0)).sum())
            if inf_cnt > 0:
                validity_issues += 1
                issues.append({
                    "issue_type": "Infinite Value",
                    "column": col,
                    "affected_count": inf_cnt,
                    "severity": "HIGH",
                    "recommended_action": "Replace +/-Inf with missing or verified numeric values.",
                })
            # Clinical / logical impossibility checks
            if "age" in col_low:
                bad = int(((s < 0) | (s > 125)).sum())
                if bad > 0:
                    validity_issues += 1
                    issues.append({
                        "issue_type": "Impossible Numerical Value",
                        "column": col,
                        "affected_count": bad,
                        "severity": "HIGH",
                        "recommended_action": "Age < 0 or > 125 detected. Verify source record before correction.",
                    })
            if any(k in col_low for k in ["sbp", "dbp", "systolic", "diastolic", "bmi", "glucose", "cholesterol", "crp"]):
                bad_neg = int((s <= 0).sum())
                if bad_neg > 0:
                    validity_issues += 1
                    issues.append({
                        "issue_type": "Impossible Physiological Value",
                        "column": col,
                        "affected_count": bad_neg,
                        "severity": "HIGH",
                        "recommended_action": "Non-positive clinical measurement detected. Inspect source entry.",
                    })
        else:
            non_null_str = s.dropna().astype(str)
            # Whitespace check
            ws_cnt = int((non_null_str != non_null_str.str.strip()).sum())
            if ws_cnt > 0:
                consistency_issues += 1
                issues.append({
                    "issue_type": "Leading/Trailing Whitespace",
                    "column": col,
                    "affected_count": ws_cnt,
                    "severity": "MEDIUM",
                    "recommended_action": "Apply Trim Whitespace cleaning step.",
                })
            # Case inconsistency check
            if 2 <= non_null_str.nunique() <= 30:
                norm_unique = non_null_str.str.strip().str.lower().nunique()
                raw_unique = non_null_str.str.strip().nunique()
                if norm_unique < raw_unique:
                    consistency_issues += 1
                    issues.append({
                        "issue_type": "Inconsistent Category Labels",
                        "column": col,
                        "affected_count": int(raw_unique - norm_unique),
                        "severity": "MEDIUM",
                        "recommended_action": "Standardize casing/labels (e.g., Title Case) in Data Cleaning.",
                    })
            # High cardinality categorical
            if len(non_null_str) >= 20 and non_null_str.nunique() > 30 and non_null_str.nunique() / len(non_null_str) < 0.95:
                issues.append({
                    "issue_type": "High-Cardinality Categorical",
                    "column": col,
                    "affected_count": int(non_null_str.nunique()),
                    "severity": "LOW",
                    "recommended_action": "Review whether grouping rare levels or free-text handling is appropriate.",
                })
            # Date validation check
            if "date" in col_low:
                parsed = pd.to_datetime(non_null_str, errors="coerce", format="mixed")
                bad_dates = int(parsed.isna().sum())
                if bad_dates > 0:
                    validity_issues += 1
                    issues.append({
                        "issue_type": "Invalid Date Format",
                        "column": col,
                        "affected_count": bad_dates,
                        "severity": "HIGH",
                        "recommended_action": "Unparseable date string(s) detected. Inspect and correct or set missing.",
                    })

    # Cross-column clinical check: DBP > SBP
    sbp_cols = [c for c in df.columns if "sbp" in c.lower() and "baseline" in c.lower()] or [c for c in df.columns if "sbp" in c.lower()]
    dbp_cols = [c for c in df.columns if "dbp" in c.lower() and "baseline" in c.lower()] or [c for c in df.columns if "dbp" in c.lower()]
    if sbp_cols and dbp_cols and pd.api.types.is_numeric_dtype(df[sbp_cols[0]]) and pd.api.types.is_numeric_dtype(df[dbp_cols[0]]):
        inv_bp = int((df[dbp_cols[0]] >= df[sbp_cols[0]]).sum())
        if inv_bp > 0:
            validity_issues += 1
            issues.append({
                "issue_type": "Impossible Cross-Column Value (DBP >= SBP)",
                "column": f"{dbp_cols[0]} vs {sbp_cols[0]}",
                "affected_count": inv_bp,
                "severity": "HIGH",
                "recommended_action": "Diastolic BP cannot equal or exceed Systolic BP. Verify possible swapped entries.",
            })

    # Text where numbers are expected (e.g. "undisclosed" in an amount column)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        rep = numeric_parse_report(df, col)
        if rep["non_empty"] == 0:
            continue
        parse_share = rep["parsed"] / rep["non_empty"]
        if parse_share >= 0.5 and rep["failed"] > 0:
            validity_issues += 1
            examples = ", ".join(e["label"] for e in rep["failed_labels"][:4])
            issues.append({
                "issue_type": "Non-Numeric Values in Numeric Column",
                "column": col,
                "affected_count": rep["failed"],
                "severity": "HIGH",
                "recommended_action": (
                    "%d of %d cells hold text instead of a number (%s). They are silently excluded from every numeric "
                    "statistic and chart. Decide per cell whether to treat it as missing or to correct it from the source."
                    % (rep["failed"], rep["non_empty"], examples)
                ),
            })

    # Values that dominate a magnitude column
    dominance = detect_dominant_values(df)
    for f in dominance["findings"]:
        validity_issues += 1
        issues.append({
            "issue_type": "Dominant / Implausible Value",
            "column": f["column"],
            "affected_count": 1,
            "severity": "HIGH",
            "recommended_action": f["message"],
        })

    # Near-duplicate category labels (same idea, several spellings)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        non_null = df[col].dropna().astype(str)
        if non_null.nunique() < 3 or non_null.nunique() > 200:
            continue
        # Free-text columns (long descriptions) are not categories; proposing merges
        # there is noise, so require short labels.
        if float(non_null.str.len().median()) > 28:
            continue
        groups = near_duplicate_groups(df[col], col)
        if not groups:
            continue
        extra_labels = sum(len(g["members"]) - 1 for g in groups)
        if extra_labels <= 0:
            continue
        consistency_issues += 1
        example = groups[0]
        example_txt = " / ".join("'%s'" % m["label"] for m in example["members"][:3])
        issues.append({
            "issue_type": "Near-Duplicate Category Labels",
            "column": col,
            "affected_count": int(extra_labels),
            "severity": "MEDIUM",
            "recommended_action": (
                "%d group(s) of labels describe the same thing, %d redundant spelling(s) in total (for example %s). "
                "Review and merge them in Clean Pipeline -> Standardize Labels." % (len(groups), extra_labels, example_txt)
            ),
        })

    total_cells = max(n_rows * len(df.columns), 1)
    overall_miss_pct = float(df.isna().sum().sum()) / total_cells * 100.0
    dup_pct = dup_count / n_rows * 100.0

    pen_complete = min(30.0, overall_miss_pct * 1.5)
    pen_unique = min(20.0, dup_pct * 2.0)
    pen_valid = min(25.0, validity_issues * 5.0)
    # Proportional to the number of redundant labels/whitespace problems so that
    # merging or fixing them visibly raises the score instead of jumping between
    # coarse steps.
    redundant_labels = sum(
        int(i["affected_count"]) for i in issues if i["issue_type"] == "Near-Duplicate Category Labels"
    )
    pen_consist = min(15.0, consistency_issues * 1.0 + redundant_labels * 0.4)
    pen_struct = min(10.0, (structural_issues + dup_cols) * 2.5)
    score = round(max(0.0, 100.0 - pen_complete - pen_unique - pen_valid - pen_consist - pen_struct), 1)

    return {
        "score": score,
        "grade": "Excellent" if score >= 90 else ("Good" if score >= 75 else ("Fair" if score >= 55 else "Poor")),
        "formula_breakdown": {
            "base": 100.0,
            "completeness_penalty": round(-pen_complete, 2),
            "uniqueness_penalty": round(-pen_unique, 2),
            "validity_penalty": round(-pen_valid, 2),
            "consistency_penalty": round(-pen_consist, 2),
            "structural_penalty": round(-pen_struct, 2),
        },
        "issues_count": len(issues),
        "issues": issues,
    }


def detect_outliers(df: pd.DataFrame, column: str, method: str = "iqr", threshold: Optional[float] = None) -> Dict[str, Any]:
    """Detect outliers via IQR (1.5x), Z-score (3.0), or Modified Z-score using MAD (3.5)."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(s) < 4:
        return {"column": column, "method": method, "n_checked": int(len(s)), "outliers": [], "note": "Insufficient non-null values (n<4)."}

    vals = s.values.astype(float)
    idxs = s.index.tolist()
    outliers: List[Dict[str, Any]] = []

    if method == "iqr":
        k = float(threshold) if threshold is not None else 1.5
        q1, q3 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        for i, v in zip(idxs, vals):
            if v < lower or v > upper:
                outliers.append({"row_index": int(i), "value": round(float(v), 4), "direction": "high" if v > upper else "low", "score": round((v - q3)/iqr if iqr > 0 and v > upper else ((v - q1)/iqr if iqr > 0 else 0.0), 3)})
        bounds = {"lower": round(lower, 4), "upper": round(upper, 4), "q1": round(q1, 4), "q3": round(q3, 4), "iqr": round(iqr, 4), "multiplier": k}
    elif method == "zscore":
        t = float(threshold) if threshold is not None else 3.0
        mean, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        if sd == 0:
            return {"column": column, "method": method, "n_checked": len(s), "outliers": [], "bounds": {"threshold": t}, "note": "Constant variable (SD=0)."}
        for i, v in zip(idxs, vals):
            z = (v - mean) / sd
            if abs(z) > t:
                outliers.append({"row_index": int(i), "value": round(float(v), 4), "direction": "high" if z > 0 else "low", "score": round(float(z), 3)})
        bounds = {"mean": round(mean, 4), "sd": round(sd, 4), "threshold": t}
    elif method == "modified_z":
        t = float(threshold) if threshold is not None else 3.5
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        if mad == 0:
            return {"column": column, "method": method, "n_checked": len(s), "outliers": [], "bounds": {"threshold": t}, "note": "MAD=0 (over 50% identical values)."}
        for i, v in zip(idxs, vals):
            mz = 0.6745 * (v - med) / mad
            if abs(mz) > t:
                outliers.append({"row_index": int(i), "value": round(float(v), 4), "direction": "high" if mz > 0 else "low", "score": round(float(mz), 3)})
        bounds = {"median": round(med, 4), "mad": round(mad, 4), "threshold": t}
    else:
        raise ValueError(f"Unsupported outlier method '{method}'. Choose iqr, zscore, or modified_z.")

    return {
        "column": column,
        "method": method,
        "n_checked": int(len(s)),
        "outlier_count": len(outliers),
        "outlier_pct": round(len(outliers) / len(s) * 100.0, 2),
        "bounds": bounds,
        "outliers": outliers,
        "scientific_note": "An outlier is not automatically a data error. Verify source records before excluding any observation.",
    }


def apply_cleaning_step(df: pd.DataFrame, step: Dict[str, Any]) -> Tuple[pd.DataFrame, int]:
    """
    Apply ONE explicit, reproducible cleaning step on a copy of df.
    Returns (new_df, affected_count). Never mutates caller's DataFrame.
    """
    out = df.copy(deep=True)
    op = step.get("op")
    col = step.get("column")
    params = step.get("params", {})
    affected = 0

    if op == "drop_duplicates":
        before = len(out)
        subset = params.get("subset") or None
        out = out.drop_duplicates(subset=subset, keep=params.get("keep", "first")).reset_index(drop=True)
        affected = before - len(out)
    elif op == "drop_column":
        if col in out.columns:
            out = out.drop(columns=[col])
            affected = len(out)
    elif op == "rename_column":
        new_name = str(params["new_name"]).strip()
        if col in out.columns and new_name:
            out = out.rename(columns={col: new_name})
            affected = 1
    elif op == "trim_whitespace":
        if col in out.columns:
            mask = out[col].notna()
            before = out.loc[mask, col].astype(str)
            after = before.str.strip()
            affected = int((before != after).sum())
            out.loc[mask, col] = after
    elif op == "standardize_case":
        if col not in out.columns:
            raise ValueError(f"Column '{col}' not found.")
        mode = str(params.get("case", "title")).strip().lower()
        if mode not in {"title", "lower", "upper"}:
            raise ValueError(
                "Standardize Casing needs case='title', 'lower' or 'upper' - got %r. Nothing was changed." % (params.get("case"),)
            )
        mask = out[col].notna()
        before = out.loc[mask, col].astype(str)
        cleaned = before.str.strip()
        if mode == "title":
            after = cleaned.str.title()
        elif mode == "lower":
            after = cleaned.str.lower()
        else:
            after = cleaned.str.upper()
        affected = int((before != after).sum())
        out.loc[mask, col] = after
    elif op == "standardize_labels":
        if col not in out.columns:
            raise ValueError(f"Column '{col}' not found.")
        mapping = params.get("mapping") or {}
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Standardize Labels needs a non-empty mapping of {old label: new label}.")
        mask = out[col].notna()
        before = out.loc[mask, col].astype(str)
        after = before.map(lambda v: mapping.get(v, mapping.get(str(v).strip(), v)))
        affected = int((before.astype(str) != after.astype(str)).sum())
        out.loc[mask, col] = after
    elif op == "replace_value":
        if col in out.columns:
            old_v = params.get("old_value")
            new_v = params.get("new_value")
            mask = out[col] == old_v
            affected = int(mask.sum())
            out.loc[mask, col] = np.nan if new_v == "__NAN__" else new_v
    elif op == "impute":
        strategy = params.get("strategy", "median")
        if col in out.columns:
            mask = out[col].isna()
            affected = int(mask.sum())
            if affected > 0:
                if strategy == "mean":
                    num_col = pd.to_numeric(out[col], errors="coerce")
                    val = float(num_col.mean())
                    out[col] = num_col.fillna(val)
                elif strategy == "median":
                    num_col = pd.to_numeric(out[col], errors="coerce")
                    val = float(num_col.median())
                    out[col] = num_col.fillna(val)
                elif strategy == "mode":
                    modes = out[col].mode(dropna=True)
                    if len(modes) > 0:
                        out.loc[mask, col] = modes.iloc[0]
                elif strategy == "constant":
                    out.loc[mask, col] = params.get("value")
                elif strategy == "drop_rows":
                    out = out.dropna(subset=[col]).reset_index(drop=True)
    elif op == "listwise_delete":
        cols = params.get("columns") or list(out.columns)
        before = len(out)
        out = out.dropna(subset=cols).reset_index(drop=True)
        affected = before - len(out)
    elif op == "filter_range":
        if params.get("min") in (None, "") and params.get("max") in (None, ""):
            raise ValueError("Filter Numeric Range needs a minimum, a maximum, or both. Nothing was changed.")
        if col not in out.columns:
            raise ValueError(f"Column '{col}' not found.")
        if True:
            num = pd.to_numeric(out[col], errors="coerce")
            keep = pd.Series(True, index=out.index)
            if params.get("min") is not None:
                keep &= num >= float(params["min"])
            if params.get("max") is not None:
                keep &= num <= float(params["max"])
            before = len(out)
            out = out[keep].reset_index(drop=True)
            affected = before - len(out)
    elif op == "exclude_rows":
        indices = set(int(i) for i in params.get("indices", []))
        before = len(out)
        out = out.drop(index=[i for i in indices if i in out.index]).reset_index(drop=True)
        affected = before - len(out)
    elif op == "transform":
        if col in out.columns:
            method = params.get("method", "log1p")
            new_col = params.get("new_column") or f"{col}_{method}"
            num = pd.to_numeric(out[col], errors="coerce")
            if method == "log1p":
                if (num.dropna() <= -1).any():
                    raise ValueError("log1p requires values > -1.")
                out[new_col] = np.log1p(num)
            elif method == "sqrt":
                if (num.dropna() < 0).any():
                    raise ValueError("sqrt requires non-negative values.")
                out[new_col] = np.sqrt(num)
            elif method == "zscore":
                sd = float(num.std(ddof=1))
                if sd == 0:
                    raise ValueError("Cannot z-score constant column.")
                out[new_col] = (num - num.mean()) / sd
            elif method == "minmax":
                rng = float(num.max() - num.min())
                if rng == 0:
                    raise ValueError("Cannot min-max scale constant column.")
                out[new_col] = (num - num.min()) / rng
            else:
                raise ValueError(f"Unsupported transform '{method}'.")
            affected = int(out[new_col].notna().sum())
    elif op == "recode":
        if col in out.columns:
            mapping = params.get("mapping", {})
            new_col = params.get("new_column") or col
            before = out[col].copy()
            out[new_col] = out[col].map(lambda x: mapping.get(x, x))
            affected = int((before.astype(str) != out[new_col].astype(str)).sum())
    elif op == "cast_type":
        if col in out.columns:
            target = params.get("target_type")
            if target == "numeric":
                converted = pd.to_numeric(out[col], errors="coerce")
                affected = int(converted.notna().sum())
                out[col] = converted
            elif target == "datetime":
                converted = pd.to_datetime(out[col], errors="coerce", format="mixed")
                affected = int(converted.notna().sum())
                out[col] = converted
            elif target == "string":
                out[col] = out[col].astype("string")
                affected = int(out[col].notna().sum())
    elif op == "sort":
        if col in out.columns:
            out = out.sort_values(by=col, ascending=bool(params.get("ascending", True)), na_position="last").reset_index(drop=True)
            affected = len(out)
    else:
        raise ValueError(f"Unknown cleaning operation: '{op}'.")

    return out, affected


def run_pipeline(raw_df: pd.DataFrame, steps: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Execute full sequence of cleaning steps from immutable raw DataFrame."""
    working = raw_df.copy(deep=True)
    log: List[Dict[str, Any]] = []
    for idx, step in enumerate(steps):
        working, affected = apply_cleaning_step(working, step)
        log.append({"step_number": idx + 1, **step, "affected": affected, "rows_after": len(working), "cols_after": len(working.columns)})
    return working, log
