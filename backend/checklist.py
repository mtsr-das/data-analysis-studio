"""Cleaning Steps checklist: a live diagnosis of the loaded dataset.

This module only reads. It never changes a project, never adds a step, and
every count it reports is computed from the project's current working
dataset, so the same checklist works for any file the user loads.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .data_engine import (
    _classify_date,
    _numeric_view,
    assess_data_quality,
    detect_date_formats,
    detect_dominant_values,
    detect_outliers,
    profile_dataset,
    suggest_range_rules,
)
from .labels import suggest_label_merges
from .missing_data import analyze_missing_data

TAB_LABELS = {
    "overview": "Inspect & Quality",
    "clean": "Clean Pipeline",
    "missing": "Missing Data",
    "eda": "EDA & Plots",
    "stats": "Statistical Tests",
    "code": "Python / R Code",
    "report": "Reports & Export",
}


def _text_columns(df: pd.DataFrame) -> List[str]:
    out = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        if s.dropna().astype(str).str.strip().replace("", np.nan).dropna().shape[0] == 0:
            continue
        out.append(col)
    return out


def _whitespace_report(df: pd.DataFrame) -> Dict[str, Any]:
    per_col = []
    for col in _text_columns(df):
        s = df[col].dropna().astype(str)
        bad = int((s != s.str.strip()).sum())
        if bad:
            per_col.append({"column": col, "cells": bad})
    return {"columns": per_col, "cells": sum(c["cells"] for c in per_col)}


def _case_variants(df: pd.DataFrame) -> List[Dict[str, Any]]:
    out = []
    for col in _text_columns(df):
        s = df[col].dropna().astype(str).str.strip()
        if s.empty:
            continue
        raw_unique = int(s.nunique())
        norm_unique = int(s.str.lower().nunique())
        if 2 <= raw_unique <= 60 and norm_unique < raw_unique:
            out.append({"column": col, "labels": raw_unique, "after_folding": norm_unique})
    return out


def _date_candidates(df: pd.DataFrame) -> List[str]:
    out = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            out.append(col)
            continue
        if not (s.dtype == object or str(s.dtype).startswith("string")):
            continue
        vals = s.dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        if len(vals) < 3:
            continue
        sample = vals.head(400).tolist()
        hits = sum(1 for v in sample if _classify_date(v)[0] not in ("empty", "unparsed"))
        share = hits / max(len(sample), 1)
        name_hint = "date" in str(col).lower() or "time" in str(col).lower()
        if share >= 0.8 and (name_hint or hits >= 10):
            out.append(col)
    return out


def _numbers_as_text(df: pd.DataFrame) -> List[Dict[str, Any]]:
    out = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        vals = s.dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        if len(vals) < 3:
            continue
        cleaned = vals.str.replace(r"[$,]", "", regex=True)
        numeric = pd.to_numeric(cleaned, errors="coerce")
        share = float(numeric.notna().mean())
        if share < 0.5:
            continue
        money = int(vals.str.contains(r"[$£€,]").sum())
        bad = int(numeric.isna().sum())
        out.append({
            "column": col,
            "cells": int(len(vals)),
            "numeric_share": round(share * 100, 1),
            "currency_or_separator_cells": money,
            "non_numeric_cells": bad,
        })
    return out


def _cross_column_check(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    def find(keys: List[str], avoid: tuple = ()) -> Optional[str]:
        for col in df.columns:
            low = str(col).lower()
            if any(k in low for k in keys) and not any(a in low for a in avoid):
                return col
        return None

    total = find(["total", "amount", "revenue", "grand"])
    qty = find(["quantity", "qty", "units"])
    price = find(["unit_price", "unit price", "price"])
    discount = find(["discount", "disc"])
    if not (total and qty and price):
        return None
    t = _numeric_view(df[total])
    q = _numeric_view(df[qty])
    p = _numeric_view(df[price])
    d = _numeric_view(df[discount]).fillna(0.0) if discount else pd.Series(0.0, index=df.index)
    expected = q * p * (1.0 - d / 100.0)
    comparable = t.notna() & q.notna() & p.notna()
    diff = (t - expected).abs()
    tolerance = np.maximum(0.02, expected.abs() * 0.01)
    mismatch = comparable & (diff > tolerance)
    examples = []
    for idx in df.index[mismatch][:5]:
        examples.append({
            "row": int(list(df.index).index(idx) + 1),
            "stored": None if pd.isna(t.loc[idx]) else round(float(t.loc[idx]), 2),
            "expected": None if pd.isna(expected.loc[idx]) else round(float(expected.loc[idx]), 2),
        })
    return {
        "total_column": total,
        "quantity_column": qty,
        "price_column": price,
        "discount_column": discount,
        "checked_rows": int(comparable.sum()),
        "mismatch_rows": int(mismatch.sum()),
        "tolerance_note": "within 2 cents or 1% of the expected amount",
        "examples": examples,
    }


def _outliers_report(df: pd.DataFrame) -> Dict[str, Any]:
    per_col = []
    for col in df.columns:
        num = _numeric_view(df[col])
        if int(num.notna().sum()) < 10:
            continue
        try:
            res = detect_outliers(df, col, method="iqr")
        except ValueError:
            continue
        if res.get("outlier_count"):
            per_col.append({"column": col, "outliers": int(res["outlier_count"]), "bounds": res.get("bounds", {})})
    per_col.sort(key=lambda r: r["outliers"], reverse=True)
    dominant = detect_dominant_values(df)
    return {"columns": per_col, "total": sum(c["outliers"] for c in per_col), "dominance": dominant}


def preview_numbers(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """What converting each text-number column would do, before it is done."""
    out = []
    for item in _numbers_as_text(df):
        col = item["column"]
        vals = df[col].dropna().astype(str).str.strip()
        num = pd.to_numeric(vals.str.replace(r"[$,]", "", regex=True), errors="coerce")
        samples = []
        for before, after in list(zip(vals.tolist(), num.tolist()))[:5]:
            samples.append({"before": before, "after": None if pd.isna(after) else float(after)})
        out.append({
            "column": col,
            "cells": int(len(vals)),
            "convertible": int(num.notna().sum()),
            "blank_after": int(num.isna().sum()),
            "currency_or_separator_cells": int(vals.str.contains(r"[$£€,]").sum()),
            "non_numeric_cells": int(num.isna().sum()),
            "samples": samples,
        })
    return out


def build_cleaning_checklist(df: pd.DataFrame, raw_df: Optional[pd.DataFrame] = None,
                             project: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return the twelve ordered cleaning steps, each diagnosed on this dataset."""
    project = project or {}
    n_rows = int(len(df))
    n_cols = int(len(df.columns))
    profile = profile_dataset(df)
    types: Dict[str, int] = {}
    for col in profile["columns"]:
        kind = col.get("variable_type") or col.get("type") or "unknown"
        types[kind] = types.get(kind, 0) + 1
    missing = analyze_missing_data(df)
    missing_by_col = sorted(
        [(c["name"], int(c["missing"])) for c in profile["columns"] if int(c.get("missing", 0)) > 0],
        key=lambda pair: pair[1], reverse=True,
    )
    applied = project.get("cleaning_steps") or []
    steps_used = len(applied)
    handled_text = {str(st.get("column")) for st in applied if st.get("op") in ("trim_whitespace", "standardize_case")}
    handled_dates = {str(st.get("column")) for st in applied if st.get("op") == "parse_dates"}
    handled_numbers = {str(st.get("column")) for st in applied
                       if st.get("op") == "cast_type" and (st.get("params") or {}).get("target_type") == "numeric"}
    steps: List[Dict[str, Any]] = []

    # 1 ---------------------------------------------------------------- understand
    blank_cells = int(df.isna().sum().sum())
    top_blanks = ", ".join("%s (%d)" % (name, cnt) for name, cnt in missing_by_col[:3])
    steps.append({
        "id": "understand",
        "number": 1,
        "title": "Understand the data",
        "status": "info",
        "count": n_rows,
        "summary": "%s rows and %s columns: %s number, %s text, %s date, %s other. %s cells are blank%s." % (
            f"{n_rows:,}", n_cols,
            types.get("continuous", 0) + types.get("discrete", 0) + types.get("invalid_numeric", 0) + types.get("numeric_with_text", 0),
            types.get("nominal", 0) + types.get("ordinal", 0) + types.get("text", 0) + types.get("binary", 0),
            types.get("datetime", 0),
            types.get("identifier", 0) + types.get("empty", 0),
            f"{blank_cells:,}",
            ("; most in " + top_blanks) if top_blanks else "",
        ),
        "problem": "You cannot judge a cleaning step without knowing the shape of the file: how many rows and columns there are, which columns are numbers, which are labels, which hold dates, and where the blanks sit.",
        "why_order": "First, because every later count is read against this baseline. If you clean before you look, you cannot tell a real improvement from a column you accidentally emptied.",
        "control": {"label": "Inspect & Quality", "tab": "overview", "tool": None, "name": "Quality score, schema table and the missing-cell list"},
        "if_clear": "There is nothing to fix here. These numbers are your before picture; keep them for step 11.",
        "manual": False,
        "details": [{"label": name, "count": cnt} for name, cnt in missing_by_col[:5]],
    })

    # 2 ---------------------------------------------------------------- duplicates
    dup = int(df.duplicated().sum())
    steps.append({
        "id": "duplicates",
        "number": 2,
        "title": "Remove exact duplicate rows",
        "status": "problem" if dup else "clear",
        "count": dup,
        "summary": ("%s rows are exact copies of an earlier row." % f"{dup:,}") if dup else "No row is an exact copy of another.",
        "problem": "An exact duplicate is the same record entered twice. It inflates every count, every total and every average, and it makes a test think you have more evidence than you do.",
        "why_order": "Before anything that rewrites values. Exact duplicates are safe to remove because the rows are identical. Once you standardise labels or fix numbers, rows that were genuinely different records can start to look identical, and a later duplicate removal would then delete real data.",
        "control": {"label": "Clean Pipeline", "tab": "clean", "tool": "standard", "name": "Standard steps, then Drop Exact Duplicates"},
        "if_clear": "Nothing to remove. Leave it: running the step on a clean file only adds a line to the history.",
        "manual": False,
        "details": [],
    })

    # 3 ---------------------------------------------------------------- text cleanup
    text_df = df[[c for c in df.columns if c not in handled_text]]
    ws = _whitespace_report(text_df)
    cases = _case_variants(text_df)
    text_problem = ws["cells"] > 0 or len(cases) > 0
    case_text = ", ".join("%s (%d labels become %d)" % (c["column"], c["labels"], c["after_folding"]) for c in cases[:3])
    steps.append({
        "id": "text",
        "number": 3,
        "title": "Clean text: spaces and casing",
        "status": "problem" if text_problem else "clear",
        "count": ws["cells"],
        "summary": (
            "%s cells carry leading or trailing spaces%s." % (
                f"{ws['cells']:,}",
                ("; %d columns mix casing (%s)" % (len(cases), case_text)) if cases else "",
            )
        ) if text_problem else "No stray spaces and no column mixes casing.",
        "problem": "A space before or after a value makes it a different value to every count and every group: \"Khartoum\" and \"Khartoum \" land in two buckets. Mixed casing does the same: \"CC\", \"cc\" and \"Cc\" look like three labels.",
        "why_order": "Before labels are standardised. Trimming and casing are mechanical and change nothing but the spelling, so they are safe to do first, and they stop the same label from being counted twice in the next step.",
        "control": {"label": "Clean Pipeline", "tab": "clean", "tool": "standard", "name": "Trim Whitespace, then Standardize Casing"},
        "if_clear": "Nothing to do. If only some columns are affected, the table below names them; the step is per column, so you can trim one column without touching the rest.",
        "manual": False,
        "details": [{"label": c["column"], "count": c["cells"]} for c in ws["columns"][:5]]
                   + [{"label": c["column"] + " (casing)", "count": c["labels"]} for c in cases[:5]],
    })

    # 4 ---------------------------------------------------------------- dates
    date_cols = _date_candidates(df)
    date_details = []
    date_problem = False
    date_summary_bits = []
    for col in date_cols:
        if col in handled_dates:
            continue
        report = detect_date_formats(df[col], col)
        stored_as_date = bool(pd.api.types.is_datetime64_any_dtype(df[col]))
        n_formats = len([f for f in report["formats"] if f["bucket"] != "unparsed"])
        amb = int(report["ambiguous"]["total"])
        bad = int(sum(u["count"] for u in report["unparsed"]))
        if (not stored_as_date and n_formats) or n_formats > 1 or amb or bad:
            date_problem = True
        date_summary_bits.append("%s: %d format(s)%s%s" % (
            col, n_formats,
            (", %d ambiguous" % amb) if amb else "",
            (", %d unrecognised" % bad) if bad else "",
        ))
        date_details.append({"label": col, "count": n_formats, "ambiguous": amb, "unparsed": bad,
                             "stored_as_date": stored_as_date,
                             "formats": [{"label": f["label"], "count": f["count"]} for f in report["formats"]]})
    steps.append({
        "id": "dates",
        "number": 4,
        "title": "Parse dates into one real date column",
        "status": ("problem" if date_problem else ("clear" if date_cols else "clear")),
        "count": sum(d["ambiguous"] for d in date_details),
        "summary": ("; ".join(date_summary_bits) if date_summary_bits else "No column looks like a date."),
        "problem": "Text dates cannot be sorted, grouped by month or used in a trend. A column that mixes YYYY-MM-DD with DD/MM/YYYY also hides a worse problem: 03/08/2026 can be two different days, and nothing in the text says which.",
        "why_order": "After the text is trimmed (a stray space stops a date from parsing) and before numbers, labels and ranges. Every later step that groups by month or checks a date range needs a real date column to work on.",
        "control": {"label": "Clean Pipeline", "tab": "clean", "tool": "dates", "name": "Date parser: it shows every format present and asks about the ambiguous ones"},
        "if_clear": "No date column needs work. If the file has no date column at all, skip the step; nothing downstream depends on it.",
        "manual": False,
        "details": date_details,
    })

    # 5 ---------------------------------------------------------------- numbers as text
    numbers = [n for n in _numbers_as_text(df) if n["column"] not in handled_numbers]
    money_cells = sum(n["currency_or_separator_cells"] for n in numbers)
    text_number_cols = [n for n in numbers if n["currency_or_separator_cells"] > 0 or n["non_numeric_cells"] > 0 or n["numeric_share"] >= 99.0]
    steps.append({
        "id": "numbers",
        "number": 5,
        "title": "Fix numbers stored as text",
        "status": "problem" if text_number_cols else "clear",
        "count": money_cells,
        "summary": (
            "%s column(s) hold numbers as text: %s." % (
                len(text_number_cols),
                ", ".join("%s (%s cells with a currency sign or separator%s)" % (
                    n["column"], f"{n['currency_or_separator_cells']:,}",
                    (", %d not a number" % n["non_numeric_cells"]) if n["non_numeric_cells"] else "",
                ) for n in text_number_cols[:3]),
            )
        ) if text_number_cols else "Every number column is stored as a number.",
        "problem": "A column read as text is skipped by every mean, sum, chart and test. \"$58.50\" and \"1,200\" are text, not numbers, so the analysis quietly leaves those rows out.",
        "why_order": "After dates, before labels and ranges. Ranges and outliers compare numbers with numbers: if you check a range while the column is still text, the comparison is a string comparison and the result is meaningless.",
        "control": {"label": "Clean Pipeline", "tab": "clean", "tool": "numbers", "name": "Numbers stored as text: strips currency signs and separators, then converts the column"},
        "if_clear": "Nothing to convert. Leave the column as it is; converting a clean numeric column changes nothing.",
        "manual": False,
        "details": [{"label": n["column"], "count": n["currency_or_separator_cells"] or n["non_numeric_cells"]} for n in numbers[:5]],
    })

    # 6 ---------------------------------------------------------------- labels
    label_groups = []
    label_rows = 0
    for col in _text_columns(df):
        s = df[col].dropna().astype(str).str.strip()
        if s.empty or s.nunique() < 2 or s.nunique() > 200:
            continue
        if float(s.str.len().median()) > 28:
            continue
        report = suggest_label_merges(df[col], col)
        if report["groups"]:
            extra = sum(len(g["members"]) - 1 for g in report["groups"])
            rows = sum(sum(m["count"] for m in g["members"] if m["label"] != g["canonical"]) for g in report["groups"])
            label_rows += rows
            label_groups.append({"column": col, "groups": len(report["groups"]), "labels": extra, "rows": rows,
                                 "examples": [g["canonical"] for g in report["groups"][:3]]})
    steps.append({
        "id": "labels",
        "number": 6,
        "title": "Standardise labels: synonyms and spellings",
        "status": "problem" if label_groups else "clear",
        "count": label_rows,
        "summary": (
            "%s column(s) use more than one spelling for the same thing: %s." % (
                len(label_groups),
                ", ".join("%s (%d group(s), %s rows)" % (g["column"], g["groups"], f"{g['rows']:,}") for g in label_groups[:3]),
            )
        ) if label_groups else "No column mixes spellings of the same label.",
        "problem": "The same thing written several ways becomes several categories. The group-by shows five payment methods when there are three, and the biggest category looks smaller than it is.",
        "why_order": "After text is trimmed and cased, and before ranges and outliers. Standardising first means the range check runs once per real category instead of once per spelling; and it must come after trimming, or \"COD \" never matches \"COD\".",
        "control": {"label": "Clean Pipeline", "tab": "clean", "tool": "labels", "name": "Custom label mapping (or Standardize Labels for the proposals the app finds itself)"},
        "if_clear": "Nothing to merge. Do not force labels together just to reduce the count: if two spellings mean different things, they should stay apart.",
        "manual": False,
        "details": [{"label": g["column"], "count": g["rows"]} for g in label_groups[:5]],
    })

    # 7 ---------------------------------------------------------------- ranges
    suggestions = suggest_range_rules(df)
    violating = [s for s in suggestions if s["violating"] > 0]
    steps.append({
        "id": "ranges",
        "number": 7,
        "title": "Check impossible values with a range",
        "status": "problem" if violating else "clear",
        "count": sum(s["violating"] for s in violating),
        "summary": (
            "%s value(s) sit outside a sensible range: %s." % (
                f"{sum(s['violating'] for s in violating):,}",
                ", ".join("%s %d outside %s-%s" % (s["column"], s["violating"], s["min"], s["max"]) for s in violating[:3]),
            )
        ) if violating else "No value sits outside the obvious ranges that apply to these columns.",
        "problem": "A negative price, a rating of 10 on a 1 to 5 scale, a discount of 150 percent or an age of 155 is not an unusual observation, it is a data error. Left in, it drags averages and hides real patterns.",
        "why_order": "After the numbers are really numbers and the labels are standardised. A range check on text compares strings, and a check before label merging reports the same error once per spelling.",
        "control": {"label": "Clean Pipeline", "tab": "clean", "tool": "ranges", "name": "Range rules: minimum and maximum per column, then flag, blank or delete"},
        "if_clear": (
            "Nothing is out of range. Checked: %s. Keep the rule anyway if the column has a hard limit (a rating cannot be 6), so a future file with the same shape is checked the same way." % (
                ", ".join("%s %s-%s" % (x["column"], x["min"], x["max"]) for x in suggestions[:5])
            )
        ) if suggestions else "No column here has an obvious numeric range. Add one by hand in Range rules if it does.",
        "manual": False,
        "details": [{"label": s["column"], "count": s["violating"]} for s in violating[:6]],
    })

    # 8 ---------------------------------------------------------------- cross-column
    cross = _cross_column_check(df)
    if cross is None:
        cross_summary = "This file has no total / quantity / price trio to check against each other. Pick the columns by hand in the cross-column check if it has one."
        cross_status = "clear"
        cross_count = 0
    else:
        cross_status = "problem" if cross["mismatch_rows"] else "clear"
        cross_count = cross["mismatch_rows"]
        cross_summary = "%s of %s checked rows do not match %s x %s x (1 - %s/100)." % (
            f"{cross['mismatch_rows']:,}",
            f"{cross['checked_rows']:,}",
            cross["quantity_column"], cross["price_column"], cross["discount_column"] or "discount",
        )
    steps.append({
        "id": "cross",
        "number": 8,
        "title": "Check consistency across columns",
        "status": cross_status,
        "count": cross_count,
        "summary": cross_summary,
        "problem": "Each column can look fine on its own and still disagree with another: a total that is not quantity x price, a delivery date before the order date, an age that contradicts a birth year. These errors are invisible in a single-column check.",
        "why_order": "After ranges. You need both numbers to be real numbers and inside their own limits before you can compare them with each other; otherwise every row looks wrong.",
        "control": {"label": "Clean Pipeline", "tab": "clean", "tool": "cross", "name": "Cross-column check: pick the columns and the rule, preview the mismatches, then flag or recompute"},
        "if_clear": "Nothing disagrees within the tolerance. Run the check anyway if the file has the same columns, so a future file is checked the same way.",
        "manual": False,
        "manual_help": [],
        "details": ([{"text": "row %d: stored %s, expected %s" % (e["row"], e["stored"], e["expected"])} for e in cross["examples"]] if cross else []),
        "examples": (cross["examples"] if cross else []),
        "columns_used": ({k: cross[k] for k in ("total_column", "quantity_column", "price_column", "discount_column")} if cross else {}),
        "cross_spec": ({
            "output": cross["total_column"],
            "quantity": cross["quantity_column"],
            "price": cross["price_column"],
            "discount": cross["discount_column"],
            "tolerance": 0.01,
        } if cross else None),
    })

    # 9 ---------------------------------------------------------------- outliers
    outliers = _outliers_report(df)
    steps.append({
        "id": "outliers",
        "number": 9,
        "title": "Check outliers and values that dominate",
        "status": "problem" if outliers["total"] else "clear",
        "count": outliers["total"],
        "summary": (
            "%s value(s) fall outside the usual spread: %s." % (
                f"{outliers['total']:,}",
                ", ".join("%s %d" % (c["column"], c["outliers"]) for c in outliers["columns"][:3]),
            )
        ) if outliers["total"] else "No value stands far outside its column's usual spread.",
        "problem": "One very large or very small value can pull a mean, a trend line or a correlation on its own. It is not automatically an error: it may be your most important customer, or a typo.",
        "why_order": "After impossible values are fixed. A negative price is an outlier too, and checking outliers first buries the real errors among values that are simply large. Fix the impossible ones, then look at what is left.",
        "control": {"label": "Statistical Tests", "tab": "stats", "test": "outliers", "name": "Outliers (IQR / Z-score / Modified Z), and EDA & Plots for the shape"},
        "if_clear": "Nothing stands out. Say so in your notes rather than deleting rows to make a chart look tidier.",
        "manual": False,
        "details": [{"label": c["column"], "count": c["outliers"]} for c in outliers["columns"][:5]],
    })

    # 10 --------------------------------------------------------------- missing
    total_missing = int(df.isna().sum().sum())
    complete = int(df.dropna().shape[0])
    steps.append({
        "id": "missing",
        "number": 10,
        "title": "Decide about missing values",
        "status": "problem" if total_missing else "clear",
        "count": total_missing,
        "summary": (
            "%s missing cell(s) in %d column(s). Dropping every row with a gap would leave %s of %s rows." % (
                f"{total_missing:,}", len(missing_by_col), f"{complete:,}", f"{n_rows:,}",
            )
        ) if total_missing else "No missing cells in the working dataset.",
        "problem": "A blank can mean the value was never recorded, does not apply, or was lost. Each answer calls for a different treatment: keep it, fill it, or drop the row. Filling blindly invents data.",
        "why_order": "Late, after the other checks. Imputing before you have fixed impossible values fills gaps with a mean that the impossible values distorted, and deleting rows before you have counted the problems hides how much data each decision costs.",
        "control": {"label": "Missing Data", "tab": "missing", "tool": None, "name": "Missingness breakdown, Little's MCAR and MICE; or Clean Pipeline for impute and listwise delete"},
        "if_clear": "Nothing to decide. Move on to the review.",
        "manual": False,
        "details": [{"label": name, "count": cnt} for name, cnt in missing_by_col[:6]],
    })

    # 11 --------------------------------------------------------------- review
    quality_now = assess_data_quality(df)
    quality_raw = assess_data_quality(raw_df) if raw_df is not None else None
    steps.append({
        "id": "review",
        "number": 11,
        "title": "Review: compare before and after",
        "status": "info",
        "count": steps_used,
        "summary": "Quality score %s/100 now%s. %d cleaning step(s) applied, %s rows now%s." % (
            quality_now.get("score"),
            (" against %s before cleaning" % quality_raw.get("score")) if quality_raw is not None else "",
            steps_used,
            f"{n_rows:,}",
            (" (raw file had %s)" % f"{len(raw_df):,}") if raw_df is not None else "",
        ),
        "problem": "Cleaning can go too far. A score that went down, a column that became empty, or a category that disappeared are all signs that a step did something you did not intend.",
        "why_order": "After every change. This is the step that catches a mistake before it reaches the report.",
        "control": {"label": "Inspect & Quality", "tab": "overview", "tool": None, "name": "Quality score with its before/after line, and Transformation History in Clean Pipeline"},
        "if_clear": "If the score went up and the row counts still make sense, the cleaning did what you meant.",
        "manual": False,
        "details": [],
    })

    # 12 --------------------------------------------------------------- export
    steps.append({
        "id": "export",
        "number": 12,
        "title": "Export and record the decisions",
        "status": "info",
        "count": steps_used,
        "summary": "%d cleaning step(s) and %d analysis record(s) to export. Every step above is replayed from the raw file, so the export matches the history." % (
            steps_used, len(project.get("analyses") or []),
        ),
        "problem": "A cleaned file without its history cannot be defended six months later. The reader needs to know what was changed, why, and what was left alone.",
        "why_order": "Last, because the export should carry the finished state and the full record of how it was reached.",
        "control": {"label": "Reports & Export", "tab": "report", "tool": None, "name": "Cleaned CSV, PDF/DOCX report, and Python / R Code that reproduces every step"},
        "if_clear": "Nothing to fix; export when the review is clean.",
        "manual": False,
        "details": [],
    })

    # Which columns each step is about, so the button can open the right tool
    # on the right column instead of the first column in the file.
    primary = {
        "text": [c["column"] for c in sorted(ws["columns"], key=lambda c: c["cells"], reverse=True)] + [c["column"] for c in cases],
        "dates": [d["label"] for d in date_details],
        "numbers": [n["column"] for n in sorted(numbers, key=lambda n: n["currency_or_separator_cells"], reverse=True)],
        "labels": [g["column"] for g in sorted(label_groups, key=lambda g: g["rows"], reverse=True)],
        "ranges": [s["column"] for s in violating],
        "cross": [cross["total_column"]] if cross else [],
        "outliers": [c["column"] for c in outliers["columns"]],
        "missing": [name for name, _ in missing_by_col],
    }
    range_hint = None
    if violating:
        range_hint = {"column": violating[0]["column"], "min": violating[0]["min"], "max": violating[0]["max"]}
    for step in steps:
        columns_for_step = primary.get(step["id"], [])
        step["columns"] = columns_for_step
        step["column"] = columns_for_step[0] if columns_for_step else None
        if step["id"] == "ranges":
            step["range"] = range_hint

    problems = sum(1 for s in steps if s["status"] == "problem")
    manual = sum(1 for s in steps if s["manual"])
    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_steps_applied": steps_used,
        "problems_found": problems,
        "manual_steps": manual,
        "steps": steps,
        "note": "This tab only reads the dataset. Nothing is changed here; every step routes to the control that does the work.",
    }
