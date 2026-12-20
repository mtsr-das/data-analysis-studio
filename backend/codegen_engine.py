"""
Data Analysis Studio v2.3 - Reproducible Python / R code generation
===================================================================
The generator emits runnable, self-contained analysis scripts that reproduce
exactly what the application computed, using the same statistical procedures as
``backend/stats_engine.py`` (SciPy for classical tests, statsmodels for OLS,
logistic regression and Cox proportional hazards via ``PHReg``).

Two calling conventions share one implementation
------------------------------------------------
1. Full-pipeline form (used by the API, the frontend export and the tests)::

       generate_python_script(dataset_name, cleaning_steps, analyses, sheet_name=None)
       generate_r_script(dataset_name, cleaning_steps, analyses, sheet_name=None)

   ``analyses`` is the same specification list the API stores on a project, e.g.
   ``{"type": "cox_ph", "time": "followup_months", "event": "cvd_event",
   "predictors": ["age"], "ties": "breslow"}``.

2. Single-analysis form (kept for callers that generate one snippet)::

       generate_python_script("descriptive", "cohort.csv", ["age"])
       generate_r_script("cox_ph", "cohort.csv", "os_months", "status", ["age"])

Both forms produce real analysis code - there are no placeholder prints.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

PYTHON_KINDS = {
    "descriptive", "ttest", "mann_whitney", "wilcoxon", "paired_t", "anova",
    "kruskal", "chi_square", "fisher", "correlation", "ols", "logit",
    "epi_2x2", "diagnostic_2x2", "roc", "kaplan_meier", "cox_ph",
}
R_KINDS = PYTHON_KINDS

CODEGEN_VERSION = "2.3.0"

PY_HEADER = '''# Data Analysis Studio v2.3 - generated analysis script
# Generated: {generated}
# Dataset:   {dataset}
# Cleaning steps: {n_steps}   Analyses: {n_analyses}
# Reproduce with:  python {script_name}
#
# This script is self-contained: it only needs pandas, numpy, scipy and
# statsmodels, the same libraries the application uses.
import json
import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

DATASET = {dataset_literal}
SHEET = {sheet_literal}
RESULTS = {{
    "dataset": {dataset_literal},
    "sheet": {sheet_literal},
    "cleaning_steps": {steps_json},
    "analyses": [],
}}


def load_dataset(path, sheet=None):
    """Load CSV, TSV or Excel exactly as the application imports it."""
    lowered = str(path).lower()
    if lowered.endswith((".xlsx", ".xls")):
        frame = pd.read_excel(path, sheet_name=sheet if sheet else 0)
    elif lowered.endswith((".tsv", ".txt")):
        frame = pd.read_csv(path, sep="\\t")
    else:
        frame = pd.read_csv(path)
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def numeric(frame, column):
    series = pd.to_numeric(frame[column], errors="coerce").astype(float)
    return series.replace([np.inf, -np.inf], np.nan).dropna()


def two_groups(frame, outcome, group):
    y = pd.to_numeric(frame[outcome], errors="coerce")
    g = frame[group].astype("object")
    keep = y.notna() & g.notna()
    y, g = y[keep], g[keep].astype(str)
    levels = sorted(g.unique())
    if len(levels) != 2:
        raise ValueError("Group column '%s' must have exactly 2 levels (found %d)" % (group, len(levels)))
    return levels, y[g == levels[0]].to_numpy(float), y[g == levels[1]].to_numpy(float)


def km_curve(times, events):
    """Kaplan-Meier product-limit estimate with Greenwood variance."""
    rows = sorted(zip([float(t) for t in times], [int(bool(e)) for e in events]))
    at_risk, surv, greenwood, out, i = len(rows), 1.0, 0.0, [], 0
    while i < len(rows):
        t = rows[i][0]
        deaths = censored = 0
        while i < len(rows) and rows[i][0] == t:
            if rows[i][1] == 1:
                deaths += 1
            else:
                censored += 1
            i += 1
        prior = surv
        if deaths > 0:
            surv *= 1.0 - deaths / at_risk
            if at_risk > deaths:
                greenwood += deaths / (at_risk * (at_risk - deaths))
        out.append({{"time": round(t, 6), "at_risk": at_risk, "events": deaths,
                     "censored": censored, "survival": round(surv, 6),
                     "survival_prior": round(prior, 6),
                     "se_greenwood": round(surv * math.sqrt(greenwood), 6)}})
        at_risk -= deaths + censored
    return out


def log_rank(groups):
    """Mantel-Haenszel log-rank test using the hypergeometric covariance form."""
    labels = list(groups)
    k = len(labels)
    pooled = []
    for gi, label in enumerate(labels):
        for t, e in zip(*groups[label]):
            pooled.append((float(t), int(bool(e)), gi))
    pooled.sort()
    observed = np.zeros(k)
    expected = np.zeros(k)
    variance = np.zeros((k, k))
    idx, total = 0, len(pooled)
    while idx < total:
        t = pooled[idx][0]
        j = idx
        while j < total and pooled[j][0] == t:
            j += 1
        at_risk = np.zeros(k)
        for pos in range(idx, total):
            at_risk[pooled[pos][2]] += 1
        deaths = np.zeros(k)
        for pos in range(idx, j):
            if pooled[pos][1] == 1:
                deaths[pooled[pos][2]] += 1
        d = float(deaths.sum())
        n = float(at_risk.sum())
        if d > 0 and n > 0:
            observed += deaths
            expected += d * at_risk / n
            if n > 1:
                scale = (n - d) / (n * n * (n - 1))
                for a in range(k):
                    for b in range(k):
                        if a == b:
                            variance[a, b] += d * at_risk[a] * (n - at_risk[a]) * scale
                        else:
                            variance[a, b] -= d * at_risk[a] * at_risk[b] * scale
        idx = j
    u = observed - expected
    chi2 = float(u @ np.linalg.pinv(variance) @ u)
    dof = k - 1
    return {{"chi2": chi2, "df": dof, "p_value": float(stats.chi2.sf(chi2, dof))}}


def rank_auc(y, score):
    y = np.asarray(y, float)
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    ranks = stats.rankdata(np.asarray(score, float))
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def cox_null_loglik(times, events, ties="breslow"):
    """Partial log-likelihood of the null Cox model (all relative hazards equal 1)."""
    order = np.argsort(times)
    t_sorted = np.asarray(times, float)[order]
    e_sorted = np.asarray(events, int)[order]
    n_total = len(t_sorted)
    ll = 0.0
    idx = 0
    while idx < n_total:
        t = t_sorted[idx]
        j = idx
        d = 0
        while j < n_total and t_sorted[j] == t:
            if e_sorted[j] == 1:
                d += 1
            j += 1
        if d > 0:
            at_risk = n_total - idx
            if ties == "efron":
                for lag in range(d):
                    ll -= math.log(max(at_risk - lag, 1e-12))
            else:
                ll -= d * math.log(max(at_risk, 1e-12))
        idx = j
    return float(ll)


def cox_design(frame, predictors):
    parts, terms = [], []
    for p in predictors:
        column = frame[p]
        numeric_column = pd.to_numeric(column, errors="coerce")
        if numeric_column.notna().sum() == column.notna().sum() and column.dropna().nunique() > 1:
            parts.append(numeric_column.rename(p))
            terms.append(p)
        else:
            for level in sorted({{str(v) for v in column.dropna().unique()}})[1:]:
                name = "%s[T.%s]" % (p, level)
                parts.append((column.astype(str) == level).astype(float).rename(name))
                terms.append(name)
    return pd.concat(parts, axis=1), terms
'''

PY_CLEAN_BLOCK = '''
# ---------------------------------------------------------------------------
# Data cleaning pipeline (mirrors the application's reproducible steps)
# ---------------------------------------------------------------------------
df = load_dataset(DATASET, SHEET)
RESULTS["raw_rows"] = int(len(df))
{clean_code}

df.to_csv("cleaned_dataset.csv", index=False)
RESULTS["n_rows"] = int(len(df))
RESULTS["n_columns"] = int(df.shape[1])
print("Cleaned dataset: %d rows x %d columns -> cleaned_dataset.csv" % (len(df), df.shape[1]))
'''


# ---------------------------------------------------------------------------
# Cleaning-step code emitters
# ---------------------------------------------------------------------------
def _py_parse_dates_code(col: str, params: Dict[str, Any]) -> str:
    """Emit Python that reproduces the date parser exactly, decision for decision."""
    from .data_engine import DATE_FORMAT_SPECS

    resolutions = dict(params.get("resolutions") or {})
    new_col = params.get("new_column") or "%s_parsed" % col
    flag_col = params.get("flag_column") or "%s_flag" % col
    specs = ",\n    ".join(
        "(%r, %r, %r, %r)" % (s["bucket"], s["regex"], s["strptime"], s["family"]) for s in DATE_FORMAT_SPECS
    )
    tpl = '''import re as _re
from datetime import datetime as _dt
_specs = [
    __SPECS__
]
_res = __RES__


def _parse_date(_raw):
    _s = "" if _raw is None else str(_raw).strip()
    if not _s or _s.lower() in ("nan", "nat", "none"):
        return None, ""
    for _bucket, _rx, _fmt, _fam in _specs:
        if not _re.match(_rx, _s):
            continue
        if _fam in ("num_dash", "num_slash"):
            _sep = "-" if _fam == "num_dash" else "/"
            _parts = _s.split(_sep)
            _a, _b = int(_parts[0]), int(_parts[1])
            if _a > 12:
                _order = "dmy"
            elif _b > 12:
                _order = "mdy"
            elif _a == _b:
                _order = "same"
            else:
                _order = "amb"
            if _order == "amb":
                _choice = str(_res.get(_fam, "flag")).lower()
                if _choice not in ("mdy", "dmy"):
                    return None, "ambiguous, left flagged: " + _s
                _afmt = ("%d" + _sep + "%m" + _sep + "%Y") if _choice == "dmy" else ("%m" + _sep + "%d" + _sep + "%Y")
                try:
                    _d = _dt.strptime(_s, _afmt).date()
                except ValueError:
                    return None, "ambiguous and not a real date: " + _s
                _note = "read as day-first (ambiguous): " if _choice == "dmy" else "read as month-first (ambiguous): "
                return _d, _note + _s
            _fmt = ("%d" + _sep + "%m" + _sep + "%Y") if _order == "dmy" else ("%m" + _sep + "%d" + _sep + "%Y")
        try:
            return _dt.strptime(_s, _fmt).date(), ""
        except ValueError:
            return None, "unparsed: " + _s
    return None, "unparsed: " + _s


_parsed = [_parse_date(_v) for _v in df[__COL__].tolist()]
df[__NEW__] = pd.to_datetime(pd.Series([_p for _p, _f in _parsed], index=df.index), errors="coerce")
_flag_values = pd.Series([_f for _p, _f in _parsed], index=df.index, dtype=object)
if _flag_values.astype(str).str.len().gt(0).any():
    df[__FLAG__] = _flag_values'''
    return (tpl.replace("__SPECS__", specs)
               .replace("__RES__", repr(resolutions))
               .replace("__COL__", repr(col))
               .replace("__NEW__", repr(new_col))
               .replace("__FLAG__", repr(flag_col)))


def _r_parse_dates_code(col: str, params: Dict[str, Any]) -> str:
    """Emit R that reproduces the same date decisions."""
    resolutions = dict(params.get("resolutions") or {})
    new_col = params.get("new_column") or "%s_parsed" % col
    flag_col = params.get("flag_column") or "%s_flag" % col
    q = _r_quote
    out: List[str] = []
    out.append('.d <- trimws(as.character(df[[%s]]))' % q(col))
    out.append('.d[is.na(df[[%s]])] <- NA_character_' % q(col))
    out.append('.parsed <- as.Date(rep(NA_character_, length(.d)))')
    out.append('.flag <- rep("", length(.d))')
    out.append('.i <- which(grepl("^\\\\d{4}-\\\\d{1,2}-\\\\d{1,2}$", .d))')
    out.append('.parsed[.i] <- as.Date(.d[.i], format = "%Y-%m-%d")')
    out.append('.i <- which(grepl("^\\\\d{4}/\\\\d{1,2}/\\\\d{1,2}$", .d))')
    out.append('.parsed[.i] <- as.Date(.d[.i], format = "%Y/%m/%d")')
    out.append('.i <- which(grepl("^\\\\d{1,2}-[A-Za-z]{3,9}-\\\\d{4}$", .d))')
    out.append('.parsed[.i] <- as.Date(.d[.i], format = "%d-%b-%Y")')
    for family, sep, pat in (("num_dash", "-", "^\\\\d{1,2}-\\\\d{1,2}-\\\\d{4}$"),
                             ("num_slash", "/", "^\\\\d{1,2}/\\\\d{1,2}/\\\\d{4}$")):
        var = "nd" if family == "num_dash" else "ns"
        out.append('.%s <- which(grepl("%s", .d))' % (var, pat))
        out.append('.%sa <- as.integer(sub("^(\\\\d{1,2})%s.*$", "\\\\1", .d[.%s]))' % (var, sep, var))
        out.append('.%sb <- as.integer(sub("^\\\\d{1,2}%s(\\\\d{1,2})%s.*$", "\\\\1", .d[.%s]))' % (var, sep, sep, var))
        out.append('.i <- .%s[.%sa > 12]; .parsed[.i] <- as.Date(.d[.i], format = "%%d%s%%m%s%%Y")' % (var, var, sep, sep))
        out.append('.i <- .%s[.%sb > 12]; .parsed[.i] <- as.Date(.d[.i], format = "%%m%s%%d%s%%Y")' % (var, var, sep, sep))
        out.append('.i <- .%s[.%sa == .%sb]; .parsed[.i] <- as.Date(.d[.i], format = "%%m%s%%d%s%%Y")' % (var, var, var, sep, sep))
        out.append('.i <- .%s[.%sa <= 12 & .%sb <= 12 & .%sa != .%sb]' % (var, var, var, var, var))
        choice = str(resolutions.get(family, "flag")).lower()
        if choice == "dmy":
            out.append('.parsed[.i] <- as.Date(.d[.i], format = "%%d%s%%m%s%%Y")' % (sep, sep))
            out.append('.flag[.i] <- paste0("read as day-first (ambiguous): ", .d[.i])')
        elif choice == "mdy":
            out.append('.parsed[.i] <- as.Date(.d[.i], format = "%%m%s%%d%s%%Y")' % (sep, sep))
            out.append('.flag[.i] <- paste0("read as month-first (ambiguous): ", .d[.i])')
        else:
            out.append('.flag[.i] <- paste0("ambiguous, left flagged: ", .d[.i])')
    out.append('.i <- which(is.na(.parsed) & !is.na(.d) & trimws(.d) != "" & .flag == "")')
    out.append('.flag[.i] <- paste0("unparsed: ", .d[.i])')
    out.append('df[[%s]] <- .parsed' % q(new_col))
    out.append('df[[%s]] <- .flag' % q(flag_col))
    return "\n".join(out)


def _clean_code(steps: Sequence[Dict[str, Any]], language: str = "python") -> str:
    """Emit reproducible cleaning code for each step (python or r)."""
    lines: List[str] = []
    for idx, step in enumerate(steps or [], start=1):
        op = step.get("op")
        col = step.get("column")
        params = step.get("params") or {}
        if language == "python":
            lines.append("# Step %d: %s%s" % (idx, op, (" on " + str(col)) if col else ""))
            if op == "drop_duplicates":
                subset = params.get("subset")
                keep = params.get("keep", "first")
                if subset:
                    lines.append("df = df.drop_duplicates(subset=%r, keep=%r).reset_index(drop=True)" % (subset, keep))
                else:
                    lines.append("df = df.drop_duplicates(keep=%r).reset_index(drop=True)" % (keep,))
            elif op == "drop_column":
                lines.append("if %r in df.columns:\n    df = df.drop(columns=[%r])" % (col, col))
            elif op == "rename_column":
                lines.append("if %r in df.columns:\n    df = df.rename(columns={%r: %r})"
                             % (col, col, params.get("new_name")))
            elif op == "trim_whitespace":
                lines.append("_m = df[%r].notna()\ndf.loc[_m, %r] = df.loc[_m, %r].astype(str).str.strip()" % (col, col, col))
            elif op == "standardize_case":
                case = params.get("case", "title")
                method = {"title": "str.title()", "lower": "str.lower()", "upper": "str.upper()"}.get(case, "str.title()")
                lines.append("_m = df[%r].notna()\ndf.loc[_m, %r] = df.loc[_m, %r].astype(str).str.strip().%s" % (col, col, col, method))
            elif op == "standardize_labels":
                mapping = params.get("mapping") or {}
                if mapping:
                    lines.append(
                        "_mapping = %r\n_m = df[%r].notna()\ndf.loc[_m, %r] = df.loc[_m, %r].astype(str).map(lambda v: _mapping.get(v, v))"
                        % (mapping, col, col, col)
                    )
            elif op == "replace_value":
                new_value = params.get("new_value")
                if new_value == "__NAN__":
                    lines.append("df.loc[df[%r] == %r, %r] = np.nan" % (col, params.get("old_value"), col))
                else:
                    lines.append("df.loc[df[%r] == %r, %r] = %r" % (col, params.get("old_value"), col, new_value))
            elif op == "impute":
                strategy = params.get("strategy", "median")
                if strategy in {"mean", "median"}:
                    lines.append("_num = pd.to_numeric(df[%r], errors='coerce')\ndf[%r] = _num.fillna(_num.%s())"
                                 % (col, col, strategy))
                elif strategy == "mode":
                    lines.append("_mode = df[%r].mode(dropna=True)\nif len(_mode):\n    df[%r] = df[%r].fillna(_mode.iloc[0])"
                                 % (col, col, col))
                elif strategy == "constant":
                    lines.append("df[%r] = df[%r].fillna(%r)" % (col, col, params.get("value")))
                elif strategy == "drop_rows":
                    lines.append("df = df.dropna(subset=[%r]).reset_index(drop=True)" % (col,))
            elif op == "listwise_delete":
                cols = params.get("columns") or []
                if cols:
                    lines.append("df = df.dropna(subset=%r).reset_index(drop=True)" % (cols,))
                else:
                    lines.append("df = df.dropna().reset_index(drop=True)")
            elif op == "filter_range":
                lo, hi = params.get("min"), params.get("max")
                conds = []
                if lo is not None:
                    conds.append("_num >= %r" % (float(lo),))
                if hi is not None:
                    conds.append("_num <= %r" % (float(hi),))
                lines.append("_num = pd.to_numeric(df[%r], errors='coerce')\ndf = df[%s].reset_index(drop=True)"
                             % (col, " & ".join(conds) if conds else "_num.notna()"))
            elif op == "exclude_rows":
                lines.append("df = df.drop(index=[i for i in %r if i in df.index]).reset_index(drop=True)"
                             % (list(params.get("indices", [])),))
            elif op == "transform":
                method = params.get("method", "log1p")
                new_col = params.get("new_column") or "%s_%s" % (col, method)
                if method == "log1p":
                    expr = "np.log1p(_num)"
                elif method == "sqrt":
                    expr = "np.sqrt(_num)"
                elif method == "zscore":
                    expr = "(_num - _num.mean()) / _num.std(ddof=1)"
                elif method == "minmax":
                    expr = "(_num - _num.min()) / (_num.max() - _num.min())"
                else:
                    raise ValueError("Unsupported transform '%s' in code generation." % method)
                lines.append("_num = pd.to_numeric(df[%r], errors='coerce')\ndf[%r] = %s" % (col, new_col, expr))
            elif op == "recode":
                new_col = params.get("new_column") or col
                lines.append("_map = %r\ndf[%r] = df[%r].map(lambda v: _map.get(v, v))"
                             % (params.get("mapping", {}), new_col, col))
            elif op == "cast_type":
                target = params.get("target_type")
                if target == "numeric":
                    if params.get("strip_currency"):
                        lines.append("df[%r] = pd.to_numeric(df[%r].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')" % (col, col))
                    else:
                        lines.append("df[%r] = pd.to_numeric(df[%r], errors='coerce')" % (col, col))
                elif target == "datetime":
                    lines.append("df[%r] = pd.to_datetime(df[%r], errors='coerce')" % (col, col))
                elif target == "string":
                    lines.append("df[%r] = df[%r].astype('string')" % (col, col))
            elif op == "sort":
                lines.append("df = df.sort_values(by=%r, ascending=%r, na_position='last').reset_index(drop=True)"
                             % (col, bool(params.get("ascending", True))))
            elif op == "label_mapping":
                mapping = params.get("mapping") or {}
                if mapping:
                    if params.get("ignore_case"):
                        lines.append(
                            "_map = {str(k).strip().lower(): v for k, v in %r.items()}\n_m = df[%r].notna()\ndf.loc[_m, %r] = df.loc[_m, %r].astype(str).map(lambda v: _map.get(v.strip().lower(), v))"
                            % (mapping, col, col, col)
                        )
                    else:
                        lines.append(
                            "_map = %r\n_m = df[%r].notna()\ndf.loc[_m, %r] = df.loc[_m, %r].astype(str).map(lambda v: _map.get(v, v))"
                            % (mapping, col, col, col)
                        )
            elif op == "parse_dates":
                lines.append(_py_parse_dates_code(col, params))
            elif op == "range_rules":
                rules = params.get("rules") or []
                drop_terms = []
                for ridx, rule in enumerate(rules, start=1):
                    rc = rule.get("column")
                    lo, hi = rule.get("min"), rule.get("max")
                    action = str(rule.get("action", "flag")).lower()
                    num = "_num%d" % ridx
                    mask = "_mask%d" % ridx
                    lines.append("if not pd.api.types.is_numeric_dtype(df[%r]):\n    %s = pd.to_numeric(df[%r].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')\nelse:\n    %s = df[%r]"
                                 % (rc, num, rc, num, rc))
                    conds = []
                    if lo is not None:
                        conds.append("%s < %r" % (num, float(lo)))
                    if hi is not None:
                        conds.append("%s > %r" % (num, float(hi)))
                    lines.append("%s = (%s).fillna(False)" % (mask, " | ".join("(%s)" % c for c in conds)))
                    if action == "blank":
                        lines.append("if pd.api.types.is_numeric_dtype(df[%r]):\n    df[%r] = pd.to_numeric(df[%r], errors='coerce').astype(float)\ndf.loc[%s, %r] = np.nan"
                                     % (rc, rc, rc, mask, rc))
                    elif action == "flag":
                        lines.append("_flag%d = pd.Series('', index=df.index, dtype=object)" % ridx)
                        if lo is not None:
                            lines.append("_flag%d[%s & (%s < %r)] = 'below %s'" % (ridx, mask, num, float(lo), ("%g" % float(lo))))
                        if hi is not None:
                            lines.append("_flag%d[%s & (%s > %r)] = 'above %s'" % (ridx, mask, num, float(hi), ("%g" % float(hi))))
                        lines.append("if %s.any():\n    df[%r] = _flag%d" % (mask, "%s_flag" % rc, ridx))
                    else:
                        drop_terms.append(mask)
                if drop_terms:
                    lines.append("_drop = %s" % " | ".join(drop_terms))
                    lines.append("df = df[~_drop.fillna(False)].reset_index(drop=True)")
            elif op == "cross_check":
                spec = params or {}
                q = spec.get("quantity")
                pr = spec.get("price")
                dsc = spec.get("discount")
                out_col = spec.get("output")
                tol = float(spec.get("tolerance") if spec.get("tolerance") not in (None, "") else 0.01)
                action = str(spec.get("action", "flag")).lower()
                lines.append("_q = pd.to_numeric(df[%r].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')" % q)
                lines.append("_p = pd.to_numeric(df[%r].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')" % pr)
                if dsc:
                    lines.append("_d = pd.to_numeric(df[%r].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce').fillna(0.0)" % dsc)
                else:
                    lines.append("_d = pd.Series(0.0, index=df.index)")
                lines.append("_st = pd.to_numeric(df[%r].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')" % out_col)
                lines.append("_exp = _q * _p * (1.0 - _d / 100.0)")
                lines.append("_mask = (_st.notna() & _q.notna() & _p.notna() & ((_st - _exp).abs() > np.maximum(0.02, _exp.abs() * %r))).fillna(False)" % tol)
                if action == "recompute":
                    lines.append("df[%r] = _exp.where(_mask, _st)" % out_col)
                else:
                    lines.append("if _mask.any():\n    _flag = pd.Series('', index=df.index, dtype=object).mask(_mask, 'expected ' + _exp.round(2).astype(str))\n    df[%r] = _flag.where(_mask, '')" % ("%s_check_flag" % out_col))
            else:
                raise ValueError("Unsupported cleaning operation '%s' in code generation." % op)
        else:  # R
            lines.append("# Step %d: %s%s" % (idx, op, (" on " + str(col)) if col else ""))
            if op == "drop_duplicates":
                lines.append("df <- df[!duplicated(df), , drop = FALSE]")
            elif op == "drop_column":
                lines.append('if ("%s" %%in%% names(df)) df[["%s"]] <- NULL' % (col, col))
            elif op == "rename_column":
                lines.append('if ("%s" %%in%% names(df)) names(df)[names(df) == "%s"] <- "%s"'
                             % (col, col, params.get("new_name")))
            elif op == "trim_whitespace":
                lines.append('df[["%s"]] <- trimws(as.character(df[["%s"]]))' % (col, col))
            elif op == "standardize_case":
                fn = {"title": "tools::toTitleCase", "lower": "tolower", "upper": "toupper"}.get(params.get("case", "title"), "tools::toTitleCase")
                lines.append('df[["%s"]] <- %s(trimws(as.character(df[["%s"]])))' % (col, fn, col))
            elif op == "standardize_labels":
                mapping = params.get("mapping") or {}
                if mapping:
                    pairs = ", ".join('%r = %r' % (k, v) for k, v in mapping.items())
                    lines.append('_map <- c(%s)\n_hit <- df[["%s"]] %%in%% names(_map)\ndf[["%s"]][_hit] <- unname(_map[df[["%s"]][_hit]])' % (pairs, col, col, col))
            elif op == "replace_value":
                lines.append('df[["%s"]][df[["%s"]] == %r] <- %r' % (col, col, params.get("old_value"), params.get("new_value")))
            elif op == "impute":
                strategy = params.get("strategy", "median")
                if strategy == "mean":
                    lines.append('df[["%s"]][is.na(df[["%s"]])] <- mean(df[["%s"]], na.rm = TRUE)' % (col, col, col))
                elif strategy == "median":
                    lines.append('df[["%s"]][is.na(df[["%s"]])] <- median(df[["%s"]], na.rm = TRUE)' % (col, col, col))
                elif strategy == "mode":
                    lines.append('_mode <- names(sort(table(df[["%s"]]), decreasing = TRUE))[1]\ndf[["%s"]][is.na(df[["%s"]])] <- _mode' % (col, col, col))
                elif strategy == "drop_rows":
                    lines.append('df <- df[!is.na(df[["%s"]]), , drop = FALSE]' % (col,))
            elif op == "listwise_delete":
                lines.append("df <- df[stats::complete.cases(df), , drop = FALSE]")
            elif op == "filter_range":
                conds = []
                if params.get("min") is not None:
                    conds.append('df[["%s"]] >= %r' % (col, float(params["min"])))
                if params.get("max") is not None:
                    conds.append('df[["%s"]] <= %r' % (col, float(params["max"])))
                if conds:
                    lines.append("df <- df[%s, , drop = FALSE]" % (" & ".join(conds)))
            elif op == "transform":
                method = params.get("method", "log1p")
                new_col = params.get("new_column") or "%s_%s" % (col, method)
                expr = {"log1p": "log1p(df[[\"%s\"]])" % col, "sqrt": "sqrt(df[[\"%s\"]])" % col,
                        "zscore": "as.numeric(scale(df[[\"%s\"]]))" % col,
                        "minmax": "(df[[\"%s\"]] - min(df[[\"%s\"]], na.rm = TRUE)) / (max(df[[\"%s\"]], na.rm = TRUE) - min(df[[\"%s\"]], na.rm = TRUE))" % (col, col, col, col)
                        }.get(method)
                if expr is None:
                    raise ValueError("Unsupported transform '%s' in R code generation." % method)
                lines.append('df[["%s"]] <- %s' % (new_col, expr))
            elif op == "recode":
                new_col = params.get("new_column") or col
                for old, new in (params.get("mapping") or {}).items():
                    lines.append('df[["%s"]][df[["%s"]] == %r] <- %r' % (new_col, col, old, new))
            elif op == "cast_type":
                if params.get("target_type") == "numeric":
                    if params.get("strip_currency"):
                        lines.append('df[["%s"]] <- suppressWarnings(as.numeric(gsub("[$,]", "", as.character(df[["%s"]]))))' % (col, col))
                    else:
                        lines.append('df[["%s"]] <- as.numeric(df[["%s"]])' % (col, col))
            elif op == "sort":
                lines.append('df <- df[order(df[["%s"]]), , drop = FALSE]' % col)
            elif op == "label_mapping":
                mapping = params.get("mapping") or {}
                if mapping:
                    if params.get("ignore_case"):
                        pairs = ", ".join('%r = %r' % (str(k).strip().lower(), v) for k, v in mapping.items())
                        lines.append('_map <- c(%s)\n_m <- tolower(trimws(as.character(df[["%s"]])))\n_hit <- _m %%in%% names(_map)\ndf[["%s"]][_hit] <- unname(_map[_m[_hit]])' % (pairs, col, col))
                    else:
                        pairs = ", ".join('%r = %r' % (k, v) for k, v in mapping.items())
                        lines.append('_map <- c(%s)\n_hit <- df[["%s"]] %%in%% names(_map)\ndf[["%s"]][_hit] <- unname(_map[df[["%s"]][_hit]])' % (pairs, col, col, col))
            elif op == "parse_dates":
                lines.append(_r_parse_dates_code(col, params))
            elif op == "range_rules":
                rules = params.get("rules") or []
                drop_terms = []
                for ridx, rule in enumerate(rules, start=1):
                    rc = rule.get("column")
                    lo, hi = rule.get("min"), rule.get("max")
                    action = str(rule.get("action", "flag")).lower()
                    num = "_num%d" % ridx
                    mask = "_mask%d" % ridx
                    lines.append('%s <- suppressWarnings(as.numeric(gsub("[$,]", "", as.character(df[["%s"]]))))' % (num, rc))
                    conds = []
                    if lo is not None:
                        conds.append("%s < %r" % (num, float(lo)))
                    if hi is not None:
                        conds.append("%s > %r" % (num, float(hi)))
                    lines.append("%s <- !is.na(%s) & (%s)" % (mask, num, " | ".join(conds)))
                    if action == "blank":
                        lines.append('df[["%s"]][%s] <- NA' % (rc, mask))
                    elif action == "flag":
                        lines.append('_flag%d <- rep("", nrow(df))' % ridx)
                        if lo is not None:
                            lines.append('_flag%d[%s & (%s < %r)] <- "below %s"' % (ridx, mask, num, float(lo), ("%g" % float(lo))))
                        if hi is not None:
                            lines.append('_flag%d[%s & (%s > %r)] <- "above %s"' % (ridx, mask, num, float(hi), ("%g" % float(hi))))
                        lines.append('df[["%s_flag"]] <- _flag%d' % (rc, ridx))
                    else:
                        drop_terms.append(mask)
                if drop_terms:
                    lines.append("_drop <- %s" % " | ".join(drop_terms))
                    lines.append("df <- df[!_drop, , drop = FALSE]")
            elif op == "cross_check":
                spec = params or {}
                q = spec.get("quantity")
                pr = spec.get("price")
                dsc = spec.get("discount")
                out_col = spec.get("output")
                tol = float(spec.get("tolerance") if spec.get("tolerance") not in (None, "") else 0.01)
                action = str(spec.get("action", "flag")).lower()
                lines.append('_q <- suppressWarnings(as.numeric(gsub("[$,]", "", as.character(df[["%s"]]))))' % q)
                lines.append('_p <- suppressWarnings(as.numeric(gsub("[$,]", "", as.character(df[["%s"]]))))' % pr)
                if dsc:
                    lines.append('_d <- suppressWarnings(as.numeric(gsub("[$,]", "", as.character(df[["%s"]])))); _d[is.na(_d)] <- 0' % dsc)
                else:
                    lines.append("_d <- rep(0, nrow(df))")
                lines.append('_st <- suppressWarnings(as.numeric(gsub("[$,]", "", as.character(df[["%s"]]))))' % out_col)
                lines.append("_exp <- _q * _p * (1 - _d / 100)")
                lines.append("_mask <- !is.na(_st) & !is.na(_q) & !is.na(_p) & (abs(_st - _exp) > pmax(0.02, abs(_exp) * %r))" % tol)
                if action == "recompute":
                    lines.append('df[["%s"]] <- ifelse(_mask, _exp, _st)' % out_col)
                else:
                    lines.append('_flag <- rep("", nrow(df)); _flag[_mask] <- paste0("expected ", round(_exp[_mask], 2)); df[["%s"]] <- _flag' % ("%s_check_flag" % out_col))
            else:
                raise ValueError("Unsupported cleaning operation '%s' in R code generation." % op)
    return "\n".join(lines) if lines else ("# No cleaning steps were applied." if language == "python" else "# No cleaning steps were applied.")


# ---------------------------------------------------------------------------
# Python analysis code emitters
# ---------------------------------------------------------------------------
def _need(spec: Dict[str, Any], *keys: str) -> List[Any]:
    missing = [k for k in keys if spec.get(k) in (None, "", [])]
    if missing:
        raise ValueError(
            "Analysis '%s' is missing required field(s): %s" % (spec.get("type"), ", ".join(missing))
        )
    return [spec[k] for k in keys]


def _py_analysis_code(idx: int, spec: Dict[str, Any]) -> str:
    atype = spec.get("type") or spec.get("kind")
    head = "# --- Analysis %d: %s ---\n" % (idx, atype)
    tail = 'RESULTS["analyses"].append(_out)\n'
    body: List[str] = ['_out = {"type": %r}' % atype]

    if atype == "descriptive":
        (column,) = _need(spec, "column")
        body.append("_s = numeric(df, %r)" % column)
        body.append("_n = int(len(_s)); _m = float(_s.mean()); _sd = float(_s.std(ddof=1)); _se = _sd / math.sqrt(_n)")
        body.append("_tc = float(stats.t.ppf(0.975, _n - 1))")
        body.append('_out.update({"test_name": "Descriptive Statistics (%s)", "column": %r, "n": _n,'
                    ' "mean": _m, "sd": _sd, "se": _se, "median": float(_s.median()),'
                    ' "q1": float(_s.quantile(0.25)), "q3": float(_s.quantile(0.75)),'
                    ' "iqr": float(_s.quantile(0.75) - _s.quantile(0.25)), "min": float(_s.min()),'
                    ' "max": float(_s.max()), "ci_95": [_m - _tc * _se, _m + _tc * _se],'
                    ' "skewness": float(stats.skew(_s, bias=False)),'
                    ' "excess_kurtosis": float(stats.kurtosis(_s, bias=False))})' % (column, column))

    elif atype == "ttest":
        outcome, group = _need(spec, "outcome", "group")
        equal_var = bool(spec.get("equal_var", False))
        body.append("_levels, _g1, _g2 = two_groups(df, %r, %r)" % (outcome, group))
        body.append("_t, _p = stats.ttest_ind(_g1, _g2, equal_var=%r)" % equal_var)
        if equal_var:
            body.append("_df = len(_g1) + len(_g2) - 2")
            body.append("_sp2 = ((len(_g1) - 1) * _g1.var(ddof=1) + (len(_g2) - 1) * _g2.var(ddof=1)) / _df")
            body.append("_se = math.sqrt(_sp2 * (1.0 / len(_g1) + 1.0 / len(_g2)))")
        else:
            body.append("_v1, _v2 = _g1.var(ddof=1), _g2.var(ddof=1)")
            body.append("_df = (_v1 / len(_g1) + _v2 / len(_g2)) ** 2 / ((_v1 / len(_g1)) ** 2 / (len(_g1) - 1) + (_v2 / len(_g2)) ** 2 / (len(_g2) - 1))")
            body.append("_se = math.sqrt(_v1 / len(_g1) + _v2 / len(_g2))")
        body.append("_diff = float(_g1.mean() - _g2.mean()); _tc = float(stats.t.ppf(0.975, _df))")
        body.append('_out.update({"test_name": %r, "outcome": %r, "group": %r, "n": int(len(_g1) + len(_g2)),'
                    ' "groups": {_levels[0]: {"n": int(len(_g1)), "mean": float(_g1.mean())},'
                    ' _levels[1]: {"n": int(len(_g2)), "mean": float(_g2.mean())}},'
                    ' "mean_difference": _diff, "t_statistic": float(_t), "p_value": float(_p), "df": _df,'
                    ' "ci_95_diff": [_diff - _tc * _se, _diff + _tc * _se]})'
                    % ("Student's Two-Sample t-test" if equal_var else "Welch's Two-Sample t-test", outcome, group))

    elif atype == "paired_t" or atype == "paired_ttest":
        before, after = _need(spec, "before", "after")
        body.append("_a = pd.to_numeric(df[%r], errors='coerce'); _b = pd.to_numeric(df[%r], errors='coerce')" % (after, before))
        body.append("_keep = _a.notna() & _b.notna(); _a = _a[_keep].to_numpy(float); _b = _b[_keep].to_numpy(float)")
        body.append("_t, _p = stats.ttest_rel(_a, _b)")
        body.append("_d = _a - _b; _n = int(len(_d)); _md = float(_d.mean()); _sd = float(_d.std(ddof=1))")
        body.append("_se = _sd / math.sqrt(_n); _tc = float(stats.t.ppf(0.975, _n - 1))")
        body.append('_out.update({"test_name": "Paired Samples t-test", "n": _n, "n_pairs": _n,'
                    ' "mean_difference": _md, "sd_difference": _sd, "t_statistic": float(_t), "p_value": float(_p),'
                    ' "df": _n - 1, "ci_95_diff": [_md - _tc * _se, _md + _tc * _se], "cohens_dz": _md / _sd})')

    elif atype == "mann_whitney":
        outcome, group = _need(spec, "outcome", "group")
        continuity = bool(spec.get("continuity", True))
        body.append("_levels, _g1, _g2 = two_groups(df, %r, %r)" % (outcome, group))
        body.append("_u, _p = stats.mannwhitneyu(_g1, _g2, alternative='two-sided', method='asymptotic', use_continuity=%r)" % continuity)
        body.append('_out.update({"test_name": "Mann-Whitney U Test", "outcome": %r, "group": %r,'
                    ' "n": int(len(_g1) + len(_g2)), "u_statistic": float(_u), "p_value": float(_p),'
                    ' "median_difference": float(np.median(_g1) - np.median(_g2)),'
                    ' "rank_biserial_r": float(2 * _u / (len(_g1) * len(_g2)) - 1)})' % (outcome, group))

    elif atype == "wilcoxon":
        before, after = _need(spec, "before", "after")
        continuity = bool(spec.get("continuity", True))
        body.append("_a = pd.to_numeric(df[%r], errors='coerce'); _b = pd.to_numeric(df[%r], errors='coerce')" % (after, before))
        body.append("_keep = _a.notna() & _b.notna(); _a = _a[_keep].to_numpy(float); _b = _b[_keep].to_numpy(float)")
        body.append("_w, _p = stats.wilcoxon(_a, _b, zero_method='wilcox', correction=%r)" % continuity)
        body.append('_out.update({"test_name": "Wilcoxon Signed-Rank Test", "n": int(len(_a)),'
                    ' "n_non_zero_pairs": int(np.sum(_a - _b != 0)), "w_statistic": float(_w), "p_value": float(_p)})')

    elif atype == "anova":
        outcome, group = _need(spec, "outcome", "group")
        body.append("_y = pd.to_numeric(df[%r], errors='coerce'); _g = df[%r].astype('object')" % (outcome, group))
        body.append("_keep = _y.notna() & _g.notna(); _y = _y[_keep].astype(float); _g = _g[_keep].astype(str)")
        body.append("_labels = sorted(_g.unique()); _arrs = [_y[_g == _lab].to_numpy(float) for _lab in _labels]")
        body.append("_f, _p = stats.f_oneway(*_arrs)")
        body.append("_grand = float(_y.mean())")
        body.append("_ssb = float(sum(len(a) * (a.mean() - _grand) ** 2 for a in _arrs))")
        body.append("_ssw = float(sum(((a - a.mean()) ** 2).sum() for a in _arrs))")
        body.append('_out.update({"test_name": "One-Way ANOVA", "outcome": %r, "group": %r, "n": int(len(_y)),'
                    ' "f_statistic": float(_f), "p_value": float(_p), "df_between": len(_arrs) - 1,'
                    ' "df_within": int(len(_y) - len(_arrs)), "eta_squared": _ssb / (_ssb + _ssw)})' % (outcome, group))

    elif atype == "kruskal":
        outcome, group = _need(spec, "outcome", "group")
        body.append("_y = pd.to_numeric(df[%r], errors='coerce'); _g = df[%r].astype('object')" % (outcome, group))
        body.append("_keep = _y.notna() & _g.notna(); _y = _y[_keep].astype(float); _g = _g[_keep].astype(str)")
        body.append("_labels = sorted(_g.unique()); _arrs = [_y[_g == _lab].to_numpy(float) for _lab in _labels]")
        body.append("_h, _p = stats.kruskal(*_arrs)")
        body.append('_out.update({"test_name": "Kruskal-Wallis H Test", "outcome": %r, "group": %r,'
                    ' "n": int(len(_y)), "h_statistic": float(_h), "df": len(_arrs) - 1, "p_value": float(_p)})'
                    % (outcome, group))

    elif atype == "chi_square":
        row, col = _need(spec, "row", "col")
        yates = bool(spec.get("yates", True))
        body.append("_sub = df[[%r, %r]].dropna()" % (row, col))
        body.append("_ct = pd.crosstab(_sub[%r], _sub[%r])" % (row, col))
        body.append("_chi2, _p, _dof, _exp = stats.chi2_contingency(_ct.values, correction=%r)" % yates)
        body.append('_out.update({"test_name": "Pearson Chi-Square (%s x %s)", "row_variable": %r, "col_variable": %r,'
                    ' "table": _ct.values.tolist(), "n": int(_ct.values.sum()), "chi2_statistic": float(_chi2),'
                    ' "df": int(_dof), "p_value": float(_p),'
                    ' "cramers_v": float(np.sqrt(_chi2 / (_ct.values.sum() * min(_ct.shape[0] - 1, _ct.shape[1] - 1)))),'
                    ' "min_expected_count": float(_exp.min())})' % (row, col, row, col))

    elif atype == "fisher":
        a, b, c, d = _need(spec, "a", "b", "c", "d")
        body.append("_a, _b, _c, _d = %r, %r, %r, %r" % (int(a), int(b), int(c), int(d)))
        body.append("_or, _p = stats.fisher_exact([[_a, _b], [_c, _d]])")
        body.append('_out.update({"test_name": "Fisher\'s Exact Test (2x2)", "table": [[_a, _b], [_c, _d]],'
                    ' "n": _a + _b + _c + _d, "odds_ratio_conditional_mle": float(_or), "p_value": float(_p),'
                    ' "odds_ratio_sample": (float(_a * _d / (_b * _c)) if _b * _c else None),'
                    ' "risk_ratio": (float((_a / (_a + _b)) / (_c / (_c + _d))) if _c else None),'
                    ' "risk_difference": float(_a / (_a + _b) - _c / (_c + _d))})')

    elif atype == "correlation":
        x, y = _need(spec, "x", "y")
        method = (spec.get("method") or "pearson").lower()
        body.append("_xs = pd.to_numeric(df[%r], errors='coerce'); _ys = pd.to_numeric(df[%r], errors='coerce')" % (x, y))
        body.append("_keep = _xs.notna() & _ys.notna(); _xs = _xs[_keep].to_numpy(float); _ys = _ys[_keep].to_numpy(float)")
        if method == "spearman":
            body.append("_r, _p = stats.spearmanr(_xs, _ys)")
            body.append('_out.update({"test_name": "Spearman Rank Correlation (%s vs %s)", "method": "spearman", "n": int(len(_xs)), "rho": float(_r), "p_value": float(_p)})' % (x, y))
        elif method == "kendall":
            body.append("_r, _p = stats.kendalltau(_xs, _ys)")
            body.append('_out.update({"test_name": "Kendall Tau-b Correlation (%s vs %s)", "method": "kendall", "n": int(len(_xs)), "tau_b": float(_r), "p_value": float(_p)})' % (x, y))
        else:
            body.append("_r, _p = stats.pearsonr(_xs, _ys)")
            body.append('_out.update({"test_name": "Pearson Correlation (%s vs %s)", "method": "pearson", "n": int(len(_xs)), "r": float(_r), "r_squared": float(_r) ** 2, "p_value": float(_p)})' % (x, y))

    elif atype == "ols":
        outcome, predictors = _need(spec, "outcome", "predictors")
        body.append("_preds = %r" % (list(predictors),))
        body.append("_cols = [%r] + _preds" % (outcome,))
        body.append("_sub = df[_cols].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()")
        body.append("_X = sm.add_constant(_sub[_preds].astype(float), has_constant='add')")
        body.append("_fit = sm.OLS(_sub[%r].astype(float), _X).fit()" % (outcome,))
        body.append("_ci = _fit.conf_int(alpha=0.05)")
        body.append('_out.update({"test_name": "Multiple Linear Regression (OLS)", "outcome": %r, "predictors": _preds,'
                    ' "n": int(_fit.nobs), "r_squared": float(_fit.rsquared), "adj_r_squared": float(_fit.rsquared_adj),'
                    ' "f_statistic": float(_fit.fvalue), "f_p_value": float(_fit.f_pvalue),'
                    ' "coefficients": [{"term": ("(Intercept)" if t == "const" else t), "beta": float(_fit.params[t]),'
                    ' "se": float(_fit.bse[t]), "t_stat": float(_fit.tvalues[t]), "p_value": float(_fit.pvalues[t]),'
                    ' "ci_95_low": float(_ci.loc[t, 0]), "ci_95_high": float(_ci.loc[t, 1])} for t in _X.columns]})' % (outcome,))

    elif atype == "logit":
        outcome, predictors = _need(spec, "outcome", "predictors")
        body.append("_preds = %r" % (list(predictors),))
        body.append("_cols = [%r] + _preds" % (outcome,))
        body.append("_sub = df[_cols].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()")
        body.append("_levels = sorted(_sub[%r].unique()); _y = (_sub[%r] == _levels[-1]).astype(float)" % (outcome, outcome))
        body.append("_X = sm.add_constant(_sub[_preds].astype(float), has_constant='add')")
        body.append("_fit = sm.Logit(_y, _X).fit(disp=False, maxiter=200)")
        body.append("_pred = _fit.predict(_X)")
        body.append("_auc = rank_auc(_y.to_numpy(float), _pred.to_numpy(float))")
        body.append("_ci = _fit.conf_int(alpha=0.05)")
        body.append('_out.update({"test_name": "Binary Logistic Regression", "outcome": %r, "predictors": _preds,'
                    ' "n": int(_fit.nobs), "auc": _auc, "mcfadden_pseudo_r2": float(_fit.prsquared),'
                    ' "llr_p_value": float(_fit.llr_pvalue),'
                    ' "coefficients": [{"term": ("(Intercept)" if t == "const" else t), "beta": float(_fit.params[t]),'
                    ' "odds_ratio": float(np.exp(_fit.params[t])), "se": float(_fit.bse[t]),'
                    ' "z_stat": float(_fit.tvalues[t]), "p_value": float(_fit.pvalues[t]),'
                    ' "or_ci_95_low": float(np.exp(_ci.loc[t, 0])), "or_ci_95_high": float(np.exp(_ci.loc[t, 1]))}'
                    ' for t in _X.columns]})' % (outcome,))

    elif atype == "epi_2x2":
        a, b, c, d = _need(spec, "a", "b", "c", "d")
        body.append("_a, _b, _c, _d = %r, %r, %r, %r" % (int(a), int(b), int(c), int(d)))
        body.append("_corr = min(_a, _b, _c, _d) == 0")
        body.append("_aa, _bb, _cc, _dd = (_a + 0.5, _b + 0.5, _c + 0.5, _d + 0.5) if _corr else (_a, _b, _c, _d)")
        body.append("_rr = (_aa / (_aa + _bb)) / (_cc / (_cc + _dd))")
        body.append("_or = (_aa * _dd) / (_bb * _cc)")
        body.append("_rd = _a / (_a + _b) - _c / (_c + _d)")
        body.append("_z = 1.959964")
        body.append("_se_rr = math.sqrt(1 / _aa - 1 / (_aa + _bb) + 1 / _cc - 1 / (_cc + _dd))")
        body.append("_se_or = math.sqrt(1 / _aa + 1 / _bb + 1 / _cc + 1 / _dd)")
        body.append('_out.update({"test_name": "Epidemiological 2x2 Measures", "table": [[_a, _b], [_c, _d]],'
                    ' "n": _a + _b + _c + _d, "haldane_anscombe_correction_applied": bool(_corr),'
                    ' "risk_ratio": float(_rr), "risk_ratio_ci_95": [float(np.exp(np.log(_rr) - _z * _se_rr)),'
                    ' float(np.exp(np.log(_rr) + _z * _se_rr))], "odds_ratio": float(_or),'
                    ' "odds_ratio_ci_95": [float(np.exp(np.log(_or) - _z * _se_or)), float(np.exp(np.log(_or) + _z * _se_or))],'
                    ' "risk_difference": float(_rd), "nnt_or_nnh": (float(1 / abs(_rd)) if _rd else None)})')

    elif atype == "diagnostic_2x2":
        tp, fp, fn, tn = _need(spec, "tp", "fp", "fn", "tn")
        body.append("_tp, _fp, _fn, _tn = %r, %r, %r, %r" % (int(tp), int(fp), int(fn), int(tn)))
        body.append('_out.update({"test_name": "Diagnostic 2x2 Accuracy",'
                    ' "table": {"tp": _tp, "fp": _fp, "fn": _fn, "tn": _tn},'
                    ' "n": _tp + _fp + _fn + _tn,'
                    ' "sensitivity": _tp / (_tp + _fn), "specificity": _tn / (_tn + _fp),'
                    ' "ppv": (_tp / (_tp + _fp) if _tp + _fp else None),'
                    ' "npv": (_tn / (_tn + _fn) if _tn + _fn else None),'
                    ' "accuracy": (_tp + _tn) / (_tp + _fp + _fn + _tn),'
                    ' "lr_positive": ((_tp / (_tp + _fn)) / (1 - _tn / (_tn + _fp)) if _tn < _tn + _fp else None),'
                    ' "lr_negative": (((1 - _tp / (_tp + _fn)) / (_tn / (_tn + _fp))) if _tn else None),'
                    ' "youden_j": _tp / (_tp + _fn) + _tn / (_tn + _fp) - 1})')

    elif atype == "roc":
        score, target = _need(spec, "score", "target")
        body.append("_s = pd.to_numeric(df[%r], errors='coerce'); _t = df[%r]" % (score, target))
        body.append("_keep = _s.notna() & _t.notna(); _s = _s[_keep]; _t = _t[_keep]")
        body.append("_levels = sorted({str(v) for v in _t.unique()}); _y = (_t.astype(str) == _levels[-1]).astype(int).to_numpy()")
        body.append("_auc = rank_auc(_y, _s.to_numpy(float))")
        body.append("_order = np.argsort(-_s.to_numpy(float)); _vals = _s.to_numpy(float)[_order]; _yy = _y[_order]")
        body.append("_n1, _n0 = int(_y.sum()), int(len(_y) - _y.sum()); _tp = _fp = 0; _best = (-1, None)")
        body.append("_i = 0\nwhile _i < len(_vals):\n    _thr = _vals[_i]\n    while _i < len(_vals) and _vals[_i] == _thr:\n        if _yy[_i] == 1:\n            _tp += 1\n        else:\n            _fp += 1\n        _i += 1\n    _j = _tp / _n1 + (1 - _fp / _n0) - 1\n    if _j > _best[0]:\n        _best = (_j, float(_thr))")
        body.append('_out.update({"test_name": "ROC / AUC Analysis", "score": %r, "target": %r, "n": int(len(_y)),'
                    ' "n_positive": _n1, "n_negative": _n0, "auc": _auc,'
                    ' "optimal_threshold_youden": _best[1], "youden_j": _best[0]})' % (score, target))

    elif atype == "kaplan_meier":
        time_col, event_col = _need(spec, "time", "event")
        group = spec.get("group")
        body.append("_t = pd.to_numeric(df[%r], errors='coerce'); _e = pd.to_numeric(df[%r], errors='coerce')" % (time_col, event_col))
        body.append("_keep = _t.notna() & _e.notna(); _t = _t[_keep]; _e = _e[_keep]")
        body.append('_frame = pd.DataFrame({"t": _t, "e": _e.astype(int)})')
        body.append("_overall_curve = km_curve(_frame['t'].tolist(), _frame['e'].tolist())")
        body.append("_overall_median = next((r['time'] for r in _overall_curve if r['survival'] <= 0.5), None)")
        body.append('_medians = {"overall": _overall_median}')
        if group:
            body.append("_frame['g'] = df.loc[_t.index, %r].astype(str)" % (group,))
            body.append("_frame = _frame.dropna()")
            body.append("_labels = sorted(_frame['g'].unique())")
            body.append("_curves = {lab: km_curve(_frame.loc[_frame['g'] == lab, 't'].tolist(), _frame.loc[_frame['g'] == lab, 'e'].tolist()) for lab in _labels}")
            body.append("for _lab, _c in _curves.items():\n    _medians[_lab] = next((r['time'] for r in _c if r['survival'] <= 0.5), None)")
            body.append("_lr = log_rank({lab: (_frame.loc[_frame['g'] == lab, 't'].tolist(), _frame.loc[_frame['g'] == lab, 'e'].tolist()) for lab in _labels})")
            body.append('_out.update({"test_name": "Kaplan-Meier Survival Analysis", "time": %r, "event": %r, "group": %r,'
                        ' "n": int(len(_frame)), "events": int(_frame["e"].sum()), "median_survival": _medians,'
                        ' "curves": {lab: c[-5:] for lab, c in _curves.items()},'
                        ' "final_survival": _overall_curve[-1]["survival"], "log_rank": _lr})' % (time_col, event_col, group))
        else:
            body.append('_out.update({"test_name": "Kaplan-Meier Survival Analysis", "time": %r, "event": %r,'
                        ' "n": int(len(_frame)), "events": int(_frame["e"].sum()), "median_survival": _medians,'
                        ' "curve": _overall_curve[-5:], "final_survival": _overall_curve[-1]["survival"]})' % (time_col, event_col))

    elif atype == "normality":
        (column,) = _need(spec, "column")
        body.append("_s = numeric(df, %r)" % column)
        body.append("_w, _p = stats.shapiro(_s.to_numpy(float))")
        body.append('_out.update({"test_name": "Normality Assessment (%s)", "column": %r, "n": int(len(_s)),'
                    ' "shapiro_wilk": {"statistic": float(_w), "p_value": float(_p)},'
                    ' "skewness": float(stats.skew(_s, bias=False)),'
                    ' "excess_kurtosis": float(stats.kurtosis(_s, bias=False))})' % (column, column))

    elif atype == "frequency":
        (column,) = _need(spec, "column")
        body.append("_counts = df[%r].value_counts(dropna=False)" % column)
        body.append('_out.update({"test_name": "Frequency Table (%s)", "column": %r, "n": int(len(df)),'
                    ' "n_levels": int(_counts.shape[0]),'
                    ' "rows": [{"level": ("(missing)" if pd.isna(k) else str(k)), "count": int(v)}'
                    ' for k, v in _counts.items()]})' % (column, column))

    elif atype == "crosstab":
        row, col = _need(spec, "row", "col")
        body.append("_ct = pd.crosstab(df[%r], df[%r])" % (row, col))
        body.append('_out.update({"test_name": "Contingency Table (%s x %s)", "row_variable": %r,'
                    ' "col_variable": %r, "row_levels": [str(v) for v in _ct.index],'
                    ' "col_levels": [str(v) for v in _ct.columns], "table": _ct.values.tolist(),'
                    ' "n": int(_ct.values.sum())})' % (row, col, row, col))

    elif atype == "outliers":
        (column,) = _need(spec, "column")
        method = spec.get("method", "iqr")
        body.append("_s = numeric(df, %r).to_numpy(float)" % column)
        if method == "zscore":
            body.append("_z = (_s - _s.mean()) / _s.std(ddof=1)")
            body.append("_mask = np.abs(_z) > %r" % float(spec.get("threshold") or 3.0))
        elif method == "modified_z":
            body.append("_med = np.median(_s); _mad = np.median(np.abs(_s - _med))")
            body.append("_z = 0.6745 * (_s - _med) / _mad if _mad else np.zeros_like(_s)")
            body.append("_mask = np.abs(_z) > %r" % float(spec.get("threshold") or 3.5))
        else:
            body.append("_q1, _q3 = np.percentile(_s, [25, 75]); _iqr = _q3 - _q1")
            body.append("_k = %r" % float(spec.get("threshold") or 1.5))
            body.append("_mask = (_s < _q1 - _k * _iqr) | (_s > _q3 + _k * _iqr)")
        body.append('_out.update({"test_name": "Outlier Detection (%s)", "column": %r, "method": %r,'
                    ' "n_checked": int(len(_s)), "outlier_count": int(_mask.sum())})'
                    % (column, column, method))

    elif atype == "recommend":
        body.append('_out.update({"test_name": "Statistical Test Recommendation", "advisory": True,'
                    ' "note": "Advisory step produced by the rule engine; it performs no computation on the data.",'
                    ' "goal": %r})' % (spec.get("goal", "compare_groups"),))

    elif atype == "normality":
        (column,) = _need(spec, "column")
        lines.append('print(shapiro.test(df[[%s]]))' % _r_quote(column))
    elif atype == "frequency":
        (column,) = _need(spec, "column")
        lines.append('print(table(df[[%s]], useNA = "ifany"))' % _r_quote(column))
    elif atype == "crosstab":
        row, col = _need(spec, "row", "col")
        lines.append('print(table(df[[%s]], df[[%s]]))' % (_r_quote(row), _r_quote(col)))
    elif atype == "outliers":
        (column,) = _need(spec, "column")
        lines.append('_q <- quantile(df[[%s]], c(0.25, 0.75), na.rm = TRUE)' % _r_quote(column))
        lines.append('_iqr <- _q[2] - _q[1]')
        lines.append('_out <- df[[%s]][df[[%s]] < _q[1] - 1.5 * _iqr | df[[%s]] > _q[2] + 1.5 * _iqr]' % (_r_quote(column), _r_quote(column), _r_quote(column)))
        lines.append('cat(sprintf("IQR outliers: %d\n", length(_out)))')
    elif atype == "recommend":
        lines.append('# Advisory step produced by the rule engine; no computation is performed on the data.')
    elif atype == "cox_ph":
        time_col, event_col = _need(spec, "time", "event")
        predictors = spec.get("predictors") or []
        if not predictors:
            raise ValueError("Analysis 'cox_ph' is missing required field(s): predictors")
        ties = spec.get("ties", "breslow")
        body.append("_preds = %r" % (list(predictors),))
        body.append("_X, _terms = cox_design(df, _preds)")
        body.append("_t = pd.to_numeric(df[%r], errors='coerce'); _e = pd.to_numeric(df[%r], errors='coerce')" % (time_col, event_col))
        body.append("_frame = pd.concat([_t.rename('__t'), _e.rename('__e'), _X], axis=1).replace([np.inf, -np.inf], np.nan).dropna()")
        body.append("_fit = PHReg(_frame['__t'].to_numpy(float), _frame[_terms].to_numpy(float), status=_frame['__e'].astype(int).to_numpy(), ties=%r).fit()" % ties)
        body.append("_ci = np.asarray(_fit.conf_int(alpha=0.05), dtype=float)")
        body.append("_null_ll = cox_null_loglik(_frame['__t'].to_numpy(float), _frame['__e'].to_numpy(int), %r)" % ties)
        body.append("_lr = 2.0 * (float(_fit.llf) - _null_ll)")
        body.append('_out.update({"test_name": "Cox Proportional Hazards Regression", "time": %r, "event": %r,'
                    ' "predictors": _preds, "covariate_terms": _terms, "ties": %r, "n": int(len(_frame)),'
                    ' "events": int(_frame["__e"].sum()), "log_likelihood": float(_fit.llf),'
                    ' "llr_statistic": _lr, "llr_df": len(_terms),'
                    ' "llr_p_value": float(stats.chi2.sf(_lr, len(_terms))),'
                    ' "coefficients": [{"term": _terms[j], "log_hr": float(_fit.params[j]),'
                    ' "hazard_ratio": float(np.exp(_fit.params[j])), "se": float(_fit.bse[j]),'
                    ' "z_stat": float(_fit.tvalues[j]), "p_value": float(_fit.pvalues[j]),'
                    ' "hr_ci_95_low": float(np.exp(_ci[j, 0])), "hr_ci_95_high": float(np.exp(_ci[j, 1]))}'
                    ' for j in range(len(_terms))]})' % (time_col, event_col, ties))

    else:
        # Unsupported analysis types are recorded explicitly instead of silently dropped.
        body = ['_out = {"type": %r, "skipped": "no Python exporter implemented for this analysis type"}' % atype]

    return head + "\n".join(body) + "\n" + tail


PY_FOOTER = '''
# ---------------------------------------------------------------------------
# Persist results
# ---------------------------------------------------------------------------
with open("analysis_results.json", "w", encoding="utf-8") as handle:
    json.dump(RESULTS, handle, indent=2, default=str)
print("Analyses written: %d -> analysis_results.json" % len(RESULTS["analyses"]))
'''


def _generate_python_single(kind: str, dataset_name: str, columns: Sequence[str]) -> str:
    """Single-analysis snippet (legacy form). Real analysis code, no placeholders."""
    cols = list(columns or [])
    head = (
        "# Data Analysis Studio v2.3 - single-analysis script (" + kind + ")\n"
        "# Dataset: " + dataset_name + "\n"
        "import math\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "from scipy import stats\n"
        "import statsmodels.api as sm\n"
        "from statsmodels.duration.hazard_regression import PHReg\n\n"
        "df = pd.read_csv(" + repr(dataset_name) + ")\n"
    )
    if kind == "descriptive":
        return head + "cols = " + repr(cols) + "\nprint(df[cols].describe(include='all'))\n"
    if kind == "mann_whitney":
        if len(cols) < 2:
            raise ValueError("mann_whitney needs two column names: [first_sample, second_sample].")
        return head + (
            "g1 = pd.to_numeric(df[" + repr(cols[0]) + "], errors='coerce').dropna()\n"
            "g2 = pd.to_numeric(df[" + repr(cols[1]) + "], errors='coerce').dropna()\n"
            "stat, p = stats.mannwhitneyu(g1, g2, alternative='two-sided', method='asymptotic', use_continuity=True)\n"
            "print(f'U={stat:.6f}  p={p:.8f}')\n"
        )
    if kind == "paired_t":
        if len(cols) < 2:
            raise ValueError("paired_t needs two column names: [before, after].")
        return head + (
            "before = pd.to_numeric(df[" + repr(cols[0]) + "], errors='coerce')\n"
            "after = pd.to_numeric(df[" + repr(cols[1]) + "], errors='coerce')\n"
            "stat, p = stats.ttest_rel(after, before, nan_policy='omit')\n"
            "print(f't={stat:.6f}  p={p:.8f}')\n"
        )
    if kind == "kaplan_meier":
        time_col = cols[0] if cols else "time"
        event_col = cols[1] if len(cols) > 1 else "event"
        group_col = cols[2] if len(cols) > 2 else None
        group_arg = "None" if group_col is None else repr(group_col)
        return head + (
            "# KM survival prep: time = " + str(time_col) + ", event = " + str(event_col) + "\n"
            "# Product-limit estimate with Greenwood variance (same arithmetic as the application).\n"
            "def km_curve(times, events):\n"
            "    rows = sorted(zip([float(t) for t in times], [int(bool(e)) for e in events]))\n"
            "    at_risk, surv, greenwood, out, i = len(rows), 1.0, 0.0, [], 0\n"
            "    while i < len(rows):\n"
            "        t = rows[i][0]\n"
            "        deaths = censored = 0\n"
            "        while i < len(rows) and rows[i][0] == t:\n"
            "            if rows[i][1] == 1:\n"
            "                deaths += 1\n"
            "            else:\n"
            "                censored += 1\n"
            "            i += 1\n"
            "        if deaths > 0:\n"
            "            surv *= 1.0 - deaths / at_risk\n"
            "            if at_risk > deaths:\n"
            "                greenwood += deaths / (at_risk * (at_risk - deaths))\n"
            "        out.append({'time': t, 'at_risk': at_risk, 'events': deaths, 'censored': censored,\n"
            "                    'survival': round(surv, 6), 'se': round(surv * math.sqrt(greenwood), 6)})\n"
            "        at_risk -= deaths + censored\n"
            "    return out\n\n"
            "t = pd.to_numeric(df[" + repr(time_col) + "], errors='coerce')\n"
            "e = pd.to_numeric(df[" + repr(event_col) + "], errors='coerce')\n"
            "keep = t.notna() & e.notna()\n"
            "group_col = " + group_arg + "\n"
            "if group_col:\n"
            "    for level in sorted(df.loc[keep, group_col].astype(str).unique()):\n"
            "        mask = keep & (df[group_col].astype(str) == level)\n"
            "        curve = km_curve(t[mask], e[mask])\n"
            "        print(f'Group {level}: n={int(mask.sum())} events={int(e[mask].sum())} final S(t)={curve[-1][\"survival\"]:.6f}')\n"
            "else:\n"
            "    curve = km_curve(t[keep], e[keep])\n"
            "    for row in curve:\n"
            "        print(f\"t={row['time']} n={row['at_risk']} d={row['events']} S(t)={row['survival']:.6f}\")\n"
        )
    if kind == "cox_ph":
        time_col = cols[0] if cols else "time"
        event_col = cols[1] if len(cols) > 1 else "event"
        predictors = cols[2:]
        preds_repr = repr(predictors) if predictors else "None"
        return head + (
            "# Cox PH prep: time = " + str(time_col) + ", event = " + str(event_col) + "\n"
            "# Proportional hazards model via statsmodels PHReg (Breslow ties).\n"
            "predictors = " + preds_repr + "\n"
            "if not predictors:\n"
            "    predictors = [c for c in df.select_dtypes(include=[np.number]).columns\n"
            "                  if c not in (" + repr(time_col) + ", " + repr(event_col) + ")]\n"
            "t = pd.to_numeric(df[" + repr(time_col) + "], errors='coerce')\n"
            "e = pd.to_numeric(df[" + repr(event_col) + "], errors='coerce')\n"
            "frame = pd.concat([t.rename('t'), e.rename('e'),\n"
            "                   df[predictors].apply(pd.to_numeric, errors='coerce')], axis=1).dropna()\n"
            "fit = PHReg(frame['t'].to_numpy(float), frame[predictors].to_numpy(float),\n"
            "            status=frame['e'].astype(int).to_numpy(), ties='breslow').fit()\n"
            "ci = np.asarray(fit.conf_int(), dtype=float)\n"
            "for j, term in enumerate(predictors):\n"
            "    print(f'{term:<24s} HR={np.exp(fit.params[j]):8.4f}  '\n"
            "          f'95% CI [{np.exp(ci[j, 0]):.4f}, {np.exp(ci[j, 1]):.4f}]  p={fit.pvalues[j]:.6f}')\n"
            "print('log-likelihood:', fit.llf, 'events:', int(frame['e'].sum()))\n"
        )
    raise ValueError("Unsupported analysis_kind: " + str(kind))


def generate_python_script(dataset_name: str, steps: Optional[Sequence[Dict[str, Any]]] = None,
                           analyses: Optional[Sequence[Dict[str, Any]]] = None,
                           sheet_name: Optional[str] = None,
                           script_name: str = "run_analysis.py") -> str:
    """Generate a runnable Python analysis script.

    Full form: ``generate_python_script(dataset, cleaning_steps, analyses, sheet_name=None)``
    Single form: ``generate_python_script(kind, dataset, columns)``
    """
    if isinstance(steps, str):
        # single-analysis form: (kind, dataset_file, columns)
        if dataset_name not in PYTHON_KINDS:
            raise ValueError("Unsupported analysis_kind: " + str(dataset_name))
        return _generate_python_single(dataset_name, steps, analyses if isinstance(analyses, (list, tuple)) else [])

    steps = list(steps or [])
    analyses = list(analyses or [])
    header = PY_HEADER.format(
        generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        dataset=dataset_name,
        dataset_literal=repr(dataset_name),
        sheet_literal=repr(sheet_name),
        n_steps=len(steps),
        n_analyses=len(analyses),
        steps_json=repr(steps),
        script_name=script_name,
    )
    body = [header, PY_CLEAN_BLOCK.format(clean_code=_clean_code(steps, "python"))]
    for idx, spec in enumerate(analyses, start=1):
        body.append(_py_analysis_code(idx, spec))
    body.append(PY_FOOTER)
    return "\n".join(body)


# ---------------------------------------------------------------------------
# R analysis code emitters
# ---------------------------------------------------------------------------
def _r_quote(value: Any) -> str:
    return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"') + '"'


def _r_analysis_code(idx: int, spec: Dict[str, Any]) -> str:
    atype = spec.get("type") or spec.get("kind")
    lines = ['cat("\\n--- Analysis %d: %s ---\\n")' % (idx, atype)]
    if atype == "descriptive":
        (column,) = _need(spec, "column")
        lines.append('print(summary(df[[%s]]))' % _r_quote(column))
    elif atype == "ttest":
        outcome, group = _need(spec, "outcome", "group")
        var_equal = "TRUE" if spec.get("equal_var") else "FALSE"
        lines.append('print(t.test(%s ~ %s, data = df, var.equal = %s))' % (outcome, group, var_equal))
    elif atype in {"paired_t", "paired_ttest"}:
        before, after = _need(spec, "before", "after")
        lines.append('print(t.test(df[[%s]], df[[%s]], paired = TRUE))' % (_r_quote(after), _r_quote(before)))
    elif atype == "mann_whitney":
        outcome, group = _need(spec, "outcome", "group")
        correct = "TRUE" if spec.get("continuity", True) else "FALSE"
        lines.append('print(wilcox.test(%s ~ %s, data = df, exact = FALSE, correct = %s))' % (outcome, group, correct))
    elif atype == "wilcoxon":
        before, after = _need(spec, "before", "after")
        correct = "TRUE" if spec.get("continuity", True) else "FALSE"
        lines.append('print(wilcox.test(df[[%s]], df[[%s]], paired = TRUE, exact = FALSE, correct = %s))'
                     % (_r_quote(after), _r_quote(before), correct))
    elif atype == "anova":
        outcome, group = _need(spec, "outcome", "group")
        lines.append('print(summary(aov(%s ~ factor(%s), data = df)))' % (outcome, group))
        lines.append('print(TukeyHSD(aov(%s ~ factor(%s), data = df)))' % (outcome, group))
    elif atype == "kruskal":
        outcome, group = _need(spec, "outcome", "group")
        lines.append('print(kruskal.test(%s ~ %s, data = df))' % (outcome, group))
    elif atype == "chi_square":
        row, col = _need(spec, "row", "col")
        correct = "TRUE" if spec.get("yates", True) else "FALSE"
        lines.append('print(chisq.test(table(df[[%s]], df[[%s]]), correct = %s))' % (_r_quote(row), _r_quote(col), correct))
    elif atype == "fisher":
        a, b, c, d = _need(spec, "a", "b", "c", "d")
        lines.append('print(fisher.test(matrix(c(%d, %d, %d, %d), nrow = 2, byrow = TRUE)))'
                     % (int(a), int(b), int(c), int(d)))
    elif atype == "correlation":
        x, y = _need(spec, "x", "y")
        method = (spec.get("method") or "pearson").lower()
        lines.append('print(cor.test(df[[%s]], df[[%s]], method = %s))' % (_r_quote(x), _r_quote(y), _r_quote(method)))
    elif atype == "ols":
        outcome, predictors = _need(spec, "outcome", "predictors")
        lines.append('fit <- lm(%s ~ %s, data = df)' % (outcome, " + ".join(predictors)))
        lines.append("print(summary(fit))")
        lines.append("print(confint(fit))")
    elif atype == "logit":
        outcome, predictors = _need(spec, "outcome", "predictors")
        lines.append('fit <- glm(%s ~ %s, data = df, family = binomial())' % (outcome, " + ".join(predictors)))
        lines.append("print(summary(fit))")
        lines.append("print(exp(cbind(OR = coef(fit), confint(fit))))")
    elif atype == "epi_2x2":
        a, b, c, d = _need(spec, "a", "b", "c", "d")
        lines.append("tbl <- matrix(c(%d, %d, %d, %d), nrow = 2, byrow = TRUE)" % (int(a), int(b), int(c), int(d)))
        lines.append("risk_exposed <- tbl[1, 1] / sum(tbl[1, ])")
        lines.append("risk_unexposed <- tbl[2, 1] / sum(tbl[2, ])")
        lines.append('cat(sprintf("Risk ratio: %.4f\\n", risk_exposed / risk_unexposed))')
        lines.append('cat(sprintf("Odds ratio: %.4f\\n", (tbl[1, 1] * tbl[2, 2]) / (tbl[1, 2] * tbl[2, 1])))')
        lines.append('cat(sprintf("Risk difference: %.4f\\n", risk_exposed - risk_unexposed))')
    elif atype == "diagnostic_2x2":
        tp, fp, fn, tn = _need(spec, "tp", "fp", "fn", "tn")
        lines.append("tp <- %d; fp <- %d; fn <- %d; tn <- %d" % (int(tp), int(fp), int(fn), int(tn)))
        lines.append('cat(sprintf("Sensitivity: %.4f\\n", tp / (tp + fn)))')
        lines.append('cat(sprintf("Specificity: %.4f\\n", tn / (tn + fp)))')
        lines.append('cat(sprintf("PPV: %.4f  NPV: %.4f\\n", tp / (tp + fp), tn / (tn + fn)))')
        lines.append('cat(sprintf("Accuracy: %.4f\\n", (tp + tn) / (tp + fp + fn + tn)))')
    elif atype == "roc":
        score, target = _need(spec, "score", "target")
        lines.append('response <- as.integer(factor(df[[%s]])) - 1' % _r_quote(target))
        lines.append('predictor <- df[[%s]]' % _r_quote(score))
        lines.append("wt <- wilcox.test(predictor ~ response, exact = FALSE)")
        lines.append("n1 <- sum(response == 1); n0 <- sum(response == 0)")
        lines.append('cat(sprintf("AUC (Mann-Whitney): %.4f\\n", as.numeric(wt$statistic) / (n1 * n0)))')
        lines.append("print(wt)")
    elif atype == "kaplan_meier":
        time_col, event_col = _need(spec, "time", "event")
        group = spec.get("group")
        rhs = "factor(%s)" % group if group else "1"
        lines.append('km_fit <- survival::survfit(Surv(%s, %s) ~ %s, data = df)' % (time_col, event_col, rhs))
        lines.append("print(summary(km_fit))")
        if group:
            lines.append('print(survival::survdiff(Surv(%s, %s) ~ factor(%s), data = df))' % (time_col, event_col, group))
    elif atype == "cox_ph":
        time_col, event_col = _need(spec, "time", "event")
        predictors = spec.get("predictors") or []
        if not predictors:
            raise ValueError("Analysis 'cox_ph' is missing required field(s): predictors")
        ties = spec.get("ties", "breslow")
        lines.append('cox_fit <- survival::coxph(Surv(%s, %s) ~ %s, data = df, ties = %s)'
                     % (time_col, event_col, " + ".join(predictors), _r_quote(ties)))
        lines.append("print(summary(cox_fit))")
        lines.append("print(cox.zph(cox_fit))")
    else:
        lines.append('# Skipped: no R exporter implemented for analysis type "%s".' % atype)
    return "\n".join(lines)


def generate_r_script(dataset_name: str, steps: Any = None, analyses: Any = None,
                      sheet_name: Optional[str] = None, covars: Optional[Sequence[str]] = None,
                      *, kind: Optional[str] = None) -> str:
    """Generate an R analysis script (survival package for Kaplan-Meier and Cox).

    Full form: ``generate_r_script(dataset, cleaning_steps, analyses, sheet_name=None)``
    Single form: ``generate_r_script(kind, dataset, time_col, event_col, covars)``
    """
    if isinstance(steps, str):
        # ---- single-analysis form ----
        if dataset_name not in R_KINDS:
            raise ValueError("Unsupported R script kind: " + str(dataset_name))
        kind = dataset_name
        dataset_file = steps if isinstance(steps, str) and steps else "dataset.csv"
        time_col = analyses if isinstance(analyses, str) and analyses else "time"
        event_col = sheet_name if isinstance(sheet_name, str) and sheet_name else "event"
        covars = list(covars) if covars else ["age"]
        header = (
            "# Data Analysis Studio v2.3 - single-analysis R script (%s)\n"
            "library(survival)\n"
            "df <- read.csv(%s, stringsAsFactors = FALSE)\n" % (kind, _r_quote(dataset_file))
        )
        if kind == "descriptive":
            return header + "summary(df)\n"
        if kind == "mann_whitney":
            return header + "wilcox.test(df[[1]], df[[2]], exact = FALSE, correct = TRUE)\n"
        if kind == "kaplan_meier":
            return header + (
                "km_fit <- survival::survfit(Surv(%s, %s) ~ 1, data = df)\n"
                "print(summary(km_fit))\n" % (time_col, event_col)
            )
        elif kind == "cox_ph":
            return header + (
                "cox_fit <- survival::coxph(Surv(%s, %s) ~ %s, data = df, ties = \"breslow\")\n"
                "print(summary(cox_fit))\n"
                "print(cox.zph(cox_fit))\n" % (time_col, event_col, " + ".join(covars))
            )
        raise ValueError("Unsupported R script kind: %s" % kind)

    # ---- full pipeline form ----
    steps = list(steps or [])
    analyses = list(analyses or [])
    out = [
        "# Data Analysis Studio v2.3 - generated R script",
        "# Generated: %s" % datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "# Dataset: %s" % dataset_name,
        "# Cleaning steps: %d   Analyses: %d" % (len(steps), len(analyses)),
        "# Requires: survival (bundled with R); run with  Rscript analysis.R",
        "library(survival)",
        'cat(sprintf("Data Analysis Studio v2.3 - %d cleaning step(s), %d analysis/analyses\\n", %d, %d))'
        % (len(steps), len(analyses), len(steps), len(analyses)),
        "df <- read.csv(%s, stringsAsFactors = FALSE)" % _r_quote(dataset_name),
        'cat(sprintf("Rows loaded: %d\\n", nrow(df)))',
        "",
        "# ---------------------------------------------------------------------------",
        "# Data cleaning pipeline",
        "# ---------------------------------------------------------------------------",
        _clean_code(steps, "r"),
        "",
        'cat(sprintf("Rows after cleaning: %d\\n", nrow(df)))',
        "",
        "# ---------------------------------------------------------------------------",
        "# Analyses",
        "# ---------------------------------------------------------------------------",
    ]
    for idx, spec in enumerate(analyses, start=1):
        out.append(_r_analysis_code(idx, spec))
    out.append("")
    out.append('cat("Analysis complete.\\n")')
    script = "\n".join(out)
    if script.count("(") != script.count(")"):
        raise ValueError("Generated R script has unbalanced parentheses; refusing to emit it.")
    if script.count("{") != script.count("}"):
        raise ValueError("Generated R script has unbalanced braces; refusing to emit it.")
    return script
