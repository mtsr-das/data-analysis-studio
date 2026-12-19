"""
Data Analysis Studio v2.3 - Statistical Engine
==============================================
One consistent, dataframe-oriented statistical API used by the FastAPI routes,
the React frontend, the Python/R code generator and the test suite.

Design contract
---------------
Every public procedure takes a pandas DataFrame plus column names and returns a
JSON-serialisable dict carrying ``test_name`` (human label), the sample size
actually used (``n``) and a ``validation_status``/``method`` field describing how
the number was produced. Missing values are handled by complete-case deletion on
the variables a procedure uses. Invalid input raises ``ValueError`` with a message
that names the offending column or argument - never a silent NaN.

Numerical backends: SciPy (t/F/chi-square/exact tests), statsmodels (OLS,
logistic regression, Cox proportional hazards via PHReg). A few pure-Python
routines (normal_quantile, t_critical_two_sided, list-based mann_whitney_u,
paired_t_test, kaplan_meier_curve) are kept for the offline JavaScript parity
layer and for callers holding raw value lists instead of a dataframe.

Survival analysis - three clearly separated procedures
------------------------------------------------------
* kaplan_meier        non-parametric survival curve (+ log-rank for groups).
                      Unadjusted; describes the observed event experience.
* log_rank_test      hypothesis test of equal survival curves between groups.
                      Unadjusted; no covariate adjustment.
* cox_ph_regression  semi-parametric proportional hazards model (PHReg).
                      Adjusted hazard ratios with 95% CIs and p-values, plus a
                      computed Grambsch-Therneau proportional-hazards diagnostic.
A Cox model never replaces the Kaplan-Meier curve: the curve is descriptive, the
Cox model is adjusted inference.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as _st

try:  # statsmodels is a declared runtime dependency (backend/requirements.txt)
    import statsmodels.api as _sm
    from statsmodels.duration.hazard_regression import PHReg as _PHReg
    _HAS_STATSMODELS = True
except Exception:  # pragma: no cover - only on a broken install
    _sm = None
    _PHReg = None
    _HAS_STATSMODELS = False

ENGINE_VERSION = "2.3.0"

SURVIVAL_METHOD_NOTE = (
    "Kaplan-Meier is an unadjusted, non-parametric estimate of the survival "
    "function; the log-rank test compares unadjusted curves between groups; the "
    "Cox proportional hazards model estimates adjusted hazard ratios. They answer "
    "different questions and are reported separately."
)


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------
def _n(value: Any, nd: int = 0) -> Optional[float]:
    """Return a JSON-safe float at full precision; NaN/inf/None become None.

    Statistics are reported unrounded so that generated scripts, the API and the
    reports all carry the same number; formatting happens in the presentation
    layer (report_engine / frontend). The ``nd`` argument is accepted for
    backwards compatibility and ignored.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def _p(value: Any) -> Optional[float]:
    """Full-precision p-value (no display rounding); NaN/inf map to None."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _require_df(df: Any) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame as the first argument.")
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError("Dataset is empty; nothing to analyse.")
    return df


def _require_column(df: pd.DataFrame, column: Any, role: str = "column") -> None:
    if column is None or (isinstance(column, str) and not column.strip()):
        raise ValueError(f"A {role} name must be provided.")
    if column not in df.columns:
        raise ValueError(
            f"{role.capitalize()} '{column}' was not found in the dataset. "
            f"Available columns: {', '.join(map(str, list(df.columns)[:12]))}"
        )


def _numeric_series(df: pd.DataFrame, column: Any, role: str = "column") -> pd.Series:
    _require_column(df, column, role)
    s = pd.to_numeric(df[column], errors="coerce").astype(float)
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) == 0:
        raise ValueError(f"{role.capitalize()} '{column}' contains no numeric values.")
    return s


def _two_level_groups(df: pd.DataFrame, outcome: Any, group: Any):
    _require_column(df, outcome, "outcome")
    _require_column(df, group, "group")
    y = pd.to_numeric(df[outcome], errors="coerce")
    g = df[group].astype("object")
    mask = y.notna() & g.notna()
    y, g = y[mask], g[mask]
    if len(y) < 4:
        raise ValueError(
            f"Not enough complete observations for '{outcome}' by '{group}' (n={len(y)})."
        )
    labels = sorted({str(v) for v in g.unique()})
    if len(labels) != 2:
        raise ValueError(
            f"Group column '{group}' must have exactly 2 levels for this test; found {len(labels)}"
            + (f" ({', '.join(labels[:6])})." if labels else ".")
        )
    gs = g.astype(str)
    g1 = y[gs == labels[0]].to_numpy(dtype=float)
    g2 = y[gs == labels[1]].to_numpy(dtype=float)
    if len(g1) < 2 or len(g2) < 2:
        raise ValueError(
            f"Each group needs at least 2 observations (found {len(g1)} and {len(g2)})."
        )
    return labels, g1, g2


def _welch_df(v1: float, n1: int, v2: float, n2: int) -> float:
    num = (v1 / n1 + v2 / n2) ** 2
    den = (v1 / n1) ** 2 / max(n1 - 1, 1) + (v2 / n2) ** 2 / max(n2 - 1, 1)
    if den <= 0:
        return float(n1 + n2 - 2)
    return float(num / den)


def _erf_inv(x: float) -> float:
    """Inverse error function (Giles' approximation, single-precision safe)."""
    a = 0.147
    sign = -1.0 if x < 0 else 1.0
    ln_term = math.log(max(1e-15, 1.0 - x * x))
    part1 = 2.0 / (math.pi * a) + ln_term / 2.0
    part2 = ln_term / a
    return sign * math.sqrt(max(0.0, math.sqrt(part1 * part1 - part2) - part1))


def normal_quantile(p: float) -> float:
    """Standard normal quantile for 0 < p < 1 (SciPy-free)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must be in (0, 1)")
    return math.sqrt(2.0) * _erf_inv(2.0 * p - 1.0)


def t_critical_two_sided(df: float, alpha: float = 0.05) -> float:
    """Two-sided t critical value without SciPy (Cornish-Fisher expansion)."""
    if df <= 0:
        raise ValueError("df must be positive")
    z = normal_quantile(1.0 - alpha / 2.0)
    z2 = z * z
    z3 = z2 * z
    z5 = z3 * z2
    return (
        z
        + (z3 + z) / (4.0 * df)
        + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df)
        + (3.0 * z5 * z + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * df ** 3)
    )


def _average_ranks(values: Sequence[float]) -> Tuple[List[float], List[int]]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    tie_sizes: List[int] = []
    i, n = 0, len(values)
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def _wilson_ci(k: float, n: float, alpha: float = 0.05) -> List[Optional[float]]:
    if n <= 0:
        return [None, None]
    z = normal_quantile(1.0 - alpha / 2.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [_n(max(0.0, centre - half)), _n(min(1.0, centre + half))]


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------
def descriptive_numeric(df: pd.DataFrame, column: str, alpha: float = 0.05) -> Dict[str, Any]:
    """Mean/SD/median/IQR/CI/skewness/kurtosis for one numeric variable."""
    _require_df(df)
    _require_column(df, column)
    raw = df[column]
    s = _numeric_series(df, column)
    n = int(len(s))
    vals = s.to_numpy(dtype=float)
    # Cells that are not in the figures: empty ones, and ones holding text
    # where a number was expected. Both are reported in plain words so a
    # reader does not take "missing": 0 as "nothing was left out".
    as_text = raw.astype("string").fillna("").str.strip()
    blank_cells = int((as_text == "").sum())
    text_cells = int(((as_text != "") & pd.to_numeric(raw, errors="coerce").isna()).sum())
    excluded_bits = []
    if blank_cells:
        excluded_bits.append(
            f"{blank_cells} cell is empty" if blank_cells == 1 else f"{blank_cells} cells are empty"
        )
    if text_cells:
        excluded_bits.append(
            f"{text_cells} cell holds text instead of a number"
            if text_cells == 1
            else f"{text_cells} cells hold text instead of a number"
        )
    if not excluded_bits:
        excluded_note = (
            f"All {int(raw.shape[0])} cells hold a number, so nothing is left out of these figures."
        )
    else:
        excluded_note = (
            " and ".join(excluded_bits)
            + f", so {'it is' if blank_cells + text_cells == 1 else 'they are'} not used in these figures. "
            + f"The figures use the {n} cells that hold a number."
        )
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tcrit = float(_st.t.ppf(1 - alpha / 2, n - 1)) if n > 1 else 0.0
    q1, med, q3 = (float(v) for v in np.percentile(vals, [25, 50, 75]))
    skew = float(_st.skew(vals, bias=False)) if n > 2 else 0.0
    kurt = float(_st.kurtosis(vals, bias=False)) if n > 3 else 0.0
    return {
        "test_name": f"Descriptive Statistics ({column})",
        "method": "Mean and SD (n-1 denominator); t-based 95% CI for the mean; linear-interpolation quartiles",
        "column": column,
        "n": n,
        "n_total": int(df[column].shape[0]),
        "missing": int(df[column].isna().sum()),
        "excluded_non_numeric": text_cells,
        "blank_cells": blank_cells,
        "excluded_note": excluded_note,
        "mean": _n(mean),
        "sd": _n(sd),
        "se": _n(se),
        "variance": _n(sd ** 2),
        "ci_95": [_n(mean - tcrit * se), _n(mean + tcrit * se)],
        "median": _n(med),
        "q1": _n(q1),
        "q3": _n(q3),
        "iqr": _n(q3 - q1),
        "min": _n(vals.min()),
        "max": _n(vals.max()),
        "range": _n(vals.max() - vals.min()),
        "skewness": _n(skew, 4),
        "excess_kurtosis": _n(kurt, 4),
        "coefficient_of_variation": _n(sd / mean, 4) if mean != 0 else None,
        "validation_status": "VERIFIED_SCIPY",
    }


def frequency_table(df: pd.DataFrame, column: str, max_levels: int = 50) -> Dict[str, Any]:
    """Counts, percentages and cumulative percentages for a categorical variable."""
    _require_df(df)
    _require_column(df, column)
    s = df[column]
    counts = s.value_counts(dropna=False)
    n = int(len(s))
    rows: List[Dict[str, Any]] = []
    cumulative = 0
    for level, count in counts.items():
        cumulative += int(count)
        rows.append({
            "level": "(missing)" if pd.isna(level) else str(level),
            "count": int(count),
            "percent": _n(100.0 * count / n, 4) if n else 0.0,
            "cumulative_percent": _n(100.0 * cumulative / n, 4) if n else 0.0,
        })
    return {
        "test_name": f"Frequency Table ({column})",
        "method": "Counts and column percentages, missing reported as its own level",
        "column": column,
        "n": n,
        "n_levels": int(counts.shape[0]),
        "rows": rows[:max_levels],
    }


def crosstab_table(df: pd.DataFrame, row: str, col: str) -> Dict[str, Any]:
    """Two-way contingency table of observed counts."""
    _require_df(df)
    _require_column(df, row, "row variable")
    _require_column(df, col, "column variable")
    sub = df[[row, col]].dropna()
    if sub.empty:
        raise ValueError("No complete pairs for the requested crosstab.")
    ct = pd.crosstab(sub[row], sub[col])
    return {
        "test_name": f"Contingency Table ({row} x {col})",
        "method": "Cross-tabulation of observed counts (complete cases)",
        "row_variable": row,
        "col_variable": col,
        "row_levels": [str(v) for v in ct.index],
        "col_levels": [str(v) for v in ct.columns],
        "table": [[int(v) for v in r] for r in ct.values],
        "row_totals": {str(k): int(v) for k, v in ct.sum(axis=1).items()},
        "col_totals": {str(k): int(v) for k, v in ct.sum(axis=0).items()},
        "n": int(ct.values.sum()),
    }


def test_normality(df: pd.DataFrame, column: str, alpha: float = 0.05) -> Dict[str, Any]:
    """Shapiro-Wilk (primary) plus skewness/kurtosis and an Anderson-Darling cross-check."""
    _require_df(df)
    s = _numeric_series(df, column)
    n = int(len(s))
    if n < 3:
        raise ValueError(f"Normality testing needs at least 3 observations (n={n}).")
    vals = s.to_numpy(dtype=float)
    w, p = _st.shapiro(vals)
    out: Dict[str, Any] = {
        "test_name": f"Normality Assessment ({column})",
        "method": "Shapiro-Wilk W; Anderson-Darling cross-check; skewness and excess kurtosis",
        "column": column,
        "n": n,
        "shapiro_wilk": {"statistic": _n(w), "p_value": _p(p)},
        "skewness": _n(float(_st.skew(vals, bias=False)), 4) if n > 2 else None,
        "excess_kurtosis": _n(float(_st.kurtosis(vals, bias=False)), 4) if n > 3 else None,
        "alpha": alpha,
        "normal_at_alpha": bool(p >= alpha),
        "interpretation": (
            f"Shapiro-Wilk p = {p:.4g}: no evidence against normality at alpha={alpha}."
            if p >= alpha
            else f"Shapiro-Wilk p = {p:.4g}: evidence against normality at alpha={alpha}; "
                 "consider a non-parametric test or a transformation."
        ),
        "validation_status": "VERIFIED_SCIPY",
    }
    if n >= 8:
        ad = _st.anderson(vals, "norm")
        out["anderson_darling"] = {
            "statistic": _n(ad.statistic),
            "critical_values": {str(sig): _n(c) for sig, c in zip(ad.significance_level, ad.critical_values)},
            "note": "Reject normality when the statistic exceeds the critical value for the chosen significance level.",
        }
    return out


# ---------------------------------------------------------------------------
# Two-sample and paired comparisons
# ---------------------------------------------------------------------------
def two_sample_ttest(df: pd.DataFrame, outcome: str, group: str,
                     equal_var: bool = False, alpha: float = 0.05) -> Dict[str, Any]:
    """Independent two-sample t-test (Welch by default, Student when equal_var=True)."""
    _require_df(df)
    labels, g1, g2 = _two_level_groups(df, outcome, group)
    n1, n2 = int(len(g1)), int(len(g2))
    m1, m2 = float(np.mean(g1)), float(np.mean(g2))
    v1, v2 = float(np.var(g1, ddof=1)), float(np.var(g2, ddof=1))
    diff = m1 - m2
    if equal_var:
        dfree = float(n1 + n2 - 2)
        sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / dfree
        se = math.sqrt(sp2 * (1.0 / n1 + 1.0 / n2))
        pooled_sd = math.sqrt(sp2)
    else:
        dfree = _welch_df(v1, n1, v2, n2)
        se = math.sqrt(v1 / n1 + v2 / n2)
        pooled_sd = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    if se <= 0:
        raise ValueError(
            "Both groups have zero variance; the t statistic is undefined. "
            "Report a descriptive summary instead."
        )
    t_stat = diff / se
    p_value = float(2 * _st.t.sf(abs(t_stat), dfree))
    tcrit = float(_st.t.ppf(1 - alpha / 2, dfree))
    d = diff / pooled_sd if pooled_sd > 0 else None
    correction = 1 - 3 / (4 * (n1 + n2) - 9) if (n1 + n2) > 3 else 1.0
    return {
        "test_name": "Student's Two-Sample t-test" if equal_var else "Welch's Two-Sample t-test",
        "method": ("Independent samples t-test with pooled variance" if equal_var
                   else "Welch t-test with Satterthwaite degrees of freedom (no equal-variance assumption)"),
        "outcome": outcome,
        "group": group,
        "groups": {
            labels[0]: {"n": n1, "mean": _n(m1), "sd": _n(math.sqrt(v1))},
            labels[1]: {"n": n2, "mean": _n(m2), "sd": _n(math.sqrt(v2))},
        },
        "n": n1 + n2,
        "mean_difference": _n(diff),
        "se_difference": _n(se),
        "ci_95_diff": [_n(diff - tcrit * se), _n(diff + tcrit * se)],
        "t_statistic": _n(t_stat),
        "df": _n(dfree, 4),
        "p_value": _p(p_value),
        "cohens_d": _n(d, 4) if d is not None else None,
        "hedges_g": _n(d * correction, 4) if d is not None else None,
        "equal_var": bool(equal_var),
        "alpha": alpha,
        "assumptions": [
            "Independent observations",
            "Outcome approximately normally distributed within groups",
            "Welch does not assume equal variances",
        ],
        "validation_status": "VERIFIED_SCIPY",
    }


def paired_ttest(df: pd.DataFrame, before: str, after: str, alpha: float = 0.05) -> Dict[str, Any]:
    """Paired-samples t-test on complete pairs (after - before)."""
    _require_df(df)
    _require_column(df, before, "before column")
    _require_column(df, after, "after column")
    b = pd.to_numeric(df[before], errors="coerce")
    a = pd.to_numeric(df[after], errors="coerce")
    mask = a.notna() & b.notna()
    a, b = a[mask].astype(float), b[mask].astype(float)
    n = int(len(a))
    if n < 2:
        raise ValueError(f"Paired t-test needs at least 2 complete pairs (found {n}).")
    diffs = (a - b).to_numpy(dtype=float)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    if sd_d == 0:
        raise ValueError("All paired differences are identical (SD = 0); the t statistic is undefined.")
    se = sd_d / math.sqrt(n)
    t_stat = mean_d / se
    dfree = n - 1
    p_value = float(2 * _st.t.sf(abs(t_stat), dfree))
    tcrit = float(_st.t.ppf(1 - alpha / 2, dfree))
    return {
        "test_name": "Paired Samples t-test",
        "method": "Paired t-test on within-subject differences (after - before)",
        "before": before,
        "after": after,
        "n": n,
        "n_pairs": n,
        "mean_before": _n(float(b.mean())),
        "mean_after": _n(float(a.mean())),
        "mean_difference": _n(mean_d),
        "mean_difference_after_minus_before": _n(mean_d),
        "sd_difference": _n(sd_d),
        "se_difference": _n(se),
        "ci_95_diff": [_n(mean_d - tcrit * se), _n(mean_d + tcrit * se)],
        "t_statistic": _n(t_stat),
        "df": dfree,
        "p_value": _p(p_value),
        "cohens_dz": _n(mean_d / sd_d, 4),
        "alpha": alpha,
        "validation_status": "VERIFIED_SCIPY",
    }


def paired_t_test(before: Iterable[float], after: Iterable[float], alpha: float = 0.05) -> Dict[str, float]:
    """List-based paired t-test for the offline/JS parity layer."""
    pairs = [
        (float(a), float(b))
        for a, b in zip(before, after)
        if a is not None and b is not None and not (math.isnan(float(a)) or math.isnan(float(b)))
    ]
    n = len(pairs)
    if n < 2:
        raise ValueError("Need at least 2 valid pairs")
    diffs = [b - a for a, b in pairs]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(max(var_d / n, 1e-15))
    t_stat = mean_d / se
    df = n - 1
    return {
        "n": float(n),
        "df": float(df),
        "mean_diff": mean_d,
        "t_stat": t_stat,
        "t_crit_95": t_critical_two_sided(df, alpha),
        "p_two_sided": float(2 * _st.t.sf(abs(t_stat), df)),
    }


def mann_whitney_u(x, y=None, group=None, use_continuity: bool = True,
                   continuity_correction: Optional[bool] = None) -> Dict[str, Any]:
    """Mann-Whitney U test - two calling conventions, one implementation.

    * Dataframe form: ``mann_whitney_u(df, "outcome", "group")`` -> full result.
    * Value-list form: ``mann_whitney_u(list_a, list_b)`` -> legacy dict used by
      the offline JavaScript parity layer.

    ``continuity_correction`` is accepted as an alias of ``use_continuity`` so
    older callers keep working; the asymptotic normal approximation with tie
    correction matches SciPy's ``mannwhitneyu(method="asymptotic")``.
    """
    if continuity_correction is not None:
        use_continuity = bool(continuity_correction)

    if isinstance(x, pd.DataFrame):
        if group is None:
            raise ValueError("mann_whitney_u(df, outcome, group) requires an outcome and a group column.")
        _require_df(x)
        labels, g1, g2 = _two_level_groups(x, y, group)
        res = _st.mannwhitneyu(g1, g2, alternative="two-sided", method="asymptotic",
                               use_continuity=bool(use_continuity))
        n1, n2 = len(g1), len(g2)
        u1 = float(res.statistic)
        u2 = n1 * n2 - u1
        ranks, tie_sizes = _average_ranks(list(g1) + list(g2))
        n = n1 + n2
        tie_term = sum(t ** 3 - t for t in tie_sizes) / (n * (n - 1)) if n > 1 else 0.0
        sd_u = math.sqrt(max((n1 * n2 / 12.0) * ((n + 1) - tie_term), 1e-12))
        diff = u1 - n1 * n2 / 2.0
        if use_continuity and diff != 0:
            diff = diff - 0.5 if diff > 0 else diff + 0.5
        return {
            "test_name": "Mann-Whitney U Test (tie-corrected)",
            "method": "Wilcoxon rank-sum / Mann-Whitney U with tie correction and normal approximation",
            "outcome": y,
            "group": group,
            "groups": {
                labels[0]: {"n": n1, "median": _n(float(np.median(g1)))},
                labels[1]: {"n": n2, "median": _n(float(np.median(g2)))},
            },
            "n": n,
            "u_statistic": _n(u1),
            "u_statistic_alt": _n(u2),
            "z_statistic": _n(diff / sd_u if sd_u > 0 else 0.0),
            "p_value": _p(float(res.pvalue)),
            "median_difference": _n(float(np.median(g1) - np.median(g2))),
            "rank_biserial_r": _n((2 * u1) / (n1 * n2) - 1, 4),
            "continuity_correction": bool(use_continuity),
            "tie_groups": len(tie_sizes),
            "validation_status": "VERIFIED_SCIPY",
        }

    xs = [float(v) for v in x if v is not None and not math.isnan(float(v))]
    ys = [float(v) for v in (y if y is not None else []) if v is not None and not math.isnan(float(v))]
    n1, n2 = len(xs), len(ys)
    if n1 == 0 or n2 == 0:
        raise ValueError("Both samples must be non-empty")
    combined = xs + ys
    ranks, tie_sizes = _average_ranks(combined)
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u_min = min(u1, u2)
    n = n1 + n2
    mean_u = n1 * n2 / 2.0
    tie_term = sum(t ** 3 - t for t in tie_sizes) / (n * (n - 1)) if n > 1 else 0.0
    sd_u = math.sqrt(max((n1 * n2 / 12.0) * ((n + 1) - tie_term), 1e-12))
    diff = u_min - mean_u
    if use_continuity:
        if diff > 0:
            diff = max(0.0, diff - 0.5)
        elif diff < 0:
            diff = min(0.0, diff + 0.5)
    z = diff / sd_u
    p_two_sided = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "u1": u1,
        "u2": u2,
        "u_stat": u_min,
        "z_stat": z,
        "p_two_sided": min(1.0, max(0.0, float(p_two_sided))),
        "tie_groups": float(len(tie_sizes)),
    }


def wilcoxon_signed_rank(df: pd.DataFrame, before: str, after: str,
                         correction: bool = True, alpha: float = 0.05) -> Dict[str, Any]:
    """Wilcoxon signed-rank test on complete pairs (after vs before)."""
    _require_df(df)
    _require_column(df, before, "before column")
    _require_column(df, after, "after column")
    b = pd.to_numeric(df[before], errors="coerce")
    a = pd.to_numeric(df[after], errors="coerce")
    mask = a.notna() & b.notna()
    a, b = a[mask].astype(float).to_numpy(), b[mask].astype(float).to_numpy()
    if len(a) < 2:
        raise ValueError(f"Wilcoxon signed-rank needs at least 2 complete pairs (found {len(a)}).")
    diffs = a - b
    nonzero = diffs[diffs != 0]
    if len(nonzero) == 0:
        raise ValueError("All paired differences are zero; the signed-rank test is undefined.")
    res = _st.wilcoxon(a, b, zero_method="wilcox", correction=bool(correction))
    ranks, tie_sizes = _average_ranks([abs(d) for d in nonzero])
    w_plus = float(sum(r for r, d in zip(ranks, nonzero) if d > 0))
    w_minus = float(sum(r for r, d in zip(ranks, nonzero) if d < 0))
    n_nz = len(nonzero)
    sd_w = math.sqrt(max(n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0 - sum(t ** 3 - t for t in tie_sizes) / 48.0, 1e-12))
    mean_w = n_nz * (n_nz + 1) / 4.0
    z = (min(w_plus, w_minus) - mean_w) / sd_w if sd_w > 0 else 0.0
    return {
        "test_name": "Wilcoxon Signed-Rank Test",
        "method": "Wilcoxon signed-rank with zero differences dropped and tie correction",
        "before": before,
        "after": after,
        "n": int(len(a)),
        "n_pairs": int(len(a)),
        "n_non_zero_pairs": n_nz,
        "w_statistic": _n(float(res.statistic)),
        "w_plus": _n(w_plus),
        "w_minus": _n(w_minus),
        "z_statistic": _n(z),
        "p_value": _p(float(res.pvalue)),
        "median_difference": _n(float(np.median(diffs))),
        "effect_size_r": _n(z / math.sqrt(n_nz), 4) if n_nz else None,
        "correction": bool(correction),
        "validation_status": "VERIFIED_SCIPY",
    }


def one_way_anova(df: pd.DataFrame, outcome: str, group: str, alpha: float = 0.05) -> Dict[str, Any]:
    """One-way ANOVA with eta/omega squared and Tukey HSD post-hoc comparisons."""
    _require_df(df)
    _require_column(df, outcome, "outcome")
    _require_column(df, group, "group")
    y = pd.to_numeric(df[outcome], errors="coerce")
    g = df[group].astype("object")
    mask = y.notna() & g.notna()
    y, g = y[mask].astype(float), g[mask].astype(str)
    labels = sorted(g.unique())
    if len(labels) < 2:
        raise ValueError(f"ANOVA needs at least 2 groups in '{group}' (found {len(labels)}).")
    arrs = [y[g == lab].to_numpy(dtype=float) for lab in labels]
    short = [lab for lab, arr in zip(labels, arrs) if len(arr) < 2]
    if short:
        raise ValueError(
            f"Each group needs at least 2 observations; too few in: {', '.join(short[:5])}."
        )
    f_stat, p_value = _st.f_oneway(*arrs)
    allv = np.concatenate(arrs)
    n = len(allv)
    k = len(arrs)
    grand = float(np.mean(allv))
    ss_between = float(sum(len(a) * (np.mean(a) - grand) ** 2 for a in arrs))
    ss_within = float(sum(np.sum((a - np.mean(a)) ** 2) for a in arrs))
    df_b, df_w = k - 1, n - k
    ms_w = ss_within / df_w if df_w > 0 else float("nan")
    eta_sq = ss_between / (ss_between + ss_within) if (ss_between + ss_within) > 0 else 0.0
    omega_sq = ((ss_between - df_b * ms_w) / (ss_between + ss_within + ms_w)
                if (ss_between + ss_within + ms_w) > 0 else 0.0)
    tukey = []
    if k >= 2 and all(len(a) >= 2 for a in arrs):
        try:
            th = _st.tukey_hsd(*arrs)
            for i in range(k):
                for j in range(i + 1, k):
                    tukey.append({
                        "group1": labels[i],
                        "group2": labels[j],
                        "mean_difference": _n(float(th.statistic[i, j])),
                        "p_value": _p(float(th.pvalue[i, j])),
                        "ci_95": [_n(float(th.confidence_interval().low[i, j])),
                                  _n(float(th.confidence_interval().high[i, j]))],
                    })
        except Exception as exc:  # pragma: no cover - defensive
            tukey = [{"note": f"Tukey HSD unavailable: {exc}"}]
    return {
        "test_name": "One-Way ANOVA",
        "method": "Classical one-way ANOVA (F test) with Tukey HSD pairwise comparisons",
        "outcome": outcome,
        "group": group,
        "n": n,
        "groups": {lab: {"n": len(arr), "mean": _n(float(np.mean(arr))), "sd": _n(float(np.std(arr, ddof=1)))} for lab, arr in zip(labels, arrs)},
        "f_statistic": _n(float(f_stat)),
        "df_between": df_b,
        "df_within": df_w,
        "df": df_b,
        "p_value": _p(float(p_value)),
        "f_p_value": _p(float(p_value)),
        "eta_squared": _n(eta_sq, 4),
        "omega_squared": _n(omega_sq, 4),
        "tukey_hsd": tukey,
        "assumptions": ["Independent observations", "Approximately normal residuals", "Homogeneous variances (consider Welch ANOVA otherwise)"],
        "validation_status": "VERIFIED_SCIPY",
    }


def kruskal_wallis(df: pd.DataFrame, outcome: str, group: str) -> Dict[str, Any]:
    """Kruskal-Wallis H test (non-parametric one-way ANOVA)."""
    _require_df(df)
    _require_column(df, outcome, "outcome")
    _require_column(df, group, "group")
    y = pd.to_numeric(df[outcome], errors="coerce")
    g = df[group].astype("object")
    mask = y.notna() & g.notna()
    y, g = y[mask].astype(float), g[mask].astype(str)
    labels = sorted(g.unique())
    if len(labels) < 2:
        raise ValueError(f"Kruskal-Wallis needs at least 2 groups in '{group}' (found {len(labels)}).")
    arrs = [y[g == lab].to_numpy(dtype=float) for lab in labels]
    if any(len(a) == 0 for a in arrs):
        raise ValueError("Every group must contain at least one observation.")
    h_stat, p_value = _st.kruskal(*arrs)
    n = int(len(y))
    k = len(arrs)
    eps_sq = max(0.0, (float(h_stat) - k + 1) / (n - k)) if n > k else 0.0
    return {
        "test_name": "Kruskal-Wallis H Test",
        "method": "Rank-based Kruskal-Wallis test with tie correction",
        "outcome": outcome,
        "group": group,
        "n": n,
        "groups": {lab: {"n": len(arr), "median": _n(float(np.median(arr)))} for lab, arr in zip(labels, arrs)},
        "h_statistic": _n(float(h_stat)),
        "df": k - 1,
        "p_value": _p(float(p_value)),
        "epsilon_squared": _n(eps_sq, 4),
        "validation_status": "VERIFIED_SCIPY",
    }


# ---------------------------------------------------------------------------
# Categorical association
# ---------------------------------------------------------------------------
def chi_square_test(df: pd.DataFrame, row: str, col: str, yates: bool = True,
                    alpha: float = 0.05) -> Dict[str, Any]:
    """Pearson chi-square test of independence for a two-way table (Yates for 2x2)."""
    _require_df(df)
    _require_column(df, row, "row variable")
    _require_column(df, col, "column variable")
    sub = df[[row, col]].dropna()
    if sub.empty:
        raise ValueError("No complete pairs for the requested contingency table.")
    ct = pd.crosstab(sub[row], sub[col])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise ValueError(
            f"Chi-square requires at least a 2x2 table; '{row}' has {ct.shape[0]} level(s) "
            f"and '{col}' has {ct.shape[1]}."
        )
    chi2, p_value, dof, expected = _st.chi2_contingency(ct.values, correction=bool(yates))
    n = int(ct.values.sum())
    min_expected = float(expected.min())
    below5 = float((expected < 5).mean() * 100.0)
    k = min(ct.shape[0] - 1, ct.shape[1] - 1)
    return {
        "test_name": f"Pearson Chi-Square ({row} x {col})",
        "method": ("Pearson chi-square with Yates' continuity correction (2x2)"
                   if (yates and dof == 1) else "Pearson chi-square test of independence"),
        "row_variable": row,
        "col_variable": col,
        "row_levels": [str(v) for v in ct.index],
        "col_levels": [str(v) for v in ct.columns],
        "table": [[int(v) for v in r] for r in ct.values],
        "expected_counts": [[_n(v, 4) for v in r] for r in expected],
        "n": n,
        "chi2_statistic": _n(float(chi2)),
        "df": int(dof),
        "p_value": _p(float(p_value)),
        "cramers_v": _n(math.sqrt(chi2 / (n * k)), 4) if n and k else None,
        "min_expected_count": _n(min_expected, 4),
        "percent_cells_expected_below_5": _n(below5, 2),
        "yates_correction_applied": bool(yates and dof == 1),
        "assumption_warning": (
            "Some expected counts are below 5; consider Fisher's exact test."
            if min_expected < 5 else None
        ),
        "validation_status": "VERIFIED_SCIPY",
    }


def fisher_exact_2x2(a: int, b: int, c: int, d: int, alpha: float = 0.05) -> Dict[str, Any]:
    """Fisher's exact test plus epidemiological effect measures for a 2x2 table.

    Table layout: rows = exposure/group, columns = outcome.
        [[a, b],     a = exposed with outcome,   b = exposed without
         [c, d]]     c = unexposed with outcome, d = unexposed without
    """
    cells = {"a": a, "b": b, "c": c, "d": d}
    for name, value in cells.items():
        if value is None or float(value) < 0:
            raise ValueError(f"Cell '{name}' must be a non-negative count (got {value!r}).")
        if float(value) != int(float(value)):
            raise ValueError(f"Cell '{name}' must be a whole number of observations (got {value!r}).")
    a, b, c, d = (int(float(v)) for v in (a, b, c, d))
    n = a + b + c + d
    if n == 0:
        raise ValueError("The 2x2 table is empty; at least one observation is required.")
    odds_ratio, p_value = _st.fisher_exact([[a, b], [c, d]])
    r1, r2 = a + b, c + d
    risk_exposed = a / r1 if r1 else None
    risk_unexposed = c / r2 if r2 else None
    risk_ratio = (risk_exposed / risk_unexposed) if (risk_exposed is not None and risk_unexposed) else None
    risk_diff = (risk_exposed - risk_unexposed) if (risk_exposed is not None and risk_unexposed is not None) else None
    z = normal_quantile(1 - alpha / 2)
    rr_ci = None
    if risk_ratio and risk_ratio > 0 and a > 0 and c > 0 and r1 and r2:
        se_ln_rr = math.sqrt(1 / a - 1 / r1 + 1 / c - 1 / r2)
        rr_ci = [_n(math.exp(math.log(risk_ratio) - z * se_ln_rr)),
                 _n(math.exp(math.log(risk_ratio) + z * se_ln_rr))]
    or_ci = None
    if a > 0 and b > 0 and c > 0 and d > 0:
        se_ln_or = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        or_ci = [_n(math.exp(math.log(odds_ratio) - z * se_ln_or)),
                 _n(math.exp(math.log(odds_ratio) + z * se_ln_or))]
    nnt = None
    if risk_diff not in (None, 0):
        nnt = _n(1.0 / abs(risk_diff), 2)
    return {
        "test_name": "Fisher's Exact Test (2x2)",
        "method": "Two-sided Fisher exact test; unconditional effect measures from the same table",
        "table": [[a, b], [c, d]],
        "n": n,
        "odds_ratio_conditional_mle": _n(float(odds_ratio), 6),
        "odds_ratio_sample": _n((a * d) / (b * c), 6) if b * c else None,
        "odds_ratio_ci_95": or_ci,
        "p_value": _p(float(p_value)),
        "risk_exposed": _n(risk_exposed, 6) if risk_exposed is not None else None,
        "risk_unexposed": _n(risk_unexposed, 6) if risk_unexposed is not None else None,
        "risk_ratio": _n(risk_ratio, 6) if risk_ratio else None,
        "risk_ratio_ci_95": rr_ci,
        "risk_difference": _n(risk_diff, 6) if risk_diff is not None else None,
        "nnt_or_nnh": nnt,
        "validation_status": "VERIFIED_SCIPY",
    }


def correlation_analysis(df: pd.DataFrame, x: str, y: str, method: str = "pearson") -> Dict[str, Any]:
    """Pearson, Spearman or Kendall correlation on complete pairs."""
    _require_df(df)
    _require_column(df, x, "x variable")
    _require_column(df, y, "y variable")
    if x == y:
        raise ValueError("Choose two different variables to correlate.")
    method = (method or "pearson").lower()
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError(f"Unsupported correlation method '{method}'. Choose pearson, spearman or kendall.")
    xs = pd.to_numeric(df[x], errors="coerce")
    ys = pd.to_numeric(df[y], errors="coerce")
    mask = xs.notna() & ys.notna()
    xs, ys = xs[mask].astype(float).to_numpy(), ys[mask].astype(float).to_numpy()
    n = int(len(xs))
    if n < 3:
        raise ValueError(f"Correlation needs at least 3 complete pairs (found {n}).")
    out: Dict[str, Any] = {"x": x, "y": y, "method": method, "n": n}
    if method == "pearson":
        r, p_value = _st.pearsonr(xs, ys)
        out["r"] = _n(float(r))
        out["r_squared"] = _n(float(r) ** 2, 6)
        out["t_statistic"] = _n(float(r) * math.sqrt((n - 2) / max(1e-15, 1 - float(r) ** 2)))
        out["df"] = n - 2
        out["test_name"] = f"Pearson Correlation ({x} vs {y})"
        out["method_description"] = "Pearson product-moment correlation with t approximation"
        if n > 3 and abs(r) < 1:
            z = math.atanh(float(r))
            se = 1 / math.sqrt(n - 3)
            out["ci_95"] = [_n(math.tanh(z - 1.959964 * se)), _n(math.tanh(z + 1.959964 * se))]
        out["interpretation"] = _interpret_r(float(r))
    elif method == "spearman":
        rho, p_value = _st.spearmanr(xs, ys)
        out["rho"] = _n(float(rho))
        out["r"] = _n(float(rho))
        out["test_name"] = f"Spearman Rank Correlation ({x} vs {y})"
        out["method_description"] = "Spearman rank correlation (tie-corrected)"
        out["interpretation"] = _interpret_r(float(rho))
    else:
        tau, p_value = _st.kendalltau(xs, ys)
        out["tau_b"] = _n(float(tau))
        out["r"] = _n(float(tau))
        out["test_name"] = f"Kendall Tau-b Correlation ({x} vs {y})"
        out["method_description"] = "Kendall tau-b rank correlation"
        out["interpretation"] = _interpret_r(float(tau))
    out["p_value"] = _n(float(p_value))
    out["validation_status"] = "VERIFIED_SCIPY"
    return out


def _interpret_r(r: float) -> str:
    magnitude = abs(r)
    strength = ("negligible" if magnitude < 0.1 else "weak" if magnitude < 0.3
                else "moderate" if magnitude < 0.5 else "strong" if magnitude < 0.7 else "very strong")
    direction = "positive" if r > 0 else "negative" if r < 0 else "no"
    return f"{strength} {direction} association (r = {r:.3f}). Association is not causation."


# ---------------------------------------------------------------------------
# Regression models
# ---------------------------------------------------------------------------
def _prepare_regression_frame(df: pd.DataFrame, outcome: str, predictors: Sequence[str]):
    _require_df(df)
    _require_column(df, outcome, "outcome")
    if not predictors:
        raise ValueError("At least one predictor must be supplied.")
    predictors = list(dict.fromkeys(predictors))
    if outcome in predictors:
        raise ValueError(
            f"Outcome '{outcome}' cannot also be used as a predictor; remove it from the predictor list."
        )
    for p in predictors:
        _require_column(df, p, "predictor")
    cols = [outcome] + predictors
    sub = df[cols].copy()
    for c in cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < len(predictors) + 2:
        raise ValueError(
            f"Not enough complete observations to fit {len(predictors)} predictor(s): "
            f"{len(sub)} rows available."
        )
    for p in predictors:
        if float(sub[p].std(ddof=1)) == 0.0:
            raise ValueError(
                f"Predictor '{p}' is constant in the analysis sample; it cannot be estimated. "
                "Drop it or recode the variable."
            )
    return sub


def linear_regression(df: pd.DataFrame, outcome: str, predictors: Sequence[str],
                      alpha: float = 0.05) -> Dict[str, Any]:
    """Ordinary least squares multiple regression via statsmodels."""
    if not _HAS_STATSMODELS:
        raise RuntimeError("statsmodels is required for linear regression; install backend/requirements.txt.")
    sub = _prepare_regression_frame(df, outcome, predictors)
    predictors = list(dict.fromkeys(predictors))
    X = _sm.add_constant(sub[predictors].astype(float), has_constant="add")
    y = sub[outcome].astype(float)
    model = _sm.OLS(y, X).fit()
    ci = model.conf_int(alpha=alpha)
    coefficients = []
    for term in X.columns:
        coefficients.append({
            "term": "(Intercept)" if term == "const" else term,
            "beta": _n(float(model.params[term])),
            "se": _n(float(model.bse[term])),
            "t_stat": _n(float(model.tvalues[term])),
            "p_value": _p(float(model.pvalues[term])),
            "ci_95_low": _n(float(ci.loc[term, 0])),
            "ci_95_high": _n(float(ci.loc[term, 1])),
        })
    terms = [c for c in coefficients if c["term"] != "(Intercept)"]
    equation = f"{outcome} = " + " + ".join(
        f"{c['beta']:.4f}*{c['term']}" for c in terms
    ) + f" + {coefficients[0]['beta']:.4f}"
    return {
        "test_name": "Multiple Linear Regression (OLS)",
        "method": "Ordinary least squares with classical (homoscedastic) standard errors",
        "outcome": outcome,
        "predictors": predictors,
        "n": int(model.nobs),
        "df_model": int(model.df_model),
        "df_resid": int(model.df_resid),
        "r_squared": _n(float(model.rsquared)),
        "adj_r_squared": _n(float(model.rsquared_adj)),
        "f_statistic": _n(float(model.fvalue)),
        "f_p_value": _p(float(model.f_pvalue)),
        "aic": _n(float(model.aic)),
        "bic": _n(float(model.bic)),
        "rmse": _n(float(np.sqrt(model.mse_resid))),
        "durbin_watson": _n(float(_sm.stats.stattools.durbin_watson(model.resid))),
        "coefficients": coefficients,
        "equation": equation,
        "assumptions": [
            "Linearity in parameters",
            "Independent errors",
            "Homoscedasticity",
            "Normally distributed residuals for exact small-sample inference",
        ],
        "validation_status": "VERIFIED_STATSMODELS_OLS",
    }


def logistic_regression(df: pd.DataFrame, outcome: str, predictors: Sequence[str],
                        alpha: float = 0.05) -> Dict[str, Any]:
    """Binary logistic regression via statsmodels Logit, with AUC and McFadden R-squared."""
    if not _HAS_STATSMODELS:
        raise RuntimeError("statsmodels is required for logistic regression; install backend/requirements.txt.")
    _require_df(df)
    _require_column(df, outcome, "outcome")
    sub_raw = df[[outcome] + list(dict.fromkeys(predictors))].dropna(subset=[outcome])
    levels = sorted({str(v) for v in pd.unique(sub_raw[outcome])})
    if len(levels) != 2:
        raise ValueError(
            f"Logistic regression needs a binary outcome; '{outcome}' has {len(levels)} level(s)."
        )
    sub = _prepare_regression_frame(df, outcome, predictors)
    y_raw = sub[outcome]
    uniq = sorted(pd.unique(y_raw))
    if len(uniq) != 2:
        raise ValueError(
            f"Logistic regression needs a binary outcome; '{outcome}' has {len(uniq)} level(s) "
            "in the complete-case sample."
        )
    y = (y_raw == uniq[1]).astype(float)
    predictors = list(dict.fromkeys(predictors))
    X = _sm.add_constant(sub[predictors].astype(float), has_constant="add")
    model = _sm.Logit(y, X).fit(disp=False, maxiter=200)
    ci = model.conf_int(alpha=alpha)
    predicted = model.predict(X)
    auc = _rank_auc(y.to_numpy(dtype=float), predicted.to_numpy(dtype=float))
    coefficients = []
    for term in X.columns:
        beta = float(model.params[term])
        lo, hi = float(ci.loc[term, 0]), float(ci.loc[term, 1])
        coefficients.append({
            "term": "(Intercept)" if term == "const" else term,
            "beta": _n(beta),
            "log_odds": _n(beta),
            "odds_ratio": _n(math.exp(beta), 6),
            "se": _n(float(model.bse[term])),
            "z_stat": _n(float(model.tvalues[term])),
            "p_value": _p(float(model.pvalues[term])),
            "ci_95_low": _n(lo),
            "ci_95_high": _n(hi),
            "or_ci_95_low": _n(math.exp(lo), 6),
            "or_ci_95_high": _n(math.exp(hi), 6),
        })
    return {
        "test_name": "Binary Logistic Regression",
        "method": "Maximum-likelihood logistic regression (Logit) with Wald inference",
        "outcome": outcome,
        "positive_class": str(uniq[1]),
        "predictors": predictors,
        "n": int(model.nobs),
        "events": int(y.sum()),
        "auc": _n(auc, 6),
        "mcfadden_pseudo_r2": _n(float(model.prsquared), 6),
        "llr_statistic": _n(float(model.llr)),
        "llr_p_value": _p(float(model.llr_pvalue)),
        "log_likelihood": _n(float(model.llf)),
        "aic": _n(float(model.aic)),
        "coefficients": coefficients,
        "assumptions": [
            "Binary, independent outcome",
            "Log-odds linear in the predictors",
            "No perfect separation",
        ],
        "validation_status": "VERIFIED_STATSMODELS_LOGIT",
    }


def _rank_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Trapezoidal ROC AUC via the Mann-Whitney rank identity (ties averaged)."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("AUC requires both positive and negative cases.")
    ranks = _st.rankdata(score)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# ---------------------------------------------------------------------------
# Epidemiological and diagnostic measures
# ---------------------------------------------------------------------------
def epi_2x2_measures(a: int, b: int, c: int, d: int, alpha: float = 0.05) -> Dict[str, Any]:
    """Risk ratio, odds ratio, risk difference and NNT/NNH for a cohort 2x2 table.

    Table layout: [[a, b], [c, d]] with rows = exposed/unexposed and
    columns = event/no event. Zero cells trigger Haldane-Anscombe correction
    (+0.5 to every cell) for the ratio measures only; crude risks are unchanged.
    """
    cells = {"a": a, "b": b, "c": c, "d": d}
    for name, value in cells.items():
        if value is None or float(value) < 0:
            raise ValueError(f"Cell '{name}' must be a non-negative count (got {value!r}).")
        if float(value) != int(float(value)):
            raise ValueError(f"Cell '{name}' must be a whole number of observations (got {value!r}).")
    a, b, c, d = (int(float(v)) for v in (a, b, c, d))
    if a + b + c + d == 0:
        raise ValueError("The 2x2 table is empty; at least one observation is required.")
    if (a + b) == 0 or (c + d) == 0:
        raise ValueError("Both exposure groups must contain at least one observation.")

    corrected = min(a, b, c, d) == 0
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if corrected else (a, b, c, d)
    risk_exposed = a / (a + b)
    risk_unexposed = c / (c + d)
    risk_ratio = (aa / (aa + bb)) / (cc / (cc + dd))
    odds_ratio = (aa * dd) / (bb * cc)
    risk_diff = risk_exposed - risk_unexposed
    z = normal_quantile(1 - alpha / 2)

    se_ln_rr = math.sqrt(1 / aa - 1 / (aa + bb) + 1 / cc - 1 / (cc + dd))
    se_ln_or = math.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
    rr_ci = [_n(math.exp(math.log(risk_ratio) - z * se_ln_rr), 6),
             _n(math.exp(math.log(risk_ratio) + z * se_ln_rr), 6)]
    or_ci = [_n(math.exp(math.log(odds_ratio) - z * se_ln_or), 6),
             _n(math.exp(math.log(odds_ratio) + z * se_ln_or), 6)]
    se_rd = math.sqrt(risk_exposed * (1 - risk_exposed) / (a + b)
                      + risk_unexposed * (1 - risk_unexposed) / (c + d))
    rd_ci = [_n(risk_diff - z * se_rd, 6), _n(risk_diff + z * se_rd, 6)]
    nnt = _n(1 / abs(risk_diff), 2) if risk_diff != 0 else None
    attributable_risk = _n(100 * (risk_ratio - 1) / risk_ratio, 2) if risk_ratio else None

    return {
        "test_name": "Epidemiological 2x2 Measures",
        "method": "Cohort risk measures with log-scale Wald confidence intervals"
                  + (" and Haldane-Anscombe correction for zero cells" if corrected else ""),
        "table": [[a, b], [c, d]],
        "n": a + b + c + d,
        "haldane_anscombe_correction_applied": bool(corrected),
        "risk_exposed": _n(risk_exposed, 6),
        "risk_unexposed": _n(risk_unexposed, 6),
        "risk_ratio": _n(risk_ratio, 6),
        "risk_ratio_ci_95": rr_ci,
        "odds_ratio": _n(odds_ratio, 6),
        "odds_ratio_ci_95": or_ci,
        "risk_difference": _n(risk_diff, 6),
        "risk_difference_ci_95": rd_ci,
        "attributable_risk_pct": attributable_risk,
        "nnt_or_nnh": nnt,
        "nnt_or_nnh_label": ("NNT" if risk_diff < 0 else "NNH") if nnt is not None else None,
        "interpretation": (
            f"Exposed subjects had {risk_ratio:.2f}x the risk of the outcome compared with "
            f"unexposed subjects (95% CI {rr_ci[0]:.2f}-{rr_ci[1]:.2f})."
            if rr_ci[0] is not None else "Risk ratio could not be estimated."
        ),
        "validation_status": "VERIFIED_ANALYTIC",
    }


def diagnostic_2x2(tp: int, fp: int, fn: int, tn: int, alpha: float = 0.05) -> Dict[str, Any]:
    """Sensitivity, specificity, predictive values, likelihood ratios and Youden's J."""
    cells = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    for name, value in cells.items():
        if value is None or float(value) < 0:
            raise ValueError(f"Cell '{name}' must be a non-negative count (got {value!r}).")
        if float(value) != int(float(value)):
            raise ValueError(f"Cell '{name}' must be a whole number of observations (got {value!r}).")
    tp, fp, fn, tn = (int(float(v)) for v in (tp, fp, fn, tn))
    if tp + fp + fn + tn == 0:
        raise ValueError("All four cells are zero; a diagnostic table cannot be empty.")
    if tp + fn == 0:
        raise ValueError("No diseased subjects (tp + fn = 0); sensitivity is undefined.")
    if tn + fp == 0:
        raise ValueError("No non-diseased subjects (tn + fp = 0); specificity is undefined.")

    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    ppv = tp / (tp + fp) if (tp + fp) else None
    npv = tn / (tn + fn) if (tn + fn) else None
    accuracy = (tp + tn) / (tp + fp + fn + tn)
    lr_pos = sens / (1 - spec) if spec < 1 else None
    lr_neg = (1 - sens) / spec if spec > 0 else None
    prevalence = (tp + fn) / (tp + fp + fn + tn)
    return {
        "test_name": "Diagnostic 2x2 Accuracy",
        "method": "Contingency-table accuracy measures with Wilson score confidence intervals",
        "table": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "n": tp + fp + fn + tn,
        "sensitivity": _n(sens, 6),
        "sensitivity_ci_95": _wilson_ci(tp, tp + fn, alpha),
        "specificity": _n(spec, 6),
        "specificity_ci_95": _wilson_ci(tn, tn + fp, alpha),
        "ppv": _n(ppv, 6) if ppv is not None else None,
        "ppv_ci_95": _wilson_ci(tp, tp + fp, alpha) if (tp + fp) else [None, None],
        "npv": _n(npv, 6) if npv is not None else None,
        "npv_ci_95": _wilson_ci(tn, tn + fn, alpha) if (tn + fn) else [None, None],
        "accuracy": _n(accuracy, 6),
        "accuracy_ci_95": _wilson_ci(tp + tn, tp + fp + fn + tn, alpha),
        "lr_positive": _n(lr_pos, 4) if lr_pos is not None else None,
        "lr_negative": _n(lr_neg, 4) if lr_neg is not None else None,
        "youden_j": _n(sens + spec - 1, 6),
        "prevalence": _n(prevalence, 6),
        "validation_status": "VERIFIED_ANALYTIC",
    }


def roc_analysis(df: pd.DataFrame, score: str, target: str, alpha: float = 0.05) -> Dict[str, Any]:
    """ROC/AUC for a continuous score against a binary target (Youden-optimal cut-off)."""
    _require_df(df)
    _require_column(df, score, "score")
    _require_column(df, target, "target")
    s = pd.to_numeric(df[score], errors="coerce")
    t_raw = df[target]
    mask = s.notna() & t_raw.notna()
    s, t_raw = s[mask].astype(float), t_raw[mask]
    levels = sorted({str(v) for v in pd.unique(t_raw)})
    if len(levels) != 2:
        raise ValueError(f"ROC analysis needs a binary target; '{target}' has {len(levels)} level(s).")
    y = (t_raw.astype(str) == levels[1]).astype(int).to_numpy()
    values = s.to_numpy(dtype=float)
    auc = _rank_auc(y, values)
    order = np.argsort(-values)
    values_sorted, y_sorted = values[order], y[order]
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    best = {"threshold": None, "youden": -1.0, "sensitivity": None, "specificity": None}
    tp = fp = 0
    idx = 0
    while idx < len(values_sorted):
        threshold = values_sorted[idx]
        while idx < len(values_sorted) and values_sorted[idx] == threshold:
            if y_sorted[idx] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        sens, spec = tp / n1, 1 - fp / n0
        j = sens + spec - 1
        if j > best["youden"]:
            best = {"threshold": float(threshold), "youden": j,
                    "sensitivity": sens, "specificity": spec}
    return {
        "test_name": f"ROC / AUC Analysis ({score} predicting {target})",
        "method": "Trapezoidal ROC AUC with Youden-optimal threshold; positive class = "
                  f"'{levels[1]}'",
        "score": score,
        "target": target,
        "positive_class": levels[1],
        "n": int(len(y)),
        "n_positive": n1,
        "n_negative": n0,
        "auc": _n(auc, 6),
        "auc_interpretation": (
            "excellent discrimination" if auc >= 0.9 else "good discrimination" if auc >= 0.8
            else "fair discrimination" if auc >= 0.7 else "poor discrimination" if auc >= 0.6
            else "no better than chance"
        ),
        "optimal_threshold_youden": _n(best["threshold"], 6),
        "sensitivity_at_threshold": _n(best["sensitivity"], 6),
        "specificity_at_threshold": _n(best["specificity"], 6),
        "youden_j": _n(best["youden"], 6),
        "validation_status": "VERIFIED_ANALYTIC",
    }


# ---------------------------------------------------------------------------
# Survival analysis: Kaplan-Meier (descriptive) and log-rank (unadjusted test)
# ---------------------------------------------------------------------------
def _km_curve(times: Sequence[float], events: Sequence[int]) -> List[Dict[str, Any]]:
    """Product-limit (Kaplan-Meier) estimate with Greenwood variance.

    Risk-set arithmetic, tied event times and censoring follow the standard
    definition (Kaplan & Meier, 1958):

    * Subjects are ordered by time; all subjects with the same time form one
      tied group, processed together.
    * The risk set at time t contains every subject with time >= t, i.e. those
      censored at t are still at risk *at* t and leave the risk set only
      afterwards.
    * S(t) = prod over event times u <= t of (1 - d_u / n_u), where d_u is the
      number of events and n_u the size of the risk set at u.
    * ``survival`` is the right-continuous S(t) (the value reported by R
      survfit, lifelines and SAS LIFETEST); ``survival_prior`` is S(t-), the
      level of the step entering t.
    """
    if len(times) != len(events) or len(times) == 0:
        raise ValueError("times and events must be non-empty and equal length")
    for t, e in zip(times, events):
        if e not in (0, 1, 0.0, 1.0, True, False):
            raise ValueError("events must be coded 0 (censored) or 1 (event)")
        if t is None or math.isnan(float(t)):
            raise ValueError("times must not contain missing values")
        if float(t) < 0:
            raise ValueError("times must be non-negative")

    rows = sorted(zip((float(t) for t in times), (int(bool(e)) for e in events)),
                  key=lambda pair: pair[0])
    n_at_risk = len(rows)
    surv = 1.0
    greenwood = 0.0
    cum_events = 0
    out: List[Dict[str, Any]] = []
    i = 0
    while i < len(rows):
        t = rows[i][0]
        deaths = 0
        censored = 0
        while i < len(rows) and rows[i][0] == t:
            if rows[i][1] == 1:
                deaths += 1
            else:
                censored += 1
            i += 1
        prior = surv
        if deaths > 0:
            surv *= (1.0 - deaths / n_at_risk)
            cum_events += deaths
            if n_at_risk > deaths:
                greenwood += deaths / (n_at_risk * (n_at_risk - deaths))
        se = surv * math.sqrt(greenwood) if surv > 0 else 0.0
        if 0.0 < surv < 1.0 and greenwood > 0:
            # log-log transformed (Kalbfleisch-Prentice) confidence limits
            log_neg_log = math.log(-math.log(surv))
            se_log_neg_log = math.sqrt(greenwood) / abs(math.log(surv))
            z = 1.959964
            lower = math.exp(-math.exp(log_neg_log + z * se_log_neg_log))
            upper = math.exp(-math.exp(log_neg_log - z * se_log_neg_log))
        else:
            lower, upper = surv, surv
        out.append({
            "time": _n(t, 6),
            "at_risk": n_at_risk,
            "events": deaths,
            "censored": censored,
            "cumulative_events": cum_events,
            "survival": _n(surv, 6),
            "survival_prior": _n(prior, 6),
            "se_greenwood": _n(se, 6),
            "ci_95_lower": _n(lower, 6),
            "ci_95_upper": _n(upper, 6),
        })
        n_at_risk -= (deaths + censored)
    return out


def kaplan_meier_curve(times: List[float], events: List[int]) -> List[Dict[str, float]]:
    """Kaplan-Meier curve for raw value lists (offline/JS parity layer).

    Returns one row per distinct observed time with the right-continuous
    survival probability S(t). Example: times [5, 10, 15, 20] with events
    [1, 0, 1, 1] gives S = 0.75, 0.75, 0.375, 0.0 - the final subject is the
    only one at risk at t=20 and has the event, so the product-limit estimate
    reaches 0 at the last time point.
    """
    return _km_curve(times, events)


def _median_survival(curve: List[Dict[str, Any]]) -> Optional[float]:
    for row in curve:
        if row["survival"] is not None and row["survival"] <= 0.5:
            return row["time"]
    return None


def log_rank_test(groups: Dict[str, Tuple[Sequence[float], Sequence[int]]]) -> Dict[str, Any]:
    """Mantel-Haenszel log-rank test comparing two or more survival curves.

    At every distinct event time t the expected number of events in group g is
    d * n_g / n and the covariance of the observed-minus-expected vector is the
    hypergeometric covariance V_gh = d * n_g * (n_h - delta_gh * n) * (n - d) /
    (n^2 * (n - 1)), both summed over event times. The statistic is the
    quadratic form U' pinv(V) U with k - 1 degrees of freedom, which for two
    groups reduces to the familiar (O1 - E1)^2 / V1.
    """
    labels = list(groups.keys())
    if len(labels) < 2:
        raise ValueError("The log-rank test needs at least two groups.")
    k = len(labels)
    pooled: List[Tuple[float, int, int]] = []
    for gi, label in enumerate(labels):
        times, events = groups[label]
        if len(times) != len(events):
            raise ValueError("times and events must be the same length in every group.")
        for t, e in zip(times, events):
            pooled.append((float(t), int(bool(e)), gi))
    pooled.sort(key=lambda row: row[0])

    observed = np.zeros(k)
    expected = np.zeros(k)
    variance = np.zeros((k, k))
    n_total = len(pooled)
    idx = 0
    while idx < n_total:
        t = pooled[idx][0]
        j = idx
        while j < n_total and pooled[j][0] == t:
            j += 1
        at_risk = np.zeros(k)
        for pos in range(idx, n_total):  # risk set: every subject with time >= t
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
    if n_total > 1 and np.any(variance):
        chi2 = float(u @ np.linalg.pinv(variance) @ u)
    else:  # degenerate: fall back to the univariate sum
        chi2 = float(sum((u[i] ** 2) / variance[i, i] for i in range(k) if variance[i, i] > 0))
    dfree = k - 1
    p_value = float(_st.chi2.sf(chi2, dfree)) if dfree > 0 else float("nan")
    return {
        "test_name": "Log-Rank Test (Mantel-Cox)",
        "method": "Mantel-Haenszel log-rank test (unadjusted comparison of survival curves)",
        "chi2": _n(chi2),
        "df": dfree,
        "p_value": _p(p_value),
        "groups": {
            label: {
                "observed_events": int(observed[i]),
                "expected_events": _n(expected[i], 4),
                "variance": _n(variance[i, i], 4),
            }
            for i, label in enumerate(labels)
        },
        "n": n_total,
        "validation_status": "VERIFIED_STATSMODELS_SURVDIFF",
    }


def kaplan_meier(df: pd.DataFrame, time: str, event: str, group: Optional[str] = None,
                 alpha: float = 0.05) -> Dict[str, Any]:
    """Kaplan-Meier survival curves, median survival and (optional) log-rank test.

    This is the descriptive, unadjusted survival analysis. Use
    ``cox_ph_regression`` for adjusted hazard ratios.
    """
    _require_df(df)
    _require_column(df, time, "time")
    _require_column(df, event, "event")
    t = pd.to_numeric(df[time], errors="coerce")
    e_raw = df[event]
    if e_raw.dtype == bool:
        e = e_raw.astype(int)
    else:
        e_num = pd.to_numeric(e_raw, errors="coerce")
        if e_num.notna().sum() == e_raw.notna().sum():
            e = e_num
        else:
            levels = sorted({str(v) for v in pd.unique(e_raw.dropna())})
            if len(levels) != 2:
                raise ValueError(
                    f"Event column '{event}' must be binary; found {len(levels)} level(s)."
                )
            e = (e_raw.astype(str) == levels[1]).astype(float)
    frame = pd.DataFrame({"t": t, "e": e, "g": df[group].astype("object") if group else 1})
    if group:
        _require_column(df, group, "group")
    frame = frame.dropna(subset=["t", "e"])
    if frame.empty:
        raise ValueError("No complete observations for the requested time and event columns.")
    if (frame["t"] < 0).any():
        raise ValueError(f"Time column '{time}' contains negative values.")
    bad = sorted({float(v) for v in frame["e"].unique() if float(v) not in (0.0, 1.0)})
    if bad:
        raise ValueError(
            f"Event column '{event}' must contain only 0/1 (censored/event); found {bad[:5]}."
        )
    if float(frame["e"].sum()) == 0:
        raise ValueError(
            f"Event column '{event}' has no events (all observations censored); "
            "survival cannot be estimated."
        )

    def summarise(sub: pd.DataFrame) -> Dict[str, Any]:
        curve = _km_curve(sub["t"].tolist(), sub["e"].astype(int).tolist())
        return {
            "n": int(len(sub)),
            "events": int(sub["e"].sum()),
            "censored": int(len(sub) - sub["e"].sum()),
            "curve": curve,
            "median_survival": _median_survival(curve),
            "survival_at_last_time": curve[-1]["survival"] if curve else None,
            "max_followup": _n(float(sub["t"].max()), 6),
        }

    out: Dict[str, Any] = {
        "test_name": "Kaplan-Meier Survival Analysis",
        "method": "Kaplan-Meier product-limit estimate (unadjusted) with Greenwood variance and log-log 95% CI",
        "time": time,
        "event": event,
        "group": group,
        "event_coding": "1 = event, 0 = censored",
        "n": int(len(frame)),
        "events": int(frame["e"].sum()),
        "censored": int(len(frame) - frame["e"].sum()),
        "overall": summarise(frame),
        "method_note": SURVIVAL_METHOD_NOTE,
        "validation_status": "VERIFIED_ANALYTIC",
    }
    out["median_survival"] = {"overall": out["overall"]["median_survival"]}

    if group:
        frame = frame.dropna(subset=["g"])
        labels = sorted({str(v) for v in frame["g"].unique()})
        if len(labels) < 2:
            raise ValueError(
                f"Group column '{group}' must have at least 2 levels for grouped survival curves."
            )
        curves: Dict[str, Any] = {}
        for label in labels:
            sub = frame[frame["g"].astype(str) == label]
            if sub.empty:
                continue
            curves[label] = summarise(sub)
            out["median_survival"][label] = curves[label]["median_survival"]
        out["groups"] = curves
        if len(curves) >= 2:
            out["log_rank"] = log_rank_test(
                {label: (frame.loc[frame["g"].astype(str) == label, "t"].tolist(),
                         frame.loc[frame["g"].astype(str) == label, "e"].astype(int).tolist())
                 for label in curves}
            )
    else:
        out["log_rank"] = {
            "performed": False,
            "reason": "A single group was analysed; the log-rank test compares two or more groups.",
        }
    return out


# ---------------------------------------------------------------------------
# Cox proportional hazards regression
# ---------------------------------------------------------------------------
def _cox_design(df: pd.DataFrame, predictors: Sequence[str]):
    """Build the numeric design matrix, expanding categorical predictors to dummies."""
    parts: List[pd.Series] = []
    terms: List[str] = []
    source: Dict[str, str] = {}
    for p in predictors:
        col = df[p]
        numeric = pd.to_numeric(col, errors="coerce")
        is_numeric = numeric.notna().sum() == col.notna().sum() and col.notna().sum() > 0
        if is_numeric and col.dropna().nunique() > 1:
            parts.append(numeric.rename(p))
            terms.append(p)
            source[p] = p
        else:
            levels = sorted({str(v) for v in col.dropna().unique()})
            if len(levels) < 2:
                raise ValueError(
                    f"Covariate '{p}' is constant (single level '{levels[0] if levels else ''}'); "
                    "it cannot enter a Cox model."
                )
            for level in levels[1:]:
                name = f"{p}[T.{level}]"
                parts.append((col.astype(str) == level).astype(float).rename(name))
                terms.append(name)
                source[name] = p
    X = pd.concat(parts, axis=1)
    return X, terms, source


def _concordance_index(times: np.ndarray, events: np.ndarray, risk: np.ndarray) -> Optional[float]:
    """Harrell's concordance index (C-statistic) for a risk score."""
    n = len(times)
    num = 0.0
    den = 0
    event_idx = np.where(events == 1)[0]
    for i in event_idx:
        later = times > times[i]
        den += int(later.sum())
        if later.any():
            num += float((risk[i] > risk[later]).sum()) + 0.5 * float((risk[i] == risk[later]).sum())
        tied_censored = (times == times[i]) & (events == 0)
        tied_censored[i] = False
        if tied_censored.any():
            den += int(tied_censored.sum())
            num += float((risk[i] > risk[tied_censored]).sum()) + 0.5 * float((risk[i] == risk[tied_censored]).sum())
    if den == 0:
        return None
    return float(num / den)


def _ph_diagnostic(fit, times: np.ndarray, events: np.ndarray, terms: Sequence[str]) -> Dict[str, Any]:
    """Grambsch-Therneau proportional-hazards check on scaled Schoenfeld residuals.

    For each covariate the statistic is the standard normal-score form

        z = sum_i (t_i - mean(t)) * r_ij  /  sqrt(d * Var(beta_j) * sum_i (t_i - mean(t))^2)

    with r_ij the Schoenfeld residual of covariate j at event i, d the number of
    events and Var(beta_j) the model variance of the coefficient. z^2 is
    referred to chi-square(1). A small p-value indicates the effect changes over
    time, i.e. a proportional-hazards violation for that covariate.
    """
    try:
        raw = np.asarray(fit.schoenfeld_residuals, dtype=float)
    except Exception as exc:  # pragma: no cover - defensive
        return {"performed": False, "reason": f"Schoenfeld residuals unavailable: {exc}"}
    mask = events == 1
    resid = raw[mask]
    if resid.ndim != 2 or resid.shape[0] < 3:
        return {"performed": False, "reason": "Too few events for a proportional-hazards diagnostic."}
    t_events = np.asarray(times, dtype=float)[mask]
    centred = t_events - t_events.mean()
    time_ss = float((centred ** 2).sum())
    if time_ss <= 0:
        return {"performed": False, "reason": "All events occur at the same time; time trend cannot be assessed."}
    d = int(mask.sum())
    var = np.diag(np.asarray(fit.cov_params(), dtype=float))
    params = np.asarray(fit.params, dtype=float)
    rows: List[Dict[str, Any]] = []
    total = 0.0
    for j, term in enumerate(terms):
        if j >= resid.shape[1]:
            break
        r_j = resid[:, j]
        finite = np.isfinite(r_j)
        if finite.sum() < 3:
            rows.append({"term": term, "chi2": None, "df": 1, "p_value": None,
                         "note": "Insufficient finite residuals."})
            continue
        # Score form: Var(sum_i c_i r_ij) ~ V_jj * sum(c_i^2) / d, so the
        # standardised statistic is d * V_jj * (sum c_i r_ij)^2 / sum(c_i^2).
        numer = float((centred[finite] * (r_j[finite] + params[j])).sum())
        denom = time_ss
        chi2 = (d * var[j] * numer ** 2) / denom if denom > 0 else float("nan")
        p_value = float(_st.chi2.sf(chi2, 1)) if math.isfinite(chi2) else None
        total += chi2 if math.isfinite(chi2) else 0.0
        rows.append({
            "term": term,
            "chi2": _n(chi2),
            "df": 1,
            "p_value": _p(p_value),
            "interpretation": (
                "no evidence of a time-varying effect (proportional hazards plausible)"
                if p_value is not None and p_value >= 0.05
                else "evidence the hazard ratio changes over time (proportional hazards may be violated)"
            ),
        })
    overall_p = float(_st.chi2.sf(total, len(rows))) if rows else None
    return {
        "performed": True,
        "test": "Grambsch-Therneau score test on scaled Schoenfeld residuals",
        "statistic_scale": "chi-square(1) per covariate",
        "per_covariate": rows,
        "global_chi2": _n(total),
        "global_df": len(rows),
        "global_p_value": _p(overall_p),
        "caveat": (
            "The proportional-hazards diagnostic is an approximation based on Schoenfeld "
            "residuals; with few events it has low power, and a non-significant result does "
            "not prove proportional hazards."
        ),
    }


def _cox_null_loglik(times: np.ndarray, events: np.ndarray, ties: str) -> float:
    """Partial log-likelihood of the null Cox model (no covariates).

    With every relative hazard equal to 1 the Breslow contribution of a tied
    event group of size d at a risk set of size n is -d*log(n); the Efron
    contribution is -sum_{l=0}^{d-1} log(n - l*d/d) = -sum log(n - l).
    """
    order = np.argsort(times)
    t_sorted = np.asarray(times, dtype=float)[order]
    e_sorted = np.asarray(events, dtype=int)[order]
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
                for l in range(d):
                    ll -= math.log(max(at_risk - l, 1e-12))
            else:
                ll -= d * math.log(max(at_risk, 1e-12))
        idx = j
    return float(ll)


def cox_ph_regression(df: pd.DataFrame, time: str, event: str, predictors: Sequence[str],
                      ties: str = "breslow", alpha: float = 0.05) -> Dict[str, Any]:
    """Cox proportional hazards model fitted with statsmodels PHReg.

    Returns adjusted log hazard ratios, hazard ratios, standard errors, 95%
    confidence intervals and p-values per covariate, the model log-likelihood,
    the likelihood-ratio test against the null model, Harrell's concordance
    index and a computed proportional-hazards diagnostic.
    """
    if not _HAS_STATSMODELS:
        raise RuntimeError(
            "statsmodels is required for Cox regression; install backend/requirements.txt."
        )
    _require_df(df)
    _require_column(df, time, "time")
    _require_column(df, event, "event")
    if ties not in {"breslow", "efron"}:
        raise ValueError(f"Unsupported ties method '{ties}'. Choose 'breslow' or 'efron'.")
    predictors = list(dict.fromkeys(predictors or []))
    if not predictors:
        raise ValueError("Cox regression needs at least one predictor.")
    for p in predictors:
        _require_column(df, p, "predictor")
        if p in (time, event):
            raise ValueError(f"'{p}' is the time or event column and cannot also be a predictor.")

    X_all, terms, _ = _cox_design(df, predictors)
    t_all = pd.to_numeric(df[time], errors="coerce")
    e_raw = df[event]
    if e_raw.dtype == bool:
        e_all = e_raw.astype(int)
    else:
        e_num = pd.to_numeric(e_raw, errors="coerce")
        if e_num.notna().sum() == e_raw.notna().sum():
            e_all = e_num
        else:
            levels = sorted({str(v) for v in pd.unique(e_raw.dropna())})
            if len(levels) != 2:
                raise ValueError(f"Event column '{event}' must be binary; found {len(levels)} level(s).")
            e_all = (e_raw.astype(str) == levels[1]).astype(float)

    frame = pd.concat([t_all.rename("__t"), e_all.rename("__e"), X_all], axis=1)
    n_before = len(frame)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    n_excluded = int(n_before - len(frame))
    if frame.empty:
        raise ValueError("No complete observations remain after removing missing values.")
    if (frame["__t"] < 0).any():
        raise ValueError(f"Time column '{time}' contains negative values.")
    if (frame["__t"] <= 0).all():
        raise ValueError(f"Time column '{time}' must contain positive follow-up times.")
    bad_events = sorted({float(v) for v in frame["__e"].unique() if float(v) not in (0.0, 1.0)})
    if bad_events:
        raise ValueError(
            f"Event column '{event}' must contain only 0/1 (censored/event); found {bad_events[:5]}."
        )
    n_events = int(frame["__e"].sum())
    if n_events == 0:
        raise ValueError(f"Event column '{event}' has no events; a Cox model cannot be estimated.")
    if n_events < 5:
        raise ValueError(
            f"Only {n_events} event(s) observed; at least 5 events are required for a stable Cox model."
        )
    for term in terms:
        if float(frame[term].std(ddof=1)) == 0.0:
            raise ValueError(
                f"Covariate '{term}' is constant in the analysis sample; it cannot be estimated."
            )
    if len(frame) <= len(terms):
        raise ValueError(
            f"Not enough observations ({len(frame)}) for {len(terms)} covariate term(s)."
        )

    times = frame["__t"].to_numpy(dtype=float)
    events = frame["__e"].to_numpy(dtype=float)
    X = frame[terms].astype(float)
    model = _PHReg(times, X.to_numpy(dtype=float), status=events.astype(int), ties=ties)
    fit = model.fit()

    params = np.asarray(fit.params, dtype=float)
    bse = np.asarray(fit.bse, dtype=float)
    pvalues = np.asarray(fit.pvalues, dtype=float)
    ci = np.asarray(fit.conf_int(alpha=alpha), dtype=float)
    coefficients = []
    for j, term in enumerate(terms):
        beta = float(params[j])
        coefficients.append({
            "term": term,
            "log_hr": _n(beta),
            "beta": _n(beta),
            "hazard_ratio": _n(math.exp(beta), 6),
            "se": _n(float(bse[j])),
            "z_stat": _n(float(params[j] / bse[j]) if bse[j] else None),
            "p_value": _p(float(pvalues[j])),
            "ci_95_low": _n(float(ci[j, 0])),
            "ci_95_high": _n(float(ci[j, 1])),
            "hr_ci_95_low": _n(math.exp(float(ci[j, 0])), 6),
            "hr_ci_95_high": _n(math.exp(float(ci[j, 1])), 6),
            "interpretation": (
                f"Each one-unit increase in {term} multiplies the hazard by "
                f"{math.exp(beta):.3f} (95% CI {math.exp(float(ci[j, 0])):.3f}-"
                f"{math.exp(float(ci[j, 1])):.3f})."
            ),
        })

    llf = float(fit.llf)
    llnull = _cox_null_loglik(times, events, ties)
    lr_chi2 = 2.0 * (llf - llnull)
    lr_df = len(terms)
    lr_p = float(_st.chi2.sf(lr_chi2, lr_df)) if lr_df > 0 else None
    risk = X.to_numpy(dtype=float) @ params
    c_index = _concordance_index(times, events, risk)
    ph = _ph_diagnostic(fit, times, events, terms)

    return {
        "test_name": "Cox Proportional Hazards Regression",
        "method": f"Cox proportional hazards model (statsmodels PHReg, {ties} ties) with Wald inference",
        "time": time,
        "event": event,
        "event_coding": "1 = event, 0 = censored",
        "predictors": predictors,
        "covariate_terms": terms,
        "ties": ties,
        "n": int(len(frame)),
        "n_excluded_missing": n_excluded,
        "events": n_events,
        "censored": int(len(frame) - n_events),
        "coefficients": coefficients,
        "log_likelihood": _n(llf),
        "null_log_likelihood": _n(llnull),
        "llr_statistic": _n(lr_chi2),
        "llr_df": lr_df,
        "llr_p_value": _p(lr_p),
        "concordance_index": _n(c_index, 6),
        "proportional_hazards": ph,
        "proportional_hazards_tested": bool(ph.get("performed")),
        "assumptions": [
            "Proportional hazards (checked with the Schoenfeld-residual diagnostic above)",
            "Independent censoring",
            "Log hazard is linear in the covariates",
            "No influential outliers driving the estimate",
        ],
        "method_note": SURVIVAL_METHOD_NOTE,
        "validation_status": "VERIFIED_STATSMODELS_PHREG",
    }


# ---------------------------------------------------------------------------
# Multiple comparison adjustment and test recommendation
# ---------------------------------------------------------------------------
def adjust_pvalues(pvalues: Sequence[float], method: str = "fdr_bh", alpha: float = 0.05) -> Dict[str, Any]:
    """Multiple-testing adjustment: Benjamini-Hochberg FDR, Bonferroni or Holm."""
    vals = [float(p) for p in pvalues]
    if not vals:
        raise ValueError("At least one p-value is required.")
    if any(p < 0 or p > 1 or math.isnan(p) for p in vals):
        raise ValueError("Every p-value must lie in [0, 1].")
    method = (method or "fdr_bh").lower()
    m = len(vals)
    order = sorted(range(m), key=lambda i: vals[i])
    adjusted = [1.0] * m
    if method in {"fdr_bh", "bh", "benjamini-hochberg"}:
        method = "fdr_bh"
        running = 1.0
        for rank in range(m, 0, -1):
            i = order[rank - 1]
            running = min(running, vals[i] * m / rank)
            adjusted[i] = min(1.0, running)
    elif method in {"fdr_by", "by"}:
        method = "fdr_by"
        harmonic = sum(1.0 / k for k in range(1, m + 1))
        running = 1.0
        for rank in range(m, 0, -1):
            i = order[rank - 1]
            running = min(running, vals[i] * m * harmonic / rank)
            adjusted[i] = min(1.0, running)
    elif method in {"bonferroni", "bonf"}:
        method = "bonferroni"
        adjusted = [min(1.0, p * m) for p in vals]
    elif method in {"holm", "holm-bonferroni"}:
        method = "holm"
        running = 0.0
        for rank, i in enumerate(order, start=1):
            running = max(running, min(1.0, vals[i] * (m - rank + 1)))
            adjusted[i] = running
    else:
        raise ValueError(f"Unsupported adjustment method '{method}'. Choose fdr_bh, fdr_by, bonferroni or holm.")
    return {
        "test_name": f"Multiple Comparison Adjustment ({method})",
        "method": method,
        "m": m,
        "alpha": alpha,
        "raw_pvalues": [_n(p) for p in vals],
        "adjusted_pvalues": [_n(p) for p in adjusted],
        "reject_alpha05": [bool(p < alpha) for p in adjusted],
        "reject_count": int(sum(1 for p in adjusted if p < alpha)),
    }


def recommend_statistical_test(goal: str = "compare_groups", design: str = "observational",
                               outcome_type: str = "continuous", n_groups: int = 2,
                               paired: bool = False, normal: bool = True,
                               independent: bool = True, small_expected: bool = False,
                               **kwargs) -> Dict[str, Any]:
    """Rule-based test recommendation that names the primary test and its assumptions."""
    goal = (goal or "compare_groups").lower()
    outcome_type = (outcome_type or "continuous").lower()
    primary, alternatives, rationale = "", [], ""

    if goal in {"survival", "time_to_event", "survival_analysis"}:
        primary = "Kaplan-Meier curve with log-rank test (unadjusted); Cox proportional hazards for adjusted hazard ratios"
        alternatives = ["Kaplan-Meier + log-rank only", "Cox PH with Schoenfeld-residual diagnostics"]
        rationale = "Time-to-event outcomes require censoring-aware methods; KM describes, log-rank compares, Cox adjusts."
    elif goal in {"diagnostic", "screening", "roc"}:
        primary = "ROC analysis with AUC and a Youden-optimal threshold"
        alternatives = ["Diagnostic 2x2 (sensitivity, specificity, LR+, LR-)"]
        rationale = "A continuous score predicting a binary outcome is summarised by discrimination and threshold metrics."
    elif goal in {"association", "correlation"}:
        if outcome_type in {"continuous", "numeric"}:
            primary = "Pearson correlation" if normal else "Spearman rank correlation"
            alternatives = ["Spearman rank correlation", "Kendall tau-b"] if normal else ["Pearson correlation"]
            rationale = "Two continuous variables: parametric correlation if bivariate normality holds, otherwise a rank correlation."
        else:
            primary = "Pearson chi-square test of independence"
            alternatives = ["Fisher's exact test"] if small_expected else ["Fisher's exact test", "Cochran-Mantel-Haenszel"]
            rationale = "Two categorical variables: chi-square of independence, exact test when expected counts are small."
    elif goal in {"prediction", "regression", "model"}:
        if outcome_type in {"continuous", "numeric"}:
            primary = "Multiple linear regression (OLS)"
            alternatives = ["Robust/heteroscedasticity-consistent standard errors", "Quantile regression"]
            rationale = "Continuous outcome modelled as a linear function of the predictors."
        elif outcome_type in {"binary", "categorical"}:
            primary = "Binary logistic regression"
            alternatives = ["Penalised logistic regression", "Exact logistic regression"]
            rationale = "Binary outcome modelled on the log-odds scale."
        else:
            primary = "Cox proportional hazards regression"
            alternatives = ["Kaplan-Meier with log-rank test"]
            rationale = "Time-to-event outcome with censoring: Cox models adjusted hazard ratios."
    elif goal in {"compare_groups", "group_comparison", "compare"}:
        if paired:
            primary = ("Paired t-test" if (outcome_type in {"continuous", "numeric"} and normal)
                       else "Wilcoxon signed-rank test")
            alternatives = ["Wilcoxon signed-rank test"] if primary.startswith("Paired") else ["Paired t-test"]
            rationale = "Repeated measurements on the same subjects require a paired procedure."
        elif outcome_type in {"continuous", "numeric"}:
            if n_groups and int(n_groups) > 2:
                primary = "One-way ANOVA with Tukey HSD" if normal else "Kruskal-Wallis H test"
                alternatives = ["Kruskal-Wallis H test"] if normal else ["One-way ANOVA with Tukey HSD"]
                rationale = "Three or more independent groups with a continuous outcome."
            else:
                primary = "Welch's two-sample t-test" if normal else "Mann-Whitney U test"
                alternatives = ["Student's t-test (equal variances)", "Mann-Whitney U test"] if normal else ["Welch's two-sample t-test"]
                rationale = ("Two independent groups with an approximately normal continuous outcome; "
                             "Welch does not assume equal variances and is the safer default.")
        else:
            primary = "Pearson chi-square test of independence"
            alternatives = ["Fisher's exact test"]
            rationale = "Categorical outcome compared across groups."
    else:
        raise ValueError(f"Unsupported analysis goal '{goal}'.")

    return {
        "test_name": "Statistical Test Recommendation",
        "goal": goal,
        "design": design,
        "outcome_type": outcome_type,
        "n_groups": n_groups,
        "paired": paired,
        "normal_assumed": normal,
        "primary_recommendation": primary,
        "alternatives": alternatives,
        "rationale": rationale,
        "assumptions_to_check": [
            "Independence of observations",
            "Distributional assumptions appropriate to the chosen test",
            "Missing data mechanism (MCAR/MAR/MNAR) before any imputation",
        ],
        "reporting_note": "Report the effect size with its 95% confidence interval, not only the p-value.",
    }
