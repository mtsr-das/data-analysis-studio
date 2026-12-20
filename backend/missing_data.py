"""
Data Analysis Studio v2.1 — Missing Data Analysis & Little's MCAR Test
Implements descriptive missingness patterns, exact EM-based Little's MCAR test (Little, 1988),
educational guidance for MCAR/MAR/MNAR, and MICE imputation via sklearn IterativeImputer.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import stats


def _em_mean_cov(data: np.ndarray, max_iter: int = 200, tol: float = 1e-6):
    """Expectation-Maximization (EM) estimate of mean and covariance under multivariate normality."""
    n, p = data.shape
    mu = np.nanmean(data, axis=0)
    # Initial covariance from mean-imputed matrix with small ridge for stability
    filled = np.where(np.isnan(data), mu, data)
    sigma = np.cov(filled, rowvar=False, ddof=0)
    if p == 1:
        sigma = np.array([[float(sigma)]])
    sigma = sigma + np.eye(p) * 1e-6

    for _ in range(max_iter):
        mu_old = mu.copy()
        sigma_old = sigma.copy()

        # E-step
        x_imp = data.copy()
        extra_cov = np.zeros((p, p))
        for i in range(n):
            row = data[i]
            obs = ~np.isnan(row)
            mis = np.isnan(row)
            if not mis.any():
                continue
            if not obs.any():
                x_imp[i, mis] = mu[mis]
                extra_cov[np.ix_(mis, mis)] += sigma[np.ix_(mis, mis)]
                continue
            s_oo = sigma[np.ix_(obs, obs)]
            s_mo = sigma[np.ix_(mis, obs)]
            s_mm = sigma[np.ix_(mis, mis)]
            try:
                s_oo_inv = np.linalg.pinv(s_oo)
            except np.linalg.LinAlgError:
                s_oo_inv = np.linalg.pinv(s_oo + np.eye(s_oo.shape[0]) * 1e-5)
            reg_coef = s_mo @ s_oo_inv
            x_imp[i, mis] = mu[mis] + reg_coef @ (row[obs] - mu[obs])
            cond_cov = s_mm - reg_coef @ s_mo.T
            extra_cov[np.ix_(mis, mis)] += cond_cov

        # M-step
        mu = np.mean(x_imp, axis=0)
        centered = x_imp - mu
        sigma = (centered.T @ centered + extra_cov) / n
        sigma = 0.5 * (sigma + sigma.T) + np.eye(p) * 1e-6

        if np.max(np.abs(mu - mu_old)) < tol and np.max(np.abs(sigma - sigma_old)) < tol:
            break

    return mu, sigma


def littles_mcar_test(df: pd.DataFrame, numeric_cols: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Little's (1988) MCAR test for numeric columns with missing values.
    H0: Data are Missing Completely At Random (MCAR).
    """
    if numeric_cols is None:
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    # Keep only columns that have at least one missing value AND at least 2 observed values and non-zero variance
    cols_with_miss = [c for c in numeric_cols if df[c].isna().any() and df[c].notna().sum() >= 3]
    usable_cols = [c for c in numeric_cols if df[c].notna().sum() >= 3 and df[c].dropna().std(ddof=1) > 0]
    if len(cols_with_miss) == 0:
        return {"performed": False, "reason": "No numeric columns with missing values require Little's MCAR test."}
    if len(usable_cols) < 2:
        return {"performed": False, "reason": "At least 2 non-constant numeric columns are required for Little's MCAR test."}

    sub = df[usable_cols].astype(float)
    # Drop rows that are completely missing across all usable columns
    sub = sub.dropna(how="all")
    data = sub.values
    n, p = data.shape

    mu_hat, sigma_hat = _em_mean_cov(data)

    # Group rows by missingness pattern
    patterns: Dict[tuple, List[int]] = {}
    for i in range(n):
        pat = tuple((~np.isnan(data[i])).tolist())
        patterns.setdefault(pat, []).append(i)

    d_sq = 0.0
    total_obs_in_patterns = 0
    for pat, idxs in patterns.items():
        obs_mask = np.array(pat, dtype=bool)
        k_j = int(obs_mask.sum())
        if k_j == 0:
            continue
        total_obs_in_patterns += k_j
        n_j = len(idxs)
        y_bar_j = np.mean(data[idxs][:, obs_mask], axis=0)
        mu_j = mu_hat[obs_mask]
        sigma_j = sigma_hat[np.ix_(obs_mask, obs_mask)]
        diff = y_bar_j - mu_j
        d_sq += float(n_j * (diff @ np.linalg.pinv(sigma_j) @ diff))

    d_sq = max(0.0, float(d_sq))
    df_stat = total_obs_in_patterns - p
    if df_stat <= 0:
        return {"performed": False, "reason": "Insufficient distinct missingness patterns (df <= 0) for Little's MCAR test."}

    p_val = float(stats.chi2.sf(d_sq, df_stat))
    return {
        "performed": True,
        "test_name": "Little's MCAR Test (EM-based)",
        "chi_square": round(d_sq, 4),
        "df": int(df_stat),
        "p_value": round(p_val, 6),
        "n_patterns": len(patterns),
        "columns_tested": usable_cols,
        "interpretation": (
            f"p = {p_val:.4f} >= 0.05: No statistically significant evidence against MCAR "
            "(note: failure to reject H0 does NOT prove data are MCAR, especially in small samples)."
            if p_val >= 0.05
            else f"p = {p_val:.4f} < 0.05: Evidence against MCAR (missingness is likely MAR or MNAR; avoid complete-case deletion alone)."
        ),
        "scientific_caveat": "MAR and MNAR cannot be reliably distinguished using a statistical test alone; domain knowledge of the clinical data collection process is required.",
    }


_MCAR_CACHE: Dict[str, Dict[str, Any]] = {}


def _frame_fingerprint(df: pd.DataFrame) -> str:
    """Cheap, stable identity for a frame so an expensive test is not recomputed."""
    try:
        import pandas as _pd
        miss_cols = [c for c in df.columns if df[c].isna().any()]
        if miss_cols:
            h = int(_pd.util.hash_pandas_object(df[miss_cols], index=False).sum())
        else:
            h = 0
        h ^= hash(tuple(str(t) for t in df.dtypes))
    except Exception:
        h = hash(tuple(df.columns) + (len(df),))
    return f"{df.shape}:{h}"


def analyze_missing_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Comprehensive descriptive missing data report + Little's MCAR test."""
    n_rows, n_cols = df.shape
    total_cells = max(n_rows * n_cols, 1)
    total_missing = int(df.isna().sum().sum())
    complete_cases = int(df.dropna().shape[0])

    per_var: List[Dict[str, Any]] = []
    for col in df.columns:
        miss = int(df[col].isna().sum())
        pct = round(miss / max(n_rows, 1) * 100.0, 2)
        if pct == 0:
            rec = "Complete; no action required."
        elif pct < 5:
            rec = "Low missingness (<5%): Complete-case analysis or median/mode imputation generally introduces minimal bias if near MCAR."
        elif pct < 20:
            rec = "Moderate missingness (5-20%): Prefer Multiple Imputation (MICE) over single mean/median imputation; document sensitivity analyses."
        else:
            rec = "Substantial missingness (>=20%): Investigate structural/clinical causes carefully; simple imputation can severely bias variance."
        per_var.append({
            "column": col,
            "missing": miss,
            "non_missing": n_rows - miss,
            "missing_pct": pct,
            "dtype": str(df[col].dtype),
            "recommendation": rec,
        })
    per_var.sort(key=lambda x: x["missing_pct"], reverse=True)

    # Missingness pattern combinations across columns that have missing values
    miss_cols = [x["column"] for x in per_var if x["missing"] > 0]
    pattern_summary: List[Dict[str, Any]] = []
    if miss_cols:
        mat = df[miss_cols].isna()
        grouped = mat.groupby(miss_cols).size().reset_index(name="count").sort_values("count", ascending=False)
        for _, r in grouped.head(15).iterrows():
            missing_in_pat = [c for c in miss_cols if bool(r[c])]
            pattern_summary.append({
                "pattern_label": "Complete" if not missing_in_pat else "Missing: " + ", ".join(missing_in_pat),
                "missing_columns": missing_in_pat,
                "row_count": int(r["count"]),
                "pct_of_rows": round(int(r["count"]) / max(n_rows, 1) * 100.0, 2),
            })

    fp = _frame_fingerprint(df)
    mcar = _MCAR_CACHE.get(fp)
    if mcar is None:
        mcar = littles_mcar_test(df)
        if len(_MCAR_CACHE) > 32:
            _MCAR_CACHE.clear()
        _MCAR_CACHE[fp] = mcar

    mechanisms = [
        {"code": "MCAR", "name": "Missing Completely At Random", "definition": "Missingness is unrelated to both observed and unobserved data (e.g., accidental lab tube breakage).", "note": "Complete-case analysis is unbiased though loses statistical power."},
        {"code": "MAR", "name": "Missing At Random", "definition": "Missingness depends systematically on observed variables, not on the missing value itself (e.g., older patients less likely to complete digital surveys).", "note": "Multiple imputation (MICE) or full-information maximum likelihood is appropriate; mean imputation underestimates variance."},
        {"code": "MNAR", "name": "Missing Not At Random", "definition": "Missingness depends directly on the unobserved value itself (e.g., patients with severe symptoms missing follow-up visits).", "note": "Standard imputation can remain biased; requires sensitivity analyses or selection/pattern-mixture models."},
    ]

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "total_missing_cells": total_missing,
        "overall_missing_pct": round(total_missing / total_cells * 100.0, 2),
        "complete_cases": complete_cases,
        "complete_case_pct": round(complete_cases / max(n_rows, 1) * 100.0, 2),
        "variables": per_var,
        "patterns": pattern_summary,
        "littles_mcar": mcar,
        "mechanisms": mechanisms,
    }


def mice_impute(df: pd.DataFrame, columns: Optional[List[str]] = None, random_state: int = 42, max_iter: int = 10) -> pd.DataFrame:
    """Single-draw chained-equations imputation (sklearn IterativeImputer, m=1) on numeric columns.
    Note: Single-draw imputation (m=1) does NOT pool variance across m>=5 datasets via Rubin's rules."""
    return mice_impute_detailed(df, columns=columns, random_state=random_state, max_iter=max_iter)["data"]


def mice_impute_detailed(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    random_state: int = 42,
    max_iter: int = 10,
) -> Dict[str, Any]:
    """
    Impute what can be imputed, skip what cannot, and say which is which.

    * a column with no observed value at all is skipped (there is nothing to learn from);
    * numeric columns with some observations are imputed with IterativeImputer;
    * non-numeric columns with some observations are filled with their most common value.
    """
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    out = df.copy(deep=True)
    candidate_cols = columns or list(out.columns)
    all_empty = [c for c in candidate_cols if c in out.columns and out[c].notna().sum() == 0]
    target_cols = [
        c for c in candidate_cols
        if c in out.columns and out[c].isna().any() and out[c].notna().sum() > 0
    ]
    if not target_cols:
        raise ValueError(
            "Nothing to impute: no column has both missing and observed values."
            + (" Skipped entirely empty columns: " + ", ".join(all_empty) + "." if all_empty else "")
        )

    numeric_targets = [c for c in target_cols if pd.api.types.is_numeric_dtype(out[c])]
    categorical_targets = [c for c in target_cols if not pd.api.types.is_numeric_dtype(out[c])]
    numeric_pool = [
        c for c in out.columns
        if pd.api.types.is_numeric_dtype(out[c]) and out[c].notna().sum() > 0
    ]

    imputed_by_column: Dict[str, int] = {}
    skipped: List[Dict[str, str]] = [
        {"column": c, "reason": "column is completely empty - nothing to learn from"} for c in all_empty
    ]

    if len(numeric_targets) and len(numeric_pool) >= 2:
        imputer = IterativeImputer(random_state=random_state, max_iter=max_iter, sample_posterior=True)
        imputed_vals = imputer.fit_transform(out[numeric_pool].values)
        for idx, col in enumerate(numeric_pool):
            if col in numeric_targets:
                n_missing = int(out[col].isna().sum())
                out[col] = np.where(out[col].isna(), np.round(imputed_vals[:, idx], 4), out[col])
                imputed_by_column[col] = n_missing
    elif numeric_targets:
        for col in numeric_targets:
            n_missing = int(out[col].isna().sum())
            out[col] = out[col].fillna(float(pd.to_numeric(out[col], errors="coerce").median()))
            imputed_by_column[col] = n_missing
            skipped.append({"column": col, "reason": "only one usable numeric column - filled with its median instead of MICE"})

    for col in categorical_targets:
        modes = out[col].mode(dropna=True)
        if len(modes) == 0:
            skipped.append({"column": col, "reason": "no observed value to copy"})
            continue
        n_missing = int(out[col].isna().sum())
        out[col] = out[col].fillna(modes.iloc[0])
        imputed_by_column[col] = n_missing

    return {
        "data": out,
        "imputed_by_column": imputed_by_column,
        "skipped_columns": skipped,
        "cells_imputed": int(sum(imputed_by_column.values())),
        "method": "MICE (IterativeImputer, single draw) for numeric columns; most frequent value for text columns",
    }
