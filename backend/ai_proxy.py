"""
Data Analysis Studio v2.1 — Secure AI Data Analyst Proxy & Offline Deterministic Interpreter
SECURITY:
  - API keys read strictly from server environment variable (GEMINI_API_KEY).
  - API key transmitted via x-goog-api-key header (never in URL query string).
  - Never accepts or transmits API keys from/to frontend code.
  - Refuses external LLM calls unless user_consented=True.
  - Strips raw patient-level rows; forwards ONLY aggregated statistical summaries.
"""
from __future__ import annotations
import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List


def _fmt_money(x: float) -> str:
    try:
        return "{:,.0f}".format(float(x))
    except (TypeError, ValueError):
        return str(x)


_STOPWORDS = {
    "data", "which", "what", "many", "much", "file", "column", "table", "total",
    "value", "values", "the", "and", "for", "with", "from", "that", "this", "have",
    "most", "many", "there", "any", "all", "does", "how", "why", "when", "where",
}


def _column_mentioned(question: str, columns: List[str]) -> Optional[str]:
    """Find the column a question is about: exact name first, then shared words."""
    q = question.lower()
    best = None
    for col in columns:
        cl = col.lower().strip()
        if cl and cl in q:
            if best is None or len(cl) > len(best):
                best = col
    if best:
        return best
    words = [w for w in q.replace("?", " ").replace(",", " ").split() if len(w) >= 4 and w not in _STOPWORDS]
    for col in columns:
        col_words = [w for w in col.lower().replace("_", " ").split() if len(w) >= 4]
        if any(w in words for w in col_words):
            if best is None or len(col) < len(best):
                best = col
    return best


def _numeric_stats(df: Any, column: str) -> Optional[Dict[str, Any]]:
    import pandas as pd
    if df is None or column not in getattr(df, "columns", []):
        return None
    num = pd.to_numeric(df[column].astype(str).str.replace(",", "", regex=False), errors="coerce")
    vals = num.dropna()
    if len(vals) == 0:
        return None
    return {
        "column": column,
        "n": int(len(vals)),
        "n_cells": int(df[column].notna().sum()),
        "sum": float(vals.sum()),
        "mean": float(vals.mean()),
        "median": float(vals.median()),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "q1": float(vals.quantile(0.25)),
        "q3": float(vals.quantile(0.75)),
    }


def local_deterministic_interpret(
    question: str,
    profile: Dict[str, Any],
    quality: Dict[str, Any],
    missing_report: Dict[str, Any],
    completed_analyses: List[Dict[str, Any]],
    df: Any = None,
    dominance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Offline, deterministic question answering over the computed results.

    It answers the question it was asked when the computed results contain the
    answer, and says plainly when they do not. It never invents a number.
    """
    q = (question or "").lower()
    columns = [c.get("name", "") for c in profile.get("columns", [])]
    named = _column_mentioned(question, columns)
    dominance = dominance or {"findings": []}
    findings: List[str] = []
    intents: List[str] = []

    wants_missing = any(k in q for k in ["missing", "null", "blank", "empty", "mcar", "imput"])
    wants_quality = any(k in q for k in ["quality", "clean", "dirty", "issue", "problem", "error", "score"])
    wants_outlier = any(k in q for k in ["outlier", "dominant", "dominat", "distort", "skew", "spike", "unusual", "implausible", "biggest", "largest", "highest"])
    wants_total = any(k in q for k in ["total", "sum", "how much", "combined", "overall value"])
    wants_dist = any(k in q for k in ["distribut", "spread", "median", "mean", "average", "range", "variab"])
    wants_tests = any(k in q for k in ["p-value", "p value", "significan", "result", "test", "regression", "correlation", "confidence"])
    wants_top = any(k in q for k in ["most", "top", "common", "frequent", "biggest", "largest", "highest number", "which "])
    dominant_columns = [f["column"].lower() for f in dominance["findings"]]

    if wants_outlier or (wants_total and named and named.lower() in dominant_columns):
        intents.append("outliers")
        if dominance["findings"]:
            for f in dominance["findings"]:
                findings.append(f["message"])
                findings.append(
                    "Without that one value the column totals %s instead of %s."
                    % (_fmt_money(f["total_without"]), _fmt_money(f["total"]))
                )
        else:
            findings.append(
                "No single value dominates a magnitude column in this dataset: the largest value is below "
                "25% of its column total or below 20x the median of the rest."
            )
        if named:
            st = _numeric_stats(df, named)
            if st:
                findings.append(
                    "For '%s': %d numeric values, total %s, median %s, largest %s, smallest %s."
                    % (named, st["n"], _fmt_money(st["sum"]), _fmt_money(st["median"]), _fmt_money(st["max"]), _fmt_money(st["min"]))
                )
        findings.append("A dominant value is a reason to check the source record, not proof that it is wrong.")

    if wants_missing:
        intents.append("missing")
        vars_missing = [v for v in missing_report.get("variables", []) if v.get("missing", 0) > 0]
        findings.append(
            "Missing cells: %s of %s (%.2f%%), across %d column(s)."
            % (
                missing_report.get("total_missing_cells", 0),
                int(profile.get("n_rows", 0)) * int(profile.get("n_cols", 0)),
                missing_report.get("overall_missing_pct", 0.0),
                len(vars_missing),
            )
        )
        for v in sorted(vars_missing, key=lambda v: -v["missing"])[:5]:
            findings.append("  - %s: %s missing (%.1f%%)." % (v["column"], v["missing"], v["missing_pct"]))
        mcar = missing_report.get("littles_mcar", {})
        if mcar.get("performed"):
            findings.append("Little's MCAR test: chi2 = %s, df = %s, p = %s." % (mcar["chi_square"], mcar["df"], mcar["p_value"]))
        elif mcar.get("reason"):
            findings.append("Little's MCAR test was not run: %s" % mcar["reason"])
        findings.append("A column that is completely empty cannot be imputed; it should be dropped or re-collected.")

    if wants_quality:
        intents.append("quality")
        b = quality.get("formula_breakdown", {})
        findings.append("Quality Score: %s/100 (%s) from %s finding(s)." % (quality.get("score"), quality.get("grade"), quality.get("issues_count")))
        if b:
            findings.append(
                "Penalties: completeness %s, uniqueness %s, validity %s, consistency %s, structure %s."
                % (b.get("completeness_penalty"), b.get("uniqueness_penalty"), b.get("validity_penalty"), b.get("consistency_penalty"), b.get("structural_penalty"))
            )
        order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
        for iss in sorted(quality.get("issues", []), key=lambda i: order.get(i["severity"], 3))[:6]:
            findings.append("  - [%s] %s in '%s' (%s affected)." % (iss["severity"], iss["issue_type"], iss["column"], iss["affected_count"]))

    if named and wants_top and not wants_dist and not wants_outlier:
        import pandas as pd
        from .labels import near_duplicate_groups, canonical_label
        if df is not None and named in df.columns:
            series = df[named].dropna().astype(str).str.strip()
            counts = series.value_counts()
            if len(counts):
                intents.append("category_counts")
                findings.append(
                    "'%s' has %d distinct values. Most frequent: %s."
                    % (named, len(counts), ", ".join("%s (%d)" % (k, v) for k, v in counts.head(5).items()))
                )
                merged: Dict[str, int] = {}
                for label, count in counts.items():
                    key = canonical_label(label, named)
                    merged[key] = merged.get(key, 0) + int(count)
                findings.append(
                    "Counted with spelling variants and synonyms merged: %s."
                    % ", ".join("%s (%d)" % (k, v) for k, v in sorted(merged.items(), key=lambda kv: -kv[1])[:5])
                )
                groups = near_duplicate_groups(df[named], named)
                if groups:
                    findings.append(
                        "%d group(s) of labels are the same thing spelled differently; merging them changes these counts "
                        "(Clean Pipeline -> Standardize Labels shows the proposal)." % len(groups)
                    )
                findings.append("These are counts of rows, not amounts of money.")

    if named and (wants_dist or wants_total) and not wants_outlier:
        st = _numeric_stats(df, named)
        if st:
            intents.append("column_stats")
            findings.append(
                "'%s': %d numeric values (of %d non-empty cells). Total %s, mean %s, median %s, range %s to %s."
                % (named, st["n"], st["n_cells"], _fmt_money(st["sum"]), _fmt_money(st["mean"]), _fmt_money(st["median"]), _fmt_money(st["min"]), _fmt_money(st["max"]))
            )
            if st["mean"] > 0 and st["median"] > 0 and st["mean"] / st["median"] >= 3:
                findings.append(
                    "The mean is %.1fx the median, which means a few very large values pull the average up; quote the median for a typical value."
                    % (st["mean"] / st["median"])
                )
            if st["n"] < st["n_cells"]:
                findings.append(
                    "%d non-empty cell(s) in this column are text, not numbers, and are left out of every figure above."
                    % (st["n_cells"] - st["n"])
                )
        elif df is not None and named in getattr(df, "columns", []):
            counts = df[named].astype(str).value_counts().head(5)
            intents.append("category_counts")
            findings.append("'%s' is not numeric. Most common values: %s." % (named, ", ".join("%s (%d)" % (k, v) for k, v in counts.items())))

    if wants_tests:
        intents.append("tests")
        if not completed_analyses:
            findings.append("No statistical test has been run in this project yet, so there is no result to interpret. Run one in Statistical Tests first.")
        else:
            for a in completed_analyses[-4:]:
                p = next((a.get(k) for k in ("p_value", "f_p_value", "llr_p_value") if a.get(k) is not None), None)
                findings.append("%s: p = %s." % (a.get("test_name", "Test"), p if p is not None else "not applicable"))
            findings.append("A p-value describes how compatible the data are with the null hypothesis; it is not the probability that the null is true.")

    intent = intents[0] if intents else "unsupported"
    if not intents:
        findings = [
            "I can't answer that from the computed results.",
            "This offline mode answers questions about: missing values, data quality and its score, outlier or dominant values, "
            "the statistics of a named column (mean, median, range, total), the most common values of a category column, "
            "and the tests you have already run.",
            "No language model was called, and I will not guess an answer that is not in the computed numbers.",
        ]
        if columns:
            findings.append("Columns I can talk about: " + ", ".join(columns[:12]) + ("..." if len(columns) > 12 else ""))

    return {
        "mode": "offline_deterministic",
        "intent": intent,
        "intents": intents,
        "computed_facts_only": True,
        "external_data_sent": False,
        "answered": intent != "unsupported",
        "answer": "\n".join(findings),
        "disclaimer": "Built only from values computed in this session; no external call, no generated numbers.",
    }


def call_external_llm_proxy(
    question: str,
    aggregated_summary: Dict[str, Any],
    user_consented: bool,
) -> Dict[str, Any]:
    """
    Opt-in server-side proxy for Gemini API.
    Never called without explicit user_consented=True and server env GEMINI_API_KEY.
    """
    if not user_consented:
        raise PermissionError("Explicit user consent is required before sending aggregated statistics to an external AI service.")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured on the server. Using offline deterministic interpreter instead.")
    model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
    prompt = (
        "You are a biostatistics assistant. Use ONLY the verified aggregated JSON metrics below. "
        "Do NOT invent any p-value, CI, coefficient, or sample size. Clearly distinguish observed facts from interpretation.\n\n"
        f"AGGREGATED_METRICS:\n{json.dumps(aggregated_summary, indent=2)}\n\nUSER_QUESTION: {question}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"External AI provider returned HTTP {exc.code}.") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"External AI provider unreachable: {exc.reason}.") from exc
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise RuntimeError("External AI provider returned an unexpected response format.") from exc

    return {
        "mode": "external_gemini_proxy",
        "external_data_sent": True,
        "raw_rows_sent": False,
        "answer": text,
        "disclaimer": "AI interpretation based on aggregated computed statistics. Verify against formal biostatistical review.",
    }
