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


def local_deterministic_interpret(
    question: str,
    profile: Dict[str, Any],
    quality: Dict[str, Any],
    missing_report: Dict[str, Any],
    completed_analyses: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Offline rule-based analytical assistant citing ONLY computed metrics (zero hallucinations)."""
    q = question.lower()
    bullets: List[str] = []

    if any(k in q for k in ["missing", "mcar", "mar", "mnar", "null"]):
        top_miss = [v for v in missing_report.get("variables", []) if v["missing"] > 0][:5]
        bullets.append(
            f"Overall missingness is {missing_report.get('overall_missing_pct', 0)}% "
            f"({missing_report.get('total_missing_cells', 0)} cells; complete cases: "
            f"{missing_report.get('complete_cases', 0)}/{missing_report.get('n_rows', 0)})."
        )
        if top_miss:
            bullets.append("Highest missing variables: " + ", ".join(f"{v['column']} ({v['missing_pct']}%)" for v in top_miss) + ".")
        mcar = missing_report.get("littles_mcar", {})
        if mcar.get("performed"):
            bullets.append(f"Little's MCAR test: chi2={mcar['chi_square']}, df={mcar['df']}, p={mcar['p_value']}.")
        bullets.append("Limitation: Failure to reject MCAR does not prove MCAR, and MAR vs MNAR cannot be separated by statistical testing alone.")
    if any(k in q for k in ["quality", "clean", "duplicate", "error", "issue"]):
        bullets.append(f"Data Quality Score: {quality.get('score', 'N/A')}/100 ({quality.get('grade', '')}).")
        bullets.append(f"Detected issues: {quality.get('issues_count', 0)}.")
        for iss in quality.get("issues", [])[:4]:
            bullets.append(f"- [{iss['severity']}] {iss['issue_type']} in '{iss['column']}' ({iss['affected_count']} affected).")
    if any(k in q for k in ["p-value", "confidence interval", "ci", "interpret", "result", "regression", "finding", "cox", "hazard"]):
        if not completed_analyses:
            bullets.append("No inferential analyses have been executed yet. Run a test or regression first so I can cite exact computed values.")
        else:
            for a in completed_analyses[-4:]:
                name = a.get("test_name", "Test")
                p = next((a.get(k) for k in ("p_value", "f_p_value", "llr_p_value") if a.get(k) is not None), None)
                eff = next(
                    (a.get(k) for k in ("cohens_d", "rank_biserial_r", "eta_squared", "r", "r_squared", "auc", "concordance_index") if a.get(k) is not None),
                    None,
                )
                bullets.append(f"{name}: p = {p}, key magnitude/metric = {eff}.")
            bullets.append("Reminder: A p-value measures compatibility of observed data with H0 assuming model assumptions hold — not the probability H0 is true, nor clinical significance.")
    if not bullets:
        bullets.append(profile.get("summary_text", "Dataset loaded."))
        bullets.append(f"Quality score: {quality.get('score', 'N/A')}/100. Completed analyses: {len(completed_analyses)}.")
        if missing_report.get("total_missing_cells", 0) > 0:
            bullets.append(f"Next step: Review {missing_report['total_missing_cells']} missing cells in Missing Data module before modeling.")
        else:
            bullets.append("Next step: Use the Statistical Test Recommendation Engine to align study design with hypothesis tests.")

    return {
        "mode": "offline_deterministic",
        "computed_facts_only": True,
        "external_data_sent": False,
        "answer": "\n".join(bullets),
        "disclaimer": "Generated locally from computed statistics only (zero external API call, zero fabricated numbers).",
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
