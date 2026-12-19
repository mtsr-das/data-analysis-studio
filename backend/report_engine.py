"""
Data Analysis Studio v2.3 - Publication-Grade PDF (ReportLab) & DOCX (python-docx) Report Generator
Embeds real computed statistics, tables, high-DPI matplotlib visualizations, methodology,
limitations, and reproducibility appendix — zero placeholder values.
"""
from __future__ import annotations
import io
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape as _xml_escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak, HRFlowable
)

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH


def _esc(val: Any) -> str:
    """Escape XML/HTML special chars for safe ReportLab Paragraph rendering."""
    return _xml_escape(str(val) if val is not None else "")


def _render_corr_heatmap(df: pd.DataFrame) -> Optional[io.BytesIO]:
    num_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    # Exclude constant columns
    num_df = num_df.loc[:, num_df.nunique(dropna=True) > 1]
    if num_df.shape[1] < 2:
        return None
    cols = num_df.columns[:10]
    corr = num_df[cols].corr()
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1,
                linewidths=0.4, cbar_kws={"shrink": 0.8}, annot_kws={"size": 7.5}, ax=ax)
    ax.set_title("Pearson Correlation Matrix Heatmap", fontsize=11, fontweight="bold", pad=10)
    plt.xticks(rotation=35, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_hist_and_box(df: pd.DataFrame, col: str) -> Optional[io.BytesIO]:
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) < 3:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1.7, 1]})
    ax1.hist(s, bins=min(20, max(6, int(np.sqrt(len(s))))), color="#1e40af", alpha=0.78, edgecolor="white")
    ax1.axvline(s.mean(), color="#dc2626", linestyle="--", linewidth=1.2, label=f"Mean: {s.mean():.1f}")
    ax1.axvline(s.median(), color="#059669", linestyle="-", linewidth=1.2, label=f"Median: {s.median():.1f}")
    ax1.set_title(f"Distribution of {col}", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel(col, fontsize=8)
    ax1.set_ylabel("Frequency", fontsize=8)
    ax1.legend(fontsize=7.5)
    ax1.grid(axis="y", alpha=0.3)

    ax2.boxplot(s, vert=True, patch_artist=True, boxprops=dict(facecolor="#bfdbfe", color="#1e40af"),
                medianprops=dict(color="#dc2626", linewidth=1.5))
    ax2.set_title(f"Boxplot of {col}", fontsize=9.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_missing_bar(missing_report: Dict[str, Any]) -> Optional[io.BytesIO]:
    vars_miss = [v for v in missing_report.get("variables", []) if v["missing"] > 0]
    if not vars_miss:
        return None
    labels = [v["column"] for v in vars_miss[:12]]
    pcts = [v["missing_pct"] for v in vars_miss[:12]]
    fig, ax = plt.subplots(figsize=(6.4, max(2.4, len(labels) * 0.38)))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, pcts, color="#d97706", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Missing Values (%)", fontsize=8.5)
    ax.set_title("Missingness Profile by Variable", fontsize=10, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    buf.seek(0)
    return buf


SURVIVAL_DISTINCTION = (
    "Kaplan-Meier is a non-parametric, unadjusted estimate of the survival function; "
    "the log-rank test compares unadjusted survival curves between groups; the Cox "
    "proportional hazards model estimates adjusted hazard ratios with 95% confidence "
    "intervals. The Kaplan-Meier curve describes what was observed, the log-rank test "
    "tests whether curves differ, and the Cox model quantifies covariate effects. "
    "They are reported separately and must not be substituted for one another."
)


def _fmt_value(value: Any) -> str:
    """Format a metric for the key-value tables: 4 decimals, scientific when tiny."""
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value != 0.0 and abs(value) < 1e-4:
            return f"{value:.4e}"
        return f"{value:.4f}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return ", ".join(f"{k}={_fmt_value(v)}" for k, v in value.items())
    return str(value)


def _is_survival_result(res: Dict[str, Any]) -> bool:
    name = str(res.get("test_name", "")).lower()
    return ("kaplan" in name) or ("cox" in name) or ("log-rank" in name)


def _fmt_num(value: Any, nd: int = 4) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.{nd}f}"
    return str(value)


def _km_rows(res: Dict[str, Any], limit: int = 12) -> List[List[str]]:
    """Rows for the Kaplan-Meier curve table of one result."""
    rows: List[List[str]] = [["Time", "At risk", "Events", "Censored", "S(t)", "95% CI"]]
    groups = res.get("groups") or {}
    if groups:
        for label, payload in groups.items():
            curve = payload.get("curve") or []
            for point in curve[:limit]:
                rows.append([
                    f"{label} @ {_fmt_num(point.get('time'), 2)}",
                    str(point.get("at_risk")),
                    str(point.get("events")),
                    str(point.get("censored")),
                    _fmt_num(point.get("survival"), 4),
                    f"[{_fmt_num(point.get('ci_95_lower'), 3)}, {_fmt_num(point.get('ci_95_upper'), 3)}]",
                ])
    else:
        for point in (res.get("overall", {}).get("curve") or [])[:limit]:
            rows.append([
                _fmt_num(point.get("time"), 2),
                str(point.get("at_risk")),
                str(point.get("events")),
                str(point.get("censored")),
                _fmt_num(point.get("survival"), 4),
                f"[{_fmt_num(point.get('ci_95_lower'), 3)}, {_fmt_num(point.get('ci_95_upper'), 3)}]",
            ])
    return rows


def _cox_coefficient_rows(res: Dict[str, Any]) -> List[List[str]]:
    rows: List[List[str]] = [["Term", "HR", "95% CI", "SE (log HR)", "z", "p-value"]]
    for coef in res.get("coefficients") or []:
        rows.append([
            str(coef.get("term")),
            _fmt_num(coef.get("hazard_ratio"), 4),
            f"[{_fmt_num(coef.get('hr_ci_95_low'), 4)}, {_fmt_num(coef.get('hr_ci_95_high'), 4)}]",
            _fmt_num(coef.get("se"), 4),
            _fmt_num(coef.get("z_stat"), 3),
            _fmt_num(coef.get("p_value"), 4),
        ])
    return rows


def generate_pdf_report(
    output_path: str,
    project_name: str,
    template_type: str,
    df_clean: pd.DataFrame,
    profile: Dict[str, Any],
    quality: Dict[str, Any],
    missing_report: Dict[str, Any],
    cleaning_log: List[Dict[str, Any]],
    descriptives: List[Dict[str, Any]],
    stat_results: List[Dict[str, Any]],
    plot_col: Optional[str] = None,
) -> str:
    """Generate a formatted, publication-oriented PDF report using ReportLab."""
    doc = SimpleDocTemplate(output_path, pagesize=letter, topMargin=0.6*inch, bottomMargin=0.6*inch,
                            leftMargin=0.65*inch, rightMargin=0.65*inch)
    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0f172a")
    accent = colors.HexColor("#1e40af")
    light_bg = colors.HexColor("#f1f5f9")

    h_title = ParagraphStyle("HTitle", parent=styles["Title"], textColor=navy, fontSize=20, spaceAfter=6, alignment=0)
    h_sub = ParagraphStyle("HSub", parent=styles["Normal"], textColor=colors.HexColor("#475569"), fontSize=10.5, spaceAfter=12)
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=accent, fontSize=13, spaceBefore=14, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["Normal"], textColor=colors.HexColor("#1e293b"), fontSize=9, leading=13, spaceAfter=6)
    small = ParagraphStyle("Small", parent=styles["Normal"], textColor=colors.HexColor("#64748b"), fontSize=7.5, leading=10)

    story: List[Any] = []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Header block
    story.append(Paragraph("DATA ANALYSIS STUDIO v2.3", ParagraphStyle("Brand", parent=styles["Normal"], textColor=accent, fontSize=8.5, fontName="Helvetica-Bold", spaceAfter=4)))
    story.append(Paragraph(_esc(project_name), h_title))
    story.append(Paragraph(f"Template: {_esc(template_type)}  |  Generated: {ts}  |  Rows: {profile['n_rows']:,}  |  Columns: {profile['n_cols']}", h_sub))
    story.append(HRFlowable(width="100%", thickness=1.5, color=accent, spaceAfter=10))

    # 1. Executive Summary & Dataset Description
    story.append(Paragraph("1. Dataset Overview & Data Quality Assessment", h1))
    story.append(Paragraph(_esc(profile["summary_text"]), body))
    story.append(Paragraph(
        f"<b>Data Quality Score:</b> {quality['score']} / 100 ({quality['grade']}). "
        f"Formula penalties — Completeness: {quality['formula_breakdown']['completeness_penalty']}, "
        f"Uniqueness: {quality['formula_breakdown']['uniqueness_penalty']}, "
        f"Validity: {quality['formula_breakdown']['validity_penalty']}, "
        f"Consistency: {quality['formula_breakdown']['consistency_penalty']}, "
        f"Structural: {quality['formula_breakdown']['structural_penalty']}.",
        body,
    ))

    # Quality issues table
    if quality["issues"]:
        q_data = [["Issue Type", "Column", "Affected", "Severity", "Action"]]
        for iss in quality["issues"][:12]:
            q_data.append([iss["issue_type"], str(iss["column"])[:20], str(iss["affected_count"]), iss["severity"], str(iss["recommended_action"])[:45]])
        qt = Table(q_data, colWidths=[1.65*inch, 1.15*inch, 0.65*inch, 0.7*inch, 2.95*inch])
        qt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(qt)
        story.append(Spacer(1, 8))

    # 2. Cleaning Log
    story.append(Paragraph("2. Reproducible Cleaning Pipeline Log", h1))
    if cleaning_log:
        c_data = [["#", "Operation", "Column", "Affected", "Rows After"]]
        for step in cleaning_log:
            c_data.append([str(step.get("step_number", "")), str(step.get("op", "")), str(step.get("column") or "ALL"), str(step.get("affected", "")), str(step.get("rows_after", ""))])
        ct = Table(c_data, colWidths=[0.4*inch, 1.9*inch, 1.8*inch, 1.2*inch, 1.2*inch])
        ct.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), accent),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ]))
        story.append(ct)
    else:
        story.append(Paragraph("No cleaning transformations applied prior to report generation.", body))

    # 3. Missing Data Analysis
    story.append(Paragraph("3. Missing Data Analysis", h1))
    mcar = missing_report.get("littles_mcar", {})
    story.append(Paragraph(
        f"Overall missingness: {missing_report['overall_missing_pct']}% ({missing_report['total_missing_cells']} cells); "
        f"Complete cases: {missing_report['complete_cases']} / {missing_report['n_rows']} ({missing_report['complete_case_pct']}%).",
        body,
    ))
    if mcar.get("performed"):
        story.append(Paragraph(f"<b>Little's MCAR Test:</b> chi2 = {mcar['chi_square']}, df = {mcar['df']}, p = {mcar['p_value']}. {_esc(mcar['interpretation'])}", body))
    else:
        story.append(Paragraph(f"<b>Little's MCAR Test:</b> Not executed — {_esc(mcar.get('reason', 'N/A'))}", body))
    miss_img = _render_missing_bar(missing_report)
    if miss_img:
        story.append(RLImage(miss_img, width=5.6*inch, height=2.2*inch))

    # 4. Descriptive Statistics
    story.append(PageBreak())
    story.append(Paragraph("4. Descriptive Statistics (Numeric Variables)", h1))
    if descriptives:
        d_data = [["Variable", "n", "Mean (SD)", "95% CI (Mean)", "Median [IQR]", "Skew / Kurt"]]
        for d in descriptives[:15]:
            if "error" in d:
                continue
            d_data.append([
                d["column"][:18], str(d["n"]),
                f"{d['mean']:.2f} ({d['sd']:.2f})",
                f"[{d['ci_95'][0]:.2f}, {d['ci_95'][1]:.2f}]",
                f"{d['median']:.2f} [{d['iqr']:.2f}]",
                f"{d['skewness']} / {d['excess_kurtosis']}",
            ])
        dt = Table(d_data, colWidths=[1.45*inch, 0.45*inch, 1.3*inch, 1.35*inch, 1.25*inch, 1.0*inch])
        dt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7.8),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ]))
        story.append(dt)
        story.append(Spacer(1, 10))

    # Visualizations
    story.append(Paragraph("5. Exploratory Visualizations", h1))
    if plot_col and plot_col in df_clean.columns:
        hbuf = _render_hist_and_box(df_clean, plot_col)
        if hbuf:
            story.append(RLImage(hbuf, width=6.6*inch, height=2.8*inch))
            story.append(Spacer(1, 6))
    cbuf = _render_corr_heatmap(df_clean)
    if cbuf:
        story.append(RLImage(cbuf, width=5.6*inch, height=3.9*inch))

    # 6. Statistical Test Results
    story.append(PageBreak())
    story.append(Paragraph("6. Inferential Statistical Results", h1))
    for res in [r for r in stat_results if not _is_survival_result(r)]:
        tname = res.get("test_name", "Statistical Procedure")
        story.append(Paragraph(f"<b>{_esc(tname)}</b>", body))
        kv_rows = []
        for k in ["n", "n_pairs", "n_non_zero_pairs", "t_statistic", "f_statistic", "u_statistic", "w_statistic",
                  "chi2_statistic", "h_statistic", "df", "df_between", "df_within", "p_value", "f_p_value", "llr_p_value",
                  "mean_difference", "mean_difference_after_minus_before", "median_diff", "ci_95", "ci_95_diff",
                  "cohens_d", "hedges_g", "cohens_dz", "effect_size_r", "rank_biserial_r", "eta_squared",
                  "omega_squared", "epsilon_squared", "cramers_v", "r", "rho", "tau_b", "r_squared", "adj_r_squared",
                  "mcfadden_pseudo_r2", "auc", "optimal_threshold_youden", "risk_ratio", "risk_ratio_ci_95",
                  "odds_ratio", "odds_ratio_ci_95", "odds_ratio_conditional_mle", "risk_difference", "nnt_or_nnh",
                  "sensitivity", "specificity", "ppv", "npv", "accuracy", "lr_positive", "lr_negative", "youden_j"]:
            if k in res and res[k] is not None:
                kv_rows.append([k.replace("_", " ").title(), _fmt_value(res[k])])
        if kv_rows:
            st = Table([["Metric", "Computed Value"]] + kv_rows, colWidths=[2.5*inch, 4.0*inch])
            st.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), accent),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
            ]))
            story.append(st)
        if res.get("coefficients"):
            crows = [["Term", "Estimate", "SE", "Stat", "p-value", "95% CI"]]
            for c in res["coefficients"]:
                est = c.get("beta") if c.get("beta") is not None else (c.get("odds_ratio") if c.get("odds_ratio") is not None else c.get("hazard_ratio"))
                stat_v = c.get("t_stat", c.get("z_stat"))
                c_lo = c.get("ci_95_low") if c.get("ci_95_low") is not None else (c.get("or_ci_95_low") if c.get("or_ci_95_low") is not None else c.get("hr_ci_95_low"))
                c_hi = c.get("ci_95_high") if c.get("ci_95_high") is not None else (c.get("or_ci_95_high") if c.get("or_ci_95_high") is not None else c.get("hr_ci_95_high"))
                crows.append([str(c["term"])[:20], str(est), str(c["se"]), str(stat_v), str(c["p_value"]), f"[{c_lo}, {c_hi}]"])
            ct2 = Table(crows, colWidths=[1.6*inch, 0.85*inch, 0.85*inch, 0.8*inch, 1.0*inch, 1.4*inch])
            ct2.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
            ]))
            story.append(Spacer(1, 4))
            story.append(ct2)
        if res.get("log_rank"):
            lr = res["log_rank"]
            story.append(Paragraph(f"Log-Rank Test: chi2 = {lr.get('chi2')}, df = {lr.get('df')}, p = {lr.get('p_value')}", body))
        if res.get("shapiro_wilk") and "statistic" in res["shapiro_wilk"]:
            sw = res["shapiro_wilk"]
            story.append(Paragraph(f"Shapiro-Wilk ({_esc(res.get('column', ''))}): W = {sw['statistic']}, p = {sw['p_value']}", body))
        story.append(Spacer(1, 10))

    # 7. Survival analysis: Kaplan-Meier, log-rank and Cox kept distinct
    survival_results = [r for r in stat_results if _is_survival_result(r)]
    if survival_results:
        story.append(PageBreak())
        story.append(Paragraph("7. Survival Analysis (Kaplan-Meier, Log-Rank, Cox PH)", h1))
        story.append(Paragraph(_esc(SURVIVAL_DISTINCTION), body))
        for res in survival_results:
            name = str(res.get("test_name", "Survival Analysis"))
            story.append(Paragraph(f"<b>{_esc(name)}</b>", body))
            if "kaplan" in name.lower():
                km_rows = _km_rows(res)
                if len(km_rows) > 1:
                    km_table = Table(km_rows, colWidths=[1.5 * inch, 0.7 * inch, 0.6 * inch, 0.7 * inch, 0.9 * inch, 1.2 * inch])
                    km_table.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), accent),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                    ]))
                    story.append(km_table)
                medians = res.get("median_survival") or {}
                if medians:
                    story.append(Paragraph(
                        "Median survival (months): " + "; ".join(
                            f"{_esc(k)} = " + (_fmt_num(v, 2) if v is not None else "not reached")
                            for k, v in medians.items()
                        ), body))
                lr = res.get("log_rank") or {}
                if lr.get("performed") is not False and lr.get("p_value") is not None:
                    story.append(Paragraph(
                        f"Log-rank test: chi2 = {_fmt_num(lr.get('chi2'), 3)}, df = {lr.get('df')}, "
                        f"p = {_fmt_num(lr.get('p_value'), 4)}.", body))
                elif lr.get("reason"):
                    story.append(Paragraph(f"Log-rank test: not performed - {_esc(lr['reason'])}", body))
            if "cox" in name.lower():
                cox_rows = _cox_coefficient_rows(res)
                if len(cox_rows) > 1:
                    cox_table = Table(cox_rows, colWidths=[1.6 * inch, 0.8 * inch, 1.5 * inch, 0.9 * inch, 0.7 * inch, 0.8 * inch])
                    cox_table.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), navy),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                    ]))
                    story.append(cox_table)
                story.append(Paragraph(
                    f"Model: n = {res.get('n')}, events = {res.get('events')}, censored = {res.get('censored')}, "
                    f"ties = {_esc(res.get('ties'))}; log-likelihood = {_fmt_num(res.get('log_likelihood'), 3)}; "
                    f"likelihood-ratio chi2 = {_fmt_num(res.get('llr_statistic'), 3)} on {res.get('llr_df')} df "
                    f"(p = {_fmt_num(res.get('llr_p_value'), 4)}); Harrell C = {_fmt_num(res.get('concordance_index'), 3)}.", body))
                ph = res.get("proportional_hazards") or {}
                if ph.get("performed"):
                    ph_rows = [["Covariate", "chi2", "p-value"]]
                    for row in ph.get("per_covariate") or []:
                        ph_rows.append([str(row.get("term")), _fmt_num(row.get("chi2"), 3), _fmt_num(row.get("p_value"), 4)])
                    ph_table = Table(ph_rows, colWidths=[2.2 * inch, 1.0 * inch, 1.0 * inch])
                    ph_table.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), accent),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                    ]))
                    story.append(Paragraph("Proportional hazards diagnostic (scaled Schoenfeld residuals):", body))
                    story.append(ph_table)
                    story.append(Paragraph(
                        f"Global PH test: chi2 = {_fmt_num(ph.get('global_chi2'), 3)}, df = {ph.get('global_df')}, "
                        f"p = {_fmt_num(ph.get('global_p_value'), 4)}. {_esc(ph.get('caveat', ''))}", small))
                else:
                    story.append(Paragraph(
                        "Proportional hazards diagnostic: not performed - " + _esc(ph.get("reason", "not available")), small))
            story.append(Spacer(1, 10))

    # 8. Limitations & Reproducibility
    story.append(Paragraph("8. Methodological Limitations & Reproducibility Statement", h1))
    story.append(Paragraph(
        "All numerical results in this report were computed directly from the cleaned working dataset using validated "
        "Python scientific libraries (SciPy, statsmodels, scikit-learn). Observational associations "
        "do not establish causality. Missing-data assumptions (MAR vs MNAR) cannot be confirmed solely by statistical "
        "testing. Original raw source data remain immutable; exact transformation steps are archived for full script reproduction.",
        body,
    ))
    story.append(Paragraph("Generated by Data Analysis Studio v2.3 — \u201cFrom Raw Data to Reliable Insights.\u201d", small))
    doc.build(story)
    return output_path


def generate_docx_report(
    output_path: str,
    project_name: str,
    template_type: str,
    df_clean: pd.DataFrame,
    profile: Dict[str, Any],
    quality: Dict[str, Any],
    missing_report: Dict[str, Any],
    cleaning_log: List[Dict[str, Any]],
    descriptives: List[Dict[str, Any]],
    stat_results: List[Dict[str, Any]],
    plot_col: Optional[str] = None,
) -> str:
    """Generate a formatted, editable Microsoft Word (.docx) report using python-docx."""
    doc = Document()
    title = doc.add_heading(project_name, level=0)
    sub = doc.add_paragraph(f"Data Analysis Studio v2.3  |  Template: {template_type}  |  Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    sub.runs[0].font.size = Pt(9.5)
    sub.runs[0].font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    doc.add_heading("1. Dataset Overview & Data Quality", level=1)
    doc.add_paragraph(profile["summary_text"])
    doc.add_paragraph(f"Data Quality Score: {quality['score']} / 100 ({quality['grade']}).")

    if quality["issues"]:
        t = doc.add_table(rows=1, cols=4)
        t.style = "Light Grid Accent 1"
        for i, h in enumerate(["Issue Type", "Column", "Affected", "Severity"]):
            t.rows[0].cells[i].text = h
        for iss in quality["issues"][:12]:
            row = t.add_row().cells
            row[0].text = str(iss["issue_type"])
            row[1].text = str(iss["column"])
            row[2].text = str(iss["affected_count"])
            row[3].text = str(iss["severity"])

    doc.add_heading("2. Reproducible Cleaning Pipeline", level=1)
    if cleaning_log:
        for s in cleaning_log:
            doc.add_paragraph(
                f"Step {s.get('step_number')}: {s.get('op')} on {s.get('column') or 'ALL'} "
                f"(affected={s.get('affected')}, rows after={s.get('rows_after')})",
                style="List Bullet",
            )
    else:
        doc.add_paragraph("No cleaning transformations applied.")

    doc.add_heading("3. Missing Data Analysis", level=1)
    doc.add_paragraph(
        f"Overall missingness: {missing_report['overall_missing_pct']}% ({missing_report['total_missing_cells']} cells); "
        f"Complete cases: {missing_report['complete_cases']} / {missing_report['n_rows']}."
    )
    mcar = missing_report.get("littles_mcar", {})
    if mcar.get("performed"):
        doc.add_paragraph(f"Little's MCAR test: chi2={mcar['chi_square']}, df={mcar['df']}, p={mcar['p_value']}. {mcar['interpretation']}")
    else:
        doc.add_paragraph(f"Little's MCAR test: Not executed — {mcar.get('reason', 'N/A')}")
    miss_img = _render_missing_bar(missing_report)
    if miss_img:
        doc.add_picture(miss_img, width=Inches(5.6))

    doc.add_heading("4. Descriptive Statistics", level=1)
    if descriptives:
        dt = doc.add_table(rows=1, cols=5)
        dt.style = "Light Grid Accent 1"
        for i, h in enumerate(["Variable", "n", "Mean (SD)", "95% CI", "Median [IQR]"]):
            dt.rows[0].cells[i].text = h
        for d in descriptives[:15]:
            if "error" in d:
                continue
            r = dt.add_row().cells
            r[0].text = str(d["column"])
            r[1].text = str(d["n"])
            r[2].text = f"{d['mean']:.2f} ({d['sd']:.2f})"
            r[3].text = f"[{d['ci_95'][0]:.2f}, {d['ci_95'][1]:.2f}]"
            r[4].text = f"{d['median']:.2f} [{d['iqr']:.2f}]"

    doc.add_heading("5. Visualizations", level=1)
    if plot_col and plot_col in df_clean.columns:
        hbuf = _render_hist_and_box(df_clean, plot_col)
        if hbuf:
            doc.add_picture(hbuf, width=Inches(6.2))
    cbuf = _render_corr_heatmap(df_clean)
    if cbuf:
        doc.add_picture(cbuf, width=Inches(5.4))

    doc.add_heading("6. Inferential Statistical Results", level=1)
    for res in [r for r in stat_results if not _is_survival_result(r)]:
        doc.add_heading(res.get("test_name", "Analysis"), level=2)
        for k in ["n", "n_pairs", "t_statistic", "f_statistic", "u_statistic", "w_statistic", "chi2_statistic", "h_statistic",
                  "df", "df_between", "df_within", "p_value", "f_p_value", "llr_p_value", "mean_difference",
                  "mean_difference_after_minus_before", "ci_95", "ci_95_diff", "cohens_d", "hedges_g", "cohens_dz",
                  "effect_size_r", "rank_biserial_r", "eta_squared", "omega_squared", "epsilon_squared", "cramers_v",
                  "r", "rho", "tau_b", "r_squared", "adj_r_squared", "mcfadden_pseudo_r2", "auc", "risk_ratio",
                  "odds_ratio", "odds_ratio_conditional_mle", "risk_difference", "nnt_or_nnh",
                  "sensitivity", "specificity", "ppv", "npv", "accuracy", "youden_j"]:
            if k in res and res[k] is not None:
                doc.add_paragraph(f"{k}: {_fmt_value(res[k])}", style="List Bullet")

        if res.get("coefficients"):
            ct = doc.add_table(rows=1, cols=6)
            ct.style = "Light Grid Accent 1"
            for i, h in enumerate(["Term", "Estimate", "SE", "Stat", "p-value", "95% CI"]):
                ct.rows[0].cells[i].text = h
            for c in res["coefficients"]:
                row = ct.add_row().cells
                row[0].text = str(c["term"])
                row[1].text = str(c.get('beta') if c.get('beta') is not None else (c.get('odds_ratio') if c.get('odds_ratio') is not None else c.get('hazard_ratio')))
                row[2].text = str(c["se"])
                row[3].text = str(c.get("t_stat", c.get("z_stat")))
                row[4].text = str(c["p_value"])
                row[5].text = f"[{c.get('ci_95_low') if c.get('ci_95_low') is not None else (c.get('or_ci_95_low') if c.get('or_ci_95_low') is not None else c.get('hr_ci_95_low'))}, {c.get('ci_95_high') if c.get('ci_95_high') is not None else (c.get('or_ci_95_high') if c.get('or_ci_95_high') is not None else c.get('hr_ci_95_high'))}]"
        if res.get("log_rank") and isinstance(res["log_rank"], dict) and res["log_rank"].get("p_value") is not None:
            lr = res["log_rank"]
            doc.add_paragraph(f"Log-Rank Test: chi2={lr.get('chi2')}, df={lr.get('df')}, p={lr.get('p_value')}")

    survival_results = [r for r in stat_results if _is_survival_result(r)]
    if survival_results:
        doc.add_heading("7. Survival Analysis (Kaplan-Meier, Log-Rank, Cox PH)", level=1)
        doc.add_paragraph(SURVIVAL_DISTINCTION)
        for res in survival_results:
            name = str(res.get("test_name", "Survival Analysis"))
            doc.add_heading(name, level=2)
            if "kaplan" in name.lower():
                km_rows = _km_rows(res)
                if len(km_rows) > 1:
                    km_table = doc.add_table(rows=1, cols=len(km_rows[0]))
                    km_table.style = "Light Grid Accent 1"
                    for i, head in enumerate(km_rows[0]):
                        km_table.rows[0].cells[i].text = head
                    for row in km_rows[1:]:
                        cells = km_table.add_row().cells
                        for i, value in enumerate(row):
                            cells[i].text = value
                medians = res.get("median_survival") or {}
                if medians:
                    doc.add_paragraph(
                        "Median survival (months): " + "; ".join(
                            f"{k} = " + (_fmt_num(v, 2) if v is not None else "not reached")
                            for k, v in medians.items()
                        ))
                lr = res.get("log_rank") or {}
                if lr.get("p_value") is not None:
                    doc.add_paragraph(
                        f"Log-rank test: chi2 = {_fmt_num(lr.get('chi2'), 3)}, df = {lr.get('df')}, "
                        f"p = {_fmt_num(lr.get('p_value'), 4)}.")
                elif lr.get("reason"):
                    doc.add_paragraph(f"Log-rank test: not performed - {lr['reason']}")
            if "cox" in name.lower():
                cox_rows = _cox_coefficient_rows(res)
                if len(cox_rows) > 1:
                    cox_table = doc.add_table(rows=1, cols=len(cox_rows[0]))
                    cox_table.style = "Light Grid Accent 1"
                    for i, head in enumerate(cox_rows[0]):
                        cox_table.rows[0].cells[i].text = head
                    for row in cox_rows[1:]:
                        cells = cox_table.add_row().cells
                        for i, value in enumerate(row):
                            cells[i].text = value
                doc.add_paragraph(
                    f"Cox model: n = {res.get('n')}, events = {res.get('events')}, censored = {res.get('censored')}, "
                    f"ties = {res.get('ties')}; log-likelihood = {_fmt_num(res.get('log_likelihood'), 3)}; "
                    f"likelihood-ratio chi2 = {_fmt_num(res.get('llr_statistic'), 3)} on {res.get('llr_df')} df "
                    f"(p = {_fmt_num(res.get('llr_p_value'), 4)}); Harrell C = {_fmt_num(res.get('concordance_index'), 3)}.")
                ph = res.get("proportional_hazards") or {}
                if ph.get("performed"):
                    ph_table = doc.add_table(rows=1, cols=3)
                    ph_table.style = "Light Grid Accent 1"
                    for i, head in enumerate(["Covariate", "chi2", "p-value"]):
                        ph_table.rows[0].cells[i].text = head
                    for row in ph.get("per_covariate") or []:
                        cells = ph_table.add_row().cells
                        cells[0].text = str(row.get("term"))
                        cells[1].text = _fmt_num(row.get("chi2"), 3)
                        cells[2].text = _fmt_num(row.get("p_value"), 4)
                    doc.add_paragraph(
                        f"Global proportional-hazards test: chi2 = {_fmt_num(ph.get('global_chi2'), 3)}, "
                        f"df = {ph.get('global_df')}, p = {_fmt_num(ph.get('global_p_value'), 4)}.")
                    doc.add_paragraph(ph.get("caveat", ""))
                else:
                    doc.add_paragraph("Proportional hazards diagnostic: not performed - " + str(ph.get("reason", "not available")))

    doc.add_heading("8. Limitations & Reproducibility", level=1)
    doc.add_paragraph(
        "All statistics were computed using validated SciPy/statsmodels/scikit-learn routines. "
        "Associations do not imply causation. Raw data snapshots remain immutable."
    )
    doc.save(output_path)
    return output_path
