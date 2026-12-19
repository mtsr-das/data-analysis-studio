# Architecture (v2.2)

```
frontend (React/Vite)                     backend (FastAPI)
  App.jsx  ── tabbed workspace             main.py ── 22 REST endpoints
  lib/api.js ───────── HTTP ───────────▶   ├── data_engine.py      import / profile / quality / cleaning
  lib/dataOps.js (offline mirror)          ├── missing_data.py     Little's MCAR (EM) + MICE
  lib/statsEngine.js (offline JS)          ├── stats_engine.py     all statistics incl. KM, log-rank, Cox
  lib/db.js (IndexedDB)                    ├── codegen_engine.py   Python / R script generation
                                           ├── report_engine.py    PDF (ReportLab) / DOCX (python-docx)
                                           ├── database.py         SQLite projects, analyses, reports
                                           └── ai_proxy.py         consent-gated Gemini proxy
```

## Statistical contract
Every procedure in `stats_engine.py` takes `(df, column names...)` and returns a JSON-safe dict with
`test_name`, `n`, `method` and `validation_status`. Missing values are complete-case deleted per
procedure and the excluded count is reported. Invalid input raises `ValueError` naming the offending
argument. The API, the frontend, the code generator and the tests all call these same functions — there
is no second implementation of any test inside the application.

The offline JavaScript engine (`frontend/src/lib/statsEngine.js`) is a *mirror* for the subset that can
run in the browser without SciPy (descriptives, t-tests, rank tests, ANOVA, chi-square, Fisher,
correlation, epi 2x2, diagnostic 2x2, BH adjustment). OLS, logistic, ROC, normality, Kaplan-Meier and
Cox are backend-only and say so in the UI.

## Survival analysis
| Procedure | Question answered | Adjustment |
|---|---|---|
| Kaplan-Meier | What was the observed survival experience? | none (unadjusted, descriptive) |
| Log-rank | Do the curves differ between groups? | none (unadjusted test) |
| Cox PH | What is the covariate-adjusted hazard ratio? | adjusted, with 95% CI |

The Cox model reports the likelihood-ratio test, Harrell's C and a Grambsch-Therneau score test on
scaled Schoenfeld residuals (χ²(1) per covariate plus a global statistic) with an explicit caveat about
its power. A non-significant diagnostic does not prove proportional hazards, and the reports say so.

## Reproducibility
Raw uploads are stored immutably; cleaning is a replayed step list; generated Python scripts re-run the
same pipeline and analyses (`cleaned_dataset.csv` + `analysis_results.json`); reports embed the exact
computed values.
