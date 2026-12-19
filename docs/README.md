# Data Analysis Studio v2.2
**"From Raw Data to Reliable Insights."**

Full-stack, research-oriented, offline-capable biostatistics & data analysis platform for medical
students, clinical researchers and analysts. v2.2 is the corrected release produced after the
independent review of v2.1 (see `VERIFICATION_REPORT_v2.2.md`).

## What changed in v2.2
- **One statistical engine** (`backend/stats_engine.py`) implementing 24 procedures on a single
  dataframe-oriented contract: descriptive statistics, frequency/crosstab, normality, Welch/Student
  t, paired t, Mann-Whitney, Wilcoxon, ANOVA + Tukey, Kruskal-Wallis, chi-square, Fisher exact,
  Pearson/Spearman/Kendall, OLS, logistic regression, epidemiological 2x2, diagnostic 2x2, ROC/AUC,
  Kaplan-Meier, log-rank, **Cox proportional hazards**, p-value adjustment and test recommendation.
- **Cox proportional hazards** via `statsmodels PHReg`: adjusted hazard ratios with 95% CI and
  p-values, likelihood-ratio test, Harrell's C, and a Grambsch-Therneau proportional-hazards
  diagnostic that is computed (and reported with its caveat), never merely asserted.
- **Kaplan-Meier** with Greenwood variance, log-log confidence limits and a log-rank test verified
  against `statsmodels.survfunc.survdiff`.
- **One code-generation API** serving both the pipeline form used by the API/UI and the single-snippet
  form; generated Python scripts are executed and compared with the application (worst difference
  3.6e-15 across 22 analyses), generated R scripts use `survival::survfit` / `survival::coxph`.
- **Reports** carry a dedicated survival section (KM curve table, median survival, log-rank, Cox table,
  PH diagnostic) and state the KM / log-rank / Cox distinction explicitly.
- **Frontend** has a first-class Cox workflow with a results table.

## Stack
- **Backend**: FastAPI + SciPy + statsmodels + pandas + openpyxl + ReportLab PDF + python-docx +
  SQLite (WAL) persistence + consent-gated Gemini proxy.
- **Frontend**: React 18 + Vite 5 + Tailwind 3.4 + Lucide + SheetJS + IndexedDB + ErrorBoundary,
  with a dual-mode API/offline workspace.
- **Tests**: `unittest` suite (67 tests) plus five verification harnesses under `verify/`.
- **Sample data**: synthetic Hypertension & CVD study in CSV, TSV and multi-sheet XLSX
  (`Patients_Raw`, `Renal_Biomarkers`), plus a cleaned reference CSV.

## Install
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt      # exact verified versions
```

## Run
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000     # API + Swagger at /docs
cd frontend && npm install && npm run build               # production bundle in frontend/dist
./start.sh --with-frontend                                # or both together
```

## Verify
```bash
python3 -m unittest discover -s tests -v   # 67 tests
python3 verify/run_all.py                  # compiles, tests, runs all five harnesses, builds the frontend
```
`verify/run_all.py` writes the complete transcript to `verify/verification_output.txt`.

## Environment notes (what was actually verified)
Verified on Python 3.10.12 with the pinned versions in `backend/requirements.txt`, Node 22.24.0.
`Rscript` and `docker` are **not** available in the verification environment, so R script execution and
the Docker images are **NOT VERIFIED** — see sections 8 and 9 of the verification report.

## Privacy & security
- Do not upload identifiable patient data (PHI/PII) without institutional ethics/IRB approval and de-identification.
- No API keys exist in frontend source. `GEMINI_API_KEY` is read server-side only.
- External AI calls require `user_consented=true` and transmit aggregated summaries, never raw rows.
- Uploads: 50 MB bound enforced while streaming, extension allowlist, constant-time API-key comparison.
