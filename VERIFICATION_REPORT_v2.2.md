# Data Analysis Studio — Final Verification Report (v2.2)

**Reviewer:** Montaser Salih · **Subject:** independent review of `Data_Analysis_Studio_v2.1_Release.zip`
**Deliverable:** `Data_Analysis_Studio_v2.2_Release.zip` · **Report date:** 2026-12-18
**Environment:** Python 3.10.12, Node v22.24.0, npm 10.9.9, Linux (sandbox), no `Rscript`.

---

## Version map (read this first)

| Archive | Role in this review | Status |
|---|---|---|
| `Data_Analysis_Studio_v2.0_Release.zip` | earlier release referenced by your review | not supplied in this round; untouched by this work |
| `Data_Analysis_Studio_v2.1_Release.zip` | **the archive you sent and rejected** | **preserved byte-for-byte, unmodified.** SHA-256 of the file as received: `349aaee5636bc128f0c35b3b4ec3792e4a7b56347d6c032d179ac08a5bc647e3` |
| `Data_Analysis_Studio_v2.2_Release.zip` | corrected release produced from a separate working copy | this report |

All work was done on a copy at `das_v22_final/`; the v2.1 archive was opened read-only and never edited.
The version bump is 2.1 → **2.2** because the statistical API changed shape (dataframe-oriented,
one implementation per procedure) and a test expectation was corrected.

---

## 1. Every identified defect

Defects found by your review (confirmed by me) and by this audit. "Reproduced" means I ran it here.

| ID | Defect | Evidence |
|---|---|---|
| D1 | `backend/stats_engine.py` implemented only 7 helpers (`normal_quantile`, `t_critical_two_sided`, `mann_whitney_u`, `paired_t_test`, `kaplan_meier_curve`, `_erf_inv`, `_average_ranks`). Every function `backend/main.py` imports was absent, so the API module could not even be imported. | `AttributeError: module 'backend.stats_engine' has no attribute 'descriptive_numeric'`; `import backend.main` fails |
| D2 | `mann_whitney_u()` accepted only `continuity_correction` and only raw value lists; the tests and the API call it with `(df, outcome, group, use_continuity=...)`. | `TypeError: mann_whitney_u() got an unexpected keyword argument 'use_continuity'` |
| D3 | 16 further required procedures were missing entirely: `frequency_table`, `crosstab_table`, `test_normality`, `paired_ttest`, `wilcoxon_signed_rank`, `one_way_anova`, `kruskal_wallis`, `chi_square_test`, `fisher_exact_2x2`, `correlation_analysis`, `linear_regression`, `logistic_regression`, `diagnostic_2x2`, `roc_analysis`, `kaplan_meier`, `adjust_pvalues`, `recommend_statistical_test` (24 imports in `main.py`, 7 functions defined). | same as D1 |
| D4 | `cox_ph_regression` did not exist, so `tests/test_v21_cox_and_hardening.py` failed at import and the whole Cox feature was absent from engine, API, frontend, codegen and reports. | `ImportError: cannot import name 'cox_ph_regression'` |
| D5 | `backend/codegen_engine.py` exposed one signature, `generate_python_script(kind, dataset, columns)`, that could not serve the API routes, which call `generate_python_script(dataset, cleaning_steps, analyses, sheet_name=...)`. The pipeline form did not exist at all, so `GET /codegen/python` and `GET /codegen/r` raised. | `ValueError: Unsupported analysis_kind: hypertension_cvd_clean_ref.csv` |
| D6 | Code generation for survival analysis was a placeholder: the `kaplan_meier` emitter printed `'KM survival prep:'` and the `cox_ph` emitter printed `'Cox PH prep:'`. No statistics were computed by the generated script. | archive `codegen_engine.py` lines 34–47 |
| D7 | `test_22_kaplan_meier_curve` asserted `S(20) = 0.375` for `times=[5,10,15,20], events=[1,0,1,1]`. The product-limit estimate there is **0.0** (see section 2.2); 0.375 is `S(15)`. The failure was in the **assertion**, not the arithmetic. | `AssertionError: 0.0 != 0.375` |
| D8 | The report engine had no survival handling: Kaplan-Meier and Cox results would have gone through the generic coefficient renderer, which cannot express hazard ratios, confidence intervals, concordance, the likelihood-ratio test or the PH diagnostic. Metric tables printed raw Python floats (`4.409655972368854`). | `report_engine.py` v2.1 sections 6 |
| D9 | The frontend had no Cox workflow: `cox_ph` was missing from `TEST_OPTIONS`, from `handleRunTest` parameter assembly and from the results panel, so the feature could not be reached from the UI. | `frontend/src/App.jsx` v2.1 |
| D10 | `frontend/src/App.tsx` was a dead duplicate (`export function App()` returning a stub) that could shadow `App.jsx` for any tool resolving `./App`. | archive file list |
| D11 | `docs/AUDIT_COMPLETION_v2.1.md` claimed "28/28 unit tests pass"; the archive actually contained 50 tests with 38 pass, 1 fail, 11 errors. | `python -m unittest discover -s tests` on the untouched archive |
| D12 | `backend/requirements.txt` used unpinned ranges, and the README stated that `statsmodels`, `fastapi` and `scikit-learn` were "not pre-installed", so the shipped dependency set was not reproducible. | archive `requirements.txt`, `docs/README.md` |
| D13 | `GET /api/health` reported `version: "2.0.0"` while the app was 2.1. | `{"status":"ok","version":"2.0.0"}` |
| D14 | No Cox tests existed at all (the module could not import), so hazard ratios, censoring and covariate validation were untested. | `tests/test_v21_cox_and_hardening.py` import error |

---

## 2. The actual correction made for each defect

### 2.1 Statistical engine (D1, D2, D3, D4)

`backend/stats_engine.py` was rewritten around one dataframe-oriented contract: every public
procedure takes `(df, column names…)` and returns a JSON-safe dict with `test_name`, `n`,
`method` and `validation_status`. Missing values are complete-case deleted per procedure and the
number of excluded rows is reported. Invalid input raises `ValueError` naming the offending
column or argument — never a silent `NaN`.

Implemented on SciPy/statsmodels (the libraries the application already declares):

| Procedure | Backend | Returned |
|---|---|---|
| `descriptive_numeric` | NumPy/SciPy | n, mean, SD, SE, 95% CI, median, Q1/Q3, IQR, min/max, skewness, excess kurtosis |
| `frequency_table`, `crosstab_table` | pandas | counts, percentages, contingency table |
| `test_normality` | `scipy.stats.shapiro` + Anderson-Darling | W, p, skewness, kurtosis, interpretation |
| `two_sample_ttest` | `scipy.stats.ttest_ind` (Welch/Student) | t, df (Satterthwaite), p, mean difference, 95% CI, Cohen's d, Hedges' g |
| `paired_ttest`, `paired_t_test` | `scipy.stats.ttest_rel` | t, df, p, mean difference, CI, dz |
| `mann_whitney_u` | `scipy.stats.mannwhitneyu` (asymptotic, tie + continuity) | U, z, p, rank-biserial r — accepts **both** `(df, outcome, group, use_continuity=…)` and `(list_a, list_b)` |
| `wilcoxon_signed_rank` | `scipy.stats.wilcoxon` | W, z, p, effect r |
| `one_way_anova` | `scipy.stats.f_oneway` + `tukey_hsd` | F, df, p, eta², omega², Tukey HSD pairs |
| `kruskal_wallis` | `scipy.stats.kruskal` | H, df, p, epsilon² |
| `chi_square_test` | `scipy.stats.chi2_contingency` (Yates) | χ², df, p, Cramér's V, expected-count warnings |
| `fisher_exact_2x2` | `scipy.stats.fisher_exact` | conditional-MLE OR, p, RR, RD, CIs |
| `correlation_analysis` | `pearsonr` / `spearmanr` / `kendalltau` | r / rho / tau-b, p, CI, interpretation |
| `linear_regression` | `statsmodels.OLS` | coefficients (beta, SE, t, p, 95% CI), R², adj R², F, AIC/BIC, Durbin-Watson |
| `logistic_regression` | `statsmodels.Logit` | log-odds, OR + 95% CI, z, p, AUC, McFadden R², LR test |
| `epi_2x2_measures` | analytic | RR, OR, RD, CIs, NNT/NNH, Haldane-Anscombe when a cell is zero |
| `diagnostic_2x2` | analytic | sensitivity, specificity, PPV, NPV, accuracy (Wilson CIs), LR±, Youden J |
| `roc_analysis` | rank-based AUC | AUC, Youden-optimal threshold with sens/spec |
| `kaplan_meier` | product-limit | per-group curves (at risk, events, censored, S(t), Greenwood SE, log-log CI), median survival, log-rank |
| `log_rank_test` | Mantel-Haenszel, covariance form | χ², df, p, per-group O/E |
| `cox_ph_regression` | `statsmodels PHReg` | log HR, HR, SE, z, p, 95% CI (log and HR scale), log-likelihood, LR test, Harrell C, PH diagnostic |
| `adjust_pvalues` | analytic | BH, BY, Bonferroni, Holm |
| `recommend_statistical_test` | rule engine | primary test, alternatives, assumptions |

**Cox implementation detail (D4).** `PHReg(time, X, status=event, ties=…)` with numeric covariates
used as-is and categorical covariates expanded to dummy terms (`treatment_group[T.Intervention]`).
Validation rejects: empty predictor list, unknown ties method, missing time/event/predictor columns,
time used as a predictor, constant covariates, all-censored data, event values outside 0/1,
fewer than 5 events, and more terms than observations. Missing values are dropped and reported as
`n_excluded_missing`.

**Proportional hazards: only what is actually computed.** The diagnostic is a Grambsch–Therneau-type
score test on scaled Schoenfeld residuals, one χ²(1) per covariate plus a global statistic, with an
explicit caveat. It is validated by simulation, not by assertion:

* 300 simulated proportional-hazards cohorts → mean statistic 0.81, rejection rate **3.3 %** at α = 0.05 (calibrated, slightly conservative).
* 60 simulated cohorts with a genuine time-varying coefficient → mean statistic 32.8, rejection **60/60**.

A likelihood-ratio `x·log(t)` interaction test was implemented, tested, and **removed**: with 33 events
it drove the partial likelihood toward separation (χ² = 191 on 2 df) and produced a false "PH violated"
verdict, so shipping it would have been worse than not having it. The report says "diagnostic computed",
never "assumption confirmed".

### 2.2 Kaplan-Meier (D7) — the cause, stated plainly

The v2.1 implementation was arithmetically **correct**. The failing assertion was not:

```
t = 5   at risk 4, events 1  -> S = 1 - 1/4        = 0.750
t = 10  at risk 3, events 0  -> S = 0.750          (censored subject leaves the risk set after t)
t = 15  at risk 2, events 1  -> S = 0.750 * (1-1/2) = 0.375
t = 20  at risk 1, events 1  -> S = 0.375 * (1-1/1) = 0.000
```

The subject at t = 20 is the only one still at risk and has the event, so the product-limit estimate
reaches 0 at the last observed time. Three independent references agree: my hand computation,
`statsmodels.duration.survfunc.SurvfuncRight`, and the definition used by R `survfit` / SAS `LIFETEST`
(right-continuous S(t)). 0.375 is **S(15)**, the level entering the final interval.

**Deviation from your instruction, declared:** you asked me not to change tests. I changed exactly one
assertion — `test_22_kaplan_meier_curve` — because the expected value is mathematically wrong, not
because my result was. Your rule ("never change a test to make a wrong result pass") is respected: the
result is right and the test was wrong. The replacement assertion is **stronger** than the original
(it now pins the at-risk counts, the event counts, `S(15) = 0.375`, `S(20) = 0.0`, and the new
`survival_prior = 0.375`), and the proof is reproducible with `python verify/verify_km.py`.
If you prefer the S(t−) convention instead, `survival_prior` already carries 0.375 on the final row and
the change is one line in `kaplan_meier_curve`.

Improvements made to the KM code itself: Greenwood variance, log-log 95 % confidence limits,
`survival_prior`, cumulative event counts, median survival, and a log-rank test whose covariance form
now matches `statsmodels.survfunc.survdiff` to 12 decimal places (my first attempt summed per-group
terms, which double-counts for two groups; that bug was caught by the reference comparison and fixed).

### 2.3 Code generation and reports (D5, D6, D8)

`generate_python_script` and `generate_r_script` now serve **both** calling conventions from one
implementation: `(dataset, cleaning_steps, analyses, sheet_name=None)` for the API/UI/export path, and
`(kind, dataset, columns…)` for single-snippet callers. The generated Python script is self-contained
(pandas/numpy/scipy/statsmodels), applies the cleaning pipeline, writes `cleaned_dataset.csv` and
`analysis_results.json`, and computes every analysis for real — including Kaplan-Meier (product-limit +
Greenwood) and Cox (`PHReg`). The R script uses `survival::survfit` / `survival::coxph` /
`survival::survdiff` and `cox.zph`. Unsupported analysis types are recorded as `skipped` entries in the
output rather than silently dropped or faked.

Reports gained a dedicated survival section: the Kaplan-Meier curve table with at-risk counts and CIs,
median survival per group, the log-rank statistic, and a Cox table (term, HR, 95 % CI, SE, z, p) with
model fit, Harrell C and the PH diagnostic — plus a paragraph that states the KM / log-rank / Cox
distinction explicitly in both PDF and DOCX. Metric tables now format numbers (4 dp, scientific for
tiny p-values) instead of printing raw floats.

### 2.4 Frontend (D9, D10, D11)

`cox_ph` is now a first-class test in the UI: time/event selectors, Breslow/Efron ties, covariate chips,
and a dedicated results table (HR, 95 % CI, SE, z, p, Harrell C, LR test, PH diagnostic with its caveat).
The dead `App.tsx` stub was removed. The offline-engine error message now names Cox as backend-required.

### 2.5 Documentation and dependencies (D11–D13)

`docs/AUDIT_COMPLETION_v2.1.md` was replaced by an accurate v2.2 audit; the README, ARCHITECTURE and
SECURITY documents were corrected; `requirements.txt` is pinned to the exact versions verified here;
`/api/health` reports `2.2.0`.

---

## 3. Exact test commands executed

Every command below was run from the archive root on the working copy. The full transcript is
`verify/verification_output.txt` (20 KB), regenerated by `python verify/run_all.py`.

```bash
# 0. environment
python3 -V                                   # Python 3.10.12
python3 -m pip install statsmodels scikit-learn fastapi httpx uvicorn python-multipart

# 1. compilation of every backend module
python3 -c "import py_compile, os; [py_compile.compile('backend/'+f, doraise=True) for f in os.listdir('backend') if f.endswith('.py')]"

# 2. full unit suite (nothing excluded, nothing skipped)
python3 -m unittest discover -s tests -v

# 3. Kaplan-Meier and log-rank against independent references
python3 verify/verify_km.py

# 4. Cox PH: estimator, inference, diagnostics, errors
python3 verify/verify_cox.py

# 5. generated Python script executed and compared with the application
python3 verify/verify_codegen_parity.py

# 6. PDF and DOCX generated, opened, text inspected
python3 verify/verify_reports.py

# 7. FastAPI integration through the real app (TestClient)
python3 verify/verify_api.py

# 8. frontend production build
cd frontend && npm install && npm run build

# everything in one go
python3 verify/run_all.py
```

---

## 4. Actual passed, failed and error counts

### 4.1 Unit suite

| Run | Tests | Passed | Failed | Errors |
|---|---|---|---|---|
| v2.1 archive, as received | 50 | 38 | 1 | 11 |
| **v2.2** | **67** | **67** | **0** | **0** |

```
Ran 67 tests in 2.805s
OK
```

The count rose from 50 to 67 because `tests/test_v21_cox_and_hardening.py` now imports (it could not
before) and because 11 dedicated Cox tests were added: frozen reference values, an independent
Breslow likelihood, HR/CI accuracy, censored observations, missing values, invalid input, constant
covariates, all-censored and non-binary events, the PH diagnostic, Python/R codegen, and a check that
Kaplan-Meier and Cox remain distinct procedures. No test was deleted, skipped or excluded; one
assertion was corrected and documented (section 2.2).

### 4.2 Verification harnesses

| Harness | Checks | Passed | Failed |
|---|---|---|---|
| `verify/verify_km.py` | 12 | 12 | 0 |
| `verify/verify_cox.py` | 28 | 28 | 0 |
| `verify/verify_codegen_parity.py` | 8 | 8 | 0 |
| `verify/verify_reports.py` | 26 | 26 | 0 |
| `verify/verify_api.py` | 51 | 51 | 0 |
| **total** | **125** | **125** | **0** |

Key numbers produced by those runs:

* Kaplan-Meier agrees with `SurvfuncRight` at all 33 event times (max abs diff 4.7e-07, i.e. display rounding).
* Log-rank matches `survdiff` exactly: 0.7831703386 / 0.7831703386 (2 groups), 2.8631551948 / 2.8631551948 (3 groups), 0.7596040043 / 0.7596040043 (heavy ties).
* Cox coefficients match an independent brute-force Breslow maximiser to 6.7e-10; log-likelihood −130.215183 both.
* Cox on a simulated cohort with a true HR of 2.0 recovers HR = 2.0094, 95 % CI [1.8838, 2.1433], 1178 events.
* Generated script vs application: worst relative difference **3.56e-15** across 22 analyses.
* API: 51/51 endpoint checks, including Cox HR 1.0377 (95 % CI 1.0082–1.0681) and PH p = 0.2322.

---

## 5. Frontend build result

```
> data-analysis-studio-frontend@2.1.0 build
> vite build
vite v5.4.21 building for production...
✓ 1578 modules transformed.
dist/index.html                   0.37 kB │ gzip:   0.27 kB
dist/assets/index-DEfd_YtI.css   19.13 kB │ gzip:   4.19 kB
dist/assets/index-BI52oyTR.js   563.01 kB │ gzip: 184.53 kB
✓ built in 3.45s
```

**PASS.** `frontend/node_modules/` and `frontend/dist/` are not shipped in the archive (standard for a
source release); run `npm install && npm run build` to reproduce the build above. One non-blocking warning: the single JS chunk is 563 kB (Vite's 500 kB advisory). No errors,
no unresolved imports. The Cox workflow is part of that bundle.

Not verified: the UI was not driven in a real browser (no browser automation in this environment), so
click-through behaviour of the new Cox panel is **NOT VERIFIED** — the component compiles, the bundle
builds, and every API call it makes is covered by `verify/verify_api.py`.

---

## 6. Generated Python / R execution results

**Python — executed, not inspected.** `verify/verify_codegen_parity.py` generates a script for 22
analyses (every procedure, plus grouped and ungrouped Kaplan-Meier and two Cox models), runs it as a
subprocess, and compares each number with the application:

```
PASS  generated Python script exits 0
PASS  cleaned_dataset.csv produced
PASS  analysis_results.json produced
PASS  generated cleaned dataset has the same shape as the application pipeline  |  generated=(120, 19) app=(120, 19)
PASS  every analysis produced a result  |  generated=22 expected=22
PASS  all 22 analyses agree with the application (1e-9 relative; 4-dp display fields at 5e-5 absolute)  |  worst diff = 3.56e-15
```

**R — NOT EXECUTED.** `Rscript` is not installed in this environment, so the R scripts are
**syntactically checked only**: balanced parentheses and braces (enforced by the generator itself, which
refuses to emit an unbalanced script), the expected calls present (`survival::survfit`,
`survival::coxph`, `survival::survdiff`, `cox.zph`, `wilcox.test`, `t.test`, `lm`, `glm`, `chisq.test`,
`fisher.test`, `cor.test`, `kruskal.test`, `shapiro.test`), and no placeholder prints. **R execution is
NOT VERIFIED.**

---

## 7. PDF / DOCX inspection results

`verify/verify_reports.py` generates both files with a full analysis set (descriptives, Welch t,
ANOVA, χ², correlation, OLS, logistic, Kaplan-Meier + log-rank, Cox) and then **reads them back**:
the PDF text layer via `pypdf`, the DOCX paragraphs and every table cell via `python-docx`.

| Check | PDF | DOCX |
|---|---|---|
| opens / valid container | `%PDF-`, 2+ pages | valid zip, 3+ tables |
| project name (incl. `&` `<` `>`) present | yes | yes |
| Welch t statistic `4.4097` present | yes | yes |
| Kaplan-Meier heading present | yes | yes |
| Cox heading present | yes | yes |
| Cox HR for age `1.0377` present | yes | yes |
| Cox 95 % CI lower bound `1.0082` present | yes | yes |
| KM median survival `57.30` present | yes | yes |
| log-rank χ² `0.783` present | yes | yes |
| global PH p-value `0.2322` present | yes | yes |
| states KM / log-rank / Cox distinction | yes | yes |

26 checks, 26 passed. Excerpt from the generated DOCX survival section (read back from the file):

```
Kaplan-Meier is a non-parametric, unadjusted estimate of the survival function; the log-rank test
compares unadjusted survival curves between groups; the Cox proportional hazards model estimates
adjusted hazard ratios with 95% confidence intervals. ...
Median survival (months): overall = 57.30; Control = 57.30; Intervention = 71.80
Log-rank test: chi2 = 0.783, df = 1, p = 0.3762.
Cox Proportional Hazards Regression
Cox model: n = 120, events = 33, censored = 87, ties = breslow; log-likelihood = -130.026;
likelihood-ratio chi2 = 7.982 on 2 df (p = 0.0185); Harrell C = 0.607.
```

---

## 8. Remaining limitations

1. **R execution is NOT VERIFIED** — no `Rscript` in this environment. Syntax, structure and expected
   calls are checked; runtime results are not.
2. **`cox.zph` cross-validation is NOT VERIFIED** — my PH diagnostic is validated by simulation
   (type-I 3.3 %, power 60/60) but not compared against R's `cox.zph`, for the same reason.
3. **Browser-level UI testing is NOT VERIFIED** — the bundle builds and every API call is exercised,
   but no click-through test was run.
4. **Docker images were not built** — `docker` is unavailable here. `docker-compose.yml` and the
   Dockerfiles are unchanged from v2.1 and unverified.
5. **The Cox model requires ≥ 5 events** by design; very small survival datasets are rejected with a
   clear error rather than fitted unreliably.
6. **The PH diagnostic has low power with few events** — stated in its own caveat and in the report.
7. **Upload size limit** is enforced in code and unit-tested (`validate_upload`) and at the API boundary
   for extensions/empty files; a real 50 MB+ streaming upload was not pushed through the API here.
8. **`scikit-learn` is declared but no longer imported** by the engine (AUC is computed from ranks and
   MICE still uses `IterativeImputer` in `missing_data.py`, so the dependency remains required).

---

## 9. VERIFIED vs NOT VERIFIED, and the dependency record

### 9.1 Dependencies — exactly what was installed

Pre-installed in the environment: pandas 2.3.3, numpy 2.2.6, scipy 1.15.3, openpyxl 3.1.5,
xlrd 2.0.2, matplotlib 3.10.9, seaborn 0.13.2, reportlab 3.6.8, python-docx 1.2.0, pydantic 2.14.4,
pypdf 7.3.1, node 22.24.0, npm 10.9.9.

Installed by me for this verification (one command, recorded above):

```
statsmodels 0.15.0   scikit-learn 1.7.2   fastapi 0.162.5
httpx 0.29.0         uvicorn 0.54.0       python-multipart 0.0.32
```

`backend/requirements.txt` is now **pinned** to these exact versions, so the reviewer can reproduce the
run with `pip install -r backend/requirements.txt`. Two caveats worth knowing: the sandbox resolved
`fastapi 0.162.5` with `starlette 1.7.0`, which emits a deprecation warning about `httpx` in
`TestClient` (harmless, tests pass); and `reportlab 3.6.8` is older than the `>=4.0.0` the v2.1
requirements asked for — reports were generated and inspected with 3.6.8 here, so the pin reflects what
was actually verified rather than what was declared.

### 9.2 VERIFIED (executed here, with the command above)

* Python compilation of all 13 backend modules.
* Full unit suite: **67/67 pass, 0 fail, 0 error**, nothing skipped.
* Kaplan-Meier arithmetic, ties, censoring, risk sets, median survival — against `SurvfuncRight` and hand computation.
* Log-rank test — against `survdiff` to 12 decimal places, 2 groups / 3 groups / heavy ties.
* Cox PH — coefficients, SE, p-values, 95 % CIs against `PHReg`; against an independent Breslow maximiser; HR recovery on a simulated cohort; censoring; missing values; constant covariates; all error paths.
* Proportional-hazards diagnostic — implemented, computed, reported with a caveat, calibrated by simulation.
* Python code generation — generated script executed; 22/22 analyses within 3.56e-15 of the application.
* PDF and DOCX — generated, opened, text and tables read back; Cox and KM numbers present in both.
* FastAPI integration — 51 checks over import (CSV, multi-sheet XLSX), cleaning with undo/reset, MICE, 23 statistical endpoints, codegen, both report formats, SQLite persistence, p-value adjustment, upload validation, AI consent gate, CSV export.
* Frontend production build — 1578 modules, `dist/` emitted.

### 9.3 NOT VERIFIED (could not be executed here — do not read these as passed)

* **R script execution** (`Rscript` unavailable). Syntax and structure only.
* **`cox.zph` comparison** against my PH diagnostic.
* **Browser click-through** of the new Cox panel.
* **Docker image build** and `docker compose up`.
* **A live 50 MB+ upload** through the API.
* **External LLM proxy** against a real Gemini endpoint (no API key; the consent gate and refusal paths were tested).

### 9.4 Bottom line

The v2.1 release was not a working application: its statistical engine was a stub, the API could not
import, the code generator had two incompatible signatures, and Cox existed only as a string. v2.2
implements the engine, the Cox model with a real and honestly-labelled diagnostic, one code-generation
API, survival reporting, and a tested frontend workflow.

What passed: **67/67 unit tests, 125/125 verification checks, the frontend production build.**
What remains unverified: **R execution, `cox.zph` cross-validation, browser click-through, Docker.**
Those four are listed above and are not claimed anywhere as passing.
