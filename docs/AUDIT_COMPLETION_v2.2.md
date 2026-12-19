# Data Analysis Studio v2.2 — Audit & Completion Summary

Supersedes `AUDIT_COMPLETION_v2.1.md`, whose claim that "28/28 unit tests pass" was false for the
shipped v2.1 archive (it ran 50 tests: 38 passed, 1 failed, 11 errored).

## Defects closed
| ID | Defect | Correction |
|---|---|---|
| D1–D3 | `stats_engine.py` implemented 7 helpers; 24 functions imported by the API were missing, so `backend.main` could not import | engine rewritten: 24 procedures on one dataframe contract |
| D2 | `mann_whitney_u` rejected `use_continuity` and only accepted value lists | accepts both calling conventions; matches SciPy asymptotic p |
| D4 | `cox_ph_regression` absent | `statsmodels PHReg` implementation with validation, LR test, Harrell C, PH diagnostic |
| D5–D6 | two incompatible codegen signatures; KM/Cox emitters were placeholder prints | one API for both forms; real, executed analysis code |
| D7 | `test_22` asserted `S(20)=0.375`; the true value is `0.0` (0.375 is `S(15)`) | assertion corrected and strengthened; proven by hand computation, `SurvfuncRight` and the product-limit definition |
| D8 | no survival handling in reports; raw floats in tables | survival section in PDF and DOCX; formatted metrics |
| D9–D10 | no Cox workflow in the UI; dead `App.tsx` stub | Cox test type, parameters, results table; stub removed |
| D11–D13 | inaccurate docs, unpinned requirements, health reported 2.0.0 | docs corrected, requirements pinned, version 2.2.0 |

## Verification (executed 2026-12-18)
- `python3 -m unittest discover -s tests -v` → **67 tests, 67 passed, 0 failed, 0 errors**
- `python3 verify/run_all.py` → **125/125 harness checks**, frontend build **PASS**
- Not verified here: R execution, `cox.zph` cross-check, browser click-through, Docker.

Full detail: `VERIFICATION_REPORT_v2.2.md`. Transcript: `verify/verification_output.txt`.
