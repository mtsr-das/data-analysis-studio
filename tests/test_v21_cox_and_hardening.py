import os
import py_compile
import tempfile
import unittest
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

from backend.stats_engine import cox_ph_regression, epi_2x2_measures
from backend.codegen_engine import generate_python_script, generate_r_script
from backend.database import StudioDatabase

SAMPLE_CSV = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "sample_data", "hypertension_cvd_clean_ref.csv")
)


class TestV21CoxPHAndHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(SAMPLE_CSV)

    def test_cox_ph_matches_statsmodels_phreg(self):
        # Use numeric predictors present in hypertension_cvd_clean_ref.csv
        cols = ["followup_months", "cvd_event", "age", "sbp_baseline"]
        sub = self.df[cols].dropna().copy()
        res_engine = cox_ph_regression(self.df, "followup_months", "cvd_event", ["age", "sbp_baseline"], ties="breslow")

        # Direct statsmodels verification
        ph_model = PHReg(sub["followup_months"].values, sub[["age", "sbp_baseline"]].values, status=sub["cvd_event"].astype(int).values, ties="breslow")
        ph_res = ph_model.fit()

        self.assertEqual(res_engine["n"], len(sub))
        self.assertEqual(res_engine["events"], int(sub["cvd_event"].sum()))
        self.assertAlmostEqual(res_engine["log_likelihood"], float(ph_res.llf), places=3)
        self.assertEqual(len(res_engine["coefficients"]), 2)
        for i, name in enumerate(["age", "sbp_baseline"]):
            c = res_engine["coefficients"][i]
            self.assertEqual(c["term"], name)
            self.assertAlmostEqual(c["log_hr"], float(ph_res.params[i]), places=5)
            self.assertAlmostEqual(c["hazard_ratio"], float(np.exp(ph_res.params[i])), places=3)
            self.assertAlmostEqual(c["p_value"], float(ph_res.pvalues[i]), places=6)

    def test_cox_ph_efron_ties_and_categorical(self):
        res = cox_ph_regression(self.df, "followup_months", "cvd_event", ["age", "treatment_group"], ties="efron")
        self.assertEqual(res["ties"], "efron")
        self.assertGreaterEqual(len(res["coefficients"]), 2)
        self.assertIn("VERIFIED_STATSMODELS_", res["validation_status"])

    def test_cox_ph_validation_errors(self):
        with self.assertRaises(ValueError):
            cox_ph_regression(self.df, "followup_months", "cvd_event", [])
        with self.assertRaises(ValueError):
            cox_ph_regression(self.df, "followup_months", "cvd_event", ["age"], ties="invalid")

    def test_cox_ph_codegen_python_and_r(self):
        spec = [{"kind": "cox_ph", "time": "followup_months", "event": "cvd_event", "predictors": ["age", "sbp_baseline"], "ties": "breslow"}]
        py_src = generate_python_script("hypertension_cvd_clean_ref.csv", [], spec)
        r_src = generate_r_script("hypertension_cvd_clean_ref.csv", [], spec)
        self.assertIn("PHReg", py_src)
        self.assertIn("survival::coxph", r_src)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tf:
            tf.write(py_src)
            py_path = tf.name
        try:
            py_compile.compile(py_path, doraise=True)
        finally:
            os.remove(py_path)

    def test_database_selected_sheet_and_delete_return(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = StudioDatabase(os.path.join(tmp, "v21.db"))
            p = db.create_project("Cox Study", "v2.1 test")
            pid = p["id"]
            db.save_raw_dataset(pid, "study.xlsx", "a,b\n1,2\n", selected_sheet="CohortA")
            loaded = db.get_project(pid)
            self.assertEqual(loaded["selected_sheet"], "CohortA")
            self.assertTrue(db.delete_project(pid))
            self.assertFalse(db.delete_project(pid))


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# v2.2 - dedicated Cox proportional hazards verification
# ---------------------------------------------------------------------------
import math

from backend.stats_engine import kaplan_meier


def _breslow_loglik(beta, times, events, X):
    """Independent Breslow partial log-likelihood used as the reference."""
    eta = [sum(b * x for b, x in zip(beta, row)) for row in X]
    ll = 0.0
    for t in sorted({tt for tt, ee in zip(times, events) if ee == 1}):
        at_risk = [i for i, tt in enumerate(times) if tt >= t]
        dead = [i for i, (tt, ee) in enumerate(zip(times, events)) if tt == t and ee == 1]
        ll += sum(eta[i] for i in dead) - len(dead) * math.log(sum(math.exp(eta[i]) for i in at_risk))
    return ll


class TestCoxPHReferenceAndEdgeCases(unittest.TestCase):
    """Reference dataset, inference accuracy, censoring, errors, codegen."""

    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(SAMPLE_CSV)

    def test_reference_dataset_coefficients_are_frozen(self):
        """Frozen PHReg reference values for the sample cohort (independent tool)."""
        res = cox_ph_regression(self.df, "followup_months", "cvd_event", ["age", "sbp_baseline"], ties="breslow")
        self.assertEqual(res["n"], 120)
        self.assertEqual(res["events"], 33)
        self.assertAlmostEqual(res["coefficients"][0]["log_hr"], 0.0369826942, places=7)
        self.assertAlmostEqual(res["coefficients"][1]["log_hr"], 0.0054395695, places=7)
        self.assertAlmostEqual(res["log_likelihood"], -130.2151833363, places=6)
        self.assertAlmostEqual(res["concordance_index"], 0.603192, places=5)

    def test_independent_breslow_likelihood_matches_engine(self):
        res = cox_ph_regression(self.df, "followup_months", "cvd_event", ["age", "sbp_baseline"], ties="breslow")
        sub = self.df[["followup_months", "cvd_event", "age", "sbp_baseline"]].dropna()
        beta = [c["log_hr"] for c in res["coefficients"]]
        reference = _breslow_loglik(beta, sub["followup_months"].tolist(), sub["cvd_event"].astype(int).tolist(),
                                    sub[["age", "sbp_baseline"]].values.tolist())
        self.assertAlmostEqual(res["log_likelihood"], reference, places=6)

    def test_hazard_ratio_and_interval_accuracy(self):
        res = cox_ph_regression(self.df, "followup_months", "cvd_event", ["age"], ties="breslow")
        coef = res["coefficients"][0]
        self.assertAlmostEqual(coef["hazard_ratio"], math.exp(coef["log_hr"]), places=9)
        self.assertLess(coef["hr_ci_95_low"], coef["hazard_ratio"])
        self.assertGreater(coef["hr_ci_95_high"], coef["hazard_ratio"])
        # Wald interval: exp(beta +/- 1.959964 * se)
        self.assertAlmostEqual(coef["hr_ci_95_low"],
                               math.exp(coef["log_hr"] - 1.959964 * coef["se"]), places=4)
        self.assertAlmostEqual(coef["hr_ci_95_high"],
                               math.exp(coef["log_hr"] + 1.959964 * coef["se"]), places=4)
        self.assertGreater(coef["p_value"], 0.0)
        self.assertLessEqual(coef["p_value"], 1.0)

    def test_censored_observations_are_counted_and_used(self):
        res = cox_ph_regression(self.df, "followup_months", "cvd_event", ["age"])
        self.assertEqual(res["events"], int(self.df["cvd_event"].sum()))
        self.assertEqual(res["censored"], len(self.df) - int(self.df["cvd_event"].sum()))
        demo = pd.DataFrame({"t": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                             "e": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
                             "x": [0.0, 1.0, 0.2, 1.2, 0.1, 1.1, 0.3, 1.3, 0.4, 1.4]})
        cens = cox_ph_regression(demo, "t", "e", ["x"])
        self.assertEqual(cens["events"], 5)
        self.assertEqual(cens["censored"], 5)
        reference = _breslow_loglik([c["log_hr"] for c in cens["coefficients"]],
                                    demo["t"].tolist(), demo["e"].tolist(), demo[["x"]].values.tolist())
        self.assertAlmostEqual(cens["log_likelihood"], reference, places=6)

    def test_missing_values_are_excluded_and_reported(self):
        frame = self.df.copy()
        frame.loc[frame.index[:6], "age"] = np.nan
        res = cox_ph_regression(frame, "followup_months", "cvd_event", ["age"])
        self.assertEqual(res["n_excluded_missing"], 6)
        self.assertEqual(res["n"], len(frame) - 6)

    def test_invalid_input_raises_value_error(self):
        with self.assertRaises(ValueError):
            cox_ph_regression(self.df, "followup_months", "cvd_event", [])
        with self.assertRaises(ValueError):
            cox_ph_regression(self.df, "followup_months", "cvd_event", ["age"], ties="weibull")
        with self.assertRaises(ValueError):
            cox_ph_regression(self.df, "missing_time", "cvd_event", ["age"])
        with self.assertRaises(ValueError):
            cox_ph_regression(self.df, "followup_months", "cvd_event", ["missing_covariate"])
        with self.assertRaises(ValueError):
            cox_ph_regression(self.df, "followup_months", "cvd_event", ["followup_months"])

    def test_constant_covariate_raises_value_error(self):
        frame = self.df.copy()
        frame["constant_cov"] = 3.0
        with self.assertRaises(ValueError):
            cox_ph_regression(frame, "followup_months", "cvd_event", ["constant_cov"])

    def test_all_censored_and_non_binary_event_raise(self):
        frame = self.df.copy()
        frame["never"] = 0
        with self.assertRaises(ValueError):
            cox_ph_regression(frame, "followup_months", "never", ["age"])
        frame["bad_event"] = 2
        with self.assertRaises(ValueError):
            cox_ph_regression(frame, "followup_months", "bad_event", ["age"])

    def test_proportional_hazards_diagnostic_is_real(self):
        res = cox_ph_regression(self.df, "followup_months", "cvd_event", ["age", "sbp_baseline"])
        ph = res["proportional_hazards"]
        self.assertTrue(res["proportional_hazards_tested"])
        self.assertTrue(ph["performed"])
        self.assertEqual(len(ph["per_covariate"]), 2)
        self.assertIsNotNone(ph["global_p_value"])
        self.assertIn("Schoenfeld", ph["test"])
        # a diagnostic that reports numbers must have a defensible caveat
        self.assertIn("does not prove", ph["caveat"])

    def test_python_and_r_codegen_cover_cox(self):
        spec = [{"type": "cox_ph", "time": "followup_months", "event": "cvd_event",
                 "predictors": ["age", "sbp_baseline"], "ties": "breslow"}]
        py_src = generate_python_script("hypertension_cvd_clean_ref.csv", [], spec)
        r_src = generate_r_script("hypertension_cvd_clean_ref.csv", [], spec)
        self.assertIn("PHReg", py_src)
        self.assertIn("hazard_ratio", py_src)
        self.assertIn("survival::coxph", r_src)
        self.assertIn("cox.zph", r_src)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as handle:
            handle.write(py_src)
            path = handle.name
        try:
            py_compile.compile(path, doraise=True)
        finally:
            os.remove(path)

    def test_kaplan_meier_and_cox_are_distinct_procedures(self):
        km = kaplan_meier(self.df, "followup_months", "cvd_event", "treatment_group")
        cox = cox_ph_regression(self.df, "followup_months", "cvd_event", ["age"])
        self.assertIn("Kaplan-Meier", km["test_name"])
        self.assertIn("Cox", cox["test_name"])
        self.assertNotEqual(km["test_name"], cox["test_name"])
        self.assertIn("log_rank", km)
        self.assertIn("unadjusted", km["method"].lower())
        self.assertIn("adjusted", cox["method_note"].lower())
