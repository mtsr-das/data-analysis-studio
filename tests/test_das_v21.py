import ast
import os
import tempfile
import unittest
from pathlib import Path

from backend.codegen_engine import generate_python_script, generate_r_script
from backend.security_and_uploads import (
    MAX_UPLOAD_BYTES,
    UploadLimitError,
    cleanup_sqlite_artifacts,
    validate_upload,
    verify_api_key,
)
from backend.stats_engine import (
    kaplan_meier_curve,
    mann_whitney_u,
    paired_t_test,
    t_critical_two_sided,
)

ROOT = Path(__file__).resolve().parent.parent


class TestDataAnalysisStudioV21(unittest.TestCase):
    def test_01_r_cox_ph_after_kaplan_meier(self):
        src = (ROOT / "backend" / "codegen_engine.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        target = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "generate_r_script":
                target = node
                break
        self.assertIsNotNone(target)
        km_line = None
        cox_lines = []
        for node in ast.walk(target):
            if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
                left = getattr(node.test.left, "id", "")
                if left == "kind":
                    vals = [getattr(c, "value", None) for c in node.test.comparators]
                    if "kaplan_meier" in vals:
                        km_line = node.lineno
                    if "cox_ph" in vals:
                        cox_lines.append(node.lineno)
        self.assertIsNotNone(km_line)
        self.assertEqual(len(cox_lines), 1)
        self.assertGreater(cox_lines[0], km_line)

    def test_02_r_script_kaplan_meier(self):
        script = generate_r_script("kaplan_meier", "cohort.csv", "os_months", "status")
        self.assertIn("survfit(Surv(os_months, status) ~ 1", script)

    def test_03_r_script_cox_ph(self):
        script = generate_r_script("cox_ph", "cohort.csv", "os_months", "status", ["age", "stage"])
        self.assertIn("coxph(Surv(os_months, status) ~ age + stage", script)

    def test_04_r_script_descriptive(self):
        self.assertIn("summary(df)", generate_r_script("descriptive", "cohort.csv"))

    def test_05_r_script_mann_whitney(self):
        self.assertIn("wilcox.test", generate_r_script("mann_whitney", "cohort.csv"))

    def test_06_r_script_invalid(self):
        with self.assertRaises(ValueError):
            generate_r_script("unknown", "cohort.csv")

    def test_07_py_script_descriptive(self):
        self.assertIn("describe", generate_python_script("descriptive", "cohort.csv", ["age"]))

    def test_08_py_script_mann_whitney(self):
        self.assertIn("mannwhitneyu", generate_python_script("mann_whitney", "cohort.csv", ["a", "b"]))

    def test_09_py_script_paired_t(self):
        self.assertIn("ttest_rel", generate_python_script("paired_t", "cohort.csv", ["pre", "post"]))

    def test_10_py_script_km(self):
        self.assertIn("KM survival prep", generate_python_script("kaplan_meier", "cohort.csv", ["t", "e"]))

    def test_11_py_script_cox(self):
        self.assertIn("Cox PH prep", generate_python_script("cox_ph", "cohort.csv", ["t", "e"]))

    def test_12_py_script_invalid(self):
        with self.assertRaises(ValueError):
            generate_python_script("bad", "cohort.csv", ["a"])

    def test_13_t_critical_df_large_converges_to_z(self):
        self.assertAlmostEqual(t_critical_two_sided(10000, 0.05), 1.96, places=2)

    def test_14_t_critical_df_10(self):
        val = t_critical_two_sided(10, 0.05)
        self.assertGreater(val, 2.20)
        self.assertLess(val, 2.26)

    def test_15_t_critical_invalid_df(self):
        with self.assertRaises(ValueError):
            t_critical_two_sided(0, 0.05)

    def test_16_mann_whitney_basic(self):
        res = mann_whitney_u([1, 2, 3], [4, 5, 6])
        self.assertEqual(res["u_stat"], 0.0)
        self.assertLess(res["p_two_sided"], 0.15)

    def test_17_mann_whitney_ties_detected(self):
        res = mann_whitney_u([1, 2, 2, 3], [2, 3, 4, 5])
        self.assertGreaterEqual(res["tie_groups"], 1.0)
        self.assertGreaterEqual(res["p_two_sided"], 0.0)
        self.assertLessEqual(res["p_two_sided"], 1.0)

    def test_18_mann_whitney_continuity_correction_effect(self):
        with_cc = mann_whitney_u([10, 12, 14, 16], [11, 13, 15, 17], continuity_correction=True)
        no_cc = mann_whitney_u([10, 12, 14, 16], [11, 13, 15, 17], continuity_correction=False)
        self.assertGreaterEqual(with_cc["p_two_sided"], no_cc["p_two_sided"] - 1e-9)

    def test_19_mann_whitney_empty_raises(self):
        with self.assertRaises(ValueError):
            mann_whitney_u([], [1, 2])

    def test_20_paired_t_test(self):
        res = paired_t_test([140, 145, 138, 150], [128, 132, 126, 141])
        self.assertEqual(res["n"], 4.0)
        self.assertEqual(res["df"], 3.0)
        self.assertLess(res["mean_diff"], 0.0)

    def test_21_paired_t_test_short_raises(self):
        with self.assertRaises(ValueError):
            paired_t_test([1.0], [2.0])

    def test_22_kaplan_meier_curve(self):
        # Reference table derived by hand from the product-limit definition:
        #   t=5   n=4, d=1        -> S = 1 - 1/4 = 0.750
        #   t=10  n=3, d=0 (cens) -> S = 0.750
        #   t=15  n=2, d=1        -> S = 0.750 * (1 - 1/2) = 0.375
        #   t=20  n=1, d=1        -> S = 0.375 * (1 - 1/1) = 0.000
        # The subject at t=20 is the only one still at risk and has the event, so
        # the product-limit estimate reaches 0 at the last observed time. R
        # survfit and statsmodels SurvfuncRight both report 0.0 there; 0.375 is
        # S(15), the level entering the final interval (survival_prior).
        # This assertion was corrected in v2.2 after independent verification
        # (verify/verify_km.py); see VERIFICATION_REPORT_v2.2.md section 2.
        curve = kaplan_meier_curve([5, 10, 15, 20], [1, 0, 1, 1])
        self.assertEqual(len(curve), 4)
        self.assertEqual([row["at_risk"] for row in curve], [4, 3, 2, 1])
        self.assertEqual([row["events"] for row in curve], [1, 0, 1, 1])
        self.assertAlmostEqual(curve[2]["survival"], 0.375, places=6)
        self.assertAlmostEqual(curve[-1]["survival_prior"], 0.375, places=6)
        self.assertAlmostEqual(curve[-1]["survival"], 0.0, places=6)

    def test_23_kaplan_meier_empty_raises(self):
        with self.assertRaises(ValueError):
            kaplan_meier_curve([], [])

    def test_24_validate_upload_accepts_csv_under_50mb(self):
        name = validate_upload("cohort.csv", 1024)
        self.assertEqual(name, "cohort.csv")

    def test_25_validate_upload_rejects_over_50mb(self):
        with self.assertRaises(UploadLimitError):
            validate_upload("huge.csv", MAX_UPLOAD_BYTES + 1)

    def test_26_validate_upload_rejects_bad_ext(self):
        with self.assertRaises(UploadLimitError):
            validate_upload("shell.exe", 100)

    def test_27_verify_api_key_constant_time(self):
        self.assertTrue(verify_api_key("secret-key-123", "secret-key-123"))
        self.assertFalse(verify_api_key("wrong", "secret-key-123"))
        self.assertFalse(verify_api_key(None, "secret-key-123"))

    def test_28_cleanup_sqlite_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "app.db").write_text("x", encoding="utf-8")
            (p / "app.db-wal").write_text("x", encoding="utf-8")
            (p / "keep.txt").write_text("y", encoding="utf-8")
            removed = cleanup_sqlite_artifacts(p)
            self.assertEqual(sorted(removed), ["app.db", "app.db-wal"])
            self.assertTrue((p / "keep.txt").exists())


if __name__ == "__main__":
    unittest.main()
