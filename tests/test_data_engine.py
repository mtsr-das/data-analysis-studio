import os
import unittest
import pandas as pd
import numpy as np
from backend.data_engine import (
    import_dataset, list_excel_sheets, profile_dataset,
    assess_data_quality, detect_outliers, run_pipeline,
)

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_data")


class TestDataEngine(unittest.TestCase):
    def setUp(self):
        self.csv_path = os.path.join(SAMPLE_DIR, "hypertension_cvd_study.csv")
        self.tsv_path = os.path.join(SAMPLE_DIR, "hypertension_cvd_study.tsv")
        self.xlsx_path = os.path.join(SAMPLE_DIR, "hypertension_cvd_study.xlsx")
        self.ref_path = os.path.join(SAMPLE_DIR, "hypertension_cvd_clean_ref.csv")

    def test_import_csv_tsv_xlsx(self):
        with open(self.csv_path, "rb") as f:
            df_csv, meta_csv = import_dataset(f.read(), "hypertension_cvd_study.csv")
        self.assertEqual(df_csv.shape, (124, 18))
        self.assertEqual(meta_csv["duplicate_rows"], 4)

        with open(self.tsv_path, "rb") as f:
            df_tsv, _ = import_dataset(f.read(), "hypertension_cvd_study.tsv")
        self.assertEqual(df_tsv.shape, (124, 18))

        with open(self.xlsx_path, "rb") as f:
            content = f.read()
        sheets = list_excel_sheets(content, ".xlsx")
        self.assertEqual(sheets, ["Patients_Raw", "Renal_Biomarkers"])
        df_s1, meta_s1 = import_dataset(content, "study.xlsx", sheet_name="Patients_Raw")
        df_s2, _ = import_dataset(content, "study.xlsx", sheet_name="Renal_Biomarkers")
        self.assertEqual(df_s1.shape, (124, 18))
        self.assertEqual(df_s2.shape, (40, 4))
        self.assertEqual(meta_s1["selected_sheet"], "Patients_Raw")

    def test_quality_raw_vs_clean_ref(self):
        df_raw = pd.read_csv(self.csv_path)
        df_ref = pd.read_csv(self.ref_path)
        q_raw = assess_data_quality(df_raw)
        q_ref = assess_data_quality(df_ref)
        self.assertLess(q_raw["score"], 75)
        self.assertGreaterEqual(q_ref["score"], 95)
        types = {i["issue_type"] for i in q_raw["issues"]}
        self.assertIn("Duplicate Observations", types)
        self.assertIn("Impossible Numerical Value", types)
        self.assertIn("Invalid Date Format", types)
        self.assertIn("Constant Variable", types)
        self.assertIn("Impossible Cross-Column Value (DBP >= SBP)", types)

    def test_profile_and_overrides(self):
        df_raw = pd.read_csv(self.csv_path)
        prof = profile_dataset(df_raw, {"cvd_event": "categorical"})
        cvd = next(c for c in prof["columns"] if c["name"] == "cvd_event")
        self.assertEqual(cvd["variable_type"], "categorical")
        self.assertTrue(cvd["overridden"])

    def test_outliers_methods(self):
        df = pd.DataFrame({"x": [10, 11, 12, 11, 10, 12, 13, 11, 10, 11, 12, 10, 11, 12, 100]})
        for m in ("iqr", "zscore", "modified_z"):
            res = detect_outliers(df, "x", method=m)
            self.assertGreaterEqual(res["outlier_count"], 1)

    def test_pipeline_immutability_and_ops(self):
        df_raw = pd.read_csv(self.csv_path)
        raw_snapshot = df_raw.copy(deep=True)
        steps = [
            {"op": "drop_duplicates", "params": {"keep": "first"}},
            {"op": "trim_whitespace", "column": "sex"},
            {"op": "standardize_case", "column": "sex", "params": {"case": "title"}},
            {"op": "trim_whitespace", "column": "smoking_status"},
            {"op": "standardize_case", "column": "smoking_status", "params": {"case": "title"}},
            {"op": "drop_column", "column": "site_constant"},
            {"op": "replace_value", "column": "age", "params": {"old_value": -5.0, "new_value": 50.0}},
            {"op": "recode", "column": "cvd_event", "params": {"mapping": {0: "No", 1: "Yes"}, "new_column": "cvd_label"}},
            {"op": "transform", "column": "crp_mgL", "params": {"method": "log1p", "new_column": "crp_log1p"}},
        ]
        cleaned, log = run_pipeline(df_raw, steps)
        pd.testing.assert_frame_equal(df_raw, raw_snapshot)  # Raw untouched
        self.assertEqual(len(log), len(steps))
        self.assertEqual(cleaned.shape[0], 120)
        self.assertNotIn("site_constant", cleaned.columns)
        self.assertEqual(set(cleaned["sex"].dropna().unique()), {"Male", "Female"})
        self.assertIn("cvd_label", cleaned.columns)
        self.assertIn("crp_log1p", cleaned.columns)


if __name__ == "__main__":
    unittest.main()
