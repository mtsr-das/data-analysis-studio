import os
import unittest
import pandas as pd
import numpy as np
from backend.missing_data import analyze_missing_data, littles_mcar_test, mice_impute

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_data")


class TestMissingData(unittest.TestCase):
    def test_analyze_and_mcar_on_sample(self):
        df = pd.read_csv(os.path.join(SAMPLE_DIR, "hypertension_cvd_clean_ref.csv"))
        rep = analyze_missing_data(df)
        self.assertEqual(rep["total_missing_cells"], 25)
        self.assertGreater(len(rep["patterns"]), 1)
        mcar = rep["littles_mcar"]
        self.assertTrue(mcar["performed"])
        self.assertGreaterEqual(mcar["p_value"], 0.0)
        self.assertLessEqual(mcar["p_value"], 1.0)

    def test_mcar_no_missing(self):
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        res = littles_mcar_test(df)
        self.assertFalse(res["performed"])

    def test_mice_impute(self):
        df = pd.read_csv(os.path.join(SAMPLE_DIR, "hypertension_cvd_clean_ref.csv"))
        num_miss_cols = ["bmi", "sbp_followup", "cholesterol_mgdl", "crp_mgL"]
        before = int(df[num_miss_cols].isna().sum().sum())
        self.assertGreater(before, 0)
        imp = mice_impute(df, columns=num_miss_cols, random_state=42, max_iter=10)
        after = int(imp[num_miss_cols].isna().sum().sum())
        self.assertEqual(after, 0)
        # Non-imputed categorical column missingness preserved
        self.assertEqual(int(imp["smoking_status"].isna().sum()), int(df["smoking_status"].isna().sum()))


if __name__ == "__main__":
    unittest.main()
