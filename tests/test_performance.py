import time
import unittest
import numpy as np
import pandas as pd
from backend.data_engine import profile_dataset, assess_data_quality
from backend.stats_engine import two_sample_ttest, correlation_analysis


class TestPerformance(unittest.TestCase):
    def test_10k_rows_under_5_seconds(self):
        rng = np.random.default_rng(42)
        n = 10000
        df = pd.DataFrame({
            "id": np.arange(n),
            "group": rng.choice(["Control", "Intervention"], size=n),
            "age": rng.normal(52, 12, size=n),
            "sbp": rng.normal(138, 18, size=n),
            "bmi": rng.normal(28, 5, size=n),
        })
        t0 = time.perf_counter()
        prof = profile_dataset(df)
        qual = assess_data_quality(df)
        tt = two_sample_ttest(df, "sbp", "group", equal_var=False)
        corr = correlation_analysis(df, "age", "sbp", "pearson")
        elapsed = time.perf_counter() - t0
        self.assertEqual(prof["n_rows"], n)
        self.assertGreaterEqual(qual["score"], 90)
        self.assertIsNotNone(tt["p_value"])
        self.assertIsNotNone(corr["r"])
        self.assertLess(elapsed, 5.0, f"10k-row pipeline too slow: {elapsed:.2f}s")


if __name__ == "__main__":
    unittest.main()
