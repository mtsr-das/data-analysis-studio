"""Cross-column check and saved recipe."""
import os
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

from backend.data_engine import apply_cleaning_step, preview_cross_check, run_pipeline
from backend.codegen_engine import generate_python_script, generate_r_script

SPEC = {
    "output": "Total",
    "quantity": "Qty",
    "price": "Price",
    "discount": "Discount",
    "tolerance": 0.01,
    "action": "flag",
}


def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "Qty": [2, 3, 1, 4, 5],
        "Price": [10.0, 5.0, 100.0, 2.5, 0.0],
        "Discount": [0.0, 10.0, 0.0, None, 0.0],
        "Total": [20.0, 13.5, 250.0, 10.0, 7.5],
    })


class TestCrossColumnCheck(unittest.TestCase):
    def test_preview_counts_the_disagreements(self):
        preview = preview_cross_check(frame(), SPEC)
        self.assertEqual(preview["checked_rows"], 5)
        self.assertEqual(preview["mismatch_rows"], 2)  # row 3 stored 250 vs 100, row 5 stored 7.5 vs 0
        self.assertEqual(preview["examples"][0]["row"], 3)

    def test_flag_writes_a_flag_column_and_keeps_values(self):
        df = frame()
        out, affected = apply_cleaning_step(df, {"op": "cross_check", "params": SPEC})
        self.assertEqual(affected, 2)
        self.assertEqual(out["Total"].tolist(), df["Total"].tolist())
        self.assertEqual(out["Total_check_flag"].ne("").sum(), 2)
        self.assertIn("expected 100", out.loc[2, "Total_check_flag"])

    def test_recompute_overwrites_only_the_mismatches(self):
        df = frame()
        out, affected = apply_cleaning_step(df, {"op": "cross_check", "params": dict(SPEC, action="recompute")})
        self.assertEqual(affected, 2)
        self.assertAlmostEqual(float(out.loc[2, "Total"]), 100.0)
        self.assertAlmostEqual(float(out.loc[0, "Total"]), 20.0)
        self.assertNotIn("Total_check_flag", out.columns)

    def test_missing_discount_column_is_allowed(self):
        spec = dict(SPEC, discount=None)
        preview = preview_cross_check(frame(), spec)
        self.assertEqual(preview["checked_rows"], 5)

    def test_bad_spec_raises(self):
        with self.assertRaises(ValueError):
            preview_cross_check(frame(), dict(SPEC, quantity="NotAColumn"))
        with self.assertRaises(ValueError):
            apply_cleaning_step(frame(), {"op": "cross_check", "params": dict(SPEC, action="explode")})

    def test_warning_when_expected_is_negative(self):
        df = frame()
        df.loc[3, "Qty"] = -4
        preview = preview_cross_check(df, SPEC)
        self.assertGreaterEqual(preview["negative_expected"], 1)
        self.assertIn("negative", preview["warning"])

    def test_python_script_reproduces_flag_and_recompute(self):
        for action in ("flag", "recompute"):
            steps = [{"op": "cross_check", "params": dict(SPEC, action=action)}]
            expected, _ = run_pipeline(frame(), steps)
            with tempfile.TemporaryDirectory() as tmp:
                csv_path = os.path.join(tmp, "f.csv")
                frame().to_csv(csv_path, index=False)
                script = os.path.join(tmp, "run.py")
                with open(script, "w", encoding="utf-8") as fh:
                    fh.write(generate_python_script(csv_path, steps, []))
                proc = subprocess.run([sys.executable, script], cwd=tmp, capture_output=True, text=True, timeout=120)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                produced = pd.read_csv(os.path.join(tmp, "cleaned_dataset.csv"))
            self.assertEqual(list(expected.columns), list(produced.columns))
            for col in expected.columns:
                a = expected[col].astype(str).replace({"nan": ""}).tolist()
                b = produced[col].astype(str).replace({"nan": ""}).tolist()
                self.assertEqual(a, b, msg="%s differs for %s" % (col, action))

    def test_r_script_balances_for_cross_check(self):
        code = generate_r_script("f.csv", [{"op": "cross_check", "params": SPEC}], [])
        self.assertEqual(code.count("("), code.count(")"))
        self.assertEqual(code.count("{"), code.count("}"))


class TestSavedRecipe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["DAS_DB_PATH"] = os.path.join(self.tmp.name, "t.db")
        from backend.main import _recipe_split
        self.split = _recipe_split

    def tearDown(self):
        self.tmp.cleanup()

    def test_steps_that_fit_are_kept_and_the_rest_are_skipped_with_a_reason(self):
        df = pd.DataFrame({"City": ["a", "b"], "Amount": [1, 2]})
        steps = [
            {"op": "trim_whitespace", "column": "City", "params": {}},
            {"op": "standardize_case", "column": "Missing_Column", "params": {"case": "title"}},
            {"op": "not_a_real_step", "column": None, "params": {}},
            {"op": "cast_type", "column": "Amount", "params": {"target_type": "numeric"}},
        ]
        will, skip = self.split(df, steps)
        self.assertEqual([w["op"] for w in will], ["trim_whitespace", "cast_type"])
        self.assertEqual([s["op"] for s in skip], ["standardize_case", "not_a_real_step"])
        self.assertIn("Missing_Column", skip[0]["reason"])
        self.assertIn("unknown", skip[1]["reason"])

    def test_range_rules_keep_the_columns_that_exist(self):
        df = pd.DataFrame({"Age": [10, 200]})
        steps = [{"op": "range_rules", "params": {"rules": [
            {"column": "Age", "min": 0, "max": 125, "action": "flag"},
            {"column": "Gone", "min": 0, "max": 1, "action": "flag"},
        ]}}]
        will, skip = self.split(df, steps)
        self.assertEqual(len(will), 1)
        self.assertEqual([r["column"] for r in will[0]["params"]["rules"]], ["Age"])
        self.assertTrue(any("partly skipped" in s["reason"] for s in skip))

    def test_cross_check_needs_all_its_columns(self):
        df = pd.DataFrame({"Total": [1], "Qty": [1]})
        steps = [{"op": "cross_check", "params": {"output": "Total", "quantity": "Qty", "price": "Price"}}]
        will, skip = self.split(df, steps)
        self.assertEqual(will, [])
        self.assertIn("Price", skip[0]["reason"])

    def test_replay_of_a_recipe_matches_running_the_steps_directly(self):
        df = pd.DataFrame({"City": [" a ", "b"], "Amount": ["$1.00", "2.00"]})
        steps = [
            {"op": "trim_whitespace", "column": "City", "params": {}},
            {"op": "cast_type", "column": "Amount", "params": {"target_type": "numeric", "strip_currency": True}},
        ]
        direct, _ = run_pipeline(df, steps)
        will, skip = self.split(df, steps)
        replay, _ = run_pipeline(df, [{"op": w["op"], "column": w["column"], "params": w["params"]} for w in will])
        self.assertEqual(skip, [])
        self.assertTrue(direct.equals(replay))


if __name__ == "__main__":
    unittest.main()
