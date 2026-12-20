"""v2.4 cleaning tools: custom label mapping, date parser, range rules.

Every step here is checked twice: what the engine does to the dataframe, and
what the generated Python script does when it is run on the same data.
"""
import os
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

from backend.data_engine import (
    apply_cleaning_step,
    column_value_counts,
    detect_date_formats,
    parse_dates_series,
    preview_label_mapping,
    preview_range_rules,
    run_pipeline,
    suggest_range_rules,
)
from backend.codegen_engine import generate_python_script, generate_r_script

DATES = [
    "2026-09-29",   # YYYY-MM-DD
    "2026-01-02",   # YYYY-MM-DD
    "03-15-2026",   # MM-DD-YYYY, unambiguous (15 > 12)
    "21-03-2026",   # DD-MM-YYYY, unambiguous (21 > 12)
    "05/07/2026",   # DD/MM vs MM/DD, ambiguous
    "2026/12/31",   # YYYY/MM/DD
    "20-Jun-2026",  # DD-Mon-YYYY
    "07-07-2026",   # same number both ways
    "",             # empty
]


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "Order_Date": DATES,
        "Payment_Method": ["CC", "Credit Card", "COD", "cod ", "M-Money", "CC", "Creadit Card", "Credit Card", None],
        "Quantity": [5, -5, 0, 220, 3, 12, 1, 4, 2],
        "Unit_Price": [29.99, -23.0, 65.0, 14.0, 24.0, 99.99, 12.5, 8.0, 5.0],
        "Discount": [0.0, 120.0, 10.0, 150.0, 5.0, 0.0, 15.0, 20.0, 8.0],
        "Customer_Rating": [5.0, 7.0, 4.0, 1.0, 0.0, 3.0, 2.0, 10.0, 4.0],
    })


def assert_codegen_matches(case, steps):
    df = sample_frame()
    expected, _ = run_pipeline(df, steps)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "sample.csv")
        df.to_csv(csv_path, index=False)
        script = generate_python_script(csv_path, steps, [])
        script_path = os.path.join(tmp, "run.py")
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write(script)
        proc = subprocess.run([sys.executable, script_path], cwd=tmp, capture_output=True, text=True, timeout=120)
        case.assertEqual(proc.returncode, 0, msg=proc.stderr)
        produced = pd.read_csv(os.path.join(tmp, "cleaned_dataset.csv"))

    def normalise(series):
        return series.astype(str).replace({"NaT": "", "nan": "", "None": ""}).str.strip()

    case.assertEqual(list(expected.columns), list(produced.columns))
    case.assertEqual(len(expected), len(produced))
    for column in expected.columns:
        case.assertTrue(
            normalise(expected[column]).equals(normalise(produced[column])),
            msg="column %s differs between engine and generated script" % column,
        )


class TestCustomLabelMapping(unittest.TestCase):
    def test_mapping_counts_and_values(self):
        df = sample_frame()
        counts = column_value_counts(df, "Payment_Method")
        self.assertEqual(counts["n_rows"], 9)
        self.assertEqual(counts["missing"], 1)
        self.assertEqual(counts["n_distinct"], 7)  # 6 labels + the empty cell
        mapping = {"CC": "Credit Card", "COD": "Cash on Delivery", "M-Money": "Mobile Money",
                   "Creadit Card": "Credit Card"}
        preview = preview_label_mapping(df, "Payment_Method", mapping)
        self.assertEqual(preview["rows_changed"], 5)  # CC twice, COD, M-Money, Creadit Card
        out, affected = apply_cleaning_step(df, {"op": "label_mapping", "column": "Payment_Method",
                                                 "params": {"mapping": mapping}})
        self.assertEqual(affected, 5)
        self.assertEqual(out["Payment_Method"].tolist()[:4], ["Credit Card", "Credit Card", "Cash on Delivery", "cod "])
        # the original frame is untouched
        self.assertEqual(df["Payment_Method"].tolist()[0], "CC")

    def test_ignore_case_matches_padded_lowercase_values(self):
        df = sample_frame()
        out, affected = apply_cleaning_step(df, {"op": "label_mapping", "column": "Payment_Method",
                                                 "params": {"mapping": {"cod": "Cash on Delivery"}, "ignore_case": True}})
        self.assertEqual(affected, 2)  # "COD" and "cod " both normalise to the same key
        self.assertEqual(out["Payment_Method"].tolist()[2:4], ["Cash on Delivery", "Cash on Delivery"])

    def test_mapping_is_replayed_by_the_generated_python_script(self):
        steps = [{"op": "label_mapping", "column": "Payment_Method",
                  "params": {"mapping": {"CC": "Credit Card", "Creadit Card": "Credit Card"}}}]
        assert_codegen_matches(self, steps)


class TestDateParser(unittest.TestCase):
    def test_detects_every_format_and_flags_ambiguity(self):
        report = detect_date_formats(sample_frame()["Order_Date"], "Order_Date")
        labels = {row["label"]: row["count"] for row in report["formats"]}
        self.assertEqual(labels["YYYY-MM-DD"], 2)
        self.assertEqual(labels["MM-DD-YYYY"], 1)
        self.assertEqual(labels["DD-MM-YYYY"], 1)
        self.assertEqual(labels["YYYY/MM/DD"], 1)
        self.assertEqual(labels["DD-Mon-YYYY"], 1)
        self.assertEqual(labels["DD-MM = MM-DD (same value)"], 1)
        self.assertEqual(labels["DD/MM vs MM/DD (ambiguous)"], 1)
        self.assertEqual(report["ambiguous"]["num_slash"], 1)
        self.assertEqual(report["unparsed"], [])

    def test_ambiguous_dates_are_left_flagged_not_guessed(self):
        out, _ = apply_cleaning_step(sample_frame(), {"op": "parse_dates", "column": "Order_Date",
                                                      "params": {"resolutions": {"num_slash": "flag"}}})
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(out["Order_Date_parsed"]))
        row = out.index[out["Order_Date"] == "05/07/2026"][0]
        self.assertTrue(pd.isna(out.loc[row, "Order_Date_parsed"]))
        self.assertIn("ambiguous", out.loc[row, "Order_Date_flag"])
        # the original text is kept beside the parsed column
        self.assertEqual(out.loc[row, "Order_Date"], "05/07/2026")

    def test_ambiguous_dates_can_be_resolved_day_first(self):
        out, _ = apply_cleaning_step(sample_frame(), {"op": "parse_dates", "column": "Order_Date",
                                                      "params": {"resolutions": {"num_slash": "dmy"}}})
        row = out.index[out["Order_Date"] == "05/07/2026"][0]
        self.assertEqual(out.loc[row, "Order_Date_parsed"].date().isoformat(), "2026-07-05")
        self.assertIn("day-first", out.loc[row, "Order_Date_flag"])

    def test_unparsed_text_is_flagged_and_kept(self):
        df = sample_frame()
        df.loc[0, "Order_Date"] = "not a date"
        out, _ = apply_cleaning_step(df, {"op": "parse_dates", "column": "Order_Date", "params": {}})
        self.assertEqual(out.loc[0, "Order_Date"], "not a date")
        self.assertTrue(pd.isna(out.loc[0, "Order_Date_parsed"]))
        self.assertIn("unparsed", out.loc[0, "Order_Date_flag"])

    def test_date_parser_is_replayed_by_the_generated_python_script(self):
        steps = [{"op": "parse_dates", "column": "Order_Date",
                  "params": {"resolutions": {"num_dash": "flag", "num_slash": "dmy"}}}]
        assert_codegen_matches(self, steps)

    def test_parse_dates_series_summary(self):
        parsed, flags, summary = parse_dates_series(sample_frame()["Order_Date"], resolutions={"num_slash": "flag"})
        self.assertEqual(summary["parsed"], 7)
        self.assertEqual(summary["ambiguous_flagged"], 1)
        self.assertEqual(summary["empty"], 1)
        self.assertEqual(int(flags.str.len().gt(0).sum()), 1)


class TestRangeRules(unittest.TestCase):
    RULES = [
        {"column": "Unit_Price", "min": 0, "max": None, "action": "flag"},
        {"column": "Quantity", "min": 1, "max": 100, "action": "blank"},
        {"column": "Discount", "min": 0, "max": 100, "action": "delete"},
    ]

    def test_preview_counts_match_what_is_applied(self):
        df = sample_frame()
        preview = preview_range_rules(df, self.RULES)
        self.assertEqual([r["violating"] for r in preview["rules"]], [1, 3, 2])
        self.assertEqual(preview["rows_deleted"], 2)
        out, affected = apply_cleaning_step(df, {"op": "range_rules", "params": {"rules": self.RULES}})
        self.assertEqual(len(out), preview["n_after"])
        self.assertEqual(out["Quantity"].isna().sum(), 1)  # the other two out-of-range rows are deleted
        self.assertNotIn("Discount_flag", out.columns)  # a delete rule writes no flag column
        self.assertEqual(affected, 2)

    def test_flag_only_leaves_values_alone(self):
        df = sample_frame()
        out, _ = apply_cleaning_step(df, {"op": "range_rules",
                                          "params": {"rules": [{"column": "Customer_Rating", "min": 1, "max": 5, "action": "flag"}]}})
        self.assertEqual(len(out), len(df))
        self.assertEqual(out["Customer_Rating"].tolist(), df["Customer_Rating"].tolist())
        self.assertEqual(out["Customer_Rating_flag"].tolist()[1], "above 5")

    def test_no_flag_column_when_nothing_is_out_of_range(self):
        df = sample_frame()
        out, affected = apply_cleaning_step(df, {"op": "range_rules",
                                                 "params": {"rules": [{"column": "Discount", "min": -100, "max": 500, "action": "flag"}]}})
        self.assertNotIn("Discount_flag", out.columns)
        self.assertEqual(affected, 0)

    def test_suggestions_are_offered_for_obvious_columns(self):
        suggestions = {s["column"]: (s["min"], s["max"]) for s in suggest_range_rules(sample_frame())}
        self.assertEqual(suggestions["Customer_Rating"], (1, 5))
        self.assertEqual(suggestions["Quantity"], (1, 100))
        self.assertEqual(suggestions["Discount"], (0, 100))
        self.assertEqual(suggestions["Unit_Price"], (0, None))

    def test_range_rules_are_replayed_by_the_generated_python_script(self):
        assert_codegen_matches(self, [{"op": "range_rules", "params": {"rules": self.RULES}}])


class TestPipelineAndCodegen(unittest.TestCase):
    ALL_STEPS = [
        {"op": "label_mapping", "column": "Payment_Method",
         "params": {"mapping": {"CC": "Credit Card", "COD": "Cash on Delivery"}}},
        {"op": "parse_dates", "column": "Order_Date",
         "params": {"resolutions": {"num_dash": "flag", "num_slash": "flag"}}},
        {"op": "range_rules", "params": {"rules": [
            {"column": "Unit_Price", "min": 0, "max": None, "action": "flag"},
            {"column": "Discount", "min": 0, "max": 100, "action": "delete"},
        ]}},
    ]

    def test_pipeline_replay_is_deterministic_and_undoable(self):
        df = sample_frame()
        first, log = run_pipeline(df, self.ALL_STEPS)
        second, _ = run_pipeline(df, self.ALL_STEPS)
        self.assertTrue(first.equals(second))
        undone, _ = run_pipeline(df, self.ALL_STEPS[:-1])
        self.assertEqual(len(undone), len(df))
        self.assertNotIn("Unit_Price_flag", undone.columns)

    def test_r_script_braces_balance_for_the_new_steps(self):
        code = generate_r_script("sample.csv", self.ALL_STEPS, [])
        self.assertEqual(code.count("("), code.count(")"))
        self.assertEqual(code.count("{"), code.count("}"))

    def _unused(self, steps):
        df = sample_frame()
        expected, _ = run_pipeline(df, steps)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "sample.csv")
            df.to_csv(csv_path, index=False)
            script = generate_python_script(csv_path, steps, [])
            script_path = os.path.join(tmp, "run.py")
            with open(script_path, "w", encoding="utf-8") as handle:
                handle.write(script)
            proc = subprocess.run([sys.executable, script_path], cwd=tmp, capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            produced = pd.read_csv(os.path.join(tmp, "cleaned_dataset.csv"))

        def normalise(series):
            return series.astype(str).replace({"NaT": "", "nan": "", "None": ""}).str.strip()

        self.assertEqual(list(expected.columns), list(produced.columns))
        self.assertEqual(len(expected), len(produced))
        for column in expected.columns:
            self.assertTrue(
                normalise(expected[column]).equals(normalise(produced[column])),
                msg="column %s differs between engine and generated script" % column,
            )


if __name__ == "__main__":
    unittest.main()
