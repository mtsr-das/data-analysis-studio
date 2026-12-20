"""The Cleaning Steps checklist: order, live counts, and that it changes nothing."""
import unittest

import pandas as pd

from backend.checklist import build_cleaning_checklist, preview_numbers

ORDER = [
    "understand", "duplicates", "text", "dates", "numbers", "labels",
    "ranges", "cross", "outliers", "missing", "review", "export",
]


def messy_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "Order_Date": ["2026-01-05", "2026-02-06", "05/07/2026", "bad date", "2026-03-09", "2026-04-10"],
        "Payment_Method": ["CC", "Credit Card", "COD", "cod ", "Credit Card", "M-Money"],
        "City": ["Khartoum", "Khartoum ", "Omdurman", "omdurman", "Bahri", "Khartoum"],
        "Quantity": [2, 3, 4, 220, 1, 2],
        "Unit_Price": ["$10.00", "20.00", "1,200.00", "5.00", "7.50", "9.00"],
        "Discount": [0.0, 10.0, 150.0, 5.0, None, 0.0],
        "Total_Amount": ["$20.00", "54.00", "4080.00", "1045.00", "7.50", "18.00"],
        "Customer_Rating": [5.0, 7.0, 4.0, -1.0, 3.0, None],
        "Age": [30, 41, 29, 155, 35, 44],
    })


def tidy_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [1, 2, 3, 4],
        "amount": [10.5, 20.0, 30.25, 40.0],
        "group": ["A", "B", "A", "B"],
    })


class TestCleaningChecklist(unittest.TestCase):
    def test_twelve_steps_in_the_agreed_order(self):
        result = build_cleaning_checklist(tidy_frame(), tidy_frame(), {"cleaning_steps": []})
        self.assertEqual([s["id"] for s in result["steps"]], ORDER)
        self.assertEqual([s["number"] for s in result["steps"]], list(range(1, 13)))

    def test_counts_come_from_the_data(self):
        df = messy_frame()
        result = build_cleaning_checklist(df, df, {"cleaning_steps": []})
        by_id = {s["id"]: s for s in result["steps"]}
        self.assertEqual(by_id["duplicates"]["count"], 0)
        self.assertGreater(by_id["text"]["count"], 0)          # "Khartoum " and "cod "
        self.assertEqual(by_id["dates"]["count"], 1)           # 05/07/2026 is ambiguous
        self.assertGreater(by_id["numbers"]["count"], 0)       # "$10.00" and "1,200.00"
        self.assertGreater(by_id["labels"]["count"], 0)        # CC / Credit Card, Omdurman / omdurman
        self.assertGreater(by_id["ranges"]["count"], 0)        # rating 7 and -1, age 155, quantity 220
        self.assertGreater(by_id["missing"]["count"], 0)
        self.assertEqual(result["n_rows"], 6)

    def test_duplicates_are_counted(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
        result = build_cleaning_checklist(df, df, {"cleaning_steps": []})
        dup = [s for s in result["steps"] if s["id"] == "duplicates"][0]
        self.assertEqual(dup["count"], 1)
        self.assertEqual(dup["status"], "problem")

    def test_clean_file_reports_no_problems_it_can_check(self):
        df = tidy_frame()
        result = build_cleaning_checklist(df, df, {"cleaning_steps": []})
        by_id = {s["id"]: s for s in result["steps"]}
        for step_id in ("duplicates", "text", "dates", "numbers", "labels", "ranges"):
            self.assertEqual(by_id[step_id]["status"], "clear", msg=step_id)
            self.assertTrue(by_id[step_id]["if_clear"])

    def test_cross_column_step_routes_to_the_real_tool(self):
        df = messy_frame()
        result = build_cleaning_checklist(df, df, {"cleaning_steps": []})
        cross = [s for s in result["steps"] if s["id"] == "cross"][0]
        self.assertFalse(cross["manual"])
        self.assertEqual(cross["control"]["tab"], "clean")
        self.assertEqual(cross["control"]["tool"], "cross")
        self.assertEqual(cross["status"], "problem")
        self.assertGreater(cross["count"], 0)  # 4 x 1200 = 4800, stored 4080
        self.assertEqual(cross["cross_spec"]["output"], "Total_Amount")
        self.assertEqual(cross["cross_spec"]["quantity"], "Quantity")

    def test_cross_column_step_clear_without_the_columns(self):
        df = tidy_frame()
        result = build_cleaning_checklist(df, df, {"cleaning_steps": []})
        cross = [s for s in result["steps"] if s["id"] == "cross"][0]
        self.assertEqual(cross["status"], "clear")

    def test_handled_columns_drop_out_of_the_check(self):
        df = messy_frame()
        steps = [{"op": "parse_dates", "column": "Order_Date", "params": {}},
                 {"op": "cast_type", "column": "Unit_Price", "params": {"target_type": "numeric", "strip_currency": True}},
                 {"op": "trim_whitespace", "column": "City", "params": {}}]
        result = build_cleaning_checklist(df, df, {"cleaning_steps": steps})
        by_id = {s["id"]: s for s in result["steps"]}
        self.assertEqual([d["label"] for d in by_id["dates"]["details"]], [])
        self.assertNotIn("Unit_Price", [d["label"] for d in by_id["numbers"]["details"]])

    def test_each_step_carries_the_column_it_is_about(self):
        df = messy_frame()
        result = build_cleaning_checklist(df, df, {"cleaning_steps": []})
        by_id = {s["id"]: s for s in result["steps"]}
        self.assertEqual(by_id["dates"]["column"], "Order_Date")
        self.assertIn("Unit_Price", by_id["numbers"]["columns"])
        self.assertIsNotNone(by_id["ranges"]["column"])
        self.assertEqual(by_id["ranges"]["range"]["column"], by_id["ranges"]["column"])
        self.assertIsNotNone(by_id["ranges"]["range"]["max"])
        self.assertEqual(by_id["cross"]["column"], "Total_Amount")
        self.assertIsNone(by_id["duplicates"]["column"])

    def test_checklist_changes_nothing(self):
        df = messy_frame()
        before = df.copy(deep=True)
        project = {"cleaning_steps": []}
        build_cleaning_checklist(df, df, project)
        self.assertTrue(df.equals(before))
        self.assertEqual(project["cleaning_steps"], [])

    def test_numbers_preview_reports_conversion(self):
        rows = preview_numbers(messy_frame())
        by_col = {r["column"]: r for r in rows}
        self.assertIn("Unit_Price", by_col)
        self.assertEqual(by_col["Unit_Price"]["cells"], 6)
        self.assertEqual(by_col["Unit_Price"]["convertible"], 6)
        self.assertEqual(by_col["Unit_Price"]["blank_after"], 0)


if __name__ == "__main__":
    unittest.main()
