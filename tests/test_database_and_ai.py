import os
import py_compile
import tempfile
import unittest
import pandas as pd

from backend.database import StudioDatabase
from backend.ai_proxy import local_deterministic_interpret, call_external_llm_proxy
from backend.data_engine import profile_dataset, assess_data_quality
from backend.missing_data import analyze_missing_data

SAMPLE_CSV = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "sample_data", "hypertension_cvd_clean_ref.csv"))


class TestDatabaseAndAI(unittest.TestCase):
    def test_sqlite_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = StudioDatabase(os.path.join(tmp, "test.db"))
            p = db.create_project("Alpha Study", "Baseline test")
            pid = p["id"]
            db.rename_project(pid, "Alpha Study v2", "Updated")
            self.assertEqual(db.get_project(pid)["name"], "Alpha Study v2")

            db.save_raw_dataset(pid, "data.csv", "a,b\n1,2\n")
            db.update_overrides(pid, {"a": "categorical"})
            db.update_pipeline(pid, [{"op": "drop_duplicates"}])
            db.append_analysis(pid, {"test_type": "welch_t", "params": {"outcome": "a", "group": "b"}, "result": {"p_value": 0.03}})
            db.append_report(pid, {"format": "pdf", "generated_at": "2026-12-18T00:00:00Z"})

            loaded = db.get_project(pid)
            self.assertEqual(loaded["overrides"], {"a": "categorical"})
            self.assertEqual(len(loaded["analyses"]), 1)
            self.assertEqual(len(loaded["reports"]), 1)

            dup = db.duplicate_project(pid)
            self.assertNotEqual(dup["id"], pid)
            self.assertEqual(dup["raw_csv"], loaded["raw_csv"])

            db.delete_analysis(pid, 0)
            self.assertEqual(len(db.get_project(pid)["analyses"]), 0)

            db.delete_project(dup["id"])
            db.delete_project(pid)
            self.assertEqual(len(db.list_projects()), 0)

    def test_ai_offline_and_consent_gate(self):
        df = pd.read_csv(SAMPLE_CSV)
        prof = profile_dataset(df)
        qual = assess_data_quality(df)
        miss = analyze_missing_data(df)
        res = local_deterministic_interpret("How is my data quality and missing data?", prof, qual, miss, [])
        self.assertEqual(res["mode"], "offline_deterministic")
        self.assertFalse(res["external_data_sent"])
        self.assertIn("Quality Score", res["answer"])

        with self.assertRaises(PermissionError):
            call_external_llm_proxy("Summarize", {"profile": prof}, user_consented=False)

    def test_backend_modules_compile(self):
        backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
        for fn in os.listdir(backend_dir):
            if fn.endswith(".py"):
                py_compile.compile(os.path.join(backend_dir, fn), doraise=True)


if __name__ == "__main__":
    unittest.main()
