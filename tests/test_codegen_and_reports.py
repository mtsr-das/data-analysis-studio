import json
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest
import pandas as pd
from docx import Document
from pypdf import PdfReader

from backend.codegen_engine import generate_python_script, generate_r_script
from backend.data_engine import profile_dataset, assess_data_quality, run_pipeline
from backend.missing_data import analyze_missing_data
from backend.stats_engine import descriptive_numeric, two_sample_ttest, correlation_analysis, linear_regression, kaplan_meier
from backend.report_engine import generate_pdf_report, generate_docx_report

SAMPLE_CSV = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "sample_data", "hypertension_cvd_study.csv"))


class TestCodegenAndReports(unittest.TestCase):
    def test_python_codegen_compiles_and_executes(self):
        steps = [
            {"op": "drop_duplicates", "params": {"keep": "first"}},
            {"op": "trim_whitespace", "column": "sex"},
            {"op": "standardize_case", "column": "sex", "params": {"case": "title"}},
            {"op": "drop_column", "column": "site_constant"},
            {"op": "recode", "column": "cvd_event", "params": {"mapping": {0: "No", 1: "Yes"}, "new_column": "cvd_cat"}},
            {"op": "impute", "column": "bmi", "params": {"strategy": "median"}},
        ]
        analyses = [
            {"type": "descriptive", "column": "age"},
            {"type": "ttest", "outcome": "sbp_followup", "group": "treatment_group", "equal_var": False},
            {"type": "mann_whitney", "outcome": "crp_mgL", "group": "treatment_group", "continuity": True},
            {"type": "wilcoxon", "before": "sbp_baseline", "after": "sbp_followup", "continuity": True},
            {"type": "kruskal", "outcome": "crp_mgL", "group": "education"},
            {"type": "chi_square", "row": "treatment_group", "col": "cvd_event", "yates": True},
            {"type": "fisher", "a": 5, "b": 25, "c": 12, "d": 18},
            {"type": "correlation", "x": "age", "y": "sbp_baseline", "method": "pearson"},
            {"type": "ols", "outcome": "sbp_followup", "predictors": ["sbp_baseline", "age"]},
            {"type": "logit", "outcome": "cvd_event", "predictors": ["age", "sbp_baseline"]},
            {"type": "epi_2x2", "a": 20, "b": 80, "c": 10, "d": 90},
            {"type": "diagnostic_2x2", "tp": 45, "fp": 5, "fn": 8, "tn": 62},
            {"type": "roc", "score": "sbp_baseline", "target": "cvd_event"},
            {"type": "kaplan_meier", "time": "followup_months", "event": "cvd_event", "group": "treatment_group"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            script = generate_python_script(SAMPLE_CSV, steps, analyses)
            sp = os.path.join(tmp, "run_analysis.py")
            with open(sp, "w", encoding="utf-8") as f:
                f.write(script)
            py_compile.compile(sp, doraise=True)
            proc = subprocess.run([sys.executable, sp], cwd=tmp, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, msg=f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
            self.assertTrue(os.path.exists(os.path.join(tmp, "cleaned_dataset.csv")))
            res_json = os.path.join(tmp, "analysis_results.json")
            self.assertTrue(os.path.exists(res_json))
            with open(res_json, "r", encoding="utf-8") as f:
                out = json.load(f)
            self.assertEqual(out["n_rows"], 120)
            self.assertEqual(len(out["analyses"]), len(analyses))

    def test_r_codegen_syntax_guards(self):
        steps = [
            {"op": "drop_duplicates"},
            {"op": "recode", "column": "sex", "params": {"mapping": {"M": "Male", "F": "Female"}}},
            {"op": "impute", "column": "bmi", "params": {"strategy": "mode"}},
            {"op": "transform", "column": "bmi", "params": {"method": "minmax"}},
        ]
        analyses = [
            {"type": "ttest", "outcome": "sbp_followup", "group": "treatment_group", "equal_var": False},
            {"type": "wilcoxon", "before": "sbp_baseline", "after": "sbp_followup", "continuity": True},
            {"type": "kruskal", "outcome": "crp_mgL", "group": "education"},
            {"type": "roc", "score": "sbp_baseline", "target": "cvd_event"},
            {"type": "kaplan_meier", "time": "followup_months", "event": "cvd_event", "group": "treatment_group"},
        ]
        r_code = generate_r_script("study.csv", steps, analyses)
        self.assertIn("\\n", r_code)
        self.assertNotIn('cols\n", nrow', r_code)
        self.assertEqual(r_code.count("("), r_code.count(")"))
        self.assertEqual(r_code.count("{"), r_code.count("}"))

    def test_pdf_and_docx_reports_with_xml_special_chars(self):
        raw_df = pd.read_csv(SAMPLE_CSV)
        clean_df, log = run_pipeline(raw_df, [{"op": "drop_duplicates"}, {"op": "drop_column", "column": "site_constant"}])
        prof = profile_dataset(clean_df)
        qual = assess_data_quality(clean_df)
        miss = analyze_missing_data(clean_df)
        desc = [descriptive_numeric(clean_df, c) for c in ["age", "sbp_baseline", "bmi"]]
        stats_res = [
            two_sample_ttest(clean_df, "sbp_followup", "treatment_group", equal_var=False),
            correlation_analysis(clean_df, "age", "sbp_baseline", "pearson"),
            linear_regression(clean_df, "sbp_followup", ["sbp_baseline", "age"]),
            kaplan_meier(clean_df, "followup_months", "cvd_event", "treatment_group"),
        ]
        tricky_name = "HTN & CVD <Cohort A> Trial"
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = os.path.join(tmp, "report.pdf")
            docx_path = os.path.join(tmp, "report.docx")
            generate_pdf_report(pdf_path, tricky_name, "Medical Research & Epi", clean_df, prof, qual, miss, log, desc, stats_res, "sbp_baseline")
            generate_docx_report(docx_path, tricky_name, "Medical Research & Epi", clean_df, prof, qual, miss, log, desc, stats_res, "sbp_baseline")
            self.assertGreater(os.path.getsize(pdf_path), 5000)
            with open(pdf_path, "rb") as f:
                self.assertEqual(f.read(5), b"%PDF-")
            reader = PdfReader(pdf_path)
            self.assertGreaterEqual(len(reader.pages), 2)

            doc = Document(docx_path)
            full_text = "\n".join(p.text for p in doc.paragraphs)
            self.assertIn(tricky_name, full_text)
            self.assertGreaterEqual(len(doc.tables), 3)


if __name__ == "__main__":
    unittest.main()
