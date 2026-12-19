import os
import unittest
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from backend import stats_engine as se

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_data")


class TestStatsEngineParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(os.path.join(SAMPLE_DIR, "hypertension_cvd_clean_ref.csv"))

    def test_descriptive_and_normality(self):
        d = se.descriptive_numeric(self.df, "age")
        vals = self.df["age"].dropna().values
        self.assertAlmostEqual(d["mean"], float(np.mean(vals)), places=4)
        self.assertAlmostEqual(d["sd"], float(np.std(vals, ddof=1)), places=4)
        self.assertAlmostEqual(d["median"], float(np.median(vals)), places=4)

        norm = se.test_normality(self.df, "sbp_baseline")
        sw_stat, sw_p = stats.shapiro(self.df["sbp_baseline"].dropna().values)
        self.assertAlmostEqual(norm["shapiro_wilk"]["statistic"], sw_stat, places=5)
        self.assertAlmostEqual(norm["shapiro_wilk"]["p_value"], sw_p, places=5)

    def test_ttests_and_paired(self):
        res_w = se.two_sample_ttest(self.df, "sbp_followup", "treatment_group", equal_var=False)
        sub = self.df[["sbp_followup", "treatment_group"]].dropna()
        grps = sorted(sub["treatment_group"].unique())
        g1 = sub.loc[sub["treatment_group"] == grps[0], "sbp_followup"]
        g2 = sub.loc[sub["treatment_group"] == grps[1], "sbp_followup"]
        t_ref, p_ref = stats.ttest_ind(g1, g2, equal_var=False)
        self.assertAlmostEqual(res_w["t_statistic"], t_ref, places=5)
        self.assertAlmostEqual(res_w["p_value"], p_ref, places=7)

        res_p = se.paired_ttest(self.df, "sbp_baseline", "sbp_followup")
        subp = self.df[["sbp_baseline", "sbp_followup"]].dropna()
        tp, pp = stats.ttest_rel(subp["sbp_followup"], subp["sbp_baseline"])
        self.assertAlmostEqual(res_p["t_statistic"], tp, places=5)
        self.assertAlmostEqual(res_p["p_value"], pp, places=7)

    def test_nonparametric_with_ties(self):
        df_t = pd.DataFrame({"y": [1, 2, 2, 3, 4, 4, 4, 5, 5, 6, 7, 7, 8, 9, 9, 10], "g": ["A"] * 8 + ["B"] * 8})
        mw = se.mann_whitney_u(df_t, "y", "g", use_continuity=True)
        u_ref, p_ref = stats.mannwhitneyu(df_t.loc[df_t["g"] == "A", "y"], df_t.loc[df_t["g"] == "B", "y"], method="asymptotic", use_continuity=True)
        self.assertAlmostEqual(mw["u_statistic"], u_ref, places=4)
        self.assertAlmostEqual(mw["p_value"], p_ref, places=7)

        df_w = pd.DataFrame({"a": [10, 12, 12, 15, 18, 20, 20, 22, 25, 30], "b": [11, 12, 14, 14, 21, 20, 24, 25, 29, 36]})
        wx = se.wilcoxon_signed_rank(df_w, "a", "b", correction=True)
        w_ref, pw_ref = stats.wilcoxon(df_w["b"], df_w["a"], zero_method="wilcox", correction=True)
        self.assertAlmostEqual(wx["w_statistic"], w_ref, places=4)
        self.assertAlmostEqual(wx["p_value"], pw_ref, places=7)

    def test_anova_and_kruskal(self):
        av = se.one_way_anova(self.df, "sbp_baseline", "education")
        sub = self.df[["sbp_baseline", "education"]].dropna()
        arrs = [sub.loc[sub["education"] == g, "sbp_baseline"].values for g in sorted(sub["education"].unique())]
        f_ref, pf_ref = stats.f_oneway(*arrs)
        self.assertAlmostEqual(av["f_statistic"], f_ref, places=5)
        self.assertAlmostEqual(av["p_value"], pf_ref, places=7)
        self.assertGreater(len(av["tukey_hsd"]), 0)

        kw = se.kruskal_wallis(self.df, "crp_mgL", "education")
        subk = self.df[["crp_mgL", "education"]].dropna()
        arrsk = [subk.loc[subk["education"] == g, "crp_mgL"].values for g in sorted(subk["education"].unique())]
        h_ref, ph_ref = stats.kruskal(*arrsk)
        self.assertAlmostEqual(kw["h_statistic"], h_ref, places=5)
        self.assertAlmostEqual(kw["p_value"], ph_ref, places=7)

    def test_chi_square_and_fisher(self):
        cs = se.chi_square_test(self.df, "treatment_group", "cvd_event", yates=True)
        ct = pd.crosstab(self.df["treatment_group"], self.df["cvd_event"])
        chi_ref, p_ref, dof_ref, _ = stats.chi2_contingency(ct.values, correction=True)
        self.assertAlmostEqual(cs["chi2_statistic"], chi_ref, places=5)
        self.assertAlmostEqual(cs["p_value"], p_ref, places=7)
        self.assertEqual(cs["df"], dof_ref)

        fe = se.fisher_exact_2x2(1, 9, 11, 3)
        or_ref, pf_ref = stats.fisher_exact([[1, 9], [11, 3]])
        self.assertAlmostEqual(fe["odds_ratio_conditional_mle"], or_ref, places=4)
        self.assertAlmostEqual(fe["p_value"], pf_ref, places=7)

    def test_correlations(self):
        sub = self.df[["age", "sbp_baseline"]].dropna()
        rp = se.correlation_analysis(self.df, "age", "sbp_baseline", "pearson")
        rs = se.correlation_analysis(self.df, "age", "sbp_baseline", "spearman")
        rk = se.correlation_analysis(self.df, "age", "sbp_baseline", "kendall")
        self.assertAlmostEqual(rp["r"], stats.pearsonr(sub["age"], sub["sbp_baseline"])[0], places=5)
        self.assertAlmostEqual(rs["rho"], stats.spearmanr(sub["age"], sub["sbp_baseline"])[0], places=5)
        self.assertAlmostEqual(rk["tau_b"], stats.kendalltau(sub["age"], sub["sbp_baseline"])[0], places=5)

    def test_ols_and_logit(self):
        ols = se.linear_regression(self.df, "sbp_followup", ["sbp_baseline", "age", "bmi"])
        sub = self.df[["sbp_followup", "sbp_baseline", "age", "bmi"]].dropna()
        m = sm.OLS(sub["sbp_followup"], sm.add_constant(sub[["sbp_baseline", "age", "bmi"]])).fit()
        self.assertAlmostEqual(ols["r_squared"], m.rsquared, places=5)
        self.assertAlmostEqual(ols["adj_r_squared"], m.rsquared_adj, places=5)

        lg = se.logistic_regression(self.df, "cvd_event", ["age", "sbp_baseline"])
        subl = self.df[["cvd_event", "age", "sbp_baseline"]].dropna()
        Xl = sm.add_constant(subl[["age", "sbp_baseline"]])
        ml = sm.Logit(subl["cvd_event"], Xl).fit(disp=False)
        self.assertAlmostEqual(lg["auc"], roc_auc_score(subl["cvd_event"], ml.predict(Xl)), places=4)

        with self.assertRaises(ValueError):
            se.linear_regression(self.df, "age", ["age", "bmi"])

    def test_epi_diagnostic_roc_km_fdr_recommend(self):
        epi = se.epi_2x2_measures(0, 20, 5, 30)
        self.assertTrue(epi["haldane_anscombe_correction_applied"])
        with self.assertRaises(ValueError):
            se.epi_2x2_measures(-1, 10, 5, 10)

        diag = se.diagnostic_2x2(45, 5, 8, 62)
        self.assertAlmostEqual(diag["sensitivity"], 45 / 53, places=4)
        self.assertAlmostEqual(diag["specificity"], 62 / 67, places=4)
        with self.assertRaises(ValueError):
            se.diagnostic_2x2(0, 0, 0, 0)

        roc = se.roc_analysis(self.df, "sbp_baseline", "cvd_event")
        self.assertGreater(roc["auc"], 0.4)
        self.assertLessEqual(roc["auc"], 1.0)

        km = se.kaplan_meier(self.df, "followup_months", "cvd_event", "treatment_group")
        self.assertIn("log_rank", km)
        self.assertIn("median_survival", km)

        adj = se.adjust_pvalues([0.001, 0.02, 0.04, 0.3], method="fdr_bh")
        self.assertEqual(len(adj["adjusted_pvalues"]), 4)
        self.assertTrue(adj["reject_alpha05"][0])

        rec = se.recommend_statistical_test("compare_groups", "rct", "continuous", n_groups=2, paired=False, normal=True)
        self.assertIn("Welch", rec["primary_recommendation"])


if __name__ == "__main__":
    unittest.main()
