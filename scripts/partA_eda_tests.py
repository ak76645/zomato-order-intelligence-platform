"""Part A tasks 7-8: exploratory tables and hypothesis tests.

Run after partA_merge_numpy.py:  PYTHONPATH=. python scripts/partA_eda_tests.py
"""
import numpy as np
import pandas as pd

from src.cleaning import load_raw, clean_orders
from src.analysis import (md_table, skew_table, correlation_table,
                          data_quality_table, run_hypothesis_tests)

np.random.seed(42)
train = pd.read_csv("data/train_imputed.csv")
raw = load_raw()
clean = clean_orders(raw)

skew = skew_table(train)
corr = correlation_table(train)
dq = data_quality_table(raw, clean)
res = run_hypothesis_tests(train)

print(skew.to_string(index=False))
print(corr.head(3))
print(dq[["dimension", "rows_affected"]].to_string(index=False))
for k in ["t1", "t2", "t3"]:
    print(k, res[k]["test"], "stat=%.4f" % res[k]["stat"], "p=%.4g" % res[k]["p"])
ci = res["ci"]
print("95%% CI for mean delivery time: %.3f to %.3f (n=%d)" % (ci["low"], ci["high"], ci["n"]))


def block(title, t, extra=None):
    out = [f"### {title}", "", f"- H0: {t['h0']}", f"- H1: {t['h1']}",
           f"- Test used: {t['test']}", f"- Test statistic: {t['stat']:.4f}",
           f"- p-value: {t['p']:.4g}", "- Significance level: 0.05",
           f"- Decision: {t['decision']}", ""]
    return out + (extra or [])


t1, t2, t3 = res["t1"], res["t2"], res["t3"]
norm_txt = ("both samples look normal, so the t-test is justified" if t1["normal"] else
            "at least one sample is not normal (Shapiro p below 0.05), so the rank-based "
            "Mann-Whitney U test is used instead of the t-test")
lines = ["", "## Task 7: exploratory analysis (imputed training set)", "",
         "### Skewness before and after log1p", "", md_table(skew, index=False), "",
         "### Pearson correlation with delivery_time_min (top three are the first three rows)", "",
         md_table(corr), "",
         "### Data-quality table", "", md_table(dq, index=False), "",
         "## Task 8: hypothesis tests (imputed training set, alpha = 0.05)", ""]
lines += block("Test 1: clear vs rain mean delivery time", t1, [
    f"- Shapiro-Wilk, clear sample (500 rows): W = {t1['shapiro_clear'][0]:.4f}, p = {t1['shapiro_clear'][1]:.4g}",
    f"- Shapiro-Wilk, rain sample (500 rows): W = {t1['shapiro_rain'][0]:.4f}, p = {t1['shapiro_rain'][1]:.4g}",
    f"- Sample means: clear {t1['clear_mean']:.2f} min, rain {t1['rain_mean']:.2f} min",
    f"- Choice of test: {norm_txt}.",
    "- Type I error: concluding that rain changes delivery time when it does not, "
    "which would trigger needless weather adjustments to ETAs.",
    "- Type II error: missing a real rain slowdown, so customers get ETAs that are too optimistic.", ""])
lines += block("Test 2: delivery time across five cities", t2, [
    "- A significant result means at least one city differs, so a single network-wide ETA "
    "rule is not enough. A non-significant result means one rule can serve all cities.", ""])
lines += block("Test 3: payment_mode vs cancelled", t3, [
    f"- Degrees of freedom: {t3['dof']}", "", "Observed frequencies:", "",
    md_table(t3["observed"]), "", "Expected frequencies under independence:", "",
    md_table(t3["expected"], digits=2), "",
    "- A significant association does not prove that payment mode causes cancellation: "
    "order value, distance or weather may drive both.", ""])
lines += ["### Test 4: 95 percent confidence interval for mean delivery time", "",
          f"- n = {ci['n']}, mean = {ci['mean']:.3f}, standard deviation = {ci['sd']:.3f}",
          f"- Interval: mean plus or minus 1.96 x s / sqrt(n) = {ci['low']:.3f} to {ci['high']:.3f} minutes",
          "- Correct interpretation: if we repeated the sampling many times, about 95 percent of "
          "intervals built this way would contain the true mean delivery time. It is not a 95 "
          "percent probability for this one interval.", ""]
with open("reports/partA_data_audit.md", "a") as f:
    f.write("\n".join(lines) + "\n")
print("appended tasks 7-8 to reports/partA_data_audit.md")
