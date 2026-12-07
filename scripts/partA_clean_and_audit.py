"""Part A: clean, split, flag outliers, impute, and write the audit report.

Run from the repo root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import load_raw, clean_orders, flag_outliers, impute_train_test

SEED = 42
np.random.seed(SEED)

# ---- Task 2: clean ---------------------------------------------------------
raw = load_raw()
clean, log = clean_orders(raw, return_log=True)

# ---- Task 3: assertion checks ----------------------------------------------
assert clean.duplicated().sum() == 0, "duplicate rows remain"
assert set(clean["city"].unique()) == {
    "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"
}, "city values are not the five expected"
assert (clean["items"] >= 1).all(), "items below 1"
assert (clean["distance_km"].dropna() > 0).all(), "non-positive distance"
assert clean["order_ts"].notna().all(), "unparsed timestamps"
assert clean["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59").all(), \
    "timestamps outside the window"
print("cleaned row count:", len(clean))

# ---- Task 4: split BEFORE any statistic is learned -------------------------
train, test = train_test_split(
    clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"]
)
train, test = train.reset_index(drop=True), test.reset_index(drop=True)

train, test, fences = flag_outliers(train, test)
train_i, test_i, imp = impute_train_test(train, test)

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)

print("train rows:", len(train), "| test rows:", len(test))
print("outliers flagged: train", int(train["is_value_outlier"].sum()),
      "| test", int(test["is_value_outlier"].sum()))
print("missing after imputation: train", int(train_i[
    ["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()),
      "| test", int(test_i[
    ["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()))

COUNT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def _miss(*dfs):
    return int(sum(d[COUNT_COLS].isna().sum().sum() for d in dfs))


log.append({"step": "after task 4 outlier flag (train + test, rows kept)",
            "rows": len(train) + len(test), "missing_cells": _miss(train, test)})
log.append({"step": "after task 4 imputation (train + test)",
            "rows": len(train_i) + len(test_i), "missing_cells": _miss(train_i, test_i)})

# ---- report ----------------------------------------------------------------
lines = ["# Part A: Data audit", "", "## Cleaning-step log", "",
         "| Step | Rows | Missing cells |", "|---|---|---|"]
for r in log:
    lines.append(f"| {r['step']} | {r['rows']:,} | {r['missing_cells']:,} |")

lines += ["", "## Split, outlier flag and imputation", "",
          "| Item | Value |", "|---|---|",
          f"| Train rows | {len(train):,} |",
          f"| Test rows | {len(test):,} |",
          f"| Q1 (train) | {fences['q1']:.2f} |",
          f"| Q3 (train) | {fences['q3']:.2f} |",
          f"| Lower fence | {fences['lower']:.2f} |",
          f"| Upper fence | {fences['upper']:.2f} |",
          f"| Outliers flagged (train) | {int(train['is_value_outlier'].sum())} |",
          f"| Outliers flagged (test) | {int(test['is_value_outlier'].sum())} |"]
for c, m in imp["medians"].items():
    lines.append(f"| Train median {c} | {m:.2f} |")
lines.append(f"| Train mode weather | {imp['weather_mode']} |")

with open("reports/partA_data_audit.md", "w") as f:
    f.write("\n".join(lines) + "\n")
print("wrote reports/partA_data_audit.md")
