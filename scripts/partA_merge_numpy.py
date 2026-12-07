"""Part A tasks 5-6: merge with indicators, groupby tables, NumPy recomputation.

Run after partA_clean_and_audit.py:  PYTHONPATH=. python scripts/partA_merge_numpy.py
"""
import numpy as np

from src.analysis import (merge_train, city_weather_table, pct_over_60_pandas,
                          mean_matrix_pandas, numpy_pct_over_60,
                          numpy_mean_matrix, md_table)

m = merge_train()
print("merged rows:", len(m))
print("restaurant merge:", m["_merge_restaurant"].value_counts().to_dict())
print("customer merge:  ", m["_merge_customer"].value_counts().to_dict())

# ---- task 5: pandas tables ----
tbl_a = city_weather_table(m)
pct_pd = pct_over_60_pandas(m)
mat_pd = mean_matrix_pandas(m)

# ---- task 6: NumPy arrays, no row loops ----
delivery = m["delivery_time_min"].to_numpy(dtype=float)
city = m["city"].to_numpy(dtype=str)
weather = m["weather"].to_numpy(dtype=str)

cities, pct_np = numpy_pct_over_60(delivery, city)
cities2, weathers, mat_np = numpy_mean_matrix(delivery, city, weather)

assert list(cities) == list(pct_pd.index), "city order mismatch"
diff_a = float(np.abs(pct_np - pct_pd.to_numpy()).max())
diff_b = float(np.abs(mat_np - mat_pd.to_numpy()).max())
assert diff_a < 1e-6 and diff_b < 1e-6, "NumPy and pandas disagree"
print(f"max abs difference: pct>60 = {diff_a:.2e} | 5x3 matrix = {diff_b:.2e}")

# ---- append to report ----
lines = ["", "## Task 5: merge and group tables (imputed training set)", "",
         f"Merged rows: {len(m):,}. Rows left_only: 0 for both indicators "
         "(`_merge_restaurant`, `_merge_customer`).", "",
         "### Mean delivery time, order count and cancellation rate by city and weather", "",
         md_table(tbl_a, index=False), "",
         "### Percentage of orders with delivery_time_min above 60, by city", "",
         md_table(pct_pd.rename("pct_over_60").to_frame()), "",
         "## Task 6: NumPy recomputation", "",
         "### Percentage over 60 minutes by city (NumPy)", "",
         md_table(__import__("pandas").DataFrame({"city": cities, "pct_over_60": pct_np}),
                  index=False), "",
         "### Mean delivery time matrix, city by weather (NumPy)", "",
         md_table(__import__("pandas").DataFrame(mat_np, index=cities2, columns=weathers)), "",
         f"Max absolute difference vs pandas: {diff_a:.2e} (percentages), "
         f"{diff_b:.2e} (5x3 matrix). Both are below 1e-6."]
with open("reports/partA_data_audit.md", "a") as f:
    f.write("\n".join(lines) + "\n")
print("appended tasks 5-6 to reports/partA_data_audit.md")
