# Part A: Data audit

## Cleaning-step log

| Step | Rows | Missing cells |
|---|---|---|
| raw | 12,400 | 1,245 |
| after step 1 (duplicates) | 12,000 | 1,200 |
| after step 2 (strings) | 12,000 | 1,440 |
| after step 3 (types) | 12,000 | 1,440 |
| after step 4 (impossible) | 11,960 | 1,437 |
| after task 4 outlier flag (train + test, rows kept) | 11,960 | 1,437 |
| after task 4 imputation (train + test) | 11,960 | 0 |

## Split, outlier flag and imputation

| Item | Value |
|---|---|
| Train rows | 9,568 |
| Test rows | 2,392 |
| Q1 (train) | 404.00 |
| Q3 (train) | 1066.00 |
| Lower fence | -589.00 |
| Upper fence | 2059.00 |
| Outliers flagged (train) | 124 |
| Outliers flagged (test) | 30 |
| Train median distance_km | 3.56 |
| Train median prep_time_min | 18.20 |
| Train median rider_load | 2.00 |
| Train mode weather | clear |

## Task 5: merge and group tables (imputed training set)

Merged rows: 9,568. Rows left_only: 0 for both indicators (`_merge_restaurant`, `_merge_customer`).

### Mean delivery time, order count and cancellation rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Percentage of orders with delivery_time_min above 60, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## Task 6: NumPy recomputation

### Percentage over 60 minutes by city (NumPy)

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

### Mean delivery time matrix, city by weather (NumPy)

| index | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

Max absolute difference vs pandas: 0.00e+00 (percentages), 1.42e-14 (5x3 matrix). Both are below 1e-6.

## Task 7: exploratory analysis (imputed training set)

### Skewness before and after log1p

| column | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

### Pearson correlation with delivery_time_min (top three are the first three rows)

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |
| order_value_inr | 0.0210 |
| items | 0.0148 |
| promo_used | -0.0100 |

### Data-quality table

| dimension | defect | rows_affected | fixed_by |
|---|---|---|---|
| accuracy | impossible values: items equal to 0 (25 rows) and negative distance_km (15 rows) | 40 | cleaning step 4 (rows removed) |
| completeness | missing distance_km, prep_time_min, rider_load, weather, and the text NA in weather (240 rows) | 1440 | step 2 (NA to missing) then training-only imputation (task 4) |
| consistency | city case, spaces and Bangalore spelling; also 2400 day-first dates and 1200 order values stored as INR text | 1438 | step 2 (city) and step 3 (dates and values) |
| timeliness | timestamps outside 2026-01-01 to 2026-04-30 or in the future | 0 | none needed (0 found, checked by assertion) |

## Task 8: hypothesis tests (imputed training set, alpha = 0.05)

### Test 1: clear vs rain mean delivery time

- H0: mean delivery time is the same in clear and rain weather
- H1: mean delivery time differs between clear and rain weather
- Test used: Mann-Whitney U test
- Test statistic: 89128.5000
- p-value: 3.996e-15
- Significance level: 0.05
- Decision: Reject H0: rain changes delivery time, so ETA estimates should be weather-aware.

- Shapiro-Wilk, clear sample (500 rows): W = 0.9658, p = 2.175e-09
- Shapiro-Wilk, rain sample (500 rows): W = 0.9823, p = 9.232e-06
- Sample means: clear 51.50 min, rain 58.28 min
- Choice of test: at least one sample is not normal (Shapiro p below 0.05), so the rank-based Mann-Whitney U test is used instead of the t-test.
- Type I error: concluding that rain changes delivery time when it does not, which would trigger needless weather adjustments to ETAs.
- Type II error: missing a real rain slowdown, so customers get ETAs that are too optimistic.

### Test 2: delivery time across five cities

- H0: delivery time has the same distribution (mean) in all five cities
- H1: at least one city differs in delivery time
- Test used: Kruskal-Wallis test
- Test statistic: 2.9936
- p-value: 0.5589
- Significance level: 0.05
- Decision: Fail to reject H0: no evidence of city differences, so one ETA policy can serve all cities.

- A significant result means at least one city differs, so a single network-wide ETA rule is not enough. A non-significant result means one rule can serve all cities.

### Test 3: payment_mode vs cancelled

- H0: payment_mode and cancelled are independent
- H1: payment_mode and cancelled are associated
- Test used: chi-square test of independence
- Test statistic: 182.2249
- p-value: 2.917e-39
- Significance level: 0.05
- Decision: Reject H0: cancellation rates differ by payment mode, so payment mode is worth watching in the risk model.

- Degrees of freedom: 3

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

- A significant association does not prove that payment mode causes cancellation: order value, distance or weather may drive both.

### Test 4: 95 percent confidence interval for mean delivery time

- n = 9568, mean = 53.917, standard deviation = 14.557
- Interval: mean plus or minus 1.96 x s / sqrt(n) = 53.625 to 54.208 minutes
- Correct interpretation: if we repeated the sampling many times, about 95 percent of intervals built this way would contain the true mean delivery time. It is not a 95 percent probability for this one interval.

