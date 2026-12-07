# Part A: Data audit

## Cleaning-step log

| Step | Rows | Missing cells |
|---|---|---|
| raw | 12,400 | 1,245 |
| after step 1 (duplicates) | 12,000 | 1,200 |
| after step 2 (strings) | 12,000 | 1,440 |
| after step 3 (types) | 12,000 | 1,440 |
| after step 4 (impossible) | 11,960 | 1,437 |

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
