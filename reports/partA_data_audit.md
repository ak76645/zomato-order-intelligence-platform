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
