# Part B - ETA regression

## Task 1: Baseline
- Training rows: 9568
- Test rows: 2392
- Mean-prediction baseline RMSE: 14.7496 minutes
- RMSE target (30% reduction): 10.3247 minutes

## Task 2: Design matrix rank
- Design matrix shape including intercept: (9568, 21)
- Matrix rank: 21
- Full column rank: Yes

## Leakage register
| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Identifier; unavailable as a predictive signal |
| customer_id | Excluded | Identifier; avoids memorising customers |
| restaurant_id | Excluded | Identifier; avoids memorising restaurants |
| order_ts | Transformed | Used to derive hour, weekday and weekend |
| city | Included | Known order location |
| items | Included | Known item count |
| order_value_inr | Included | Known order value |
| distance_km | Included | Known delivery distance |
| prep_time_min | Included | Preparation-time estimate available at prediction |
| rider_load | Included | Rider load available at prediction |
| weather | Included | Weather condition available at prediction |
| payment_mode | Included | Known payment mode |
| promo_used | Included | Known promotion indicator |
| delivery_time_min | Target | Value being predicted |
| cancelled | Excluded | Outcome information; leakage |
| refund_issued | Excluded | Post-order outcome; leakage |

## Tasks 3-4: k-NN and linear model comparisons

| Model | Best parameters | CV RMSE | Test RMSE |
|---|---|---:|---:|
| k-NN | {'model__n_neighbors': 15} | 7.2266 | 7.3111 |
| Linear Regression | default | N/A | 5.3678 |
| Ridge | {'model__alpha': np.float64(1.0)} | 5.2347 | 5.3678 |
| Lasso | {'model__alpha': np.float64(0.01)} | 5.2328 | 5.3632 |
| ElasticNet | {'model__alpha': np.float64(0.001), 'model__l1_ratio': 0.8} | 5.2345 | 5.3672 |


## Random Forest OOB Evaluation
- Trees: 250
- Minimum samples per leaf: 2
- OOB RMSE: 5.3328
- OOB R2: 0.8658
- Test RMSE: 5.4380
- Test R2: 0.8641
- OOB metrics use training rows not included in each tree's bootstrap sample.

## Final ETA Pipeline Artifact

- Model: `models/eta_pipeline.joblib`
- Algorithm: Lasso Regression
- Alpha: 0.01
- Training rows: 9,568
- Input features: 13
- Artifact size: 0.005 MB
- SHA-256: `0618f1276b84327087207bad445bcb7ed0556a164ff29bed9682d974f2a9e8ea`


## XGBoost ETA Experiments
- Experiments: 12 configurations
- Validation: 20% holdout from training data
- Early stopping: 50 rounds without validation improvement
- Best parameters: `{"colsample_bytree": 0.8, "learning_rate": 0.03, "max_depth": 2, "min_child_weight": 3, "subsample": 0.8}`
- Best iteration: 690
- Best validation RMSE: 4.9048
- Final test RMSE: 5.0137
- Experiment log: `experiments/experiment_log.csv`
- Saved challenger model: `models/eta_xgboost_pipeline.joblib`
