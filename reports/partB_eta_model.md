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
