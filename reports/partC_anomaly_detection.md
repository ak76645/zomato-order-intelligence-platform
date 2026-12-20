# Part C — Anomaly Detection

## Method
Isolation Forest with 300 trees and contamination set to 0.01.
The model was fitted on training data only.

Features: items, order_value_inr, distance_km, prep_time_min, rider_load, promo_used, order_hour, order_weekday, city, weather, payment_mode.

Excluded from model features: order ID, anomaly truth labels, is_value_outlier,
cancelled, refund_issued, and delivery_time_min.

## Test Evaluation

- Training rows: 9568
- Test rows: 2392
- Known test anomalies: 26
- Predicted anomalies: 18
- Precision: 0.5000
- Recall: 0.3462
- F1: 0.4091
- PR-AUC: 0.4292

Confusion matrix (normal, anomaly):
[[2357, 9], [17, 9]]

## Limitations
Isolation Forest is unsupervised and may miss anomalies that resemble normal
orders. Evaluation uses the held-out anomaly IDs only; those IDs are not model
features. The contamination setting is an assumed anomaly-rate parameter.
