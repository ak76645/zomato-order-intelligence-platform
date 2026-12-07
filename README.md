# Zomato Order Intelligence Platform

Capstone: a cleaned order dataset, a delivery-time (ETA) regression model, a
cancellation-risk classifier with a neural challenger, customer segmentation,
anomaly detection, a recommender, a RAG support assistant, and a served,
monitored API. All data is synthetic, produced by `data/generate_data.py` (seed 2026).

## Data dictionary

### orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | Identifier. 12,400 rows, 12,000 unique (400 exact duplicates). |
| customer_id | Joins to customers.csv. |
| restaurant_id | Joins to restaurants.csv. |
| order_ts | Order time, stored as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM). |
| city | City with inconsistent case, stray spaces and the spelling "Bangalore". |
| items | Number of items (25 rows have an impossible 0). |
| order_value_inr | Basket value in rupees. Some rows are text such as "INR 1,240". |
| distance_km | Restaurant-to-customer distance (some missing, 15 negative). |
| prep_time_min | Kitchen preparation time (some missing). |
| rider_load | Orders already assigned to the rider (some missing). |
| weather | clear, rain, heavy_rain, or the text NA. |
| payment_mode | upi, card, cod or wallet. |
| promo_used | 0 or 1. |
| delivery_time_min | Target of Part B Stage 1 (ETA). |
| cancelled | 0 or 1. Target of Part B Stage 2 (cancellation risk). |
| refund_issued | 0 or 1, recorded after the order outcome (leaky for prediction). |

### Other data files

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments, used in Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); a separate rating panel, and user_id is not the customer_id of customers.csv.
- `tickets.csv`: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- `help_center.json`: 18 policy documents (doc_id, text).
- `golden_set.json`: 16 questions with the expected_doc_id that answers each.
- `anomaly_truth.csv`: order_id of the 120 orders with an injected abnormal basket; used only to score anomaly detectors in Part C.

## Environment

Python 3.12.7, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1. Exact pins will be in `requirements.txt`.

## Reproduction (run from the repository root)

1. `python data/generate_data.py`: writes the CSV and JSON files in `data/`.
2. `PYTHONPATH=. python scripts/partA_clean_and_audit.py`: prints cleaned rows 11960, train 9568, test 2392, zero missing after imputation.
3. `PYTHONPATH=. python scripts/partA_merge_numpy.py`: prints 9568 merged rows, no unmatched rows, and NumPy vs pandas max difference below 1e-6.
4. `PYTHONPATH=. python scripts/partA_eda_tests.py`: prints skewness, top correlations, data-quality counts, and the four hypothesis test results.

Run steps 2 to 4 in this order: step 2 rewrites `reports/partA_data_audit.md` and the other two append to it.
