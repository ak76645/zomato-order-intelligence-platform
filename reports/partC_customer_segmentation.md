# Part C — Customer Segmentation

## Method

- Customers: 1800
- Features: monthly_orders, avg_order_value_inr, promo_share, late_night_share
- Scaling: StandardScaler
- Algorithm: K-Means
- Random state: 42
- Candidate cluster counts: 2 to 6
- Selected cluster count: 3

## Cluster evaluation

 k  silhouette_score     inertia
 2          0.531868 3587.042519
 3          0.705652  900.642647
 4          0.463725  811.787979
 5          0.299790  741.751326
 6          0.288446  702.039732

## Segment profiles

         monthly_orders  avg_order_value_inr  promo_share  late_night_share  customer_count  customer_share_pct
segment                                                                                                        
0                  5.08               647.27         0.15              0.40             338               18.78
1                  3.06               280.62         0.10              0.05             842               46.78
2                  9.01               421.31         0.45              0.10             620               34.44

## Interpretation

- Segment 0: 338 customers (18.78%). Average monthly orders: 5.08; average order value: INR 647.27; promo share: 0.15; late-night share: 0.40.
- Segment 1: 842 customers (46.78%). Average monthly orders: 3.06; average order value: INR 280.62; promo share: 0.10; late-night share: 0.05.
- Segment 2: 620 customers (34.44%). Average monthly orders: 9.01; average order value: INR 421.31; promo share: 0.45; late-night share: 0.10.

## Limitations

- Cluster labels are arbitrary identifiers, not rankings.
- K-Means assumes roughly compact clusters in standardized feature space.
- Results describe synthetic data and should not be generalized to real customers.
- Hidden synthetic segment labels were not used for fitting.
