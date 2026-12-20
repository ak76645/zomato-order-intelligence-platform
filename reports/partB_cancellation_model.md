# Cancellation Risk Prediction

- Training rows: 9568
- Test rows: 2392
- Training cancellation rate: 0.0654
- Model: class-weighted Logistic Regression
- Threshold: 0.50 (initial baseline, not cost-optimized)
- Excluded features: prep_time_min, rider_load, delivery_time_min, refund_issued

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0656 |
| Balanced Logistic Regression | 0.1463 | 0.7006 | 0.2420 | 0.7623 | 0.2368 |


## Cost-Based Threshold Optimization
- False-negative cost assumption: 5
- False-positive cost assumption: 1
- Threshold selected using 5-fold stratified OOF training predictions.
- Selected threshold: 0.80
- Test precision: 0.2925
- Test recall: 0.1975
- Test F1: 0.2357
- Test ROC-AUC: 0.7623
- Test PR-AUC: 0.2368
- Test cost: 705


## Pruned Decision Tree
- Best parameters: `{'model__ccp_alpha': 0.0, 'model__max_depth': 5, 'model__min_samples_leaf': 25}`
- Cross-validation PR-AUC: 0.1615
- Test threshold: 0.50
- Test precision: 0.1284
- Test recall: 0.6624
- Test F1: 0.2151
- Test ROC-AUC: 0.7302
- Test PR-AUC: 0.1886


## Five Resampling Approaches
- Selection criterion: mean five-fold training CV PR-AUC.
- Preprocessing and resampling were fitted within each CV fold.
- Test metrics are reported for comparison; model selection uses training CV only.

| Method | CV PR-AUC (mean ± std) | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Over-sampling | 0.1967 ± 0.0217 | 0.1427 | 0.6752 | 0.2356 | 0.7609 | 0.2363 |
| Random Under-sampling | 0.1871 ± 0.0202 | 0.1400 | 0.6752 | 0.2319 | 0.7535 | 0.2363 |
| SMOTE | 0.1962 ± 0.0202 | 0.1413 | 0.6752 | 0.2337 | 0.7583 | 0.2379 |
| Borderline-SMOTE | 0.2013 ± 0.0261 | 0.1589 | 0.6306 | 0.2538 | 0.7593 | 0.2343 |
| ADASYN | 0.1936 ± 0.0200 | 0.1394 | 0.7006 | 0.2326 | 0.7576 | 0.2341 |

- Best CV method: Borderline-SMOTE
- Best CV PR-AUC: 0.2013
- Saved challenger: `models/cancellation_resampled_challenger.joblib`


## SHAP Feature Explanations
SHAP LinearExplainer was applied to the fitted production logistic-regression cancellation model. The background sample contains up to 100 training rows and explanations cover up to 300 held-out test rows. Features are ranked by mean absolute SHAP value.

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | numeric__distance_km | 0.428442 |
| 2 | numeric__items | 0.331170 |
| 3 | categorical__payment_mode_cod | 0.308781 |
| 4 | numeric__promo_used | 0.259173 |
| 5 | categorical__payment_mode_upi | 0.141066 |
| 6 | categorical__weather_clear | 0.137205 |
| 7 | categorical__weather_rain | 0.122883 |
| 8 | numeric__is_weekend | 0.100787 |
| 9 | categorical__weather_heavy_rain | 0.091780 |
| 10 | categorical__payment_mode_card | 0.087494 |
| 11 | numeric__order_weekday | 0.087041 |
| 12 | numeric__order_value_inr | 0.080084 |
| 13 | categorical__city_Mumbai | 0.064846 |
| 14 | categorical__payment_mode_wallet | 0.061372 |
| 15 | categorical__city_Delhi | 0.052830 |

SHAP summary plot: `outputs/cancellation_shap_summary.png`
Full importance table: `outputs/cancellation_shap_importance.csv`


## PyTorch Neural-Network Challenger
- Architecture: 128 and 64 hidden units with batch normalization, ReLU and dropout.
- Optimizer: Adam; loss: weighted binary cross-entropy.
- Learning-rate scheduler: ReduceLROnPlateau; early stopping based on validation loss.
- Device: mps; best validation loss: 1.1027.

| Test metric | Value |
|---|---:|
| precision | 0.1349 |
| recall | 0.7070 |
| f1 | 0.2265 |
| roc_auc | 0.7626 |
| pr_auc | 0.2428 |

Saved model: `models/cancellation_neural.pt`
Saved preprocessing: `models/cancellation_neural_preprocessor.joblib`
