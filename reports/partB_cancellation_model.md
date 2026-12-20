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
