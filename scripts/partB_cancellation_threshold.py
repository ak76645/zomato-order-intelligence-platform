import json
import numpy as np
import joblib

from sklearn.base import clone
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.features import build_features, load_split

train, test = load_split()
train = train.dropna(subset=["cancelled"]).copy()
test = test.dropna(subset=["cancelled"]).copy()

X_train = build_features(train).drop(
    columns=["prep_time_min", "rider_load"]
)
X_test = build_features(test).drop(
    columns=["prep_time_min", "rider_load"]
)

y_train = train["cancelled"].astype(int)
y_test = test["cancelled"].astype(int)

pipeline = joblib.load("models/cancellation_pipeline.joblib")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_probabilities = cross_val_predict(
    clone(pipeline),
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

false_negative_cost = 5
false_positive_cost = 1

best = None

for threshold in np.arange(0.05, 0.96, 0.01):
    predictions = (oof_probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_train, predictions, labels=[0, 1]
    ).ravel()

    cost = false_negative_cost * fn + false_positive_cost * fp

    if best is None or cost < best["cost"]:
        best = {
            "threshold": float(threshold),
            "cost": int(cost),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }

threshold = best["threshold"]

test_probabilities = pipeline.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

print("CANCELLATION THRESHOLD OPTIMIZATION")
print("False-negative cost:", false_negative_cost)
print("False-positive cost:", false_positive_cost)
print("Selected threshold:", threshold)
print("Training OOF cost:", best["cost"])

print("\nTEST SET RESULTS")
print("Confusion matrix:")
print(confusion_matrix(y_test, test_predictions))
print(f"Precision: {precision_score(y_test, test_predictions, zero_division=0):.4f}")
print(f"Recall: {recall_score(y_test, test_predictions, zero_division=0):.4f}")
print(f"F1: {f1_score(y_test, test_predictions, zero_division=0):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, test_probabilities):.4f}")
print(f"PR-AUC: {average_precision_score(y_test, test_probabilities):.4f}")
print(f"Test cost: {false_negative_cost * fn + false_positive_cost * fp}")

threshold_path = "models/cancellation_threshold.json"

with open(threshold_path, "w") as f:
    json.dump({
        "threshold": threshold,
        "false_negative_cost": false_negative_cost,
        "false_positive_cost": false_positive_cost,
        "selection_method": "5-fold stratified out-of-fold training predictions"
    }, f, indent=2)

with open("reports/partB_cancellation_model.md", "a") as f:
    f.write("\n\n## Cost-Based Threshold Optimization\n")
    f.write(f"- False-negative cost assumption: {false_negative_cost}\n")
    f.write(f"- False-positive cost assumption: {false_positive_cost}\n")
    f.write("- Threshold selected using 5-fold stratified OOF training predictions.\n")
    f.write(f"- Selected threshold: {threshold:.2f}\n")
    f.write(f"- Test precision: {precision_score(y_test, test_predictions, zero_division=0):.4f}\n")
    f.write(f"- Test recall: {recall_score(y_test, test_predictions, zero_division=0):.4f}\n")
    f.write(f"- Test F1: {f1_score(y_test, test_predictions, zero_division=0):.4f}\n")
    f.write(f"- Test ROC-AUC: {roc_auc_score(y_test, test_probabilities):.4f}\n")
    f.write(f"- Test PR-AUC: {average_precision_score(y_test, test_probabilities):.4f}\n")
    f.write(f"- Test cost: {false_negative_cost * fn + false_positive_cost * fp}\n")

print("\nThreshold saved:", threshold_path)
print("Report updated.")
