from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
CONTAMINATION = 0.01

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])

numeric_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

categorical_features = [
    "city",
    "weather",
    "payment_mode",
]

for df in (train, test):
    df["order_ts"] = pd.to_datetime(df["order_ts"], errors="coerce")
    df["order_hour"] = df["order_ts"].dt.hour
    df["order_weekday"] = df["order_ts"].dt.day_of_week

numeric_features += ["order_hour", "order_weekday"]

X_train = train[numeric_features + categorical_features]
X_test = test[numeric_features + categorical_features]

y_test = test["order_id"].isin(truth).astype(int)

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("isolation_forest", IsolationForest(
        n_estimators=300,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
])

model.fit(X_train)

predictions = model.predict(X_test)
y_pred = (predictions == -1).astype(int)

scores = -model.decision_function(X_test)

precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
pr_auc = average_precision_score(y_test, scores)
cm = confusion_matrix(y_test, y_pred)

print("\nISOLATION FOREST — ANOMALY DETECTION")
print("Training rows:", len(train))
print("Test rows:", len(test))
print("Known test anomalies:", int(y_test.sum()))
print("Predicted anomalies:", int(y_pred.sum()))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1:", round(f1, 4))
print("PR-AUC:", round(pr_auc, 4))
print("\nConfusion matrix:")
print(cm)
print("\nClassification report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Anomaly"],
    zero_division=0,
))

Path("outputs").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

results = test[["order_id"]].copy()
results["anomaly_score"] = scores
results["actual_anomaly"] = y_test
results["predicted_anomaly"] = y_pred
results.to_csv("outputs/anomaly_predictions.csv", index=False)

joblib.dump(model, "models/anomaly_isolation_forest.joblib")

report = f"""# Part C — Anomaly Detection

## Method
Isolation Forest with {300} trees and contamination set to {CONTAMINATION}.
The model was fitted on training data only.

Features: {", ".join(numeric_features + categorical_features)}.

Excluded from model features: order ID, anomaly truth labels, is_value_outlier,
cancelled, refund_issued, and delivery_time_min.

## Test Evaluation

- Training rows: {len(train)}
- Test rows: {len(test)}
- Known test anomalies: {int(y_test.sum())}
- Predicted anomalies: {int(y_pred.sum())}
- Precision: {precision:.4f}
- Recall: {recall:.4f}
- F1: {f1:.4f}
- PR-AUC: {pr_auc:.4f}

Confusion matrix (normal, anomaly):
{cm.tolist()}

## Limitations
Isolation Forest is unsupervised and may miss anomalies that resemble normal
orders. Evaluation uses the held-out anomaly IDs only; those IDs are not model
features. The contamination setting is an assumed anomaly-rate parameter.
"""

Path("reports/partC_anomaly_detection.md").write_text(report)

print("\nSaved: outputs/anomaly_predictions.csv")
print("Saved: models/anomaly_isolation_forest.joblib")
print("Saved: reports/partC_anomaly_detection.md")
