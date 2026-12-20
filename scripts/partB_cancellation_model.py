from pathlib import Path
import joblib
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import build_features, load_split

TARGET = "cancelled"

NUMERIC = [
    "items", "order_value_inr", "distance_km",
    "promo_used", "order_hour", "order_weekday", "is_weekend"
]
CATEGORICAL = ["city", "weather", "payment_mode", "distance_band"]

train, test = load_split()
train = train.dropna(subset=[TARGET]).copy()
test = test.dropna(subset=[TARGET]).copy()

X_train = build_features(train).drop(
    columns=["prep_time_min", "rider_load"]
)
X_test = build_features(test).drop(
    columns=["prep_time_min", "rider_load"]
)

y_train = train[TARGET].astype(int)
y_test = test[TARGET].astype(int)

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), NUMERIC),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), CATEGORICAL)
])

models = {
    "Majority baseline": DummyClassifier(strategy="most_frequent"),
    "Balanced Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )
}

results = []
logistic_pipeline = None

print("CANCELLATION RISK MODEL")
print("Training rows:", len(train))
print("Test rows:", len(test))
print("Training cancellation rate:", round(y_train.mean(), 4))
print("Test cancellation rate:", round(y_test.mean(), 4))
print("Features:", len(NUMERIC) + len(CATEGORICAL))

for name, estimator in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = (
        pipeline.predict_proba(X_test)[:, 1]
        if hasattr(estimator, "predict_proba")
        else np.zeros(len(y_test))
    )

    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc = roc_auc_score(y_test, probabilities) if len(set(y_test)) > 1 else float("nan")
    pr_auc = average_precision_score(y_test, probabilities)

    results.append({
        "name": name,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc,
        "pr_auc": pr_auc
    })

    print(f"\n{name}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"ROC-AUC: {roc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")

    if name == "Balanced Logistic Regression":
        logistic_pipeline = pipeline
        print("Confusion matrix:")
        print(confusion_matrix(y_test, predictions))
        print("\nClassification report:")
        print(classification_report(y_test, predictions, zero_division=0))

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)
model_path = model_dir / "cancellation_pipeline.joblib"
joblib.dump(logistic_pipeline, model_path)

report_path = Path("reports/partB_cancellation_model.md")
with report_path.open("w", encoding="utf-8") as f:
    f.write("# Cancellation Risk Prediction\n\n")
    f.write(f"- Training rows: {len(train)}\n")
    f.write(f"- Test rows: {len(test)}\n")
    f.write(f"- Training cancellation rate: {y_train.mean():.4f}\n")
    f.write("- Model: class-weighted Logistic Regression\n")
    f.write("- Threshold: 0.50 (initial baseline, not cost-optimized)\n")
    f.write("- Excluded features: prep_time_min, rider_load, delivery_time_min, refund_issued\n\n")
    f.write("| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |\n")
    f.write("|---|---:|---:|---:|---:|---:|\n")
    for result in results:
        f.write(
            f"| {result['name']} | {result['precision']:.4f} | "
            f"{result['recall']:.4f} | {result['f1']:.4f} | "
            f"{result['roc_auc']:.4f} | {result['pr_auc']:.4f} |\n"
        )

print("\nModel saved:", model_path)
print("Report saved:", report_path)
