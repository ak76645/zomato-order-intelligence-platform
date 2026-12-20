from pathlib import Path
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

from src.features import build_features, load_split

NUMERIC = [
    "items", "order_value_inr", "distance_km",
    "promo_used", "order_hour", "order_weekday", "is_weekend"
]
CATEGORICAL = ["city", "weather", "payment_mode", "distance_band"]

train, test = load_split()
train = train.dropna(subset=["cancelled"]).copy()
test = test.dropna(subset=["cancelled"]).copy()

X_train = build_features(train).drop(columns=["prep_time_min", "rider_load"])
X_test = build_features(test).drop(columns=["prep_time_min", "rider_load"])
y_train = train["cancelled"].astype(int)
y_test = test["cancelled"].astype(int)

preprocessor = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), NUMERIC),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), CATEGORICAL)
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ))
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

search = GridSearchCV(
    pipeline,
    {
        "model__max_depth": [3, 5, 7, 10, None],
        "model__min_samples_leaf": [10, 25, 50],
        "model__ccp_alpha": [0.0, 0.0001, 0.001, 0.005, 0.01]
    },
    scoring="average_precision",
    cv=cv,
    n_jobs=-1,
    error_score="raise"
)

search.fit(X_train, y_train)

best_model = search.best_estimator_
probabilities = best_model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.5).astype(int)

precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
roc = roc_auc_score(y_test, probabilities)
pr = average_precision_score(y_test, probabilities)

print("PRUNED CANCELLATION DECISION TREE")
print("Best parameters:", search.best_params_)
print(f"CV PR-AUC: {search.best_score_:.4f}")
print(f"Test precision: {precision:.4f}")
print(f"Test recall: {recall:.4f}")
print(f"Test F1: {f1:.4f}")
print(f"Test ROC-AUC: {roc:.4f}")
print(f"Test PR-AUC: {pr:.4f}")
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))

model_path = Path("models/cancellation_tree_pipeline.joblib")
joblib.dump(best_model, model_path)

with open("reports/partB_cancellation_model.md", "a", encoding="utf-8") as f:
    f.write("\n\n## Pruned Decision Tree\n")
    f.write(f"- Best parameters: `{search.best_params_}`\n")
    f.write(f"- Cross-validation PR-AUC: {search.best_score_:.4f}\n")
    f.write("- Test threshold: 0.50\n")
    f.write(f"- Test precision: {precision:.4f}\n")
    f.write(f"- Test recall: {recall:.4f}\n")
    f.write(f"- Test F1: {f1:.4f}\n")
    f.write(f"- Test ROC-AUC: {roc:.4f}\n")
    f.write(f"- Test PR-AUC: {pr:.4f}\n")

print("Model saved:", model_path)
print("Report updated.")
