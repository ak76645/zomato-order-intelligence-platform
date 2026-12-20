from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from imblearn.over_sampling import (
    ADASYN,
    BorderlineSMOTE,
    RandomOverSampler,
    SMOTE,
)
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import build_features, load_split

TARGET = "cancelled"

NUMERIC = [
    "items", "order_value_inr", "distance_km",
    "promo_used", "order_hour", "order_weekday", "is_weekend"
]
CATEGORICAL = ["city", "weather", "payment_mode", "distance_band"]

SAMPLERS = {
    "Random Over-sampling": RandomOverSampler(random_state=42),
    "Random Under-sampling": RandomUnderSampler(random_state=42),
    "SMOTE": SMOTE(random_state=42),
    "Borderline-SMOTE": BorderlineSMOTE(random_state=42),
    "ADASYN": ADASYN(random_state=42),
}


def make_preprocessor():
    return ColumnTransformer([
        ("numeric", PipelineNumeric(), NUMERIC),
        ("categorical", PipelineCategorical(), CATEGORICAL),
    ])


def PipelineNumeric():
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def PipelineCategorical():
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])


def main():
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

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    fitted = []

    print("CANCELLATION RESAMPLING COMPARISON")
    print("Training rows:", len(train))
    print("Test rows:", len(test))
    print("Training cancellation rate:", round(y_train.mean(), 4))

    for name, sampler in SAMPLERS.items():
        pipeline = ImbPipeline([
            ("preprocessor", make_preprocessor()),
            ("sampler", sampler),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ])

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="average_precision",
            n_jobs=-1,
        )

        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        result = {
            "method": name,
            "cv_pr_auc_mean": float(cv_scores.mean()),
            "cv_pr_auc_std": float(cv_scores.std()),
            "test_precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "test_recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "test_f1": f1_score(y_test, predictions, zero_division=0),
            "test_roc_auc": roc_auc_score(y_test, probabilities),
            "test_pr_auc": average_precision_score(y_test, probabilities),
        }
        results.append(result)
        fitted.append((cv_scores.mean(), name, pipeline))

        print(f"\n{name}")
        print(f"CV PR-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"Test precision: {result['test_precision']:.4f}")
        print(f"Test recall: {result['test_recall']:.4f}")
        print(f"Test F1: {result['test_f1']:.4f}")
        print(f"Test ROC-AUC: {result['test_roc_auc']:.4f}")
        print(f"Test PR-AUC: {result['test_pr_auc']:.4f}")

    # Select the challenger using training-only cross-validation PR-AUC.
    best_cv, best_name, best_pipeline = max(fitted, key=lambda x: x[0])

    model_path = Path("models/cancellation_resampled_challenger.joblib")
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    report_path = Path("reports/partB_cancellation_model.md")
    with report_path.open("a", encoding="utf-8") as report:
        report.write("\n\n## Five Resampling Approaches\n")
        report.write(
            "- Selection criterion: mean five-fold training CV PR-AUC.\n"
        )
        report.write(
            "- Preprocessing and resampling were fitted within each CV fold.\n"
        )
        report.write(
            "- Test metrics are reported for comparison; model selection "
            "uses training CV only.\n\n"
        )
        report.write(
            "| Method | CV PR-AUC (mean ± std) | Test Precision | "
            "Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |\n"
        )
        report.write(
            "|---|---:|---:|---:|---:|---:|---:|\n"
        )
        for r in results:
            report.write(
                f"| {r['method']} | {r['cv_pr_auc_mean']:.4f} ± "
                f"{r['cv_pr_auc_std']:.4f} | {r['test_precision']:.4f} | "
                f"{r['test_recall']:.4f} | {r['test_f1']:.4f} | "
                f"{r['test_roc_auc']:.4f} | {r['test_pr_auc']:.4f} |\n"
            )
        report.write(f"\n- Best CV method: {best_name}\n")
        report.write(f"- Best CV PR-AUC: {best_cv:.4f}\n")
        report.write(
            f"- Saved challenger: `{model_path}`\n"
        )

    print("\nBest method by training CV PR-AUC:", best_name)
    print(f"Best CV PR-AUC: {best_cv:.4f}")
    print("Challenger saved:", model_path)
    print("Report updated:", report_path)


if __name__ == "__main__":
    main()
