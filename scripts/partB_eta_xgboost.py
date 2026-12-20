import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import build_features, load_split, make_preprocessor

TARGET = "delivery_time_min"
RANDOM_STATE = 42

CONFIGS = [
    {"max_depth": 2, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3},
    {"max_depth": 2, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 1.0, "min_child_weight": 3},
    {"max_depth": 2, "learning_rate": 0.08, "subsample": 1.0, "colsample_bytree": 0.8, "min_child_weight": 5},
    {"max_depth": 3, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3},
    {"max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3},
    {"max_depth": 3, "learning_rate": 0.05, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 5},
    {"max_depth": 3, "learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 1.0, "min_child_weight": 3},
    {"max_depth": 4, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3},
    {"max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
    {"max_depth": 4, "learning_rate": 0.05, "subsample": 1.0, "colsample_bytree": 0.8, "min_child_weight": 3},
    {"max_depth": 4, "learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 1.0, "min_child_weight": 3},
    {"max_depth": 5, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
]


def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def main():
    train, test = load_split()
    train = train.dropna(subset=[TARGET]).copy()
    test = test.dropna(subset=[TARGET]).copy()

    X = build_features(train)
    y = train[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    X_test = build_features(test)
    y_test = test[TARGET]

    preprocessor = make_preprocessor(linear=False)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    results = []
    fitted_models = []

    print("XGBOOST ETA EXPERIMENTS")
    print(f"Training rows: {len(X_train)}")
    print(f"Validation rows: {len(X_val)}")
    print(f"Test rows: {len(X_test)}")

    for index, config in enumerate(CONFIGS, start=1):
        model = XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=2000,
            early_stopping_rounds=50,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
            **config,
        )

        model.fit(
            X_train_processed,
            y_train,
            eval_set=[(X_val_processed, y_val)],
            verbose=False,
        )

        best_iteration = int(model.best_iteration)
        val_predictions = model.predict(
            X_val_processed,
            iteration_range=(0, best_iteration + 1),
        )
        validation_rmse = rmse(y_val, val_predictions)

        results.append({
            "run_id": f"XGB_{index:02d}",
            "status": "EXPERIMENT",
            "model": "XGBRegressor",
            "parameters": json.dumps(config, sort_keys=True),
            "best_iteration": best_iteration,
            "validation_rmse": validation_rmse,
            "test_rmse": "",
        })
        fitted_models.append((validation_rmse, model, config, best_iteration))

        print(
            f"Run {index:02d}/12 | "
            f"Validation RMSE: {validation_rmse:.4f} | "
            f"Best iteration: {best_iteration}"
        )

    best_val_rmse, best_model, best_config, best_iteration = min(
        fitted_models, key=lambda item: item[0]
    )

    # The test set is evaluated only after selecting the best validation run.
    test_predictions = best_model.predict(
        X_test_processed,
        iteration_range=(0, best_iteration + 1),
    )
    test_rmse = rmse(y_test, test_predictions)

    results.append({
        "run_id": "FINAL",
        "status": "FINAL",
        "model": "XGBRegressor",
        "parameters": json.dumps(best_config, sort_keys=True),
        "best_iteration": best_iteration,
        "validation_rmse": best_val_rmse,
        "test_rmse": test_rmse,
    })

    Path("experiments").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    log_path = Path("experiments/experiment_log.csv")
    pd.DataFrame(results).to_csv(log_path, index=False)

    final_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", best_model),
    ])
    model_path = Path("models/eta_xgboost_pipeline.joblib")
    joblib.dump(final_pipeline, model_path)

    report_path = Path("reports/partB_eta_model.md")
    with report_path.open("a") as report:
        report.write("\n\n## XGBoost ETA Experiments\n")
        report.write("- Experiments: 12 configurations\n")
        report.write("- Validation: 20% holdout from training data\n")
        report.write("- Early stopping: 50 rounds without validation improvement\n")
        report.write(f"- Best parameters: `{json.dumps(best_config, sort_keys=True)}`\n")
        report.write(f"- Best iteration: {best_iteration}\n")
        report.write(f"- Best validation RMSE: {best_val_rmse:.4f}\n")
        report.write(f"- Final test RMSE: {test_rmse:.4f}\n")
        report.write(f"- Experiment log: `{log_path}`\n")
        report.write(f"- Saved challenger model: `{model_path}`\n")

    print("\nBEST XGBOOST CONFIGURATION")
    print(json.dumps(best_config, indent=2))
    print(f"Best iteration: {best_iteration}")
    print(f"Validation RMSE: {best_val_rmse:.4f}")
    print(f"Final test RMSE: {test_rmse:.4f}")
    print(f"Experiment log saved: {log_path}")
    print(f"Model saved: {model_path}")


if __name__ == "__main__":
    main()
