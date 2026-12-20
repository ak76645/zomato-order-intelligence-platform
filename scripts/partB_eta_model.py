from pathlib import Path
import numpy as np
from sklearn.metrics import mean_squared_error

from src.features import (
    build_features,
    make_eta_preprocessing,
    load_split
)

TARGET = "delivery_time_min"

LEAKAGE_REGISTER = [
    ("order_id", "Excluded", "Identifier; unavailable as a predictive signal"),
    ("customer_id", "Excluded", "Identifier; avoids memorising customers"),
    ("restaurant_id", "Excluded", "Identifier; avoids memorising restaurants"),
    ("order_ts", "Transformed", "Used to derive hour, weekday and weekend"),
    ("city", "Included", "Known order location"),
    ("items", "Included", "Known item count"),
    ("order_value_inr", "Included", "Known order value"),
    ("distance_km", "Included", "Known delivery distance"),
    ("prep_time_min", "Included", "Preparation-time estimate available at prediction"),
    ("rider_load", "Included", "Rider load available at prediction"),
    ("weather", "Included", "Weather condition available at prediction"),
    ("payment_mode", "Included", "Known payment mode"),
    ("promo_used", "Included", "Known promotion indicator"),
    ("delivery_time_min", "Target", "Value being predicted"),
    ("cancelled", "Excluded", "Outcome information; leakage"),
    ("refund_issued", "Excluded", "Post-order outcome; leakage"),
]


def main():
    train, test = load_split()

    train = train.dropna(subset=[TARGET]).copy()
    test = test.dropna(subset=[TARGET]).copy()

    X_train = build_features(train)
    X_test = build_features(test)
    y_train = train[TARGET].astype(float)
    y_test = test[TARGET].astype(float)

    baseline_prediction = np.full(len(y_test), y_train.mean())
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_prediction)))
    target_rmse = baseline_rmse * 0.70

    preprocessor = make_eta_preprocessing(linear=True)
    X_encoded = preprocessor.fit_transform(X_train)
    design_matrix = np.column_stack([
        np.ones(X_encoded.shape[0]), X_encoded
    ])
    rank = int(np.linalg.matrix_rank(design_matrix))
    columns = int(design_matrix.shape[1])

    report = [
        "# Part B - ETA regression",
        "",
        "## Task 1: Baseline",
        f"- Training rows: {len(train)}",
        f"- Test rows: {len(test)}",
        f"- Mean-prediction baseline RMSE: {baseline_rmse:.4f} minutes",
        f"- RMSE target (30% reduction): {target_rmse:.4f} minutes",
        "",
        "## Task 2: Design matrix rank",
        f"- Design matrix shape including intercept: {design_matrix.shape}",
        f"- Matrix rank: {rank}",
        f"- Full column rank: {'Yes' if rank == columns else 'No'}",
        "",
        "## Leakage register",
        "| Column | Decision | Reason |",
        "|---|---|---|",
    ]

    for column, decision, reason in LEAKAGE_REGISTER:
        report.append(f"| {column} | {decision} | {reason} |")

    Path("reports").mkdir(exist_ok=True)
    Path("reports/partB_eta_model.md").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

    print("PART B - ETA BASELINE")
    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(f"Baseline RMSE: {baseline_rmse:.4f}")
    print(f"30% improvement target RMSE: {target_rmse:.4f}")
    print()
    print("DESIGN MATRIX CHECK")
    print(f"Shape including intercept: {design_matrix.shape}")
    print(f"Rank: {rank}")
    print(f"Full column rank: {rank == columns}")
    print()
    print("Report saved to reports/partB_eta_model.md")


if __name__ == "__main__":
    main()
