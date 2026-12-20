from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.features import build_features, load_split

TARGET = "cancelled"


def main():
    model_path = Path("models/cancellation_pipeline.joblib")
    pipeline = joblib.load(model_path)

    train, test = load_split()
    train = train.dropna(subset=[TARGET]).copy()
    test = test.dropna(subset=[TARGET]).copy()

    X_train = build_features(train).drop(
        columns=["prep_time_min", "rider_load"]
    )
    X_test = build_features(test).drop(
        columns=["prep_time_min", "rider_load"]
    )

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["model"]

    rng = np.random.default_rng(42)
    background_indices = rng.choice(
        len(X_train), size=min(100, len(X_train)), replace=False
    )
    explain_indices = rng.choice(
        len(X_test), size=min(300, len(X_test)), replace=False
    )

    background = preprocessor.transform(
        X_train.iloc[background_indices]
    )
    explain_data = preprocessor.transform(
        X_test.iloc[explain_indices]
    )

    if hasattr(background, "toarray"):
        background = background.toarray()
    if hasattr(explain_data, "toarray"):
        explain_data = explain_data.toarray()

    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.LinearExplainer(classifier, background)
    shap_values = explainer(explain_data)

    values = np.asarray(shap_values.values)
    if values.ndim == 3:
        values = values[:, :, -1]

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": np.abs(values).mean(axis=0),
    }).sort_values("mean_absolute_shap", ascending=False)

    importance.to_csv(
        output_dir / "cancellation_shap_importance.csv",
        index=False,
    )

    plt.figure()
    shap.summary_plot(
        values,
        explain_data,
        feature_names=feature_names,
        show=False,
        max_display=15,
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "cancellation_shap_summary.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    with open(
        "reports/partB_cancellation_model.md", "a", encoding="utf-8"
    ) as report:
        report.write("\n\n## SHAP Feature Explanations\n")
        report.write(
            "SHAP LinearExplainer was applied to the fitted production "
            "logistic-regression cancellation model. The background sample "
            "contains up to 100 training rows and explanations cover up to "
            "300 held-out test rows. Features are ranked by mean absolute "
            "SHAP value.\n\n"
        )
        report.write("| Rank | Feature | Mean absolute SHAP |\n")
        report.write("|---:|---|---:|\n")
        for rank, row in enumerate(importance.head(15).itertuples(), 1):
            report.write(
                f"| {rank} | {row.feature} | "
                f"{row.mean_absolute_shap:.6f} |\n"
            )
        report.write(
            "\nSHAP summary plot: "
            "`outputs/cancellation_shap_summary.png`\n"
        )
        report.write(
            "Full importance table: "
            "`outputs/cancellation_shap_importance.csv`\n"
        )

    print("Top 15 cancellation features by mean absolute SHAP:")
    print(importance.head(15).to_string(index=False))
    print("\nSaved outputs/cancellation_shap_summary.png")
    print("Saved outputs/cancellation_shap_importance.csv")
    print("Updated reports/partB_cancellation_model.md")


if __name__ == "__main__":
    main()
