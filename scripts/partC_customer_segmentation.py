from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

DATA_PATH = Path("data/customers.csv")
OUTPUT_DIR = Path("outputs")
REPORT_DIR = Path("reports")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    if df[FEATURES].isna().any().any():
        raise ValueError("Missing values found in segmentation features.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    results = []

    for k in range(2, 7):
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
        )
        labels = model.fit_predict(X_scaled)

        results.append({
            "k": k,
            "silhouette_score": silhouette_score(X_scaled, labels),
            "inertia": model.inertia_,
        })

    scores = pd.DataFrame(results)
    best_k = int(scores.loc[scores["silhouette_score"].idxmax(), "k"])

    final_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=20,
    )

    df["segment"] = final_model.fit_predict(X_scaled)

    profiles = (
        df.groupby("segment")[FEATURES]
        .mean()
        .round(2)
    )

    profiles["customer_count"] = df.groupby("segment").size()
    profiles["customer_share_pct"] = (
        profiles["customer_count"] / len(df) * 100
    ).round(2)

    df.to_csv(OUTPUT_DIR / "customer_segments.csv", index=False)
    scores.to_csv(OUTPUT_DIR / "segmentation_scores.csv", index=False)
    profiles.to_csv(OUTPUT_DIR / "segment_profiles.csv")

    report = [
        "# Part C — Customer Segmentation",
        "",
        "## Method",
        "",
        f"- Customers: {len(df)}",
        f"- Features: {', '.join(FEATURES)}",
        "- Scaling: StandardScaler",
        "- Algorithm: K-Means",
        "- Random state: 42",
        "- Candidate cluster counts: 2 to 6",
        f"- Selected cluster count: {best_k}",
        "",
        "## Cluster evaluation",
        "",
        scores.to_string(index=False),
        "",
        "## Segment profiles",
        "",
        profiles.to_string(),
        "",
        "## Interpretation",
        "",
    ]

    for segment, row in profiles.iterrows():
        report.append(
            f"- Segment {segment}: {int(row['customer_count'])} customers "
            f"({row['customer_share_pct']:.2f}%). "
            f"Average monthly orders: {row['monthly_orders']:.2f}; "
            f"average order value: INR {row['avg_order_value_inr']:.2f}; "
            f"promo share: {row['promo_share']:.2f}; "
            f"late-night share: {row['late_night_share']:.2f}."
        )

    report.extend([
        "",
        "## Limitations",
        "",
        "- Cluster labels are arbitrary identifiers, not rankings.",
        "- K-Means assumes roughly compact clusters in standardized feature space.",
        "- Results describe synthetic data and should not be generalized to real customers.",
        "- Hidden synthetic segment labels were not used for fitting.",
        "",
    ])

    (REPORT_DIR / "partC_customer_segmentation.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("CUSTOMER SEGMENTATION")
    print("Customers:", len(df))
    print("Selected k:", best_k)
    print("\nCluster scores:")
    print(scores.to_string(index=False))
    print("\nSegment profiles:")
    print(profiles.to_string())
    print("\nSaved: outputs/customer_segments.csv")
    print("Saved: outputs/segmentation_scores.csv")
    print("Saved: outputs/segment_profiles.csv")
    print("Saved: reports/partC_customer_segmentation.md")


if __name__ == "__main__":
    main()
