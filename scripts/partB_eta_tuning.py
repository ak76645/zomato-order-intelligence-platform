from pathlib import Path
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

from src.features import build_features, make_eta_preprocessing, load_split

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    train, test = load_split()
    train = train.dropna(subset=["delivery_time_min"]).copy()
    test = test.dropna(subset=["delivery_time_min"]).copy()

    X_train = build_features(train)
    X_test = build_features(test)
    y_train = train["delivery_time_min"].astype(float)
    y_test = test["delivery_time_min"].astype(float)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    knn_pipe = Pipeline([
        ("prep", make_eta_preprocessing(linear=True)),
        ("model", KNeighborsRegressor())
    ])
    knn_search = GridSearchCV(
        knn_pipe,
        {"model__n_neighbors": list(range(3, 32, 2))},
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1
    )
    knn_search.fit(X_train, y_train)
    knn_pred = knn_search.predict(X_test)
    results.append(
        ("k-NN", str(knn_search.best_params_),
         -knn_search.best_score_, rmse(y_test, knn_pred))
    )

    linear_pipe = Pipeline([
        ("prep", make_eta_preprocessing(linear=True)),
        ("model", LinearRegression())
    ])
    linear_pipe.fit(X_train, y_train)
    linear_pred = linear_pipe.predict(X_test)
    results.append(
        ("Linear Regression", "default",
         float("nan"), rmse(y_test, linear_pred))
    )

    alphas = np.logspace(-4, 3, 8)

    for name, estimator in [
        ("Ridge", Ridge()),
        ("Lasso", Lasso(max_iter=20000)),
        ("ElasticNet", ElasticNet(max_iter=20000))
    ]:
        pipe = Pipeline([
            ("prep", make_eta_preprocessing(linear=True)),
            ("model", estimator)
        ])
        params = {"model__alpha": alphas}
        if name == "ElasticNet":
            params["model__l1_ratio"] = [0.2, 0.5, 0.8]

        search = GridSearchCV(
            pipe,
            params,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1
        )
        search.fit(X_train, y_train)
        pred = search.predict(X_test)
        results.append(
            (name, str(search.best_params_),
             -search.best_score_, rmse(y_test, pred))
        )

    lines = [
        "",
        "## Tasks 3-4: k-NN and linear model comparisons",
        "",
        "| Model | Best parameters | CV RMSE | Test RMSE |",
        "|---|---|---:|---:|"
    ]

    print("ETA MODEL COMPARISON")
    for name, params, cv_score, test_score in results:
        cv_text = f"{cv_score:.4f}" if np.isfinite(cv_score) else "N/A"
        lines.append(
            f"| {name} | {params} | {cv_text} | {test_score:.4f} |"
        )
        print(
            f"{name}: CV RMSE={cv_text}, "
            f"Test RMSE={test_score:.4f}, Parameters={params}"
        )

    report_path = Path("reports/partB_eta_model.md")
    with report_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\nReport updated:", report_path)


if __name__ == "__main__":
    main()
