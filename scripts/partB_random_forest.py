import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

from src.features import build_features, make_preprocessor, load_split

TARGET = "delivery_time_min"

train, test = load_split()
train = train.dropna(subset=[TARGET]).copy()
test = test.dropna(subset=[TARGET]).copy()

X_train = build_features(train).drop(columns=[TARGET], errors="ignore")
X_test = build_features(test).drop(columns=[TARGET], errors="ignore")
y_train = train[TARGET]
y_test = test[TARGET]

model = Pipeline([
    ("preprocessor", make_preprocessor(linear=False)),
    ("model", RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        max_features=0.8,
        bootstrap=True,
        oob_score=True,
        n_jobs=-1,
        random_state=42
    ))
])

model.fit(X_train, y_train)

rf = model.named_steps["model"]
oob_rmse = mean_squared_error(y_train, rf.oob_prediction_) ** 0.5
test_predictions = model.predict(X_test)
test_rmse = mean_squared_error(y_test, test_predictions) ** 0.5
test_r2 = r2_score(y_test, test_predictions)

print("RANDOM FOREST OOB EVALUATION")
print(f"OOB RMSE: {oob_rmse:.4f}")
print(f"OOB R2: {rf.oob_score_:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")
print(f"Test R2: {test_r2:.4f}")

report = Path("reports/partB_eta_model.md")
with report.open("a") as f:
    f.write("\n\n## Random Forest OOB Evaluation\n")
    f.write(f"- Trees: 250\n")
    f.write(f"- Minimum samples per leaf: 2\n")
    f.write(f"- OOB RMSE: {oob_rmse:.4f}\n")
    f.write(f"- OOB R2: {rf.oob_score_:.4f}\n")
    f.write(f"- Test RMSE: {test_rmse:.4f}\n")
    f.write(f"- Test R2: {test_r2:.4f}\n")
    f.write("- OOB metrics use training rows not included in each tree's bootstrap sample.\n")
