from pathlib import Path
import hashlib
import joblib

from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline

from src.features import build_features, make_eta_preprocessing, load_split

train, test = load_split()
train = train.dropna(subset=["delivery_time_min"]).copy()

X_train = build_features(train)
y_train = train["delivery_time_min"].astype(float)

pipeline = Pipeline([
    ("preprocessor", make_eta_preprocessing(linear=True)),
    ("model", Lasso(alpha=0.01, max_iter=20000))
])

pipeline.fit(X_train, y_train)

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

model_path = model_dir / "eta_pipeline.joblib"
joblib.dump(pipeline, model_path)

sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

print("ETA MODEL SAVED")
print("Model:", model_path)
print("Size (MB):", round(model_path.stat().st_size / (1024 * 1024), 3))
print("SHA-256:", sha256)
print("Training rows:", len(train))
print("Features:", len(X_train.columns))
