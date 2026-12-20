from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import build_features, load_split

TARGET = "cancelled"
NUMERIC = [
    "items", "order_value_inr", "distance_km",
    "promo_used", "order_hour", "order_weekday", "is_weekend"
]
CATEGORICAL = ["city", "weather", "payment_mode", "distance_band"]

BATCH_SIZE = 128
MAX_EPOCHS = 100
PATIENCE = 10
RANDOM_STATE = 42


class CancellationNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


def make_preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])


def main():
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print("Using device:", device)

    train, test = load_split()
    train = train.dropna(subset=[TARGET]).copy()
    test = test.dropna(subset=[TARGET]).copy()

    X_train = build_features(train).drop(
        columns=["prep_time_min", "rider_load"]
    )
    X_test = build_features(test).drop(
        columns=["prep_time_min", "rider_load"]
    )
    y_train = train[TARGET].astype(int).to_numpy()
    y_test = test[TARGET].astype(int).to_numpy()

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )

    preprocessor = make_preprocessor()
    X_fit = preprocessor.fit_transform(X_fit)
    X_val = preprocessor.transform(X_val)
    X_test = preprocessor.transform(X_test)

    def dense_float32(values):
        if hasattr(values, "toarray"):
            values = values.toarray()
        return np.asarray(values, dtype=np.float32)

    X_fit = dense_float32(X_fit)
    X_val = dense_float32(X_val)
    X_test = dense_float32(X_test)

    def make_loader(features, labels, shuffle=False, drop_last=False):
        dataset = TensorDataset(
            torch.from_numpy(features),
            torch.from_numpy(labels.astype(np.float32)),
        )
        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            drop_last=drop_last,
        )

    train_loader = make_loader(
        X_fit, y_fit, shuffle=True, drop_last=True
    )
    val_loader = make_loader(X_val, y_val)

    model = CancellationNet(X_fit.shape[1]).to(device)

    positives = float(y_fit.sum())
    negatives = float(len(y_fit) - positives)
    pos_weight = torch.tensor(
        [negatives / positives], dtype=torch.float32, device=device
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    print("Training rows:", len(X_fit))
    print("Validation rows:", len(X_val))
    print("Test rows:", len(X_test))
    print("Input features:", X_fit.shape[1])

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss_total = 0.0
        train_count = 0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item() * len(labels)
            train_count += len(labels)

        model.eval()
        val_loss_total = 0.0
        val_count = 0

        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                labels = labels.to(device)
                loss = criterion(model(features), labels)
                val_loss_total += loss.item() * len(labels)
                val_count += len(labels)

        train_loss = train_loss_total / train_count
        val_loss = val_loss_total / val_count
        scheduler.step(val_loss)

        if val_loss < best_val_loss - 0.0001:
            best_val_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"train loss {train_loss:.4f} | "
                f"validation loss {val_loss:.4f}"
            )

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping at epoch:", epoch)
            break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        test_tensor = torch.from_numpy(X_test).to(device)
        probabilities = (
            torch.sigmoid(model(test_tensor)).cpu().numpy()
        )

    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
    }

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "cancellation_neural.pt"

    torch.save({
        "state_dict": best_state,
        "input_dim": X_fit.shape[1],
        "feature_names": list(preprocessor.get_feature_names_out()),
        "best_validation_loss": best_val_loss,
        "device_used": str(device),
    }, model_path)

    joblib.dump(
        preprocessor,
        model_dir / "cancellation_neural_preprocessor.joblib",
    )

    report_path = Path("reports/partB_cancellation_model.md")
    with report_path.open("a", encoding="utf-8") as report:
        report.write("\n\n## PyTorch Neural-Network Challenger\n")
        report.write(
            "- Architecture: 128 and 64 hidden units with batch "
            "normalization, ReLU and dropout.\n"
        )
        report.write("- Optimizer: Adam; loss: weighted binary cross-entropy.\n")
        report.write(
            "- Learning-rate scheduler: ReduceLROnPlateau; "
            "early stopping based on validation loss.\n"
        )
        report.write(
            f"- Device: {device}; best validation loss: "
            f"{best_val_loss:.4f}.\n\n"
        )
        report.write("| Test metric | Value |\n|---|---:|\n")
        for name, value in metrics.items():
            report.write(f"| {name} | {value:.4f} |\n")
        report.write(
            "\nSaved model: `models/cancellation_neural.pt`\n"
        )
        report.write(
            "Saved preprocessing: "
            "`models/cancellation_neural_preprocessor.joblib`\n"
        )

    print("\nNeural challenger test metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print("\nSaved:", model_path)
    print("Saved preprocessing: models/cancellation_neural_preprocessor.joblib")
    print("Updated:", report_path)


if __name__ == "__main__":
    main()
