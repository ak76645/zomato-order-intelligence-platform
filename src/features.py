import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "items", "order_value_inr", "distance_km",
    "prep_time_min", "rider_load", "promo_used",
    "order_hour", "order_weekday", "is_weekend"
]

CATEGORICAL = ["city", "weather", "payment_mode", "distance_band"]


def build_features(df, freq_counts=None):
    X = df.copy()
    ts = pd.to_datetime(X["order_ts"], format="mixed", dayfirst=True, errors="coerce")
    X["order_hour"] = ts.dt.hour
    X["order_weekday"] = ts.dt.dayofweek
    X["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(float)
    X["distance_band"] = pd.cut(
        pd.to_numeric(X["distance_km"], errors="coerce"),
        bins=[-float("inf"), 2, 5, float("inf")],
        labels=["short", "medium", "long"]
    ).astype("object")
    return X[NUMERIC + CATEGORICAL]


def get_freq_counts(df):
    return {}


def make_preprocessor(linear=True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if linear:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            drop="first" if linear else None,
            sparse_output=False
        ))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])


def make_eta_preprocessing(freq_counts=None, linear=True):
    return make_preprocessor(linear=linear)


def load_split():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    return train, test
