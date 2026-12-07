"""Cleaning functions for the Zomato order intelligence project."""
import numpy as np
import pandas as pd

RAW_PATH = "data/orders.csv"
CITY_MAP = {"Bangalore": "Bengaluru"}
COUNT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def load_raw(path=RAW_PATH):
    """Load the raw file. keep_default_na=False keeps the text 'NA' until step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _missing_cells(df):
    """Total missing cells across the four columns named in the brief."""
    return int(df[COUNT_COLS].isna().sum().sum())


def _log(log, step, df):
    log.append({"step": step, "rows": len(df), "missing_cells": _missing_cells(df)})


def clean_orders(df, return_log=False):
    """Apply the four cleaning steps in the required order.

    1. remove exact duplicate rows (keep first)
    2. standardise strings (city, weather NA -> NaN)
    3. correct types (order_value_inr float, order_ts datetime)
    4. remove impossible values (items == 0, distance_km < 0)
    """
    log = []
    df = df.copy()
    _log(log, "raw", df)

    # Step 1: exact duplicates
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "after step 1 (duplicates)", df)

    # Step 2: standardise strings
    df["city"] = (
        df["city"].astype(str).str.strip().str.title().replace(CITY_MAP)
    )
    df["weather"] = df["weather"].replace("NA", np.nan)
    _log(log, "after step 2 (strings)", df)

    # Step 3: correct types
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    ts = df["order_ts"].astype(str).str.strip()
    iso = ts.str.match(r"^\d{4}-\d{2}-\d{2}")
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed[iso] = pd.to_datetime(ts[iso], format="%Y-%m-%d %H:%M")
    parsed[~iso] = pd.to_datetime(ts[~iso], format="%d/%m/%Y %H:%M")
    df["order_ts"] = parsed
    _log(log, "after step 3 (types)", df)

    # Step 4: impossible values
    df = df[(df["items"] > 0)].copy()
    df = df[~(df["distance_km"] < 0)].reset_index(drop=True)
    _log(log, "after step 4 (impossible)", df)

    return (df, log) if return_log else df
