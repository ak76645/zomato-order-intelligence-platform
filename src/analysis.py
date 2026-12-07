"""Part A analysis helpers: merge, groupby tables, NumPy recomputation, markdown output."""
import numpy as np
import pandas as pd


def md_table(df, digits=4, index=True):
    """Render a DataFrame as a Markdown table (no extra dependencies)."""
    d = df.reset_index() if index else df.copy()
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        cells = [f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
                 for v in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def merge_train(train_path="data/train_imputed.csv",
                rest_path="data/restaurants.csv",
                cust_path="data/customers.csv"):
    """Left-join restaurants then customers onto the imputed training set (task 5)."""
    train = pd.read_csv(train_path)
    rest = pd.read_csv(rest_path)
    cust = pd.read_csv(cust_path).drop(columns=["city"])  # avoid a duplicate city column
    m = train.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
    m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
    assert not (m["_merge_restaurant"] == "left_only").any(), "unmatched restaurant rows"
    assert not (m["_merge_customer"] == "left_only").any(), "unmatched customer rows"
    return m


def city_weather_table(m):
    """(a) mean delivery time, order count and cancellation rate by city and weather."""
    return (m.groupby(["city", "weather"])
              .agg(mean_delivery_min=("delivery_time_min", "mean"),
                   orders=("order_id", "count"),
                   cancel_rate=("cancelled", "mean"))
              .reset_index())


def pct_over_60_pandas(m):
    """(b) percentage of orders per city with delivery_time_min above 60."""
    return m.groupby("city")["delivery_time_min"].apply(lambda s: (s > 60).mean() * 100)


def mean_matrix_pandas(m):
    """5 x 3 matrix of mean delivery time by city and weather."""
    return m.pivot_table(index="city", columns="weather",
                         values="delivery_time_min", aggfunc="mean")


# ---------------- Task 6: NumPy only, no loops over rows ----------------
def numpy_pct_over_60(delivery, city):
    cities = np.unique(city)
    city_mask = city[None, :] == cities[:, None]          # (cities, n)
    over = delivery > 60
    pct = (city_mask & over[None, :]).sum(axis=1) / city_mask.sum(axis=1) * 100
    return cities, pct


def numpy_mean_matrix(delivery, city, weather):
    cities, weathers = np.unique(city), np.unique(weather)
    city_mask = city[None, :] == cities[:, None]          # (5, n)
    wx_mask = weather[None, :] == weathers[:, None]       # (3, n)
    cell = city_mask[:, None, :] & wx_mask[None, :, :]    # (5, 3, n)
    sums = (cell * delivery).sum(axis=2)
    counts = cell.sum(axis=2)
    return cities, weathers, sums / counts
