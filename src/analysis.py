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


# ---------------------------------------------------------------------------
# Task 7: exploratory analysis on the (imputed) training set
# ---------------------------------------------------------------------------
from scipy import stats

CORR_FEATURES = ["items", "order_value_inr", "distance_km",
                 "prep_time_min", "rider_load", "promo_used"]
CANON_CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]


def skew_table(train):
    """Skewness of delivery_time_min and order_value_inr before and after log1p."""
    rows = []
    for c in ["delivery_time_min", "order_value_inr"]:
        x = train[c].to_numpy(dtype=float)
        rows.append({"column": c,
                     "skew_raw": float(stats.skew(x)),
                     "skew_log1p": float(stats.skew(np.log1p(x)))})
    return pd.DataFrame(rows)


def correlation_table(train):
    """Pearson correlation of each numeric feature with delivery_time_min, sorted by |r|."""
    corr = train[CORR_FEATURES].corrwith(train["delivery_time_min"])
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
    return corr.rename("pearson_r").to_frame().rename_axis("feature")


def data_quality_table(raw, clean):
    """One row per quality dimension, with counts computed from the data."""
    d = raw.drop_duplicates()
    n_items0 = int((d["items"] == 0).sum())
    n_negdist = int((d["distance_km"] < 0).sum())
    n_missing = int(d[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()
                    + d["weather"].isna().sum() + (d["weather"] == "NA").sum())
    n_na_text = int((d["weather"] == "NA").sum())
    n_city = int((~d["city"].isin(CANON_CITIES)).sum())
    n_dayfirst = int((~d["order_ts"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}")).sum())
    n_text_val = int(d["order_value_inr"].astype(str).str.startswith("INR").sum())
    lo, hi = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
    n_time = int(((clean["order_ts"] < lo) | (clean["order_ts"] > hi)).sum())
    return pd.DataFrame([
        {"dimension": "accuracy",
         "defect": f"impossible values: items equal to 0 ({n_items0} rows) and negative distance_km ({n_negdist} rows)",
         "rows_affected": n_items0 + n_negdist,
         "fixed_by": "cleaning step 4 (rows removed)"},
        {"dimension": "completeness",
         "defect": f"missing distance_km, prep_time_min, rider_load, weather, and the text NA in weather ({n_na_text} rows)",
         "rows_affected": n_missing,
         "fixed_by": "step 2 (NA to missing) then training-only imputation (task 4)"},
        {"dimension": "consistency",
         "defect": f"city case, spaces and Bangalore spelling; also {n_dayfirst} day-first dates and {n_text_val} order values stored as INR text",
         "rows_affected": n_city,
         "fixed_by": "step 2 (city) and step 3 (dates and values)"},
        {"dimension": "timeliness",
         "defect": "timestamps outside 2026-01-01 to 2026-04-30 or in the future",
         "rows_affected": n_time,
         "fixed_by": "none needed (0 found, checked by assertion)"},
    ])


# ---------------------------------------------------------------------------
# Task 8: hypothesis tests on the imputed training set
# ---------------------------------------------------------------------------
ALPHA = 0.05


def _decide(p, reject_msg, keep_msg):
    return ("Reject H0: " + reject_msg) if p < ALPHA else ("Fail to reject H0: " + keep_msg)


def run_hypothesis_tests(train, seed=42):
    res = {}
    t = train["delivery_time_min"]

    # i. normality (Shapiro-Wilk, 500 rows each) then t-test or Mann-Whitney U
    clear = train.loc[train["weather"] == "clear", "delivery_time_min"].sample(500, random_state=seed)
    rain = train.loc[train["weather"] == "rain", "delivery_time_min"].sample(500, random_state=seed)
    sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
    normal = bool(sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA)
    if normal:
        r = stats.ttest_ind(clear, rain, equal_var=False)
        name = "Welch independent two-sample t-test"
    else:
        r = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        name = "Mann-Whitney U test"
    res["t1"] = {
        "test": name, "stat": float(r.statistic), "p": float(r.pvalue),
        "h0": "mean delivery time is the same in clear and rain weather",
        "h1": "mean delivery time differs between clear and rain weather",
        "shapiro_clear": (float(sw_c.statistic), float(sw_c.pvalue)),
        "shapiro_rain": (float(sw_r.statistic), float(sw_r.pvalue)),
        "normal": normal,
        "clear_mean": float(clear.mean()), "rain_mean": float(rain.mean()),
        "decision": _decide(r.pvalue,
                            "rain changes delivery time, so ETA estimates should be weather-aware.",
                            "no evidence that rain changes delivery time in this sample."),
    }

    # ii. one-way ANOVA across cities, or Kruskal-Wallis if normality failed in (i)
    groups = [g["delivery_time_min"].to_numpy() for _, g in train.groupby("city")]
    if normal:
        r2 = stats.f_oneway(*groups)
        name2 = "one-way ANOVA"
    else:
        r2 = stats.kruskal(*groups)
        name2 = "Kruskal-Wallis test"
    res["t2"] = {
        "test": name2, "stat": float(r2.statistic), "p": float(r2.pvalue),
        "h0": "delivery time has the same distribution (mean) in all five cities",
        "h1": "at least one city differs in delivery time",
        "decision": _decide(r2.pvalue,
                            "cities differ, so ETA and staffing decisions should be city-specific.",
                            "no evidence of city differences, so one ETA policy can serve all cities."),
    }

    # iii. chi-square test of independence: payment_mode vs cancelled
    ct = pd.crosstab(train["payment_mode"], train["cancelled"])
    chi2, p3, dof, expected = stats.chi2_contingency(ct)
    res["t3"] = {
        "test": "chi-square test of independence", "stat": float(chi2), "p": float(p3),
        "dof": int(dof), "observed": ct,
        "expected": pd.DataFrame(expected, index=ct.index, columns=ct.columns),
        "h0": "payment_mode and cancelled are independent",
        "h1": "payment_mode and cancelled are associated",
        "decision": _decide(p3,
                            "cancellation rates differ by payment mode, so payment mode is worth watching in the risk model.",
                            "no evidence that cancellation depends on payment mode."),
    }

    # iv. 95% confidence interval for the mean delivery time
    n, mean, sd = len(t), float(t.mean()), float(t.std(ddof=1))
    half = 1.96 * sd / np.sqrt(n)
    res["ci"] = {"n": n, "mean": mean, "sd": sd, "half": half,
                 "low": mean - half, "high": mean + half}
    return res
