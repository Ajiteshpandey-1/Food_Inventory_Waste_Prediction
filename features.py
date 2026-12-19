import numpy as np
import pandas as pd

FIXED_HOLIDAYS = {(1, 26), (8, 15), (10, 2), (12, 25)}
FESTIVALS = {
    pd.Timestamp(d)
    for d in [
        "2025-03-14", "2025-10-20",   # Holi, Diwali 2025
        "2026-03-04", "2026-11-08",   # Holi, Diwali 2026
        "2027-03-22", "2027-10-29",
    ]
}

FEATURES = [
    "product_id", "dow", "month", "day", "is_weekend", "is_holiday",
    "temperature", "promo", "lag_7", "lag_14", "roll_7", "roll_28",
]


def holiday_flag(dates):
    flags = [
        int((d.month, d.day) in FIXED_HOLIDAYS or d.normalize() in FESTIVALS)
        for d in pd.to_datetime(dates)
    ]
    return np.array(flags)


def add_features(df):
    """Calendar features + lag features.

    Every lag is at least 7 days old, so the same function works for training and
    for a 7 to 14 day recursive forecast: the model never needs a value that
    would not be known on the forecast date (except predicted ones, by design).
    """
    df = df.sort_values(["product_id", "date"]).copy()
    d = df["date"]
    df["dow"] = d.dt.dayofweek
    df["month"] = d.dt.month
    df["day"] = d.dt.day
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_holiday"] = holiday_flag(d)

    g = df.groupby("product_id")["qty_sold"]
    df["lag_7"] = g.shift(7)
    df["lag_14"] = g.shift(14)
    df["roll_7"] = g.transform(lambda s: s.shift(7).rolling(7, min_periods=4).mean())
    df["roll_28"] = g.transform(lambda s: s.shift(7).rolling(28, min_periods=14).mean())
    return df
