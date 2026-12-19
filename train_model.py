"""Train the demand model and save it with its evaluation numbers."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from db import engine
from features import FEATURES, add_features

MODEL_DIR = Path(__file__).parent / "models"
TEST_DAYS = 60


def make_model():
    return HistGradientBoostingRegressor(
        loss="poisson",            # demand is a non-negative count
        learning_rate=0.05,
        max_iter=400,
        max_depth=6,
        min_samples_leaf=30,
        categorical_features=[FEATURES.index("product_id")],
        random_state=42,
    )


def main():
    sales = pd.read_sql("SELECT date, product_id, qty_sold, promo FROM sales",
                        engine, parse_dates=["date"])
    ctx = pd.read_sql("SELECT date, temperature FROM daily_context",
                      engine, parse_dates=["date"])
    df = add_features(sales.merge(ctx, on="date"))
    df = df.dropna(subset=["lag_14", "roll_28"])

    cutoff = df["date"].max() - pd.Timedelta(days=TEST_DAYS)
    train, test = df[df["date"] <= cutoff], df[df["date"] > cutoff]

    model = make_model().fit(train[FEATURES], train["qty_sold"])
    pred = np.clip(model.predict(test[FEATURES]), 0, None)
    err = test["qty_sold"] - pred

    mae = float(np.abs(err).mean())
    naive_mae = float(np.abs(test["qty_sold"] - test["lag_7"]).mean())
    wape = float(np.abs(err).sum() / test["qty_sold"].sum())
    naive_wape = float(np.abs(test["qty_sold"] - test["lag_7"]).sum() / test["qty_sold"].sum())

    per_product = (
        test.assign(abs_err=np.abs(err), pred=pred)
        .groupby("product_id")
        .agg(actual=("qty_sold", "sum"), abs_err=("abs_err", "sum"))
    )
    per_product["wape"] = per_product["abs_err"] / per_product["actual"]
    resid_std = err.groupby(test["product_id"]).std().to_dict()

    imp = permutation_importance(model, test[FEATURES], test["qty_sold"],
                                 n_repeats=5, random_state=42, scoring="neg_mean_absolute_error")
    importance = dict(sorted(zip(FEATURES, imp.importances_mean.round(4).tolist()),
                             key=lambda kv: -kv[1]))

    # final model uses all available data
    final = make_model().fit(df[FEATURES], df["qty_sold"])

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_DIR / "demand_model.joblib")
    metrics = {
        "test_days": TEST_DAYS,
        "mae": mae, "naive_mae": naive_mae,
        "wape": wape, "naive_wape": naive_wape,
        "per_product_wape": {str(k): float(v) for k, v in per_product["wape"].items()},
        "residual_std": {str(k): float(v) for k, v in resid_std.items()},
        "overall_residual_std": float(err.std()),
        "feature_importance": importance,
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"MAE   model={mae:.2f}  naive(lag_7)={naive_mae:.2f}")
    print(f"WAPE  model={wape:.1%}  naive(lag_7)={naive_wape:.1%}")
    print("top features:", list(importance)[:5])


if __name__ == "__main__":
    main()
