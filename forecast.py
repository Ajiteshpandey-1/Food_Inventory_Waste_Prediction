"""Demand forecast -> batch level waste prediction -> reorder suggestions."""
import numpy as np
import pandas as pd
from sqlalchemy import text

from features import FEATURES, add_features

LEAD_DAYS = 1
Z_SERVICE = 1.28   # about 90% service level


def load_history(engine, days=90):
    last = pd.Timestamp(pd.read_sql("SELECT MAX(date) AS d FROM sales", engine)["d"].iloc[0])
    cutoff = (last - pd.Timedelta(days=days)).date().isoformat()
    sales = pd.read_sql(
        text("SELECT date, product_id, qty_sold, promo FROM sales WHERE date >= :c"),
        engine, params={"c": cutoff}, parse_dates=["date"])
    ctx = pd.read_sql("SELECT date, temperature FROM daily_context", engine, parse_dates=["date"])
    return sales, ctx


def load_batches(engine):
    q = """
        SELECT b.id AS batch_id, b.product_id, b.received_date, b.expiry_date, b.qty_remaining
        FROM batches b WHERE b.qty_remaining > 0
    """
    return pd.read_sql(q, engine, parse_dates=["received_date", "expiry_date"])


def forecast_demand(history, ctx, model, horizon=14):
    """Recursive multi-step forecast: each predicted day becomes a lag for later days."""
    last = history["date"].max()
    future_dates = pd.date_range(last + pd.Timedelta(days=1), periods=horizon)
    pids = sorted(history["product_id"].unique())

    future = pd.DataFrame([(d, p) for d in future_dates for p in pids],
                          columns=["date", "product_id"])
    future["qty_sold"] = np.nan
    future["promo"] = 0

    df = pd.concat([history, future], ignore_index=True).merge(ctx, on="date", how="left")
    month_temp = ctx.groupby(ctx["date"].dt.month)["temperature"].mean()
    df["temperature"] = df["temperature"].fillna(df["date"].dt.month.map(month_temp))
    df["qty_sold"] = df["qty_sold"].astype(float)

    for d in future_dates:
        feats = add_features(df)
        rows = feats[feats["date"] == d]
        pred = np.clip(model.predict(rows[FEATURES]), 0, None)
        df.loc[rows.index, "qty_sold"] = pred

    out = df[df["date"] >= future_dates[0]][["date", "product_id", "qty_sold"]]
    return out.rename(columns={"qty_sold": "forecast"}).reset_index(drop=True)


def predict_waste(batches, fc, products):
    """Walk forward day by day, selling oldest batches first (FIFO).

    Stock left in a batch at the end of its expiry day is predicted waste.
    """
    start = fc["date"].min()
    live = batches[batches["expiry_date"] >= start]
    names = products.set_index("id")
    rows = []

    for pid, grp in live.groupby("product_id"):
        demand = fc[fc["product_id"] == pid].set_index("date")["forecast"]
        stock = [dict(batch_id=r.batch_id, expiry=r.expiry_date, qty=float(r.qty_remaining),
                      start_qty=int(r.qty_remaining), waste=0.0)
                 for r in grp.sort_values("expiry_date").itertuples()]

        for day, dem in demand.items():
            need = float(dem)
            for b in stock:
                if b["expiry"] < day or b["qty"] <= 0:
                    continue
                take = min(b["qty"], need)
                b["qty"] -= take
                need -= take
                if need <= 1e-9:
                    break
            for b in stock:
                if b["expiry"] == day and b["qty"] > 0:
                    b["waste"] += b["qty"]
                    b["qty"] = 0.0

        for b in stock:
            rows.append(dict(
                batch_id=b["batch_id"], product_id=pid, product=names.loc[pid, "name"],
                qty_in_stock=b["start_qty"], expiry_date=b["expiry"],
                days_to_expiry=int((b["expiry"] - start).days),
                predicted_waste=round(b["waste"], 1),
                waste_value=round(b["waste"] * names.loc[pid, "unit_cost"], 0),
            ))

    out = pd.DataFrame(rows, columns=[
        "batch_id", "product_id", "product", "qty_in_stock", "expiry_date",
        "days_to_expiry", "predicted_waste", "waste_value"])
    share = out["predicted_waste"] / out["qty_in_stock"].clip(lower=1)
    out["risk"] = np.select([share >= 0.5, share >= 0.2, share > 0],
                            ["High", "Medium", "Low"], default="None")
    return out.sort_values(["predicted_waste"], ascending=False).reset_index(drop=True)


def reorder_plan(batches, fc, products, waste, residual_std, overall_std):
    rows = []
    for p in products.itertuples():
        days = LEAD_DAYS + min(p.shelf_life_days, 3)   # do not over-stock short-life items
        need = fc[(fc["product_id"] == p.id)].sort_values("date")["forecast"].head(days).sum()
        std = residual_std.get(str(p.id), overall_std)
        safety = Z_SERVICE * std * np.sqrt(days)
        on_hand = batches.loc[batches["product_id"] == p.id, "qty_remaining"].sum()
        will_waste = waste.loc[waste["product_id"] == p.id, "predicted_waste"].sum()
        sellable = on_hand - will_waste
        order = int(np.ceil(max(0.0, need + safety - sellable)))
        rows.append(dict(
            product=p.name, on_hand=int(on_hand), expected_waste=round(will_waste, 1),
            forecast_need=round(need, 1), safety_stock=round(safety, 1),
            suggested_order=order, order_cost=round(order * p.unit_cost, 0),
        ))
    return pd.DataFrame(rows)


def run_pipeline(engine, model, metrics, horizon=14):
    history, ctx = load_history(engine)
    fc = forecast_demand(history, ctx, model, horizon)
    products = pd.read_sql("SELECT * FROM products", engine)
    batches = load_batches(engine)
    waste = predict_waste(batches, fc, products)
    plan = reorder_plan(batches, fc, products, waste,
                        metrics["residual_std"], metrics["overall_residual_std"])
    return history, fc, products, batches, waste, plan
