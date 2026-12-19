import json
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import text

from db import engine
from forecast import run_pipeline

BASE = Path(__file__).parent
HORIZON = 14

st.set_page_config(page_title="Food Inventory & Waste Prediction", layout="wide")

@st.cache_resource
def load_model():
    model_path = BASE / "models" / "demand_model.joblib"
    if not model_path.exists():
        return None, None
    return joblib.load(model_path), json.loads((BASE / "models" / "metrics.json").read_text())

@st.cache_data(ttl=120)
def pipeline():
    model, metrics = load_model()
    return run_pipeline(engine, model, metrics, HORIZON)

@st.cache_data(ttl=120)
def waste_history():
    q = """SELECT w.date, w.qty_wasted, p.name AS product, p.unit_cost
           FROM waste_log w JOIN products p ON p.id = w.product_id"""
    df = pd.read_sql(q, engine, parse_dates=["date"])
    df["value"] = df["qty_wasted"] * df["unit_cost"]
    return df

model, metrics = load_model()
if model is None:
    st.error("No trained model found. Run `python train_model.py` first.")
    st.stop()

history, fc, products, batches, waste, plan = pipeline()
page = st.sidebar.radio("View", ["Overview", "Demand forecast", "Waste risk",
                                 "Reorder plan", "Receive stock", "Model performance"])
st.sidebar.caption(f"Data up to {history['date'].max():%d %b %Y}")
if st.sidebar.button("Refresh data"):
    st.cache_data.clear()
    st.rerun()

st.title("Food Inventory & Waste Prediction")

if page == "Overview":
    wh = waste_history()
    last_30 = wh[wh["date"] > wh["date"].max() - pd.Timedelta(days=30)]
    stock_value = (batches.merge(products, left_on="product_id", right_on="id")
                   .eval("qty_remaining * unit_cost").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stock value on hand", f"Rs {stock_value:,.0f}")
    c2.metric("Waste cost, last 30 days", f"Rs {last_30['value'].sum():,.0f}")
    c3.metric("Predicted waste on current stock", f"Rs {waste['waste_value'].sum():,.0f}")
    c4.metric("Batches at risk", int((waste["risk"].isin(["High", "Medium"])).sum()))

    left, right = st.columns(2)
    with left:
        st.subheader("Predicted waste by product (Rs)")
        by_prod = waste.groupby("product")["waste_value"].sum().sort_values(ascending=False)
        st.bar_chart(by_prod)
    with right:
        st.subheader("Weekly waste cost, last 12 weeks (Rs)")
        weekly = wh.set_index("date")["value"].resample("W").sum().tail(12)
        st.line_chart(weekly)

elif page == "Demand forecast":
    name = st.selectbox("Product", products["name"])
    pid = int(products.loc[products["name"] == name, "id"].iloc[0])
    past = history[history["product_id"] == pid].set_index("date")["qty_sold"].tail(30)
    future = fc[fc["product_id"] == pid].set_index("date")["forecast"]
    chart = pd.concat([past.rename("Actual sales"), future.rename("Forecast")], axis=1)
    st.line_chart(chart)
    st.caption(f"Forecast for the next {HORIZON} days is generated recursively from the last 90 days of sales.")
    st.dataframe(future.round(1).rename("forecast units").to_frame(), width="stretch")

elif page == "Waste risk":
    st.write("Each active batch is run forward through the demand forecast, oldest stock sold first. "
             "Units still unsold on the expiry date count as predicted waste.")
    levels = st.multiselect("Risk level", ["High", "Medium", "Low", "None"], default=["High", "Medium", "Low"])
    view = waste[waste["risk"].isin(levels)].drop(columns=["product_id"])
    st.dataframe(view, width="stretch", hide_index=True)
    if (waste["risk"] != "None").any():
        st.info("Typical actions: move high-risk batches to the front, run a discount, "
                "or transfer / donate before expiry.")

elif page == "Reorder plan":
    st.write(f"Order = forecast demand over lead time + cover period + safety stock "
             f"(about 90% service level), minus stock we expect to actually sell.")
    st.dataframe(plan, width="stretch", hide_index=True)
    st.metric("Total suggested purchase", f"Rs {plan['order_cost'].sum():,.0f}")

elif page == "Receive stock":
    st.write("Add a new delivery. Expiry defaults to received date plus the product's shelf life.")
    with st.form("receive"):
        name = st.selectbox("Product", products["name"])
        row = products[products["name"] == name].iloc[0]
        qty = st.number_input("Quantity received", min_value=1, value=50, step=1)
        received = st.date_input("Received on", value=history["date"].max().date() + timedelta(days=1))
        submitted = st.form_submit_button("Save batch")
    if submitted:
        expiry = received + timedelta(days=int(row["shelf_life_days"]))
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO batches (product_id, received_date, expiry_date, qty_received, qty_remaining) "
                "VALUES (:p, :r, :e, :q, :q)"),
                {"p": int(row["id"]), "r": received, "e": expiry, "q": int(qty)})
        st.cache_data.clear()
        st.success(f"Saved {qty} x {name}, expires {expiry:%d %b %Y}.")

    st.subheader("Current batches")
    current = batches.merge(products[["id", "name"]], left_on="product_id", right_on="id")
    st.dataframe(current[["batch_id", "name", "received_date", "expiry_date", "qty_remaining"]]
                 .sort_values("expiry_date"), width="stretch", hide_index=True)

else:
    c1, c2, c3 = st.columns(3)
    c1.metric("WAPE (model)", f"{metrics['wape']:.1%}")
    c2.metric("WAPE (same day last week)", f"{metrics['naive_wape']:.1%}")
    c3.metric("Hold-out period", f"last {metrics['test_days']} days")

    left, right = st.columns(2)
    with left:
        st.subheader("Error by product (WAPE)")
        names = products.set_index("id")["name"]
        per = pd.Series({names[int(k)]: v for k, v in metrics["per_product_wape"].items()})
        st.bar_chart(per.sort_values())
    with right:
        st.subheader("Permutation feature importance")
        st.bar_chart(pd.Series(metrics["feature_importance"]))
    st.caption("WAPE = sum of absolute errors / sum of actual sales. Lower is better.")
