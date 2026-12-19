"""Create tables and fill them with two years of simulated store data.

The simulation also runs a simple (slightly wasteful) ordering policy, so that
batches and waste history look like what a real store would have.
"""
import argparse
from datetime import timedelta, date

import numpy as np
import pandas as pd
from sqlalchemy import text

from db import engine
from features import holiday_flag
from models import Base

# name, category, shelf_life, cost, price, base_demand, temp_effect, weekend_boost
PRODUCTS = [
    ("Milk 1L", "Dairy", 3, 48, 56, 120, 0.05, 0.10),
    ("Curd 400g", "Dairy", 5, 30, 40, 70, 0.25, 0.05),
    ("Paneer 200g", "Dairy", 7, 70, 90, 40, -0.05, 0.25),
    ("Bread", "Bakery", 4, 28, 40, 90, 0.00, 0.15),
    ("Eggs (6)", "Poultry", 12, 42, 55, 60, 0.00, 0.10),
    ("Tomato 1kg", "Produce", 6, 22, 35, 80, -0.10, 0.10),
    ("Spinach bunch", "Produce", 3, 8, 15, 50, -0.15, 0.20),
    ("Banana dozen", "Produce", 4, 40, 60, 55, 0.10, 0.15),
    ("Chicken 500g", "Meat", 3, 110, 150, 45, 0.00, 0.35),
    ("Fruit salad box", "Ready-to-eat", 2, 60, 99, 25, 0.30, 0.30),
    ("Lassi bottle", "Beverage", 7, 18, 30, 65, 0.45, 0.10),
]


def simulate(days, seed=42):
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(date.today() - timedelta(days=1))
    dates = pd.date_range(end=end, periods=days)

    doy = dates.dayofyear.values
    temps = 27 + 9 * np.sin(2 * np.pi * (doy - 50) / 365) + rng.normal(0, 2, len(dates))
    context = pd.DataFrame({"date": dates.date, "temperature": temps.round(1)})
    holiday = holiday_flag(dates)

    products, sales, batches, waste = [], [], [], []
    batch_id = 0

    for pid, (name, cat, shelf, cost, price, base, t_eff, wk_eff) in enumerate(PRODUCTS, start=1):
        products.append(dict(id=pid, name=name, category=cat, shelf_life_days=shelf,
                             unit_cost=cost, unit_price=price))
        stock = []
        for i, d in enumerate(dates):
            promo = int(rng.random() < 0.08)
            mean = (
                base
                * (1 + wk_eff * (d.dayofweek >= 5))
                * (1 + t_eff * (temps[i] - 27) / 10)
                * (1.35 if holiday[i] else 1.0)
                * (1.30 if promo else 1.0)
                * (1 + 0.0004 * i)
            )
            demand = int(rng.poisson(max(mean, 0.5)))
            day = d.date()

            # morning delivery: order up to a noisy multiple of expected demand
            on_hand = sum(b["qty_remaining"] for b in stock)
            target = mean * min(shelf, 4) * rng.uniform(0.9, 1.7)
            order = int(max(0, target - on_hand))
            if order > 0:
                batch_id += 1
                b = dict(id=batch_id, product_id=pid, received_date=day,
                         expiry_date=day + timedelta(days=shelf),
                         qty_received=order, qty_remaining=order)
                batches.append(b)
                stock.append(b)

            # sell oldest stock first
            need, sold = demand, 0
            for b in sorted(stock, key=lambda x: x["expiry_date"]):
                take = min(b["qty_remaining"], need)
                b["qty_remaining"] -= take
                need -= take
                sold += take
                if need == 0:
                    break
            sales.append(dict(date=day, product_id=pid, qty_sold=sold, promo=promo))

            # whatever is left on its last day is thrown away
            for b in stock:
                if b["expiry_date"] <= day and b["qty_remaining"] > 0:
                    waste.append(dict(date=day, product_id=pid, batch_id=b["id"],
                                      qty_wasted=b["qty_remaining"], reason="expired"))
                    b["qty_remaining"] = 0
            stock = [b for b in stock if b["qty_remaining"] > 0]

    return (pd.DataFrame(products), context, pd.DataFrame(sales),
            pd.DataFrame(batches), pd.DataFrame(waste))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--reset", action="store_true", help="drop and recreate all tables")
    args = ap.parse_args()

    if args.reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    with engine.connect() as conn:
        if conn.execute(text("SELECT COUNT(*) FROM products")).scalar():
            raise SystemExit("Tables already contain data. Re-run with --reset to rebuild.")

    products, context, sales, batches, waste = simulate(args.days)
    for name, frame in [("products", products), ("daily_context", context), ("sales", sales),
                        ("batches", batches), ("waste_log", waste)]:
        frame.to_sql(name, engine, if_exists="append", index=False, chunksize=2000)

    if engine.dialect.name == "postgresql":
        # explicit ids were inserted, so move the serial counters forward
        with engine.begin() as conn:
            for table in ("products", "batches"):
                conn.execute(text(
                    f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                    f"(SELECT MAX(id) FROM {table}))"))

    print(f"products={len(products)} sales={len(sales)} batches={len(batches)} waste_rows={len(waste)}")
    wasted = waste.merge(products, left_on="product_id", right_on="id")
    print("total waste value:", round((wasted.qty_wasted * wasted.unit_cost).sum()))


if __name__ == "__main__":
    main()
