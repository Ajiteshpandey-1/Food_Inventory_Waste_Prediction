# AI Food Inventory & Waste Prediction System

Forecasts daily demand for perishable products, predicts which stock batches will expire
unsold, and suggests how much to reorder. Python, scikit-learn, PostgreSQL, Streamlit.

## How it works

1. **Data (PostgreSQL)**: products, daily sales, per-batch inventory with expiry dates, waste log, daily temperature.
2. **Demand model**: one global gradient boosting model (Poisson loss) for all products, using calendar,
   holiday, temperature, promotion and lagged-sales features. Evaluated on the last 60 days against a
   "same day last week" baseline.
3. **Waste prediction**: the demand forecast is run forward over each active batch, oldest stock sold first (FIFO).
   Units left on the expiry date are predicted waste, valued at cost.
4. **Reorder plan**: forecast over lead time + cover days + safety stock, minus stock expected to sell.
5. **Dashboard (Streamlit)**: overview KPIs, forecasts, risky batches, reorder plan, stock receiving form, model quality.

```
sales / batches / context --> features.py --> train_model.py --> demand_model.joblib
                                                    |
PostgreSQL --> forecast.py (14-day forecast -> FIFO waste simulation -> reorder) --> app.py
```

## Run it

```bash
docker compose up -d                  # PostgreSQL on localhost:5432 (or use your own server)
pip install -r requirements.txt
python generate_data.py --reset       # 2 years of simulated data
python train_model.py                 # trains and prints metrics
streamlit run app.py
```

Use another database with `DATABASE_URL`, e.g. `export DATABASE_URL=postgresql+psycopg2://user:pass@host:5432/dbname`.

## Files

| File | Purpose |
|---|---|
| `models.py` | table definitions (SQLAlchemy) |
| `generate_data.py` | simulates a store and loads it into the database |
| `features.py` | feature engineering shared by training and forecasting |
| `train_model.py` | time-based validation, baseline comparison, feature importance |
| `forecast.py` | recursive forecast, FIFO waste simulation, reorder logic |
| `app.py` | Streamlit dashboard |

## Known limitations

- Data is simulated. To use real data, load your own rows into the same five tables.
- Sales are capped by available stock, so demand during stock-outs is under-recorded.
- Forecast uses average monthly temperature for future days, not a weather forecast.
- Waste prediction covers current stock only, not orders that have not been placed yet.
