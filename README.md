# Enterprise Revenue, Inventory & Dynamic Pricing AI

An end-to-end econometric price-elasticity and constrained profit-optimization engine built for retail, wholesale, and D2C businesses.

## Key Capabilities
- **Econometric Price Elasticity ($E_d$):** Estimates SKU-level price sensitivity using log-log Ridge regression across historical invoice data, competitor price benchmarks, and weekend seasonality.
- **Inventory-Constrained Optimization:** Adjusts pricing bounds dynamically based on warehouse stock coverage—protecting margins on low-stock items and accelerating cash recovery on overstocked SKUs.
- **Market-Basket Combo Bundler:** Identifies high-frequency co-purchased item pairs and computes margin-safe bundle pricing to boost Average Order Value (AOV).
- **Competitor War-Game & Custom Sandbox:** Allows business owners to simulate competitor price shocks (-20% to +20%) and test custom SKU prices against a 30-day cumulative gross profit forecast.

## Tech Stack
- **Modeling & Optimization:** Python, `scikit-learn`, `scipy.optimize`, `pandas`, `numpy`
- **Interactive Dashboard:** `Streamlit`, `Plotly`
- **Benchmark Dataset:** UCI Online Retail II Commercial Transaction Repository

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
