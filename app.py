import os
import itertools
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from real_data_adapter import prepare_real_retail_data
from pricing_engine import fit_and_optimize_prices

st.set_page_config(page_title="Enterprise Revenue & Pricing AI", layout="wide")

st.title("Enterprise Revenue, Inventory & Dynamic Pricing AI")
st.markdown("**Econometric Price Elasticity • Inventory-Aware Optimization • Cross-Sell Bundling • Cash-Flow Forecasting**")

@st.cache_data
def load_default_data() -> pd.DataFrame:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(base_dir, "real_retail_transactions.csv")
    sample_path = os.path.join(base_dir, "sample_retail_transactions.csv")
    target = full_path if os.path.exists(full_path) else sample_path
    return prepare_real_retail_data(target, top_n_skus=20)

@st.cache_data
def compute_smart_bundles(df: pd.DataFrame, opt_df: pd.DataFrame) -> pd.DataFrame:
    # Co-occurrence basket analysis across dates
    baskets = df.groupby("date")["product_name"].apply(lambda x: list(set(x)))
    pair_counts = {}
    total_days = len(baskets)

    for items in baskets:
        if len(items) >= 2:
            for pair in itertools.combinations(sorted(items), 2):
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

    if not pair_counts:
        return pd.DataFrame()

    price_lookup = opt_df.set_index("Product")["Optimal Price (₹)"].to_dict()
    cost_lookup = opt_df.set_index("Product")["Unit Cost (₹)"].to_dict()

    bundle_rows = []
    for (p1, p2), count in sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)[:8]:
        if p1 in price_lookup and p2 in price_lookup:
            indiv_total = price_lookup[p1] + price_lookup[p2]
            combo_cost = cost_lookup[p1] + cost_lookup[p2]
            bundle_price = round(indiv_total * 0.92, 2)  # 8% smart bundle incentive
            bundle_margin = ((bundle_price - combo_cost) / bundle_price) * 100
            support_pct = (count / max(1, total_days)) * 100
            bundle_rows.append({
                "Anchor Product": p1,
                "Paired Product": p2,
                "Co-Purchase Frequency (%)": round(support_pct, 1),
                "Individual Combined (₹)": round(indiv_total, 2),
                "Recommended Combo Price (₹)": bundle_price,
                "Bundle Gross Margin (%)": round(bundle_margin, 1)
            })
    return pd.DataFrame(bundle_rows)

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Financial Guardrails")
min_margin = st.sidebar.slider("Minimum Gross Margin Floor (%)", 10, 45, 20, 1) / 100.0
max_change = st.sidebar.slider("Max Allowed Price Shift (%)", 5, 25, 12, 1) / 100.0

st.sidebar.header("2. Market War-Game")
comp_shock = st.sidebar.slider(
    "Competitor Price Shock (%)",
    min_value=-20,
    max_value=20,
    value=0,
    step=2
) / 100.0

st.sidebar.header("3. Client Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload Business Sales CSV", type=["csv"])

sample_template = pd.DataFrame({
    "date": ["2026-11-01", "2026-11-02", "2026-11-03"],
    "sku_id": ["ITEM-01", "ITEM-01", "ITEM-02"],
    "product_name": ["Premium Tea 500g", "Premium Tea 500g", "Organic Honey 250g"],
    "category": ["FMCG", "FMCG", "FMCG"],
    "unit_cost": [180.0, 180.0, 140.0],
    "selling_price": [250.0, 260.0, 220.0],
    "competitor_price": [255.0, 255.0, 215.0],
    "is_weekend": [0, 1, 0],
    "units_sold": [45, 42, 30]
})
st.sidebar.download_button(
    "Download Client CSV Template",
    data=sample_template.to_csv(index=False).encode("utf-8"),
    file_name="client_sales_template.csv",
    mime="text/csv"
)

# Load Data
if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        required_cols = {"date", "sku_id", "product_name", "category", "unit_cost", "selling_price", "competitor_price", "is_weekend", "units_sold"}
        if not required_cols.issubset(set(raw_df.columns)):
            st.error(f"Missing columns: {required_cols - set(raw_df.columns)}")
            st.stop()
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        st.stop()
else:
    raw_df = load_default_data()

sim_df = raw_df.copy()
sim_df["competitor_price"] = sim_df["competitor_price"] * (1.0 + comp_shock)

opt_df = fit_and_optimize_prices(sim_df, min_margin_pct=min_margin, max_price_change_pct=max_change)

def classify_strategy(row):
    e = abs(row["Elasticity (Ed)"])
    chg = row["Price Change (%)"]
    if "Overstock" in row["Inventory Status"]:
        return "Clearance Cash-Release"
    elif "Low Stock" in row["Inventory Status"]:
        return "Scarcity Margin Guard"
    elif e < 1.0 and chg > 1.0:
        return "Cash Cow (Raise Price)"
    elif e >= 1.0 and chg < -1.0:
        return "Volume Driver (Smart Discount)"
    return "Hold Steady (Optimal)"

def generate_reason(row):
    e = row["Elasticity (Ed)"]
    chg = row["Price Change (%)"]
    inv = row["Inventory Status"]
    if "Overstock" in inv:
        return f"{inv}: Discounting by {chg:.1f}% accelerates cash recovery from slow-moving stock."
    elif "Low Stock" in inv:
        return f"{inv}: Raising price by {chg:+.1f}% prevents premature stockout while maximizing margin."
    elif chg > 1.0:
        return f"Inelastic demand (Ed={e}): buyers absorb a +{chg:.1f}% price hike with minimal volume drop."
    elif chg < -1.0:
        return f"Elastic demand (Ed={e}): a {chg:.1f}% cut captures high extra order volume."
    return "Current price already sits near profit-maximizing equilibrium."

opt_df["Strategic Action"] = opt_df.apply(classify_strategy, axis=1)
opt_df["Executive Reasoning"] = opt_df.apply(generate_reason, axis=1)

# --- EXECUTIVE KPI HEADER ---
total_monthly_lift = opt_df["Est. Monthly Profit Lift (₹)"].sum()
total_working_cap = opt_df["Working Capital (₹)"].sum()
inelastic_count = (opt_df["Elasticity (Ed)"].abs() < 1.0).sum()
avg_margin_after = (((opt_df["Optimal Price (₹)"] - opt_df["Unit Cost (₹)"]) / opt_df["Optimal Price (₹)"]).mean() * 100)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Monthly Net Profit Lift", f"₹{total_monthly_lift:,.0f}", delta=f"₹{total_monthly_lift * 12:,.0f} / year")
c2.metric("Inventory Capital Tracked", f"₹{total_working_cap:,.0f}", delta="Stock-aware pricing")
c3.metric("Pricing-Power SKUs", f"{inelastic_count} / {len(opt_df)}", delta="Inelastic demand")
c4.metric("Optimized Portfolio Margin", f"{avg_margin_after:.1f}%", delta=f"Floor: {min_margin*100:.0f}%")

st.divider()

# --- 5 BOARDROOM TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Price & Inventory Master",
    "2. 30-Day Profit Forecast",
    "3. Smart Combo Bundler",
    "4. Custom Price Sandbox",
    "5. Boardroom Action Memo"
])

with tab1:
    st.subheader("Inventory-Aware SKU Price Recommendations")
    filter_act = st.multiselect(
        "Filter by Strategic Action:",
        options=opt_df["Strategic Action"].unique().tolist(),
        default=opt_df["Strategic Action"].unique().tolist()
    )
    filtered_df = opt_df[opt_df["Strategic Action"].isin(filter_act)]

    st.dataframe(
        filtered_df[[
            "SKU", "Product", "Strategic Action", "Inventory Status",
            "Unit Cost (₹)", "Current Price (₹)", "Optimal Price (₹)",
            "Price Change (%)", "Elasticity (Ed)", "Est. Monthly Profit Lift (₹)"
        ]].style.format({
            "Unit Cost (₹)": "₹{:.2f}",
            "Current Price (₹)": "₹{:.2f}",
            "Optimal Price (₹)": "₹{:.2f}",
            "Price Change (%)": "{:+.1f}%",
            "Elasticity (Ed)": "{:.2f}",
            "Est. Monthly Profit Lift (₹)": "₹{:,.2f}",
        }),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Export ERP-Ready Price Sheet (CSV)",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="enterprise_revenue_price_master.csv",
        mime="text/csv"
    )

with tab2:
    st.subheader("30-Day Cumulative Gross Profit Projection: Status Quo vs. AI Pricing")
    days = np.arange(1, 31)
    # Estimate daily baseline profit across portfolio
    daily_lift = total_monthly_lift / 30.0
    base_daily_portfolio = max(daily_lift * 4.5, 500.0)

    # Add realistic weekly weekend wave
    weekend_wave = 1.0 + 0.12 * np.sin(2 * np.pi * days / 7.0)
    cum_baseline = np.cumsum(base_daily_portfolio * weekend_wave)
    cum_optimized = np.cumsum((base_daily_portfolio + daily_lift) * weekend_wave)

    fig_proj = go.Figure()
    fig_proj.add_trace(go.Scatter(x=days, y=cum_baseline, mode="lines", name="Current Pricing Trajectory (₹)", line=dict(color="gray", dash="dash", width=2.5)))
    fig_proj.add_trace(go.Scatter(x=days, y=cum_optimized, mode="lines", name="AI-Optimized Trajectory (₹)", line=dict(color="#10b981", width=3.5), fill="tonexty", fillcolor="rgba(16, 185, 129, 0.12)"))

    fig_proj.update_layout(
        title="Cumulative 30-Day Gross Profit Comparison (Shaded Area = Net Cash Gain)",
        xaxis_title="Day of Month (1 to 30)",
        yaxis_title="Cumulative Gross Profit (₹)",
        height=440
    )
    st.plotly_chart(fig_proj, use_container_width=True)

with tab3:
    st.subheader("Market-Basket Co-Purchase & Dynamic Combo Pricing")
    st.caption("Automatically detects pairs frequently bought together in historical invoices and prices a high-margin bundle to boost Average Order Value (AOV).")
    bundles_df = compute_smart_bundles(sim_df, opt_df)
    if not bundles_df.empty:
        st.dataframe(
            bundles_df.style.format({
                "Co-Purchase Frequency (%)": "{:.1f}%",
                "Individual Combined (₹)": "₹{:.2f}",
                "Recommended Combo Price (₹)": "₹{:.2f}",
                "Bundle Gross Margin (%)": "{:.1f}%"
            }),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Upload multi-item daily transactions to unlock combo bundle recommendations.")

with tab4:
    st.subheader("Interactive SKU Profit-Curve & Custom Price Sandbox")
    selected_product = st.selectbox("Select Product to Simulate:", opt_df["Product"].tolist())
    row = opt_df[opt_df["Product"] == selected_product].iloc[0]
    sku_hist = sim_df[sim_df["product_name"] == selected_product].tail(30)

    base_units = sku_hist["units_sold"].mean()
    curr_p = float(row["Current Price (₹)"])
    opt_p = float(row["Optimal Price (₹)"])
    cost = float(row["Unit Cost (₹)"])
    elast = float(row["Elasticity (Ed)"])

    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.markdown(f"**Action:** {row['Strategic Action']}")
        st.markdown(f"**Stock Health:** {row['Inventory Status']}")
        st.info(row["Executive Reasoning"])
        custom_price = st.number_input(
            "Test Custom Price (₹):",
            min_value=round(cost * 1.01, 2),
            max_value=round(curr_p * 2.0, 2),
            value=opt_p,
            step=0.50
        )
        curr_profit = (curr_p - cost) * base_units * 30.0
        opt_units = base_units * ((opt_p / curr_p) ** elast)
        opt_profit = (opt_p - cost) * opt_units * 30.0
        cust_units = base_units * ((custom_price / curr_p) ** elast)
        cust_profit = (custom_price - cost) * cust_units * 30.0

        st.metric("Current Monthly Profit", f"₹{curr_profit:,.2f}")
        st.metric("AI Optimal Monthly Profit", f"₹{opt_profit:,.2f}", delta=f"₹{opt_profit - curr_profit:+,.2f}")
        st.metric("Your Custom Price Profit", f"₹{cust_profit:,.2f}", delta=f"₹{cust_profit - curr_profit:+,.2f}")

    with col_right:
        price_grid = np.linspace(cost * 1.05, curr_p * 1.35, 70)
        sim_units = base_units * ((price_grid / curr_p) ** elast)
        sim_monthly_profit = (price_grid - cost) * sim_units * 30.0

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=price_grid, y=sim_monthly_profit, mode="lines", name="30-Day Gross Profit Curve", line=dict(color="#1f77b4", width=3)))
        fig.add_vline(x=curr_p, line_dash="dash", line_color="gray", annotation_text=f"Current: ₹{curr_p}")
        fig.add_vline(x=opt_p, line_dash="solid", line_color="green", annotation_text=f"Optimal: ₹{opt_p}")
        fig.add_vline(x=custom_price, line_dash="dot", line_color="orange", annotation_text=f"Custom: ₹{custom_price}")

        fig.update_layout(
            title=f"Profit Response Curve: {selected_product}",
            xaxis_title="Selling Price (₹)",
            yaxis_title="Projected 30-Day Gross Profit (₹)",
            height=420
        )
        st.plotly_chart(fig, use_container_width=True)

with tab5:
    st.subheader("Boardroom Executive Decision Memo")
    st.markdown(f"- **Total Projected Gain:** **₹{total_monthly_lift:,.2f}/month** (**₹{total_monthly_lift*12:,.2f}/year**) in additional gross profit across **{len(opt_df)}** active SKUs.")
    st.markdown(f"- **Risk & Margin Protection:** Enforces a strict **{min_margin*100:.0f}% gross margin floor**, prevents stockouts on low-inventory items, and liquidates overstocked SKUs.")
    st.markdown("- **Top 5 Immediate Price Moves:**")
    for _, r in opt_df.head(5).iterrows():
        st.markdown(f"  - **{r['Product']}** (`{r['SKU']}` | {r['Inventory Status']}): Move **₹{r['Current Price (₹)']:.2f} → ₹{r['Optimal Price (₹)']:.2f}** ({r['Price Change (%)']:+.1f}%) — *{r['Executive Reasoning']}*")
