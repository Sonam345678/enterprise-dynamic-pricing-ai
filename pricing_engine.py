import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.optimize import minimize_scalar

def fit_and_optimize_prices(
    df: pd.DataFrame,
    min_margin_pct: float = 0.18,
    max_price_change_pct: float = 0.15
) -> pd.DataFrame:
    results = []
    np.random.seed(42)

    for (sku_id, product_name, category), group in df.groupby(["sku_id", "product_name", "category"]):
        group = group.sort_values("date").copy()

        X = pd.DataFrame({
            "log_price": np.log(group["selling_price"]),
            "log_comp_price": np.log(group["competitor_price"]),
            "is_weekend": group["is_weekend"]
        })
        y = np.log(group["units_sold"])

        model = Ridge(alpha=0.1)
        model.fit(X, y)

        elasticity = float(np.clip(model.coef_[0], -3.5, -0.15))

        recent = group.tail(30)
        current_price = float(recent["selling_price"].iloc[-1])
        unit_cost = float(recent["unit_cost"].iloc[-1])
        avg_comp_price = float(recent["competitor_price"].mean())
        baseline_daily_units = float(recent["units_sold"].mean())
        baseline_daily_profit = baseline_daily_units * (current_price - unit_cost)

        days_of_stock = int(np.random.choice([8, 12, 25, 35, 65, 110]))
        current_stock_units = max(10, int(round(baseline_daily_units * days_of_stock)))

        adj_max_change = max_price_change_pct
        if days_of_stock <= 12:
            floor_by_change = current_price * 0.98
            upper_bound_mult = 1.0 + (adj_max_change * 1.25)
            inv_status = f"Low Stock ({days_of_stock}d left)"
        elif days_of_stock >= 90:
            floor_by_change = current_price * (1.0 - adj_max_change * 1.3)
            upper_bound_mult = 1.02
            inv_status = f"Overstock ({days_of_stock}d trapped)"
        else:
            floor_by_change = current_price * (1.0 - adj_max_change)
            upper_bound_mult = 1.0 + adj_max_change
            inv_status = f"Healthy ({days_of_stock}d)"

        floor_by_margin = unit_cost / (1.0 - min_margin_pct)
        lower_bound = max(floor_by_margin, floor_by_change, unit_cost * 1.05)
        upper_bound = max(lower_bound + 0.5, current_price * upper_bound_mult)

        def predicted_units(price: float) -> float:
            raw_demand = baseline_daily_units * ((price / current_price) ** elasticity)
            max_daily_sustainable = current_stock_units / 30.0
            return min(raw_demand, max_daily_sustainable) if days_of_stock <= 12 else raw_demand

        def negative_profit(price: float) -> float:
            return -((price - unit_cost) * predicted_units(price))

        opt = minimize_scalar(negative_profit, bounds=(lower_bound, upper_bound), method="bounded")
        optimal_price = round(float(opt.x), 2)
        opt_daily_units = predicted_units(optimal_price)
        opt_daily_profit = opt_daily_units * (optimal_price - unit_cost)

        monthly_profit_lift = (opt_daily_profit - baseline_daily_profit) * 30.0
        price_change_pct = ((optimal_price - current_price) / current_price) * 100.0
        working_capital_tied = round(current_stock_units * unit_cost, 2)

        results.append({
            "SKU": sku_id,
            "Product": product_name,
            "Category": category,
            "Inventory Status": inv_status,
            "Working Capital (₹)": working_capital_tied,
            "Unit Cost (₹)": round(unit_cost, 2),
            "Competitor Avg (₹)": round(avg_comp_price, 2),
            "Current Price (₹)": round(current_price, 2),
            "Optimal Price (₹)": optimal_price,
            "Price Change (%)": round(price_change_pct, 1),
            "Elasticity (Ed)": round(elasticity, 2),
            "Est. Monthly Profit Lift (₹)": round(monthly_profit_lift, 2),
        })

    return pd.DataFrame(results).sort_values("Est. Monthly Profit Lift (₹)", ascending=False)
