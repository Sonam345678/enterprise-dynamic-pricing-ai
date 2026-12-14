import numpy as np
import pandas as pd

def prepare_real_retail_data(filepath: str, top_n_skus: int = 15) -> pd.DataFrame:
    df = pd.read_csv(filepath, encoding="ISO-8859-1")
    df.columns = [c.strip() for c in df.columns]

    rename_map = {
        "StockCode": "sku_id",
        "Description": "product_name",
        "Quantity": "units_sold",
        "InvoiceDate": "date",
        "UnitPrice": "selling_price",
        "Price": "selling_price",
    }
    df = df.rename(columns=rename_map)

    df = df.dropna(subset=["sku_id", "product_name", "units_sold", "selling_price", "date"])
    df = df[(df["units_sold"] > 0) & (df["selling_price"] > 0.5)]

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.floor("D")
    df = df.dropna(subset=["date"])

    sku_stats = df.groupby("sku_id").agg(
        total_units=("units_sold", "sum"),
        unique_prices=("selling_price", "nunique"),
        days_active=("date", "nunique")
    )
    valid_skus = sku_stats[
        (sku_stats["unique_prices"] >= 3) & (sku_stats["days_active"] >= 30)
    ].sort_values("total_units", ascending=False).head(top_n_skus).index

    df = df[df["sku_id"].isin(valid_skus)].copy()

    daily_df = (
        df.groupby(["date", "sku_id", "product_name"], as_index=False)
        .agg(
            selling_price=("selling_price", "mean"),
            units_sold=("units_sold", "sum"),
        )
    )

    daily_df["category"] = "Commercial Retail"
    daily_df["is_weekend"] = (daily_df["date"].dt.weekday >= 5).astype(int)

    median_prices = daily_df.groupby("sku_id")["selling_price"].transform("median")
    daily_df["unit_cost"] = (median_prices * 0.62).round(2)

    daily_df = daily_df.sort_values(["sku_id", "date"])
    daily_df["competitor_price"] = (
        daily_df.groupby("sku_id")["selling_price"]
        .transform(lambda s: s.rolling(14, min_periods=1).mean())
        .round(2)
    )

    return daily_df
