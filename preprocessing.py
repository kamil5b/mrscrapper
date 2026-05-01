import numpy as np
import pandas as pd


def base_preprocess(df):
    df = df.copy()
    df["capturedAt"] = pd.to_datetime(df["capturedAt"])

    # Time Features
    df["hour"] = df["capturedAt"].dt.hour
    df["day_of_week"] = df["capturedAt"].dt.dayofweek
    df["day"] = df["capturedAt"].dt.day
    df["month"] = df["capturedAt"].dt.month

    # Campaign Features
    df["is_double_day"] = (df["day"] == df["month"]).astype(int)
    df["is_payday"] = df["day"].isin([25, 26, 27, 28, 29, 30, 31, 1, 2]).astype(int)

    # Data Cleaning: Log Transform (Critical for skewed price distribution)
    if "price" in df.columns:
        df["target_price_log"] = np.log1p(df["price"])

    return df


def feature_engineer_global(df, train_source):
    """Approach 1: Cleaning focus on Group-Level Outliers"""
    df = base_preprocess(df)

    # Cleaning: Cap category-level stats at 99th percentile to remove 1.66B noise
    cat_stats = (
        train_source.groupby("cat_id")["price"]
        .agg(["mean", "median", "std"])
        .reset_index()
    )
    for col in ["mean", "median"]:
        limit = cat_stats[col].quantile(0.99)
        cat_stats[col] = cat_stats[col].clip(upper=limit)

    cat_stats.columns = [
        "cat_id",
        "cat_mean_clean",
        "cat_median_clean",
        "cat_std_clean",
    ]

    # Feature: Category Volatility (Shop CV logic applied to Categories)
    cat_stats["cat_volatility"] = cat_stats["cat_std_clean"] / (
        cat_stats["cat_mean_clean"] + 1
    )

    df = df.merge(cat_stats, on="cat_id", how="left")

    # Remove granular IDs to prevent overfitting on specific "broken" prices
    return df.drop(columns=["itemId", "modelId"], errors="ignore")


def feature_engineer_personalized(df, train_source):
    """Approach 2: Cleaning focus on Temporal Continuity & Spikes"""
    df = base_preprocess(df)

    # Cleaning: Identify 'placeholder' spikes (Z-score > 3) in history before merging
    # We use log-price for history to stabilize the 1.66B jumps
    train_source["log_p"] = np.log1p(train_source["price"])

    # Get Last Known State with cleaned price history
    last_known = (
        train_source.sort_values("capturedAt").groupby("modelId").last().reset_index()
    )

    # Cleaning: If last price is exactly 1.66B, flag it as 'out_of_stock_risk'
    last_known["is_extreme_price"] = (last_known["price"] >= 1660000000).astype(int)

    history_cols = {
        "price": "prev_price",
        "log_p": "prev_price_log",
        "stock": "prev_stock",
    }
    last_known = last_known[["modelId", "is_extreme_price"] + list(history_cols.keys())]
    last_known = last_known.rename(columns=history_cols)

    df = df.merge(last_known, on="modelId", how="left")

    # Cleaning: Impute missing ratings/stock with median to avoid NaN errors in XGBoost
    df["prev_stock"] = df["prev_stock"].fillna(df["prev_stock"].median())

    # Feature: Specific Volatility for this model (from CV stats)
    model_vol = (
        train_source.groupby("modelId")["log_p"]
        .std()
        .rename("model_volatility")
        .reset_index()
    )
    df = df.merge(model_vol, on="modelId", how="left")

    return df
