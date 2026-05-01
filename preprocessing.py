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


def feature_engineer_global(df, train_source, is_split=False):
    """Approach 1: Focus on broad market patterns and category stability."""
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

    # --- STRICT COLUMN FILTERING ---
    # We only want numeric features that generalize across the whole market
    features = [
        "hour",
        "day_of_week",
        "day",
        "month",
        "is_double_day",
        "is_payday",
        "cat_id",
        "cat_mean_clean",
        "cat_median_clean",
        "cat_volatility",
    ]

    # Include target only if it exists (for training)
    if "target_price_log" in df.columns:
        features.append("target_price_log")

    cols_to_fill = [f for f in features if f != "price"]

    if is_split:
        return df[features].fillna(0), df["price"]

    # If is_split is False
    features.append("price")

    # Fill only the engineered features, leave 'price' as is
    df_out = df[features].copy()
    df_out[cols_to_fill] = df_out[cols_to_fill].fillna(0)

    return df_out


def feature_engineer_personalized(df, train_source, is_split=False):
    """Approach 2: Cleaning focus on Temporal Continuity & Spikes"""
    df = base_preprocess(df)
    train_source = train_source.copy()
    train_source["log_p"] = np.log1p(train_source["price"])

    # 1. Last Known State
    last_known = (
        train_source.sort_values("capturedAt").groupby("modelId").last().reset_index()
    )

    # The 1.66B price is our 'de facto' stock indicator
    last_known["is_extreme_price"] = (last_known["price"] >= 1660000000).astype(int)

    # Use only price-related history
    history_cols = {"price": "prev_price", "log_p": "prev_price_log"}
    last_known = last_known[["modelId", "is_extreme_price"] + list(history_cols.keys())]
    last_known = last_known.rename(columns=history_cols)

    # 2. Model Volatility
    model_vol = (
        train_source.groupby("modelId")["log_p"]
        .std()
        .fillna(0)  # Standardize units if only one record exists
        .rename("model_volatility")
        .reset_index()
    )

    # 3. Merge and Strict Filter
    df = df.merge(last_known, on="modelId", how="left")
    df = df.merge(model_vol, on="modelId", how="left")

    # STRICT COLUMN SELECTION.
    features = [
        "modelId",
        "hour",
        "day_of_week",
        "prev_price_log",
        "is_extreme_price",
        "model_volatility",
    ]

    if "target_price_log" in df.columns:
        features.append("target_price_log")

    cols_to_fill = [f for f in features if f != "price"]

    if is_split:
        return df[features].fillna(0), df["price"]

    # If is_split is False
    features.append("price")

    # Fill only the engineered features, leave 'price' as is
    df_out = df[features].copy()
    df_out[cols_to_fill] = df_out[cols_to_fill].fillna(0)

    return df_out
