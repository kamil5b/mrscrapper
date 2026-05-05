import numpy as np
import pandas as pd


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates().reset_index(drop=True)
    df["capturedAt"] = pd.to_datetime(df["capturedAt"])

    bool_cols = [
        "is_free_shipping",
        "is_pre_order",
        "is_official_shop",
        "is_verified",
        "is_preferred_plus_seller",
    ]
    for col in bool_cols:
        if col not in df.columns:
            continue
        df[col] = df[col].map(
            lambda x: 1 if x in (1, True, "t", "true", "True", "1") else 0
        )

    df = df.drop(columns=["stock", "normal_stock"], errors="ignore")

    if (
        "promotionId" in df.columns
        and "priceBeforeDiscount" in df.columns
        and "price" in df.columns
    ):
        mask_no_promo = df["promotionId"] == 0
        df.loc[mask_no_promo, "priceBeforeDiscount"] = df.loc[mask_no_promo, "price"]
        mask_suspicious = (
            (df["promotionId"] != 0)
            & (df["priceBeforeDiscount"] > 0)
            & (df["price"] > df["priceBeforeDiscount"])
        )
        df["is_price_anomaly"] = mask_suspicious.astype(int)

    if "brand" in df.columns:
        df["brand"] = df["brand"].fillna("unknown")

    if "shop_response_rate" in df.columns:
        shop_median = df.groupby("shopId")["shop_response_rate"].transform("median")
        global_median = df["shop_response_rate"].median()
        df["shop_response_rate"] = (
            df["shop_response_rate"].fillna(shop_median).fillna(global_median)
        )

    return df


def clip_price_outliers(
    df: pd.DataFrame,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
    target_col: str = "price",
) -> pd.DataFrame:
    df = df.copy()
    lower = df[target_col].quantile(lower_q)
    upper = df[target_col].quantile(upper_q)
    df[target_col] = df[target_col].clip(lower, upper)
    print(f"  Price clipped [{lower:,.0f} — {upper:,.0f}]")
    return df


def make_time_split(
    df: pd.DataFrame,
    val_days: int = 7,
    date_col: str = "capturedAt",
    prevent_cold_start: bool = True,
) -> tuple:
    df = df.sort_values(date_col).reset_index(drop=True)
    cutoff = df[date_col].max() - pd.Timedelta(days=val_days)

    df_train = df[df[date_col] <= cutoff].copy().reset_index(drop=True)
    df_val = df[df[date_col] > cutoff].copy().reset_index(drop=True)

    if prevent_cold_start:
        initial_val_size = len(df_val)
        seen_models = set(df_train["modelId"].unique())
        seen_items = set(df_train["itemId"].unique())
        seen_shops = set(df_train["shopId"].unique())
        df_val = df_val[
            df_val["modelId"].isin(seen_models)
            & df_val["itemId"].isin(seen_items)
            & df_val["shopId"].isin(seen_shops)
        ].reset_index(drop=True)
        dropped = initial_val_size - len(df_val)
        if dropped > 0:
            print(
                f"  Cold Start  : Dropped {dropped:,} rows from Val (New IDs not in Train)"
            )

    print(f"  Cutoff      : {cutoff.date()}")
    print(
        f"  Train range : {df_train[date_col].min().date()} → {df_train[date_col].max().date()}  ({len(df_train):,} rows)"
    )
    print(
        f"  Val range   : {df_val[date_col].min().date()} → {df_val[date_col].max().date()}  ({len(df_val):,} rows)"
    )

    return df_train, df_val


def _assign_cat_label(median_m: float) -> str:
    if median_m >= 80:
        return "ULTRA-PREMIUM"
    elif median_m >= 30:
        return "PREMIUM"
    elif median_m >= 12:
        return "MID"
    return "BUDGET"


def build_historical_agg_features(train: pd.DataFrame) -> dict:
    store = {}

    store["model_agg"] = (
        train.groupby("modelId")["price"]
        .agg(
            model_price_mean="mean",
            model_price_std="std",
            model_price_median="median",
            model_price_min="min",
            model_price_max="max",
            model_obs_count="count",
        )
        .reset_index()
    )

    store["item_agg"] = (
        train.groupby("itemId")["price"]
        .agg(
            item_price_mean="mean",
            item_price_std="std",
            item_price_median="median",
            item_price_min="min",
            item_price_max="max",
            item_obs_count="count",
        )
        .reset_index()
    )

    store["shop_agg"] = (
        train.groupby("shopId")["price"]
        .agg(
            shop_price_mean="mean",
            shop_price_std="std",
            shop_price_median="median",
            shop_price_min="min",
            shop_price_max="max",
            shop_obs_count="count",
        )
        .reset_index()
    )

    store["cat_agg"] = (
        train.groupby("cat_id")["price"]
        .agg(
            cat_price_mean="mean",
            cat_price_std="std",
            cat_price_median="median",
        )
        .reset_index()
    )

    cat = store["cat_agg"].copy()
    cat["cat_price_tier"] = pd.qcut(
        cat["cat_price_median"], q=4, labels=[1, 2, 3, 4], duplicates="drop"
    ).astype(int)
    cat["cat_price_rank"] = cat["cat_price_median"].rank(pct=True)
    cat["cat_price_cv"] = cat["cat_price_std"] / cat["cat_price_mean"].replace(
        0, np.nan
    )
    cat["cat_label"] = (cat["cat_price_median"] / 1e6).apply(_assign_cat_label)
    store["cat_tier"] = cat[
        ["cat_id", "cat_price_tier", "cat_price_rank", "cat_price_cv", "cat_label"]
    ].copy()

    train_temp = train.copy()
    train_temp["has_promo"] = (train_temp["promotionId"] != 0).astype(int)
    store["cat_discount_rate"] = (
        train_temp.groupby("cat_id")["has_promo"]
        .mean()
        .reset_index()
        .rename(columns={"has_promo": "cat_discount_rate"})
    )

    store["cat_tier"] = store["cat_tier"].merge(
        store["cat_discount_rate"][["cat_id", "cat_discount_rate"]],
        on="cat_id",
        how="left",
    )
    store["cat_tier"]["is_always_promo"] = (
        store["cat_tier"]["cat_discount_rate"] >= 0.80
    ).astype(int)
    store["cat_tier"] = store["cat_tier"].drop(
        columns=["cat_discount_rate"], errors="ignore"
    )

    train_sorted_cat = train.sort_values(["cat_id", "capturedAt"]).copy()
    train_sorted_cat["has_promo"] = (train_sorted_cat["promotionId"] != 0).astype(int)
    store["cat_promo_trend"] = (
        train_sorted_cat.groupby("cat_id")["has_promo"]
        .apply(lambda x: x.iloc[-30:].mean())
        .reset_index()
        .rename(columns={"has_promo": "cat_recent_promo_rate"})
    )

    store["shop_meta"] = (
        train.groupby("shopId")
        .agg(
            shop_rating_mean=("shop_rating", "mean"),
            shop_response_rate_mean=("shop_response_rate", "mean"),
            shop_follower_count_mean=("shop_follower_count", "mean"),
            shop_is_official=("is_official_shop", "max"),
            shop_is_verified=("is_verified", "max"),
            shop_is_premium=("is_preferred_plus_seller", "max"),
        )
        .reset_index()
    )

    # item_price_min / item_price_max only exist in the raw CSV — fall back to
    # price min/max derived from this split when the raw columns are absent.
    _has_raw_price_range = (
        "item_price_min" in train.columns and "item_price_max" in train.columns
    )
    _item_meta_agg: dict = dict(
        item_review_rating_mean=("review_rating", "mean"),
        item_total_rating_count_max=("total_rating_count", "max"),
        item_cmt_count_max=("cmt_count", "max"),
        item_is_free_shipping=("is_free_shipping", "max"),
        item_is_pre_order=("is_pre_order", "max"),
    )
    if _has_raw_price_range:
        _item_meta_agg["item_price_min_ever"] = ("item_price_min", "min")
        _item_meta_agg["item_price_max_ever"] = ("item_price_max", "max")
    else:
        _item_meta_agg["item_price_min_ever"] = ("price", "min")
        _item_meta_agg["item_price_max_ever"] = ("price", "max")
    store["item_meta"] = train.groupby("itemId").agg(**_item_meta_agg).reset_index()

    store["last_known"] = (
        train.sort_values("capturedAt")
        .groupby("modelId")
        .agg(
            last_known_price=("price", "last"),
            last_known_discount=("raw_discount", "last"),
            last_seen_at=("capturedAt", "last"),
        )
        .reset_index()
    )

    train_sorted = train.sort_values(["modelId", "capturedAt"])
    for window in [7, 14]:
        train_sorted[f"model_roll_mean_{window}"] = train_sorted.groupby("modelId")[
            "price"
        ].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        train_sorted[f"model_roll_std_{window}"] = train_sorted.groupby("modelId")[
            "price"
        ].transform(lambda x: x.shift(1).rolling(window, min_periods=1).std())
    store["model_rolling"] = (
        train_sorted.groupby("modelId")[
            [f"model_roll_mean_{w}" for w in [7, 14]]
            + [f"model_roll_std_{w}" for w in [7, 14]]
        ]
        .last()
        .reset_index()
    )

    store["global_stats"] = {
        "mean": store["model_agg"]["model_price_mean"].mean(),
        "median": store["model_agg"]["model_price_median"].median(),
        "std": store["model_agg"]["model_price_std"].mean(),
    }

    return store


def _apply_cold_start_fallback_pre(df: pd.DataFrame, store: dict) -> pd.DataFrame:
    df = df.copy()
    g = store["global_stats"]

    df["last_known_price"] = (
        df["last_known_price"]
        .fillna(df["item_price_median"])
        .fillna(df["shop_price_median"])
        .fillna(g["median"])
    )
    df["model_price_mean"] = (
        df["model_price_mean"]
        .fillna(df["item_price_mean"])
        .fillna(df["shop_price_mean"])
        .fillna(g["mean"])
    )
    df["model_price_std"] = (
        df["model_price_std"]
        .fillna(df["item_price_std"])
        .fillna(df["shop_price_std"])
        .fillna(g["std"])
    )
    df["model_roll_mean_7"] = df["model_roll_mean_7"].fillna(df["model_price_mean"])
    df["model_roll_mean_14"] = df["model_roll_mean_14"].fillna(df["model_price_mean"])
    df["model_roll_std_7"] = df["model_roll_std_7"].fillna(g["std"])
    df["model_roll_std_14"] = df["model_roll_std_14"].fillna(g["std"])
    df["is_cold_start"] = (
        df["model_obs_count"].isna() | (df["model_obs_count"] == 0)
    ).astype(int)

    return df


def _apply_cold_start_fallback_post(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["model_cv"] = df["model_cv"].fillna(df["shop_cv"]).fillna(0.0)
    df["days_since_last_seen"] = df["days_since_last_seen"].fillna(999)
    return df


def merge_historical_features(df: pd.DataFrame, store: dict) -> pd.DataFrame:
    df = df.copy()
    df = df.merge(store["model_agg"], on="modelId", how="left")
    df = df.merge(store["item_agg"], on="itemId", how="left")
    df = df.merge(store["shop_agg"], on="shopId", how="left")
    df = df.merge(store["shop_meta"], on="shopId", how="left")
    df = df.merge(store["item_meta"], on="itemId", how="left")
    df = df.merge(store["last_known"], on="modelId", how="left")
    df = df.merge(store["model_rolling"], on="modelId", how="left")
    if "cat_id" in df.columns:
        df = df.merge(store["cat_agg"], on="cat_id", how="left")
        df = df.merge(store["cat_tier"], on="cat_id", how="left")
        df = df.merge(store["cat_discount_rate"], on="cat_id", how="left")
        df = df.merge(store["cat_promo_trend"], on="cat_id", how="left")
    df = _apply_cold_start_fallback_pre(df, store)
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df["capturedAt"].dt.hour
    df["day_of_week"] = df["capturedAt"].dt.dayofweek
    df["day_of_month"] = df["capturedAt"].dt.day
    df["week_of_year"] = df["capturedAt"].dt.isocalendar().week.astype(int)
    df["month"] = df["capturedAt"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["is_harbolnas"] = (df["month"] == df["day_of_month"]).astype(int)
    df["days_since_epoch"] = (df["capturedAt"] - pd.Timestamp("2025-01-01")).dt.days
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    price_range = df["item_price_max_ever"] - df["item_price_min_ever"]
    df["price_range_ever"] = price_range
    df["last_price_position"] = (
        df["last_known_price"] - df["item_price_min_ever"]
    ) / price_range.replace(0, np.nan)

    df["model_cv"] = df["model_price_std"] / df["model_price_mean"].replace(0, np.nan)
    df["shop_cv"] = df["shop_price_std"] / df["shop_price_mean"].replace(0, np.nan)
    df["is_price_stable"] = (df["model_cv"].fillna(0) < 0.01).astype(int)

    df["log_item_rating_count"] = np.log1p(df["item_total_rating_count_max"].fillna(0))
    df["log_item_cmt_count"] = np.log1p(df["item_cmt_count_max"].fillna(0))
    df["log_shop_followers"] = np.log1p(df["shop_follower_count_mean"].fillna(0))
    df["log_shop_obs_count"] = np.log1p(df["shop_obs_count"].fillna(0))
    df["log_model_obs_count"] = np.log1p(df["model_obs_count"].fillna(0))

    if "last_seen_at" in df.columns:
        df["days_since_last_seen"] = (
            df["capturedAt"] - df["last_seen_at"]
        ).dt.days.clip(lower=0)
    else:
        df["days_since_last_seen"] = 999

    df["shop_is_official"] = df["shop_is_official"].fillna(0).astype(int)
    df["shop_is_verified"] = df["shop_is_verified"].fillna(0).astype(int)
    df["shop_is_premium"] = df["shop_is_premium"].fillna(0).astype(int)
    df["shop_is_any_premium"] = (
        df["shop_is_official"] | df["shop_is_verified"] | df["shop_is_premium"]
    ).astype(int)

    df = _apply_cold_start_fallback_post(df)

    return df


def add_log_target(df: pd.DataFrame, target_col: str = "price") -> pd.DataFrame:
    df = df.copy()
    df["log_price"] = np.log1p(df[target_col])
    return df
