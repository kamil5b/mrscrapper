import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str = "Model",
) -> dict:
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    log_true = np.log1p(y_true)
    log_pred = np.log1p(y_pred)
    rmsle = np.sqrt(mean_squared_error(log_true, log_pred))
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    smape = (
        np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100
    )
    mdape = np.median(np.abs((y_true - y_pred) / y_true)) * 100

    print(f"\n{'=' * 50}")
    print(f"  {label}")
    print(f"{'=' * 50}")
    print(f"  RMSLE (primary)  : {rmsle:.4f}")
    print(f"  MAPE             : {mape:.2f}%")
    print(f"  sMAPE            : {smape:.2f}%")
    print(f"  MdAPE            : {mdape:.2f}%")
    print(f"  MAE  (IDR)       : {mae:>20,.0f}")
    print(f"  RMSE (IDR)       : {rmse:>20,.0f}")
    print(f"{'=' * 50}")

    return {
        "label": label,
        "rmsle": rmsle,
        "mape": mape,
        "smape": smape,
        "mdape": mdape,
        "mae": mae,
        "rmse": rmse,
    }


def check_categorical_overlap(
    train: pd.DataFrame,
    test: pd.DataFrame,
    col_name: str,
) -> set:
    train_ids = set(train[col_name].unique())
    test_ids = set(test[col_name].unique())
    common = train_ids & test_ids
    new_in_test = test_ids - train_ids
    missing_in_test = train_ids - test_ids

    print(f"--- Analysis for: {col_name} ---")
    print(f"Total Unique in Train: {len(train_ids)}")
    print(f"Total Unique in Test:  {len(test_ids)}")
    print(
        f"Common IDs:            {len(common)} ({len(common) / len(test_ids) * 100:.2f}% of Test set)"
    )
    print(f"New IDs (Cold Start):  {len(new_in_test)}")
    print(f"IDs dropped in Test:   {len(missing_in_test)}")
    print("-" * 30)

    return new_in_test


def analyze_prediction_spikes_multi(
    df_val: pd.DataFrame,
    y_true,
    pred_dict: dict,
    spike_threshold: float = 0.5,
    top_n: int = 20,
    plot: bool = True,
) -> tuple:
    import matplotlib.pyplot as plt

    base_df = df_val.copy()
    base_df["actual_price"] = np.array(y_true)

    summary_rows = []
    detailed_results = {}

    print("=" * 70)
    print("MULTI-MODEL SPIKE ANALYSIS")
    print("=" * 70)

    for model_name, preds in pred_dict.items():
        df = base_df.copy()
        df["pred_price"] = np.array(preds)
        df["error"] = df["pred_price"] - df["actual_price"]
        df["abs_error"] = df["error"].abs()
        df["pct_error"] = df["error"] / np.maximum(df["actual_price"], 1)
        df["abs_pct_error"] = df["pct_error"].abs()
        df["is_spike"] = df["abs_pct_error"] > spike_threshold

        spike_rate = df["is_spike"].mean()
        mae = df["abs_error"].mean()
        mape = df["abs_pct_error"].mean()

        summary_rows.append(
            {
                "model": model_name,
                "spike_rate": spike_rate,
                "mae": mae,
                "mape": mape,
                "max_pct_error": df["abs_pct_error"].max(),
            }
        )
        detailed_results[model_name] = {
            "full_df": df,
            "top_spikes": df.sort_values("abs_pct_error", ascending=False).head(top_n),
        }

        print(f"\n{model_name.upper()}")
        print("-" * 40)
        print(f"Spike rate: {spike_rate:.2%}")
        print(f"MAE: {mae:,.0f}")
        print(f"MAPE: {mape:.2%}")
        print(f"Max spike: {df['abs_pct_error'].max():.2f}x")

    summary_df = pd.DataFrame(summary_rows).sort_values("spike_rate")

    print("\n" + "=" * 70)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 70)
    print(summary_df)

    spike_matrix = pd.DataFrame(index=base_df.index)
    for model_name, result in detailed_results.items():
        spike_matrix[model_name] = result["full_df"]["is_spike"]
    spike_matrix["num_models_spiking"] = spike_matrix.sum(axis=1)

    common_spikes = spike_matrix[spike_matrix["num_models_spiking"] >= 2]
    print(f"\nRows where multiple models spike: {len(common_spikes):,} rows")

    if len(common_spikes) > 0:
        common_indices = common_spikes.index[:top_n]
        display_cols = [
            c
            for c in [
                "price",
                "cat_label",
                "brand",
                "raw_discount",
                "is_cold_start",
                "model_obs_count",
            ]
            if c in base_df.columns
        ]
        print(base_df.loc[common_indices, display_cols])

    if plot:
        plt.figure(figsize=(8, 5))
        plt.bar(summary_df["model"], summary_df["spike_rate"])
        plt.title("Spike Rate by Model")
        plt.ylabel("Spike Rate")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(8, 5))
        plt.bar(summary_df["model"], summary_df["mape"])
        plt.title("MAPE by Model")
        plt.ylabel("MAPE")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(10, 6))
        for model_name, result in detailed_results.items():
            df = result["full_df"]
            plt.scatter(
                df["actual_price"], df["abs_pct_error"], alpha=0.2, label=model_name
            )
        plt.xscale("log")
        plt.legend()
        plt.title("Absolute % Error vs Price")
        plt.xlabel("Actual Price")
        plt.ylabel("Absolute % Error")
        plt.tight_layout()
        plt.show()

    return summary_df, detailed_results, spike_matrix
