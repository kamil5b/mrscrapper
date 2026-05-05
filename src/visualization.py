import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_model_comparison_deltas(results_df: pd.DataFrame) -> None:
    df_plot = results_df.copy()
    baseline_rmsle = df_plot.loc[df_plot["model_id"] == "naive", "rmsle"].values[0]
    baseline_mae = df_plot.loc[df_plot["model_id"] == "naive", "mae"].values[0]

    df_plot["rmsle_delta"] = df_plot["rmsle"] - baseline_rmsle
    df_plot["mae_delta_idr"] = df_plot["mae"] - baseline_mae
    df_plot = df_plot[df_plot["model_id"] != "naive"].sort_values("rmsle_delta")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    sns.set_style("whitegrid")

    sns.barplot(
        data=df_plot,
        x="rmsle_delta",
        y="label",
        hue="label",
        palette="Reds_r",
        legend=False,
        ax=ax1,
    )
    ax1.axvline(0, color="black", linestyle="--", lw=2)
    ax1.set_title(
        "RMSLE Difference vs Baseline\n(Bars to the right = Worse than Naive)",
        fontsize=14,
        fontweight="bold",
    )
    ax1.set_xlabel("Delta RMSLE")
    for i, v in enumerate(df_plot["rmsle_delta"]):
        ax1.text(v, i, f" +{v:.4f}", va="center", fontweight="bold")

    sns.barplot(
        data=df_plot,
        x="mae_delta_idr",
        y="label",
        hue="label",
        palette="Oranges_r",
        legend=False,
        ax=ax2,
    )
    ax2.axvline(0, color="black", linestyle="--", lw=2)
    ax2.set_title(
        "MAE Difference vs Baseline (IDR)\n(Additional Avg. Error in Rupiah)",
        fontsize=14,
        fontweight="bold",
    )
    ax2.set_xlabel("Delta IDR")
    for i, v in enumerate(df_plot["mae_delta_idr"]):
        ax2.text(v, i, f" +{int(v):,} IDR", va="center")

    plt.tight_layout()
    plt.show()


def plot_prediction_error_lines(
    y_true,
    model_preds_dict: dict,
    models_to_plot: list = None,
    sample_size: int = 500,
) -> None:
    plt.figure(figsize=(15, 7))
    sns.set_style("whitegrid")

    if models_to_plot is None:
        models_to_plot = list(model_preds_dict.keys())

    y_true = np.array(y_true)
    indices = np.linspace(0, len(y_true) - 1, sample_size).astype(int)
    plot_data = []

    for model_name in models_to_plot:
        if model_name not in model_preds_dict:
            print(f"Warning: {model_name} not found in model_preds_dict. Skipping.")
            continue
        y_pred = np.array(model_preds_dict[model_name])
        diff_pct = ((y_pred - y_true) / y_true) * 100
        for idx in indices:
            plot_data.append(
                {
                    "Data Index": idx,
                    "Diff Percentage (%)": diff_pct[idx],
                    "Model": model_name,
                }
            )

    if not plot_data:
        print("No data to plot. Check your model names.")
        plt.close()
        return

    df_plot = pd.DataFrame(plot_data)
    sns.lineplot(
        data=df_plot, x="Data Index", y="Diff Percentage (%)", hue="Model", alpha=0.8
    )
    plt.axhline(
        0, color="black", linestyle="--", linewidth=2, label="Perfect Prediction"
    )
    plt.title("Model Prediction Error Variance (% Diff from Actual)", fontsize=16)
    plt.ylabel("Difference (%)", fontsize=12)
    plt.xlabel("Validation Data Index", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.ylim(-100, 100)
    plt.tight_layout()
    plt.show()


def plot_feature_importance_multi(
    models: dict,
    feature_map: dict,
    top_n: int = 30,
    compare_plot: bool = True,
):
    all_importances = []

    for model_name, model in models.items():
        if model_name not in feature_map:
            print(f"Skipping {model_name}: no feature names")
            continue

        feature_names = feature_map[model_name]
        name_lower = model_name.lower()

        try:
            if "lgb" in name_lower:
                imp = model.feature_importance(importance_type="gain")
            elif "xgb" in name_lower:
                scores = model.get_score(importance_type="gain")
                imp = np.array([scores.get(f, 0) for f in feature_names])
            elif "cat" in name_lower:
                imp = model.get_feature_importance()
            else:
                print(f"Skipping {model_name}: unrecognised type")
                continue

            if len(imp) != len(feature_names):
                print(f"{model_name}: mismatch {len(imp)} vs {len(feature_names)}")
                continue

            fi = pd.DataFrame(
                {"feature": feature_names, "importance": imp}
            ).sort_values("importance", ascending=False)
            fi["model"] = model_name
            all_importances.append(fi)

            top_fi = fi.head(top_n)
            plt.figure(figsize=(10, max(6, top_n // 2)))
            plt.barh(top_fi["feature"][::-1], top_fi["importance"][::-1])
            plt.title(f"{model_name} — Top {top_n} Features")
            plt.tight_layout()
            plt.show()

        except Exception as exc:
            print(f"Error with {model_name}: {exc}")

    if not (compare_plot and all_importances):
        return None

    all_fi = pd.concat(all_importances)
    pivot = all_fi.pivot_table(
        index="feature", columns="model", values="importance", fill_value=0
    )
    pivot_norm = pivot.divide(pivot.max(axis=0), axis=1)
    top_features = (
        pivot_norm.mean(axis=1).sort_values(ascending=False).head(top_n).index
    )
    pivot_norm = pivot_norm.loc[top_features]

    plt.figure(figsize=(14, max(6, top_n // 2)))
    sns.heatmap(pivot_norm, cmap="Blues")
    plt.title("Feature Importance Comparison (normalised)")
    plt.tight_layout()
    plt.show()

    return pivot_norm
