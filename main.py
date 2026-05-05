import pandas as pd

from src.evaluation import analyze_prediction_spikes_multi, check_categorical_overlap
from src.features import CAT_IDS
from src.persistence import save_agg_store
from src.pipeline import build_experiment, infer, run_pipeline
from src.visualization import (
    plot_feature_importance_multi,
    plot_model_comparison_deltas,
    plot_prediction_error_lines,
)

TRAIN_PATH = "data/ecommerce_price_prediction-train.csv"
TEST_PATH = "data/ecommerce_price_prediction-test-3-days.csv"
ARTEFACTS_DIR = "artefacts"
RUN_NAME = "run_01"


def train() -> None:
    df_train_raw = pd.read_csv(TRAIN_PATH)
    df_test_raw = pd.read_csv(TEST_PATH)

    df_train, df_val, df_test, agg_store = run_pipeline(
        train_raw=df_train_raw,
        test_raw=df_test_raw,
        val_days=7,
        clip_outliers=True,
        prevent_cold_start=False,
        # split=False,   # ← uncomment to train on the full dataset (no val)
    )

    # persist the agg_store — needed at inference time to rebuild features
    save_agg_store(agg_store, f"{ARTEFACTS_DIR}/{RUN_NAME}/agg_store")

    results, val_preds, test_preds, models, feature_map = build_experiment(
        df_train,
        df_val,
        df_test,
        seed=422,
        # model_keys=["lgbm_sp_v2"],   # ← uncomment to train a single model
        save_dir=ARTEFACTS_DIR,
        run_name=RUN_NAME,
    )

    # ── Results table ─────────────────────────────────────────────────────────
    df_results = (
        pd.DataFrame.from_dict(results, orient="index")
        .rename_axis("model_id")
        .reset_index()
        .sort_values("rmsle")
        .reset_index(drop=True)
    )
    print(
        df_results[
            ["model_id", "label", "rmsle", "mape", "smape", "mdape", "mae", "rmse"]
        ].to_string(index=False)
    )

    # ── Categorical overlap diagnostics ──────────────────────────────────────
    for col in CAT_IDS:
        check_categorical_overlap(df_train, df_val, col)

    # ── Spike analysis ────────────────────────────────────────────────────────
    analyze_prediction_spikes_multi(
        df_val=df_val,
        y_true=df_val["price"],
        pred_dict=val_preds,
        spike_threshold=0.5,
        top_n=20,
    )

    # ── Visualisations ────────────────────────────────────────────────────────
    plot_model_comparison_deltas(df_results)
    plot_prediction_error_lines(df_val["price"].values, val_preds, sample_size=5000)
    plot_feature_importance_multi(models=models, feature_map=feature_map, top_n=10)


def predict(model_key: str = "lgbm_sp_v2") -> None:
    """Load a saved run and produce predictions on the test CSV."""
    df_test_raw = pd.read_csv(TEST_PATH)

    preds = infer(
        df_raw=df_test_raw,
        run_dir=f"{ARTEFACTS_DIR}/{RUN_NAME}",
        agg_store_path=f"{ARTEFACTS_DIR}/{RUN_NAME}/agg_store.pkl",
        model_key=model_key,
    )

    out = df_test_raw[["modelId", "itemId", "shopId", "capturedAt"]].copy()
    out["predicted_price"] = preds
    print(out.head(20).to_string(index=False))


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "train"
    if mode == "train":
        train()
    elif mode == "predict":
        model_key = sys.argv[2] if len(sys.argv) > 2 else "lgbm_sp_v2"
        predict(model_key)
    else:
        print(f"Unknown mode {mode!r}. Use 'train' or 'predict [model_key]'.")
