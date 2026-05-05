import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from api.db import load_dataset
from api.schemas import (
    EvaluationResult,
    ModelPrediction,
    TestCsvRequest,
    TestCsvResponse,
)
from api.storage import model_registry_store
from src.evaluation import evaluate
from src.features import (
    CAT_IDS,
    GLOBAL_FEATURES,
    SHOP_PRODUCT_FEATURES,
    SHOP_PRODUCT_FEATURES_V2,
)
from src.pipeline import MODEL_REGISTRY
from src.preprocessing import (
    add_derived_features,
    add_temporal_features,
    merge_historical_features,
)
from src.training import predict_log

router = APIRouter()


def _apply_feature_engineering(df_clean: pd.DataFrame, agg_store: dict) -> pd.DataFrame:
    """Apply the test-time feature engineering pipeline (mirrors infer() in pipeline.py)."""
    df = merge_historical_features(df_clean, agg_store)
    df = add_temporal_features(df)
    df = add_derived_features(df)
    return df


def _predict_single_model(
    model_key: str,
    model,
    df_feat: pd.DataFrame,
    # for encode-based models we need train-encoded features; pass the raw
    # feature slices so we can re-encode consistently using category codes
) -> np.ndarray:
    """Run prediction for a single in-memory model following MODEL_REGISTRY spec."""
    spec = MODEL_REGISTRY.get(model_key)
    if spec is None:
        raise ValueError(f"'{model_key}' is not in MODEL_REGISTRY.")

    fs = spec.get("feature_set")
    enc = spec.get("encode")
    trainer: str = spec.get("trainer") or ""

    if not trainer:
        raise ValueError(
            f"Model '{model_key}' has no trainer defined in MODEL_REGISTRY."
        )

    if fs == "global":
        X = df_feat[GLOBAL_FEATURES]
    elif fs == "sp":
        X = df_feat[SHOP_PRODUCT_FEATURES].copy()
        if enc == "int":
            for col in CAT_IDS:
                X[col] = X[col].astype("category").cat.codes
        elif enc == "catboost":
            for col in CAT_IDS:
                X[col] = X[col].astype(str)
    elif fs == "sp_v2":
        X = df_feat[SHOP_PRODUCT_FEATURES_V2]
    else:
        raise ValueError(f"Unknown feature_set '{fs}' for model '{model_key}'.")

    log_preds = predict_log(model, X, trainer)
    return np.expm1(log_preds)


@router.post("/test-csv", response_model=TestCsvResponse)
def test_csv(request: TestCsvRequest):
    # ── Lookup test dataset ────────────────────────────────────────────────────
    entry = load_dataset(request.csvId)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset id '{request.csvId}' not found.",
        )
    if entry.get("data_type") == "train":
        raise HTTPException(
            status_code=400,
            detail=f"Dataset '{request.csvId}' is not a test dataset (got '{entry.get('data_type')}').",
        )

    # ── Lookup trained models ──────────────────────────────────────────────────
    if not model_registry_store:
        raise HTTPException(
            status_code=400,
            detail="No trained models found. Call POST /train first.",
        )

    models: dict = model_registry_store["models"]
    agg_store: dict = model_registry_store["agg_store"]

    # ── Feature engineering on test data ──────────────────────────────────────
    df_clean: pd.DataFrame = entry["df"]
    try:
        df_feat = _apply_feature_engineering(df_clean, agg_store)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Feature engineering on test data failed: {exc}",
        )

    # Validate requested model keys
    unknown = set(request.models) - set(MODEL_REGISTRY)
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model key(s): {sorted(unknown)}. Valid: {sorted(MODEL_REGISTRY)}",
        )

    # ── Run predictions ────────────────────────────────────────────────────────
    y_preds: list[ModelPrediction] = []
    pred_arrays: dict[str, np.ndarray] = {}

    for model_key in request.models:
        if model_key == "naive":
            preds = (
                df_feat["last_known_price"].fillna(df_feat["item_price_mean"]).values
            )
            pred_arrays[model_key] = preds
            y_preds.append(ModelPrediction(modelName=model_key, result=preds.tolist()))
            continue

        if model_key == "ensemble":
            # Requires lgbm_global + lgbm_sp to be present in models
            if "lgbm_global" not in models or "lgbm_sp" not in models:
                raise HTTPException(
                    status_code=400,
                    detail="'ensemble' requires 'lgbm_global' and 'lgbm_sp' to be trained.",
                )
            X_g = df_feat[GLOBAL_FEATURES]
            X_sp_raw = df_feat[SHOP_PRODUCT_FEATURES].copy()
            for col in CAT_IDS:
                X_sp_raw[col] = X_sp_raw[col].astype("category").cat.codes

            obs = X_g["model_obs_count"].fillna(0).values
            w_sp = np.clip(obs / (obs + 50), 0, 1)
            log_g = predict_log(models["lgbm_global"], X_g, "lgbm")
            log_sp = predict_log(models["lgbm_sp"], X_sp_raw, "lgbm")
            preds = np.expm1((1 - w_sp) * log_g + w_sp * log_sp)
            pred_arrays[model_key] = preds
            y_preds.append(ModelPrediction(modelName=model_key, result=preds.tolist()))
            continue

        if model_key not in models:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{model_key}' was not trained. Available: {list(models.keys())}",
            )

        try:
            preds = _predict_single_model(model_key, models[model_key], df_feat)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Prediction failed for model '{model_key}': {exc}",
            )

        pred_arrays[model_key] = preds
        y_preds.append(ModelPrediction(modelName=model_key, result=preds.tolist()))

    # ── Optional evaluation (requires 'price' column) ─────────────────────────
    evaluations: list[EvaluationResult] | None = None
    if request.withEvaluation:
        if "price" not in df_clean.columns or df_clean["price"].isna().all():
            raise HTTPException(
                status_code=400,
                detail="withEvaluation=true requires a non-null 'price' column in the test CSV.",
            )
        y_true = df_feat["price"].values
        evaluations = []
        for model_key, preds in pred_arrays.items():
            try:
                metrics = evaluate(y_true, preds, MODEL_REGISTRY[model_key]["label"])
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Evaluation failed for model '{model_key}': {exc}",
                )
            evaluations.append(
                EvaluationResult(
                    modelName=model_key,
                    rmsle=float(metrics.get("rmsle", 0.0)),
                    mape=float(metrics.get("mape", 0.0)),
                    smape=float(metrics.get("smape", 0.0)),
                    mdape=float(metrics.get("mdape", 0.0)),
                    mae=float(metrics.get("mae", 0.0)),
                    rmse=float(metrics.get("rmse", 0.0)),
                )
            )

    return TestCsvResponse(y_preds=y_preds, evaluations=evaluations)
