import pandas as pd
from fastapi import APIRouter, HTTPException

from api.schemas import EvaluationResult, TrainRequest, TrainResponse
from api.storage import dataset_store, model_registry_store
from src.pipeline import build_experiment

router = APIRouter()


@router.post("/train", response_model=TrainResponse)
def train(request: TrainRequest):
    entry = dataset_store.get(request.csvId)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset id '{request.csvId}' not found.",
        )
    if entry.get("data_type") != "train":
        raise HTTPException(
            status_code=400,
            detail=f"Dataset '{request.csvId}' is not a train dataset (got '{entry.get('data_type')}').",
        )

    df_train: pd.DataFrame = entry["df"]
    agg_store: dict = entry["agg_store"]

    # Retrieve validation set if one was created during data-processing
    val_id: str | None = entry.get("val_id")
    if val_id and val_id in dataset_store:
        df_val: pd.DataFrame = dataset_store[val_id]["df"]
    else:
        df_val = pd.DataFrame()

    # build_experiment requires a df_test — use df_val if available, else empty df
    df_test_for_exp = df_val if not df_val.empty else df_train.head(0)

    try:
        results, val_preds, test_preds, models, feature_map = build_experiment(
            df_train=df_train,
            df_val=df_val,
            df_test=df_test_for_exp,
            seed=request.seed,
            model_keys=request.models,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")

    # Persist models + agg_store as the global inference slot
    model_registry_store.clear()
    model_registry_store.update({"models": models, "agg_store": agg_store})

    # Build evaluation results when validation was present
    evaluations: list[EvaluationResult] | None = None
    if results:
        evaluations = []
        for model_key, metrics in results.items():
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

    return TrainResponse(
        message="Training complete.",
        evaluations=evaluations if evaluations else None,
    )
