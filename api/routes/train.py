import uuid

import pandas as pd
from fastapi import APIRouter, HTTPException

from api.db import load_dataset, save_model_run
from api.schemas import EvaluationResult, TrainRequest, TrainResponse
from api.storage import model_registry_store
from src.persistence import save_agg_store, save_experiment
from src.pipeline import build_experiment

ARTEFACTS_DIR = "artefacts"

router = APIRouter()


@router.post("/train", response_model=TrainResponse)
def train(request: TrainRequest):
    entry = load_dataset(request.csvId)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset id '{request.csvId}' not found.",
        )
    if entry["data_type"] != "train":
        raise HTTPException(
            status_code=400,
            detail=f"Dataset '{request.csvId}' is not a train dataset (got '{entry['data_type']}').",
        )

    df_train: pd.DataFrame = entry["df"]
    agg_store: dict = entry["agg_store"]

    val_id: str | None = entry.get("val_id")
    if val_id:
        val_entry = load_dataset(val_id)
        df_val = val_entry["df"] if val_entry else pd.DataFrame()
    else:
        df_val = pd.DataFrame()

    df_test_for_exp = df_val if not df_val.empty else df_train.head(0)

    try:
        results, val_preds, test_preds, models, feature_map = build_experiment(
            df_train=df_train,
            df_val=df_val,
            df_test=df_test_for_exp,
            seed=request.seed,
            model_keys=request.models,
            parallel=request.parallelTraining,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")

    model_registry_store.clear()
    model_registry_store.update({"models": models, "agg_store": agg_store})

    # ── Persist to disk and record in DB ─────────────────────────────────
    run_id = str(uuid.uuid4())
    run_dir = save_experiment(models, output_dir=ARTEFACTS_DIR, run_name=run_id)
    agg_path = save_agg_store(agg_store, run_dir / "agg_store")
    save_model_run(run_id, str(run_dir), str(agg_path))

    evaluations: list[EvaluationResult] | None = None
    if results:
        evaluations = [
            EvaluationResult(
                modelName=model_key,
                rmsle=float(metrics.get("rmsle", 0.0)),
                mape=float(metrics.get("mape", 0.0)),
                smape=float(metrics.get("smape", 0.0)),
                mdape=float(metrics.get("mdape", 0.0)),
                mae=float(metrics.get("mae", 0.0)),
                rmse=float(metrics.get("rmse", 0.0)),
            )
            for model_key, metrics in results.items()
        ]

    return TrainResponse(
        message="Training complete.",
        evaluations=evaluations or None,
    )
