import uuid

import pandas as pd
from fastapi import APIRouter, HTTPException

from api.db import load_csv, load_latest_train_agg_store, save_dataset
from api.schemas import (
    DataProcessingRequest,
    DataProcessingResponse,
    DataType,
    ProcessedDataset,
)
from src.preprocessing import (
    add_derived_features,
    add_log_target,
    add_temporal_features,
    build_historical_agg_features,
    clean_dataframe,
    clip_price_outliers,
    make_time_split,
    merge_historical_features,
)

router = APIRouter()


@router.post("/data-processing", response_model=DataProcessingResponse)
def data_processing(request: DataProcessingRequest):
    raw_df = load_csv(request.csvId)
    if raw_df is None:
        raise HTTPException(
            status_code=404, detail=f"CSV id '{request.csvId}' not found."
        )

    # ── TEST path ──────────────────────────────────────────────────────────────
    if request.dataType == DataType.test:
        try:
            df_clean = clean_dataframe(raw_df)
        except Exception as exc:
            raise HTTPException(
                status_code=422, detail=f"Failed to clean dataframe: {exc}"
            )

        agg_store = load_latest_train_agg_store()
        if agg_store is None:
            raise HTTPException(
                status_code=400,
                detail="No train dataset found. Run /data-processing with dataType='train' first.",
            )

        try:
            df_test = merge_historical_features(df_clean, agg_store)
            df_test = add_temporal_features(df_test)
            df_test = add_derived_features(df_test)
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Feature engineering on test data failed: {exc}",
            )

        test_id = str(uuid.uuid4())
        save_dataset(test_id, "test", df_test, source_csv_id=request.csvId)
        return DataProcessingResponse(
            message="Test dataset processed and stored.",
            data=[ProcessedDataset(dataType="test", id=test_id)],
        )

    # ── TRAIN path ─────────────────────────────────────────────────────────────
    try:
        df_clean = clean_dataframe(raw_df)
        df_clean = clip_price_outliers(df_clean)
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Failed to clean/clip dataframe: {exc}"
        )

    val_options = request.valOptions
    do_split = val_options is not None

    if do_split:
        try:
            df_train_raw, df_val_raw = make_time_split(
                df_clean,
                val_days=val_options.valDays,
                prevent_cold_start=val_options.preventColdStart,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Time split failed: {exc}")
    else:
        df_train_raw = df_clean
        df_val_raw = pd.DataFrame()

    try:
        agg_store = build_historical_agg_features(df_train_raw)
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Building agg features failed: {exc}"
        )

    try:
        df_train = merge_historical_features(df_train_raw, agg_store)
        df_train = add_temporal_features(df_train)
        df_train = add_derived_features(df_train)
        df_train = add_log_target(df_train)
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Feature engineering on train failed: {exc}"
        )

    val_id: str | None = None
    if do_split and not df_val_raw.empty:
        try:
            df_val = merge_historical_features(df_val_raw, agg_store)
            df_val = add_temporal_features(df_val)
            df_val = add_derived_features(df_val)
            df_val = add_log_target(df_val)
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Feature engineering on validation failed: {exc}",
            )
        val_id = str(uuid.uuid4())
        save_dataset(val_id, "validation", df_val, source_csv_id=request.csvId)

    train_id = str(uuid.uuid4())
    save_dataset(
        train_id,
        "train",
        df_train,
        agg_store=agg_store,
        val_id=val_id,
        source_csv_id=request.csvId,
    )

    result_data = [ProcessedDataset(dataType="train", id=train_id)]
    if val_id:
        result_data.append(ProcessedDataset(dataType="validation", id=val_id))

    return DataProcessingResponse(
        message="Training dataset processed and stored.",
        data=result_data,
    )
