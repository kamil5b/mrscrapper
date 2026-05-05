from src.evaluation import (
    analyze_prediction_spikes_multi,
    check_categorical_overlap,
    evaluate,
)
from src.features import (
    CAT_IDS,
    GLOBAL_FEATURES,
    SHOP_PRODUCT_FEATURES,
    SHOP_PRODUCT_FEATURES_V2,
)
from src.persistence import (
    load_agg_store,
    load_experiment,
    load_model,
    save_agg_store,
    save_experiment,
    save_model,
)
from src.pipeline import (
    ALL_MODEL_KEYS,
    MODEL_REGISTRY,
    build_experiment,
    infer,
    run_pipeline,
    sliding_window_retrain,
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
from src.training import (
    LGBM_PARAMS,
    XGB_PARAMS,
    XGB_PARAMS_V2,
    encode_ids,
    encode_ids_for_catboost,
    predict_log,
    train_catboost,
    train_lgbm,
    train_xgb,
)
from src.visualization import (
    plot_feature_importance_multi,
    plot_model_comparison_deltas,
    plot_prediction_error_lines,
)

__all__ = [
    # features
    "CAT_IDS",
    "GLOBAL_FEATURES",
    "SHOP_PRODUCT_FEATURES",
    "SHOP_PRODUCT_FEATURES_V2",
    # preprocessing
    "clean_dataframe",
    "clip_price_outliers",
    "make_time_split",
    "build_historical_agg_features",
    "merge_historical_features",
    "add_temporal_features",
    "add_derived_features",
    "add_log_target",
    # training
    "LGBM_PARAMS",
    "XGB_PARAMS",
    "XGB_PARAMS_V2",
    "train_lgbm",
    "train_xgb",
    "train_catboost",
    "predict_log",
    "encode_ids",
    "encode_ids_for_catboost",
    # evaluation
    "evaluate",
    "check_categorical_overlap",
    "analyze_prediction_spikes_multi",
    # visualization
    "plot_model_comparison_deltas",
    "plot_prediction_error_lines",
    "plot_feature_importance_multi",
    # pipeline
    "run_pipeline",
    "sliding_window_retrain",
    "build_experiment",
    "infer",
    "MODEL_REGISTRY",
    "ALL_MODEL_KEYS",
    # persistence
    "save_model",
    "load_model",
    "save_experiment",
    "load_experiment",
    "save_agg_store",
    "load_agg_store",
]
