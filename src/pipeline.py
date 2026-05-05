from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import evaluate
from src.features import (
    CAT_IDS,
    GLOBAL_FEATURES,
    SHOP_PRODUCT_FEATURES,
    SHOP_PRODUCT_FEATURES_V2,
)
from src.persistence import (
    load_agg_store,
    load_experiment,
    save_agg_store,
    save_experiment,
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
    XGB_PARAMS_V2,
    encode_ids,
    encode_ids_for_catboost,
    predict_log,
    train_catboost,
    train_lgbm,
    train_xgb,
)


def run_pipeline(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    val_days: int = 7,
    clip_outliers: bool = True,
    prevent_cold_start: bool = False,
    split: bool = True,
) -> tuple:
    """
    Parameters
    ----------
    train_raw, test_raw   : raw DataFrames straight from CSV.
    val_days              : how many trailing days to hold out as validation.
                            Ignored when *split=False*.
    clip_outliers         : whether to clip price outliers on the train set.
    prevent_cold_start    : drop val rows whose IDs never appeared in train.
    split                 : when False the entire cleaned train set is used for
                            training (no validation split).  ``df_val`` in the
                            returned tuple will be an empty DataFrame.

    Returns
    -------
    df_train, df_val, df_test, agg_store
    """
    total_steps = 6 if not split else 7
    step = 0

    def _step(msg: str) -> None:
        nonlocal step
        step += 1
        print("=" * 50)
        print(f"Step {step}/{total_steps}: {msg}")

    # ── 1. Clean ──────────────────────────────────────────────────────────────
    _step("Cleaning...")
    train_clean = clean_dataframe(train_raw)
    test_clean = clean_dataframe(test_raw)

    # ── 2. Split (optional) ───────────────────────────────────────────────────
    if split:
        _step(f"Temporal split (val={val_days}d)...")
        df_train, df_val = make_time_split(
            train_clean, val_days=val_days, prevent_cold_start=prevent_cold_start
        )
    else:
        _step("Split skipped — using full dataset for training.")
        df_train = train_clean
        df_val = pd.DataFrame()  # empty, signals "no validation"
        print(f"  Train : {len(df_train):,} rows (all data)")

    # ── 3. Clip outliers (train only) ─────────────────────────────────────────
    if clip_outliers:
        _step("Clipping outliers (train only)...")
        df_train = clip_price_outliers(df_train)
    else:
        _step("Skipping outlier clip.")

    # ── 4. Build agg features (train only — no leakage) ───────────────────────
    _step("Building agg features (train only)...")
    agg_store = build_historical_agg_features(df_train)

    # ── 5. Merge historical features ─────────────────────────────────────────
    _step("Merging historical features...")
    df_train = merge_historical_features(df_train, agg_store)
    if not df_val.empty:
        df_val = merge_historical_features(df_val, agg_store)
    df_test = merge_historical_features(test_clean, agg_store)

    # ── 6. Temporal + derived features ───────────────────────────────────────
    _step("Temporal + derived features...")
    df_train = add_derived_features(add_temporal_features(df_train))
    if not df_val.empty:
        df_val = add_derived_features(add_temporal_features(df_val))
    df_test = add_derived_features(add_temporal_features(df_test))

    # ── 7. Log-transform target ───────────────────────────────────────────────
    _step("Log-transforming target...")
    df_train = add_log_target(df_train)
    if not df_val.empty:
        df_val = add_log_target(df_val)

    val_shape = df_val.shape if not df_val.empty else "(none)"
    print(f"\nTrain:{df_train.shape} | Val:{val_shape} | Test:{df_test.shape}")
    return df_train, df_val, df_test, agg_store


def sliding_window_retrain(
    df_historical: pd.DataFrame,
    df_new: pd.DataFrame,
    df_test: pd.DataFrame,
    window_days: int = 90,
    val_days: int = 7,
    clip_outliers: bool = True,
    split: bool = True,
    date_col: str = "capturedAt",
) -> tuple:
    print("=" * 50)
    print(f"SLIDING WINDOW RETRAIN  (window={window_days}d, val={val_days}d)")
    print("=" * 50)

    df_all = pd.concat([df_historical, df_new], ignore_index=True)
    df_all = clean_dataframe(df_all)
    df_all = df_all.sort_values(date_col).reset_index(drop=True)

    total_days = (df_all[date_col].max() - df_all[date_col].min()).days
    print(f"\nCombined : {len(df_all):,} rows  |  {total_days} days total")

    cutoff_window = df_all[date_col].max() - pd.Timedelta(days=window_days)
    df_window = df_all[df_all[date_col] > cutoff_window].reset_index(drop=True)
    print(
        f"Windowed : {len(df_window):,} rows  "
        f"({df_window[date_col].min().date()} → {df_window[date_col].max().date()})"
    )

    return run_pipeline(
        train_raw=df_window,
        test_raw=df_test,
        val_days=val_days,
        clip_outliers=clip_outliers,
        split=split,
    )


# ---------------------------------------------------------------------------
# Registry: every trainable model defined once as a spec dict.
#
# Keys
# ----
# label        : human-readable name used in evaluate()
# trainer      : 'lgbm' | 'xgb' | 'catboost'
# feature_set  : 'global' | 'sp' | 'sp_v2'
# encode       : None | 'int' | 'catboost'   (only relevant for sp)
# train_kwargs : extra kwargs forwarded to the trainer
# ---------------------------------------------------------------------------
MODEL_REGISTRY: dict[str, dict] = {
    "naive": {
        "label": "Naive Baseline",
        "trainer": None,  # computed directly, no training
        "feature_set": None,
    },
    "lgbm_global": {
        "label": "LightGBM | Global",
        "trainer": "lgbm",
        "feature_set": "global",
        "encode": None,
        "train_kwargs": {},
    },
    "lgbm_sp": {
        "label": "LightGBM | SP",
        "trainer": "lgbm",
        "feature_set": "sp",
        "encode": "int",
        "train_kwargs": {"cat_features": CAT_IDS},
    },
    "xgb_global": {
        "label": "XGBoost | Global",
        "trainer": "xgb",
        "feature_set": "global",
        "encode": None,
        "train_kwargs": {},
    },
    "xgb_sp": {
        "label": "XGBoost | SP",
        "trainer": "xgb",
        "feature_set": "sp",
        "encode": "int",
        "train_kwargs": {},
    },
    "catboost_global": {
        "label": "CatBoost | Global",
        "trainer": "catboost",
        "feature_set": "global",
        "encode": None,
        "train_kwargs": {"cat_features": []},
    },
    "catboost_sp": {
        "label": "CatBoost | SP",
        "trainer": "catboost",
        "feature_set": "sp",
        "encode": "catboost",
        "train_kwargs": {"cat_features": CAT_IDS},
    },
    "ensemble": {
        "label": "Adaptive Ensemble",
        "trainer": None,  # derived from lgbm_global + lgbm_sp
        "feature_set": None,
        "depends_on": ["lgbm_global", "lgbm_sp"],
    },
    "lgbm_sp_v2": {
        "label": "LightGBM | SP | v2",
        "trainer": "lgbm",
        "feature_set": "sp_v2",
        "encode": None,
        "train_kwargs": {"cat_features": []},
    },
    "xgb_sp_v2": {
        "label": "XGBoost | SP | v2",
        "trainer": "xgb",
        "feature_set": "sp_v2",
        "encode": None,
        "train_kwargs": {"params": XGB_PARAMS_V2},
    },
    "catboost_sp_v2": {
        "label": "CatBoost | SP | v2",
        "trainer": "catboost",
        "feature_set": "sp_v2",
        "encode": None,
        "train_kwargs": {
            "cat_features": [],
            "iterations": 3000,
            "early_stopping_rounds": 200,
        },
    },
    "catboost_sp_v3": {
        "label": "CatBoost | SP | v3",
        "trainer": "catboost",
        "feature_set": "sp_v2",
        "encode": None,
        "train_kwargs": {
            "cat_features": [],
            "iterations": 5000,
            "early_stopping_rounds": 300,
            "learning_rate": 0.01,
        },
    },
}

ALL_MODEL_KEYS: list[str] = list(MODEL_REGISTRY.keys())


def _resolve_keys(model_keys: list[str] | None) -> list[str]:
    """Expand requested keys, always prepending naive and injecting ensemble
    dependencies.  Unknown keys raise ValueError immediately."""
    if model_keys is None:
        return ALL_MODEL_KEYS

    unknown = set(model_keys) - set(MODEL_REGISTRY)
    if unknown:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(
            f"Unknown model key(s): {sorted(unknown)}.\nValid keys: {valid}"
        )

    resolved: list[str] = []
    # naive baseline always runs — it is free and needed for delta plots
    if "naive" not in model_keys:
        resolved.append("naive")

    for key in model_keys:
        spec = MODEL_REGISTRY[key]
        # inject dependencies silently (ensemble needs lgbm_global + lgbm_sp)
        for dep in spec.get("depends_on", []):
            if dep not in resolved and dep not in model_keys:
                resolved.append(dep)
        resolved.append(key)

    # stable order: preserve registry order for keys that were pulled in
    seen: set[str] = set()
    ordered: list[str] = []
    for k in ALL_MODEL_KEYS:
        if k in resolved and k not in seen:
            ordered.append(k)
            seen.add(k)
    return ordered


def build_experiment(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    seed: int = 422,
    model_keys: list[str] | None = None,
    save_dir: str | Path | None = None,
    run_name: str = "experiment",
    parallel: bool = False,
) -> tuple:
    """
    Train and evaluate models.

    Parameters
    ----------
    df_train, df_val, df_test : prepared DataFrames from run_pipeline().
    seed       : random seed forwarded to every trainer.
    model_keys : list of keys from MODEL_REGISTRY to run, e.g.
                 ``['lgbm_sp_v2']``.
                 When *None* (default) every model in the registry is run.
                 Unknown keys raise ValueError.
    save_dir   : if given, all trained models are saved to
                 ``save_dir/<run_name>/`` via :func:`save_experiment`.
    run_name   : sub-directory name used when *save_dir* is set.
    parallel   : if True, standard trainable models are submitted to a
                 ThreadPoolExecutor and trained concurrently.  ``naive`` and
                 ``ensemble`` always run sequentially (ensemble depends on
                 lgbm_global + lgbm_sp being finished first).

    Returns
    -------
    results    : dict  — evaluation metrics per model key
    val_preds  : dict  — val predictions per model key
    test_preds : dict  — test predictions per model key
    models     : dict  — fitted model objects
    feature_map: dict  — model_key -> feature list used
    """
    keys = _resolve_keys(model_keys)

    results: dict = {}
    val_preds: dict = {}
    test_preds: dict = {}
    models: dict = {}

    has_val = not df_val.empty

    y_train = df_train["log_price"]
    y_val_log = df_val["log_price"] if has_val else pd.Series(dtype=float)
    y_val = df_val["price"] if has_val else None

    # ── Pre-build all feature slices and encoded variants up-front ────────────
    def _val_slice(cols):
        return df_val[cols] if has_val else pd.DataFrame(columns=cols)

    X: dict = {
        "global": (
            df_train[GLOBAL_FEATURES],
            _val_slice(GLOBAL_FEATURES),
            df_test[GLOBAL_FEATURES],
        ),
        "sp": (
            df_train[SHOP_PRODUCT_FEATURES],
            _val_slice(SHOP_PRODUCT_FEATURES),
            df_test[SHOP_PRODUCT_FEATURES],
        ),
        "sp_v2": (
            df_train[SHOP_PRODUCT_FEATURES_V2],
            _val_slice(SHOP_PRODUCT_FEATURES_V2),
            df_test[SHOP_PRODUCT_FEATURES_V2],
        ),
    }
    # encoded variants of sp (only materialised if sp keys are requested)
    _sp_needs_int = any(MODEL_REGISTRY.get(k, {}).get("encode") == "int" for k in keys)
    _sp_needs_cb = any(
        MODEL_REGISTRY.get(k, {}).get("encode") == "catboost" for k in keys
    )
    X_sp_int = encode_ids(*X["sp"], CAT_IDS, nan=0) if _sp_needs_int else None
    X_sp_cb = encode_ids_for_catboost(*X["sp"], CAT_IDS) if _sp_needs_cb else None

    def _get_X(feature_set: str, encode: str | None) -> tuple:
        """Return (X_train, X_val, X_test) for the given feature-set/encoding."""
        if feature_set == "sp" and encode == "int":
            return X_sp_int
        if feature_set == "sp" and encode == "catboost":
            return X_sp_cb
        return X[feature_set]

    # ── Feature map (for importance plotting) ─────────────────────────────────
    _feat_for_set = {
        "global": GLOBAL_FEATURES,
        "sp": SHOP_PRODUCT_FEATURES,
        "sp_v2": SHOP_PRODUCT_FEATURES_V2,
    }
    feature_map: dict = {
        k: _feat_for_set[MODEL_REGISTRY[k]["feature_set"]]
        for k in keys
        if MODEL_REGISTRY[k].get("feature_set") in _feat_for_set
    }

    # ── Train / evaluate each key ─────────────────────────────────────────────
    # Keys that cannot be parallelised: naive (no training) and ensemble
    # (depends on lgbm_global + lgbm_sp results).
    SEQUENTIAL_KEYS = {"naive", "ensemble"}
    parallel_keys = [k for k in keys if k not in SEQUENTIAL_KEYS]
    sequential_keys = [k for k in keys if k in SEQUENTIAL_KEYS]

    def _train_single(key: str) -> tuple[str, object | None, dict, dict]:
        """Train one standard model and return (key, model, val_p, test_p)."""
        spec = MODEL_REGISTRY[key]
        trainer = spec["trainer"]
        fs = spec["feature_set"]
        enc = spec.get("encode")
        kwargs = {**spec.get("train_kwargs", {}), "seed": seed}
        X_train_k, X_val_k, X_test_k = _get_X(fs, enc)

        print(f"\n{'─' * 50}\n  {key}\n{'─' * 50}")

        if trainer == "lgbm":
            model = train_lgbm(X_train_k, y_train, X_val_k, y_val_log, **kwargs)
        elif trainer == "xgb":
            model = train_xgb(X_train_k, y_train, X_val_k, y_val_log, **kwargs)
        elif trainer == "catboost":
            model = train_catboost(X_train_k, y_train, X_val_k, y_val_log, **kwargs)
        else:
            raise ValueError(f"Unknown trainer {trainer!r} for key {key!r}")

        t_preds = np.expm1(predict_log(model, X_test_k, trainer))
        v_preds = None
        v_result = None
        if has_val:
            v_preds = np.expm1(predict_log(model, X_val_k, trainer))
            v_result = evaluate(y_val.values, v_preds, spec["label"])
        return key, model, v_preds, v_result, t_preds

    # ── Run trainable models (parallel or sequential) ──────────────────────────
    if parallel and parallel_keys:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        print(f"\nParallel training: {parallel_keys}")
        with ThreadPoolExecutor() as executor:
            futures = {executor.submit(_train_single, k): k for k in parallel_keys}
            for future in as_completed(futures):
                key, model, v_preds, v_result, t_preds = future.result()
                models[key] = model
                test_preds[key] = t_preds
                if has_val and v_preds is not None:
                    val_preds[key] = v_preds
                    results[key] = v_result
    else:
        for key in parallel_keys:
            key, model, v_preds, v_result, t_preds = _train_single(key)
            models[key] = model
            test_preds[key] = t_preds
            if has_val and v_preds is not None:
                val_preds[key] = v_preds
                results[key] = v_result

    # ── Sequential keys (naive + ensemble) ────────────────────────────────────
    for key in sequential_keys:
        spec = MODEL_REGISTRY[key]
        label = spec["label"]
        trainer = spec["trainer"]

        print(f"\n{'─' * 50}")
        print(f"  {key}")
        print(f"{'─' * 50}")

        # ── naive ──────────────────────────────────────────────────────────
        if key == "naive":
            test_preds["naive"] = (
                df_test["last_known_price"].fillna(df_test["item_price_mean"]).values
            )
            if has_val:
                val_naive = (
                    df_val["last_known_price"].fillna(df_val["item_price_mean"]).values
                )
                val_preds["naive"] = val_naive
                results["naive"] = evaluate(y_val.values, val_naive, label)
            continue

        # ── ensemble (depends on lgbm_global + lgbm_sp already trained) ────
        if key == "ensemble":
            if "lgbm_global" not in models or "lgbm_sp" not in models:
                print("  Skipping ensemble: lgbm_global or lgbm_sp not available.")
                continue
            X_val_g, X_test_g = X["global"][1], X["global"][2]
            X_val_sp_int, X_test_sp_int = X_sp_int[1], X_sp_int[2]

            if has_val:
                obs_val = X_val_g["model_obs_count"].fillna(0).values
                w_sp_val = np.clip(obs_val / (obs_val + 50), 0, 1)
                log_g_val = predict_log(models["lgbm_global"], X_val_g, "lgbm")
                log_sp_val = predict_log(models["lgbm_sp"], X_val_sp_int, "lgbm")
                val_preds["ensemble"] = np.expm1(
                    (1 - w_sp_val) * log_g_val + w_sp_val * log_sp_val
                )
                results["ensemble"] = evaluate(
                    y_val.values, val_preds["ensemble"], label
                )

            obs_test = X_test_g["model_obs_count"].fillna(0).values
            w_sp_test = np.clip(obs_test / (obs_test + 50), 0, 1)
            log_g_test = predict_log(models["lgbm_global"], X_test_g, "lgbm")
            log_sp_test = predict_log(models["lgbm_sp"], X_test_sp_int, "lgbm")
            test_preds["ensemble"] = np.expm1(
                (1 - w_sp_test) * log_g_test + w_sp_test * log_sp_test
            )
            continue

        # ensemble is always last in sequential_keys, standard models already done

    if save_dir is not None:
        print(f"\n{'=' * 50}")
        print("Saving models...")
        save_experiment(models, output_dir=save_dir, run_name=run_name)

    return results, val_preds, test_preds, models, feature_map


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def infer(
    df_raw: pd.DataFrame,
    run_dir: str | Path,
    agg_store_path: str | Path,
    model_key: str,
) -> np.ndarray:
    """Run end-to-end inference on new raw data using a previously saved run.

    Parameters
    ----------
    df_raw          : raw DataFrame in the same schema as the training CSV.
    run_dir         : directory written by :func:`save_experiment`
                      (contains the manifest.json and model files).
    agg_store_path  : .pkl file written by :func:`save_agg_store`.
    model_key       : key of the model to use for prediction,
                      e.g. ``'lgbm_sp_v2'``.

    Returns
    -------
    np.ndarray  predicted prices (original IDR scale, not log)
    """
    # ── Load artefacts ────────────────────────────────────────────────────────
    print(f"  Loading agg_store from {agg_store_path}")
    store = load_agg_store(agg_store_path)

    print(f"  Loading model '{model_key}' from {run_dir}")
    models = load_experiment(run_dir)
    if model_key not in models:
        available = list(models.keys())
        raise KeyError(f"Model '{model_key}' not found in run.  Available: {available}")
    model = models[model_key]

    # ── Feature engineering (mirrors run_pipeline, test path only) ────────────
    df = clean_dataframe(df_raw)
    df = merge_historical_features(df, store)
    df = add_derived_features(add_temporal_features(df))

    # ── Select feature set and encoding from registry ─────────────────────────
    spec = MODEL_REGISTRY.get(model_key)
    if spec is None:
        raise KeyError(f"'{model_key}' is not in MODEL_REGISTRY.")

    fs = spec.get("feature_set")
    enc = spec.get("encode")
    trainer = spec.get("trainer")

    if fs == "global":
        X = df[GLOBAL_FEATURES]
    elif fs == "sp":
        X = df[SHOP_PRODUCT_FEATURES]
        if enc == "int":
            # use unseen-id value 0 consistent with training
            for col in CAT_IDS:
                X = X.copy()
                X[col] = X[col].astype("category").cat.codes
        elif enc == "catboost":
            X = X.copy()
            for col in CAT_IDS:
                X[col] = X[col].astype(str)
    elif fs == "sp_v2":
        X = df[SHOP_PRODUCT_FEATURES_V2]
    else:
        raise ValueError(f"Unknown feature_set {fs!r} for model '{model_key}'")

    log_preds = predict_log(model, X, trainer)
    return np.expm1(log_preds)
