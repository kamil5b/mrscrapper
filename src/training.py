import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "max_depth": -1,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "n_jobs": -1,
}

XGB_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "learning_rate": 0.05,
    "max_depth": 7,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "tree_method": "hist",
    "verbosity": 0,
    "n_jobs": -1,
}

XGB_PARAMS_V2 = {
    **XGB_PARAMS,
    "min_child_weight": 5,  # less conservative than v1
}


def train_lgbm(
    X_train,
    y_train,
    X_val,
    y_val_log,
    params=None,
    num_boost_round: int = 2000,
    early_stopping_rounds: int = 100,
    cat_features=None,
    seed: int = None,
) -> lgb.Booster:
    params = params or LGBM_PARAMS
    if seed is not None:
        params = {**params, "seed": seed}
    dtrain = lgb.Dataset(
        X_train, label=y_train, categorical_feature=cat_features or "auto"
    )
    dval = lgb.Dataset(
        X_val,
        label=y_val_log,
        categorical_feature=cat_features or "auto",
        reference=dtrain,
    )
    callbacks = [
        lgb.early_stopping(early_stopping_rounds, verbose=True),
        lgb.log_evaluation(100),
    ]
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        callbacks=callbacks,
    )
    print(
        f"  Best iter : {model.best_iteration}  |  "
        f"Val RMSE (log) : {model.best_score['valid_0']['rmse']:.4f}"
    )
    return model


def train_xgb(
    X_train,
    y_train,
    X_val,
    y_val_log,
    params=None,
    num_boost_round: int = 2000,
    early_stopping_rounds: int = 100,
    seed: int = None,
) -> xgb.Booster:
    params = params or XGB_PARAMS
    if seed is not None:
        params = {**params, "seed": seed}
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val_log)
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=[(dval, "val")],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=100,
    )
    print(
        f"  Best iter : {model.best_iteration}  |  "
        f"Val RMSE (log) : {model.best_score:.4f}"
    )
    return model


def train_catboost(
    X_train,
    y_train,
    X_val,
    y_val_log,
    cat_features=None,
    iterations: int = 2000,
    early_stopping_rounds: int = 100,
    learning_rate: float = 0.05,
    seed: int = None,
) -> CatBoostRegressor:
    model = CatBoostRegressor(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=7,
        loss_function="RMSE",
        eval_metric="RMSE",
        cat_features=cat_features or [],
        early_stopping_rounds=early_stopping_rounds,
        verbose=100,
        thread_count=-1,
        random_seed=seed,
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val_log), use_best_model=True)
    print(
        f"  Best iter : {model.best_iteration_}  |  "
        f"Val RMSE (log) : {model.best_score_['validation']['RMSE']:.4f}"
    )
    return model


def predict_log(model, X: pd.DataFrame, model_type: str) -> np.ndarray:
    if model_type == "lgbm":
        return model.predict(X)
    elif model_type == "xgb":
        return model.predict(xgb.DMatrix(X))
    elif model_type == "catboost":
        return model.predict(X)
    raise ValueError(f"Unknown model_type: {model_type!r}")


def encode_ids(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    id_cols: list,
    nan: int = -1,
) -> tuple:
    df_train, df_val, df_test = df_train.copy(), df_val.copy(), df_test.copy()
    for col in id_cols:
        enc = {v: i for i, v in enumerate(df_train[col].unique())}
        df_train[col] = df_train[col].map(enc).fillna(nan).astype(int)
        df_val[col] = df_val[col].map(enc).fillna(nan).astype(int)
        df_test[col] = df_test[col].map(enc).fillna(nan).astype(int)
    return df_train, df_val, df_test


def encode_ids_for_catboost(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    id_cols: list,
) -> tuple:
    df_train, df_val, df_test = df_train.copy(), df_val.copy(), df_test.copy()
    for col in id_cols:
        df_train[col] = df_train[col].astype(str)
        df_val[col] = df_val[col].astype(str)
        df_test[col] = df_test[col].astype(str)
    return df_train, df_val, df_test
