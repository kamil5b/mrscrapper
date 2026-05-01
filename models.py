import lightgbm as lgb
import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA


def train_lgb(X, y):

    params_lgb = {
        "objective": "regression_l1",
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "verbosity": -1,
    }
    train_g = lgb.Dataset(X, label=y)
    lgbm = lgb.train(params_lgb, train_g, num_boost_round=1000)
    return lgbm


def train_sgd(X, y):

    # Crucial: SGD requires scaling. Use X_train_g/p as appropriate.
    scaler = StandardScaler().fit(X)

    sgdm = SGDRegressor(loss="huber", max_iter=2000)
    return sgdm.fit(scaler.transform(X), y)


def train_mlpmlp(X, y):
    scaler = StandardScaler().fit(X)
    mlp_app1 = MLPRegressor(hidden_layer_sizes=(256, 128, 64), early_stopping=True)
    mlp_app1.fit(scaler.transform(X), y)


def train_rls(X, y, lam):
    # Ensure X is a numpy array for speed
    X_mat = X.values if hasattr(X, "values") else X
    y_vec = y.values if hasattr(y, "values") else y

    n_features = X_mat.shape[1]
    theta = np.zeros(n_features)
    P = np.eye(n_features) * 100

    for i in range(len(y_vec)):
        x_i = X_mat[i].reshape(-1, 1)
        k = (P @ x_i) / (lam + x_i.T @ P @ x_i)
        error = y_vec[i] - (x_i.T @ theta)
        theta = theta + k.flatten() * error
        P = (1 / lam) * (P - k @ x_i.T @ P)
    return theta


def train_arima(series, steps=72):
    model = ARIMA(series, order=(1, 1, 1))
    model_fit = model.fit()
    return model_fit.forecast(steps=steps)
