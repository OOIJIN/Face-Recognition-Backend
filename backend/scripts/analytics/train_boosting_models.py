from typing import Dict

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from model_utils import (
    build_series_and_exog,
    build_supervised_features,
    compute_metrics,
    load_daily_frame,
)


def _split_xy_for_timeseries(X: pd.DataFrame, y: pd.Series, test_size: int):
    if test_size <= 0 or test_size >= len(X):
        raise ValueError("test_size must be in (0, len(X))")
    X_train, X_test = X.iloc[:-test_size], X.iloc[-test_size:]
    y_train, y_test = y.iloc[:-test_size], y.iloc[-test_size:]
    return X_train, X_test, y_train, y_test


def run_histgbr(test_size: int = 20) -> Dict[str, object]:
    daily = load_daily_frame()
    ts, exog = build_series_and_exog(daily)
    X, y = build_supervised_features(ts, exog, max_lag=10)
    X_train, X_test, y_train, y_test = _split_xy_for_timeseries(X, y, test_size)

    model = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_depth=5,
        max_iter=400,
        random_state=42,
    )
    model.fit(X_train, y_train)
    pred_vals = model.predict(X_test)
    pred = pd.Series(pred_vals, index=y_test.index)
    metrics = compute_metrics(y_test, pred)
    return {"model": "HistGradientBoosting", "metrics": metrics, "actual": y_test, "pred": pred}


def run_xgboost(test_size: int = 20) -> Dict[str, object]:
    try:
        from xgboost import XGBRegressor
    except Exception as e:
        raise RuntimeError("xgboost not installed") from e

    daily = load_daily_frame()
    ts, exog = build_series_and_exog(daily)
    X, y = build_supervised_features(ts, exog, max_lag=14)
    X_train, X_test, y_train, y_test = _split_xy_for_timeseries(X, y, test_size)

    model = XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
    )
    model.fit(X_train, y_train)
    pred_vals = model.predict(X_test)
    pred = pd.Series(pred_vals, index=y_test.index)
    metrics = compute_metrics(y_test, pred)
    return {"model": "XGBoostRegressor", "metrics": metrics, "actual": y_test, "pred": pred}


def run_lightgbm(test_size: int = 20) -> Dict[str, object]:
    try:
        from lightgbm import LGBMRegressor
    except Exception as e:
        raise RuntimeError("lightgbm not installed") from e

    daily = load_daily_frame()
    ts, exog = build_series_and_exog(daily)
    X, y = build_supervised_features(ts, exog, max_lag=14)
    X_train, X_test, y_train, y_test = _split_xy_for_timeseries(X, y, test_size)

    model = LGBMRegressor(
        n_estimators=700,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
    )
    model.fit(X_train, y_train)
    pred_vals = model.predict(X_test)
    pred = pd.Series(pred_vals, index=y_test.index)
    metrics = compute_metrics(y_test, pred)
    return {"model": "LightGBMRegressor", "metrics": metrics, "actual": y_test, "pred": pred}


if __name__ == "__main__":
    for fn in [run_histgbr, run_xgboost, run_lightgbm]:
        try:
            out = fn(test_size=20)
            m = out["metrics"]
            print(f"[{out['model']}] RMSE={m['rmse']:.4f} | MAPE={m['mape']:.2f}%")
        except RuntimeError as e:
            print(f"[SKIP] {fn.__name__}: {e}")

