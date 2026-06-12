from typing import Dict

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from model_utils import (
    build_series_and_exog,
    compute_metrics,
    load_daily_frame,
    split_exog,
    split_train_test,
)


def run_sarimax(test_size: int = 20) -> Dict[str, object]:
    daily = load_daily_frame()
    ts, exog = build_series_and_exog(daily)
    train_ts, test_ts = split_train_test(ts, test_size=test_size)
    exog_train, exog_test = split_exog(exog, test_size=test_size)

    model = SARIMAX(
        train_ts,
        exog=exog_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 5),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    result = model.fit(disp=False)
    pred = result.get_forecast(steps=test_size, exog=exog_test).predicted_mean
    pred.index = test_ts.index
    metrics = compute_metrics(test_ts, pred)
    return {"model": "SARIMAX(1,1,1)x(1,1,1,5)", "metrics": metrics, "actual": test_ts, "pred": pred}


if __name__ == "__main__":
    out = run_sarimax(test_size=20)
    m = out["metrics"]
    print(f"[SARIMAX] RMSE={m['rmse']:.4f} | MAPE={m['mape']:.2f}%")

