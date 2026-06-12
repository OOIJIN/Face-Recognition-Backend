from typing import Dict

import pandas as pd
from statsmodels.tsa.ar_model import AutoReg

from model_utils import (
    build_series_and_exog,
    compute_metrics,
    load_daily_frame,
    split_exog,
    split_train_test,
)


def run_autoreg(test_size: int = 20, lags: int = 10) -> Dict[str, object]:
    daily = load_daily_frame()
    ts, exog = build_series_and_exog(daily)
    train_ts, test_ts = split_train_test(ts, test_size=test_size)
    exog_train, exog_test = split_exog(exog, test_size=test_size)

    model = AutoReg(
        train_ts,
        lags=lags,
        trend="c",
        seasonal=True,
        period=5,
        exog=exog_train,
        old_names=False,
    )
    fit = model.fit()

    pred = fit.predict(
        start=len(train_ts),
        end=len(train_ts) + test_size - 1,
        exog_oos=exog_test,
    )
    pred = pd.Series(pred.values, index=test_ts.index)
    metrics = compute_metrics(test_ts, pred)
    return {"model": f"AutoReg(lags={lags},seasonal=5)", "metrics": metrics, "actual": test_ts, "pred": pred}


if __name__ == "__main__":
    out = run_autoreg(test_size=20, lags=10)
    m = out["metrics"]
    print(f"[AutoReg] RMSE={m['rmse']:.4f} | MAPE={m['mape']:.2f}%")

