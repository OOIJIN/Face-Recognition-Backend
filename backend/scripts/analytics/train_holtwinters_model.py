from typing import Dict

from statsmodels.tsa.holtwinters import ExponentialSmoothing

from model_utils import (
    build_series_and_exog,
    compute_metrics,
    load_daily_frame,
    split_train_test,
)


def run_holtwinters(test_size: int = 20) -> Dict[str, object]:
    daily = load_daily_frame()
    ts, _exog = build_series_and_exog(daily)  # Holt-Winters ignores exog
    train_ts, test_ts = split_train_test(ts, test_size=test_size)

    model = ExponentialSmoothing(
        train_ts,
        trend="add",
        seasonal="add",
        seasonal_periods=5,
    )
    fit = model.fit(optimized=True)
    pred = fit.forecast(test_size)
    pred.index = test_ts.index
    metrics = compute_metrics(test_ts, pred)
    return {"model": "HoltWinters(add,add,5)", "metrics": metrics, "actual": test_ts, "pred": pred}


if __name__ == "__main__":
    out = run_holtwinters(test_size=20)
    m = out["metrics"]
    print(f"[Holt-Winters] RMSE={m['rmse']:.4f} | MAPE={m['mape']:.2f}%")

