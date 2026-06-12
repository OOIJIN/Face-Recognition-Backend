"""
Walk-forward rolling-mean forecasts aligned with train/test split in model_utils.
Used as a simple baseline and for Timescale/Influx/TDengine round-trip comparisons.
"""

from typing import Tuple

import pandas as pd

from model_utils import compute_metrics, load_daily_frame, build_series_and_exog, split_train_test


def walk_forward_rolling_mean(ts: pd.Series, test_size: int, window: int = 5) -> Tuple[pd.Series, pd.Series]:
    """
    For each day in the test split, predict mean of the prior `window` observations
    (using all data strictly before that day in the full series).
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    train, test = split_train_test(ts, test_size=test_size)
    preds: list[float] = []
    for i in range(len(test)):
        end = len(train) + i
        chunk = ts.iloc[max(0, end - window) : end]
        preds.append(float(chunk.mean()))
    pred = pd.Series(preds, index=test.index, name="pred")
    return test, pred


def run_pandas_rolling_baseline(*, test_size: int = 20, window: int = 5) -> dict:
    daily = load_daily_frame()
    ts, _ex = build_series_and_exog(daily)
    test_ts, pred = walk_forward_rolling_mean(ts, test_size=test_size, window=window)
    metrics = compute_metrics(test_ts, pred)
    return {
        "model": f"RollingMean-{window}d (pandas)",
        "metrics": metrics,
        "actual": test_ts,
        "pred": pred,
        "ingest_sec": None,
        "query_sec": None,
    }
