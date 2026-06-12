"""
SARIMAX Attendance Prediction Model
=====================================
Uses the 2018-2019 NYC daily attendance dataset to:
  1. Aggregate attendance rate across all schools per day
  2. Produce EDA plots (time series, decomposition, ACF/PACF)
  3. Fit SARIMAX(1,1,1)(1,1,1)[5] with day-of-week exog
  4. Evaluate on the last 20 business days (RMSE, MAPE)
  5. Forecast the next 10 business days with confidence intervals

Outputs are saved to:  FYP/result/analytics/
"""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")  # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[3]   # backend/scripts/analytics/sarimax_attendance.py → FYP/
CSV_PATH = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_20240429.csv"
OUT_DIR = PROJECT_ROOT / "result" / "analytics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-darkgrid")
FIGSIZE = (14, 5)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load & Preprocess
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  SARIMAX Attendance Prediction")
print("=" * 60)

print("\n[1/6] Loading data …")
df = pd.read_csv(CSV_PATH, parse_dates=["Date"], date_format="%Y%m%d")
print(f"      Rows loaded : {len(df):,}")
print(f"      Schools     : {df['School DBN'].nunique():,}")
print(f"      Date range  : {df['Date'].min().date()} → {df['Date'].max().date()}")

# Aggregate across all schools per day
daily = (
    df.groupby("Date")[["Enrolled", "Present"]]
    .sum()
    .reset_index()
    .sort_values("Date")
)
daily["attendance_rate"] = daily["Present"] / daily["Enrolled"] * 100  # in %

# Reindex to business-day frequency, forward-fill any missing days
ts = daily.set_index("Date")["attendance_rate"]
ts = ts.asfreq("B").ffill()   # B = business days

print(f"      Business days in series: {len(ts)}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. EDA – Time-series Overview
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/6] Generating EDA plots …")

fig, ax = plt.subplots(figsize=FIGSIZE)
ax.plot(ts.index, ts.values, color="#4A90D9", linewidth=0.9)
ax.set_title("Daily Attendance Rate – All Schools (2018-2019)", fontsize=14, fontweight="bold")
ax.set_ylabel("Attendance Rate (%)")
ax.set_xlabel("Date")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator())
plt.xticks(rotation=40)
plt.tight_layout()
fig.savefig(OUT_DIR / "01_attendance_timeseries.png", dpi=150)
plt.close(fig)
print("      Saved: 01_attendance_timeseries.png")

# Seasonal decomposition (weekly period = 5 business days)
PERIOD = 5
decomp = seasonal_decompose(ts, model="additive", period=PERIOD)

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
decomp.observed.plot(ax=axes[0], color="#4A90D9");  axes[0].set_ylabel("Observed")
decomp.trend.plot(ax=axes[1], color="#E87722");     axes[1].set_ylabel("Trend")
decomp.seasonal.plot(ax=axes[2], color="#50C878");  axes[2].set_ylabel("Seasonal")
decomp.resid.plot(ax=axes[3], color="#C0392B");     axes[3].set_ylabel("Residual")
axes[0].set_title("Seasonal Decomposition (Weekly Period)", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(OUT_DIR / "02_decomposition.png", dpi=150)
plt.close(fig)
print("      Saved: 02_decomposition.png")

# ACF / PACF
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(ts.dropna(),  lags=40, ax=axes[0], color="#4A90D9")
plot_pacf(ts.dropna(), lags=40, ax=axes[1], color="#E87722", method="ywm")
axes[0].set_title("ACF – Attendance Rate")
axes[1].set_title("PACF – Attendance Rate")
plt.tight_layout()
fig.savefig(OUT_DIR / "03_acf_pacf.png", dpi=150)
plt.close(fig)
print("      Saved: 03_acf_pacf.png")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Train / Test Split
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/6] Train/test split …")
TEST_SIZE = 20

train_ts = ts.iloc[:-TEST_SIZE]
test_ts  = ts.iloc[-TEST_SIZE:]

def make_exog(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Day-of-week as a single numeric exogenous variable (Mon=0 … Fri=4)."""
    return pd.DataFrame({"dow": index.dayofweek.astype(float)}, index=index)

exog_train = make_exog(train_ts.index)
exog_test  = make_exog(test_ts.index)

print(f"      Train : {train_ts.index[0].date()} → {train_ts.index[-1].date()} ({len(train_ts)} days)")
print(f"      Test  : {test_ts.index[0].date()}  → {test_ts.index[-1].date()}  ({len(test_ts)} days)")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Fit SARIMAX
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/6] Fitting SARIMAX(1,1,1)(1,1,1)[5] …")

model = SARIMAX(
    train_ts,
    exog=exog_train,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, PERIOD),
    enforce_stationarity=False,
    enforce_invertibility=False,
)
result = model.fit(disp=False)
print(result.summary())

# ─────────────────────────────────────────────────────────────────────────────
# 5. Evaluate on Test Set
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/6] Evaluating on test set …")

forecast_obj = result.get_forecast(steps=TEST_SIZE, exog=exog_test)
pred_mean = forecast_obj.predicted_mean
pred_ci   = forecast_obj.conf_int(alpha=0.05)

rmse = np.sqrt(mean_squared_error(test_ts, pred_mean))
mape = np.mean(np.abs((test_ts.values - pred_mean.values) / test_ts.values)) * 100

print(f"\n  ┌─────────────────────────────┐")
print(f"  │  Test RMSE : {rmse:6.3f} pp       │")
print(f"  │  Test MAPE : {mape:6.2f} %        │")
print(f"  └─────────────────────────────┘")
print("  (pp = percentage-point error in attendance rate)")

fig, ax = plt.subplots(figsize=FIGSIZE)
ax.plot(train_ts.index[-60:], train_ts.values[-60:], color="#4A90D9", label="Train (last 60 days)", linewidth=1.2)
ax.plot(test_ts.index, test_ts.values, color="#2ECC71", label="Actual (test)", linewidth=1.5, marker="o", markersize=4)
ax.plot(pred_mean.index, pred_mean.values, color="#E87722", label="SARIMAX Forecast", linewidth=1.5, linestyle="--", marker="s", markersize=4)
ax.fill_between(pred_ci.index, pred_ci.iloc[:, 0], pred_ci.iloc[:, 1], color="#E87722", alpha=0.15, label="95% CI")
ax.set_title(f"SARIMAX Forecast vs Actual  |  RMSE={rmse:.3f} pp  |  MAPE={mape:.2f}%",
             fontsize=12, fontweight="bold")
ax.set_ylabel("Attendance Rate (%)")
ax.set_xlabel("Date")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
plt.xticks(rotation=30)
plt.tight_layout()
fig.savefig(OUT_DIR / "04_forecast_vs_actual.png", dpi=150)
plt.close(fig)
print("\n      Saved: 04_forecast_vs_actual.png")

# ─────────────────────────────────────────────────────────────────────────────
# 6. 10-Day Future Forecast
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6/6] Generating 10-day future forecast …")

FUTURE_DAYS = 10
# Refit on the FULL series for best future forecast
full_model = SARIMAX(
    ts,
    exog=make_exog(ts.index),
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, PERIOD),
    enforce_stationarity=False,
    enforce_invertibility=False,
)
full_result = full_model.fit(disp=False)

# Build future business-day index
last_date    = ts.index[-1]
future_index = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=FUTURE_DAYS)
exog_future  = make_exog(future_index)

future_fc    = full_result.get_forecast(steps=FUTURE_DAYS, exog=exog_future)
future_mean  = future_fc.predicted_mean
future_ci    = future_fc.conf_int(alpha=0.05)
future_mean.index = future_index
future_ci.index   = future_index

fig, ax = plt.subplots(figsize=FIGSIZE)
history_tail = ts.iloc[-40:]
ax.plot(history_tail.index, history_tail.values, color="#4A90D9", label="Historical (last 40 days)", linewidth=1.2)
ax.axvline(x=ts.index[-1], color="grey", linestyle=":", linewidth=1.2, label="Forecast start")
ax.plot(future_mean.index, future_mean.values, color="#E87722", label="10-day Forecast",
        linewidth=2, linestyle="--", marker="o", markersize=6)
ax.fill_between(future_ci.index, future_ci.iloc[:, 0], future_ci.iloc[:, 1],
                color="#E87722", alpha=0.2, label="95% CI")
ax.set_title("SARIMAX – 10-Day Future Attendance Forecast", fontsize=13, fontweight="bold")
ax.set_ylabel("Predicted Attendance Rate (%)")
ax.set_xlabel("Date")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
plt.xticks(rotation=30)
plt.tight_layout()
fig.savefig(OUT_DIR / "05_future_forecast.png", dpi=150)
plt.close(fig)
print("      Saved: 05_future_forecast.png")

# Print the future forecast table
print("\n  📅 10-Day Forecast (attendance rate %):")
print("  " + "-" * 48)
print(f"  {'Date':<14} {'Predicted':>10} {'Lower 95%':>11} {'Upper 95%':>11}")
print("  " + "-" * 48)
for date, pred, lo, hi in zip(
    future_mean.index,
    future_mean.values,
    future_ci.iloc[:, 0].values,
    future_ci.iloc[:, 1].values,
):
    print(f"  {str(date.date()):<14} {pred:>9.2f}%  {lo:>9.2f}%  {hi:>9.2f}%")
print("  " + "-" * 48)

print(f"\n✅  All outputs saved to: {OUT_DIR}")
print("=" * 60)
