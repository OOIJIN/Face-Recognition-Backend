import pandas as pd

from model_utils import OUT_DIR
from train_boosting_models import run_lightgbm, run_xgboost
from train_sarimax_model import run_sarimax


def main() -> None:
    test_size = 20

    runs = [run_sarimax(test_size=test_size)]

    for fn in [run_xgboost, run_lightgbm]:
        try:
            runs.append(fn(test_size=test_size))
        except RuntimeError as e:
            print(f"[SKIP] {fn.__name__}: {e}")

    rows = []
    preds = []
    actual_ref = runs[0]["actual"]

    for r in runs:
        row = {
            "category": "forecast_model",
            "model": r["model"],
            "rmse": r["metrics"]["rmse"],
            "mape": r["metrics"]["mape"],
        }
        rows.append(row)
        pred_series = r["pred"].rename(r["model"])
        preds.append(pred_series)

    result_df = pd.DataFrame(rows).sort_values(["rmse", "mape", "model"]).reset_index(drop=True)
    print("\n=== Attendance Model Comparison: SARIMAX, XGBoost, LightGBM ===")
    print("Lower RMSE/MAPE is better.")
    print(result_df.to_string(index=False))

    if not result_df.empty:
        best = result_df.iloc[0]
        print(f"\nBest model by RMSE: {best['model']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUT_DIR / "model_metrics.csv"
    preds_path = OUT_DIR / "test_predictions.csv"

    result_df.to_csv(metrics_path, index=False)
    pred_df = pd.concat([actual_ref.rename("actual"), *preds], axis=1)
    pred_df.to_csv(preds_path, index=True)

    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved predictions to: {preds_path}")


if __name__ == "__main__":
    main()
