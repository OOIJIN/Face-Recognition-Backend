from pathlib import Path
import sys


def main() -> None:
    # Allow importing backend.api.attendance_model when this script is run directly.
    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from backend.api.attendance_model import train_and_save_best_model

    out = train_and_save_best_model()
    print(f"Saved best attendance model artifact: {out}")
    print("Model: XGBoostRegressor (uses weather + weekend/day-of-week features + lags)")


if __name__ == "__main__":
    main()
