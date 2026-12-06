import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.env_twin import EnvironmentalDigitalTwin
from src.schemas import RegionName

HORIZON_HRS = 6       # Predict 6 hours into the future
TOTAL_DAYS = 60       # 60 days = 1,440 hourly observations per region
TRAIN_RATIO = 0.80    # Chronological split: Days 1-48 train, Days 49-60 test


def build_dataset(seed: int = 42) -> pd.DataFrame:
    """
    Generates multi-region hourly telemetry with realistic AR(1) weather fronts
    and cloud-cover noise, then engineers cyclical, lag, and rolling features.
    """
    rng = np.random.default_rng(seed)
    total_hours = TOTAL_DAYS * 24
    region_frames = []

    for region in RegionName:
        rows = []
        # Autoregressive weather & cloud anomalies (today's front persists into next hour)
        twb_anomaly = 0.0
        ci_anomaly = 0.0

        for h in range(total_hours):
            base = EnvironmentalDigitalTwin.get_environment(region, h)

            # AR(1) stochastic process: 85% persistence + fresh random disturbance
            twb_anomaly = 0.85 * twb_anomaly + rng.normal(0.0, 0.9)
            ci_anomaly = 0.80 * ci_anomaly + rng.normal(0.0, 14.0)

            observed_twb = round(base.wet_bulb_temp_c + twb_anomaly, 2)
            observed_ci = round(max(10.0, base.carbon_intensity_g_kwh + ci_anomaly), 2)

            rows.append({
                "region": region.value,
                "hour": h,
                "hour_of_day": h % 24,
                "twb": observed_twb,
                "ci": observed_ci,
            })

        df_r = pd.DataFrame(rows)

        # 1. Cyclical time features (maps 0..23 onto a continuous unit circle)
        df_r["sin_hour"] = np.sin(2 * np.pi * df_r["hour_of_day"] / 24.0)
        df_r["cos_hour"] = np.cos(2 * np.pi * df_r["hour_of_day"] / 24.0)

        # 2. Lag features (past observations the model is legally allowed to see)
        for lag in (1, 3, 24):
            df_r[f"twb_lag_{lag}"] = df_r["twb"].shift(lag)
            df_r[f"ci_lag_{lag}"] = df_r["ci"].shift(lag)

        # 3. Rolling 6-hour trend averages
        df_r["twb_roll_6"] = df_r["twb"].rolling(6).mean()
        df_r["ci_roll_6"] = df_r["ci"].rolling(6).mean()

        # 4. Supervised targets: values HORIZON_HRS into the future
        df_r["target_twb"] = df_r["twb"].shift(-HORIZON_HRS)
        df_r["target_ci"] = df_r["ci"].shift(-HORIZON_HRS)

        # Drop boundary rows with NaNs from lag_24 and future shift
        region_frames.append(df_r.dropna().reset_index(drop=True))

    df_all = pd.concat(region_frames, ignore_index=True)

    # 5. One-hot encode categorical region names into numeric indicator columns
    df_all = pd.get_dummies(df_all, columns=["region"], dtype=float)
    return df_all


def evaluate_predictions(name: str, y_true: np.ndarray, y_pred: np.ndarray, unit: str) -> None:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    print(f"  {name:<26} | MAE: {mae:6.2f} {unit:<6} | RMSE: {rmse:6.2f} {unit:<6} | R2: {r2:6.3f}")


def train_and_compare(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    current_col: str,
    label: str,
    unit: str,
):
    split_hour = int(TOTAL_DAYS * 24 * TRAIN_RATIO)
    train_df = df[df["hour"] < split_hour]
    test_df = df[df["hour"] >= split_hour]

    X_train, y_train = train_df[feature_cols], train_df[target_col].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df[target_col].to_numpy()

    print(f"\n=== {label} ({HORIZON_HRS}h-Ahead Forecast) ===")
    print(f"Train rows: {len(train_df)} (Days 1-48) | Test rows: {len(test_df)} (Days 49-60)")

    # Model 0: Persistence Baseline (assume future == current)
    evaluate_predictions("0. Persistence (No ML)", y_test, test_df[current_col].to_numpy(), unit)

    # Model 1: Ridge Regression (StandardScaler prevents scale distortion)
    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])
    ridge.fit(X_train, y_train)
    evaluate_predictions("1. Ridge Regression", y_test, ridge.predict(X_test), unit)

    # Model 2: Regularized Gradient Boosted Decision Trees
    hgb = HistGradientBoostingRegressor(
        max_iter=120,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=30,
        l2_regularization=5.0,
        random_state=42,
    )
    hgb.fit(X_train, y_train)
    evaluate_predictions("2. HistGradientBoosting", y_test, hgb.predict(X_test), unit)

    return hgb


def main() -> None:
    df = build_dataset()

    region_cols = sorted([c for c in df.columns if c.startswith("region_")])

    # Domain-isolated feature sets (prevents spurious cross-target shortcuts)
    twb_features = [
        "sin_hour", "cos_hour",
        "twb", "twb_lag_1", "twb_lag_3", "twb_lag_24", "twb_roll_6",
        *region_cols,
    ]
    ci_features = [
        "sin_hour", "cos_hour",
        "ci", "ci_lag_1", "ci_lag_3", "ci_lag_24", "ci_roll_6",
        *region_cols,
    ]

    twb_model = train_and_compare(
        df, twb_features, "target_twb", "twb", "Wet-Bulb Temperature (Twb)", "C"
    )
    ci_model = train_and_compare(
        df, ci_features, "target_ci", "ci", "Grid Carbon Intensity (CI)", "g/kWh"
    )

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    artifact_path = models_dir / "forecaster.joblib"

    joblib.dump(
        {
            "twb_model": twb_model,
            "ci_model": ci_model,
            "twb_features": twb_features,
            "ci_features": ci_features,
            "horizon_hrs": HORIZON_HRS,
        },
        artifact_path,
    )
    print(f"\nSaved domain-isolated ML models to: {artifact_path.resolve()}")


if __name__ == "__main__":
    main()