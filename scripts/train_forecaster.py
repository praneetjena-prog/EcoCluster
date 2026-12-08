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

MAX_HORIZON_HRS = 24  # Direct multi-horizon forecasting: k = 1..24 hours ahead
TOTAL_DAYS = 60       # 60 days = 1,440 hourly observations per region
TRAIN_RATIO = 0.80    # Purged chronological split: Days 1-48 train, Days 49-60 test


def build_multi_horizon_dataset(seed: int = 42) -> pd.DataFrame:
    """
    Generates multi-region hourly telemetry with AR(1) weather/cloud anomalies,
    then expands each origin hour t across horizons k = 1..24 with zero future leakage.
    """
    rng = np.random.default_rng(seed)
    total_hours = TOTAL_DAYS * 24
    expanded_frames = []

    for region in RegionName:
        rows = []
        twb_anomaly = 0.0
        ci_anomaly = 0.0

        for h in range(total_hours):
            base = EnvironmentalDigitalTwin.get_environment(region, h)

            # AR(1) stochastic process: weather fronts & cloud cover persist hour-to-hour
            twb_anomaly = 0.85 * twb_anomaly + rng.normal(0.0, 0.9)
            ci_anomaly = 0.80 * ci_anomaly + rng.normal(0.0, 14.0)

            rows.append({
                "region": region.value,
                "origin_hour": h,
                "origin_hod": h % 24,
                "twb": round(base.wet_bulb_temp_c + twb_anomaly, 2),
                "ci": round(max(10.0, base.carbon_intensity_g_kwh + ci_anomaly), 2),
            })

        df_r = pd.DataFrame(rows)

        # Past/present features strictly observed at origin_hour t
        df_r["origin_sin_hour"] = np.sin(2 * np.pi * df_r["origin_hod"] / 24.0)
        df_r["origin_cos_hour"] = np.cos(2 * np.pi * df_r["origin_hod"] / 24.0)

        for lag in (1, 3, 24):
            df_r[f"twb_lag_{lag}"] = df_r["twb"].shift(lag)
            df_r[f"ci_lag_{lag}"] = df_r["ci"].shift(lag)

        df_r["twb_roll_6"] = df_r["twb"].rolling(6).mean()
        df_r["ci_roll_6"] = df_r["ci"].rolling(6).mean()

        # Expand across lead times k = 1..MAX_HORIZON_HRS
        for k in range(1, MAX_HORIZON_HRS + 1):
            df_k = df_r.copy()
            target_hour = df_k["origin_hour"] + k
            target_hod = target_hour % 24

            df_k["horizon"] = float(k)
            df_k["target_hour"] = target_hour
            # Target time-of-day is known in advance (zero telemetry leakage)
            df_k["target_sin_hour"] = np.sin(2 * np.pi * target_hod / 24.0)
            df_k["target_cos_hour"] = np.cos(2 * np.pi * target_hod / 24.0)

            df_k["target_twb"] = df_r["twb"].shift(-k)
            df_k["target_ci"] = df_r["ci"].shift(-k)

            expanded_frames.append(df_k.dropna())

    df_all = pd.concat(expanded_frames, ignore_index=True)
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

    # Purged chronological split: zero target overlap across train/test boundary
    train_df = df[df["target_hour"] < split_hour]
    test_df = df[df["origin_hour"] >= split_hour]

    X_train, y_train = train_df[feature_cols], train_df[target_col].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df[target_col].to_numpy()

    print(f"\n=== {label} (Multi-Horizon: 1h to {MAX_HORIZON_HRS}h Ahead) ===")
    print(f"Train rows: {len(train_df):,} | Test rows: {len(test_df):,} (Purged boundary @ hr {split_hour})")

    # Model 0: Persistence Baseline
    evaluate_predictions("0. Persistence (No ML)", y_test, test_df[current_col].to_numpy(), unit)

    # Model 1: Ridge Regression
    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])
    ridge.fit(X_train, y_train)
    evaluate_predictions("1. Ridge Regression", y_test, ridge.predict(X_test), unit)

    # Model 2: Regularized HistGradientBoosting (learns horizon x region x time interactions)
    hgb = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        max_depth=5,
        min_samples_leaf=40,
        l2_regularization=5.0,
        random_state=42,
    )
    hgb.fit(X_train, y_train)
    hgb_preds = hgb.predict(X_test)
    evaluate_predictions("2. HistGradientBoosting", y_test, hgb_preds, unit)

    # Breakdown by forecast horizon so we can inspect uncertainty growth
    print("  Horizon Breakdown (HistGradientBoosting Test MAE):")
    for k in (1, 6, 12, 24):
        mask = (test_df["horizon"] == float(k)).to_numpy()
        mae_k = mean_absolute_error(y_test[mask], hgb_preds[mask])
        rmse_k = float(np.sqrt(mean_squared_error(y_test[mask], hgb_preds[mask])))
        print(f"    +{k:<2}h ahead -> MAE: {mae_k:6.2f} {unit:<6} | RMSE: {rmse_k:6.2f} {unit}")

    return hgb


def main() -> None:
    df = build_multi_horizon_dataset()
    region_cols = sorted([c for c in df.columns if c.startswith("region_")])

    shared_time_cols = [
        "horizon",
        "origin_sin_hour", "origin_cos_hour",
        "target_sin_hour", "target_cos_hour",
    ]

    # Strict domain-isolated feature sets
    twb_features = [
        *shared_time_cols,
        "twb", "twb_lag_1", "twb_lag_3", "twb_lag_24", "twb_roll_6",
        *region_cols,
    ]
    ci_features = [
        *shared_time_cols,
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
            "max_horizon_hrs": MAX_HORIZON_HRS,
            "horizon_hrs": 6,  # Default lead time for /telemetry/forecast
        },
        artifact_path,
    )
    print(f"\nSaved multi-horizon ML models to: {artifact_path.resolve()}")


if __name__ == "__main__":
    main()