from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

from src.env_twin import EnvironmentalDigitalTwin
from src.schemas import RegionName

DEFAULT_MODEL_PATH = Path("models/forecaster.joblib")


class EcoForecaster:
    """
    Loads trained multi-horizon HistGradientBoosting models and predicts
    future Twb, CI, PUE, and WUE strictly from observations <= origin_hour.
    """

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `python scripts/train_forecaster.py` first."
            )
        artifact = joblib.load(model_path)
        self.twb_model = artifact["twb_model"]
        self.ci_model = artifact["ci_model"]
        self.twb_features: list[str] = artifact["twb_features"]
        self.ci_features: list[str] = artifact["ci_features"]
        self.max_horizon_hrs: int = artifact.get("max_horizon_hrs", 24)
        self.default_horizon_hrs: int = artifact.get("horizon_hrs", 6)

    @staticmethod
    def _history_hour(origin_hour: int, offset: int) -> int:
        target = origin_hour - offset
        return target if target >= 0 else target % 24

    def _build_origin_state(self, region: RegionName, origin_hour: int) -> dict[str, float]:
        """Collects past/present lags and 6h rolling averages observed at origin_hour."""
        offsets = {0, 1, 2, 3, 4, 5, 24}
        history = {
            k: EnvironmentalDigitalTwin.get_environment(region, self._history_hour(origin_hour, k))
            for k in offsets
        }

        origin_hod = origin_hour % 24
        state: dict[str, float] = {
            "origin_sin_hour": float(np.sin(2 * np.pi * origin_hod / 24.0)),
            "origin_cos_hour": float(np.cos(2 * np.pi * origin_hod / 24.0)),
            "twb": history[0].wet_bulb_temp_c,
            "twb_lag_1": history[1].wet_bulb_temp_c,
            "twb_lag_3": history[3].wet_bulb_temp_c,
            "twb_lag_24": history[24].wet_bulb_temp_c,
            "twb_roll_6": float(np.mean([history[k].wet_bulb_temp_c for k in range(6)])),
            "ci": history[0].carbon_intensity_g_kwh,
            "ci_lag_1": history[1].carbon_intensity_g_kwh,
            "ci_lag_3": history[3].carbon_intensity_g_kwh,
            "ci_lag_24": history[24].carbon_intensity_g_kwh,
            "ci_roll_6": float(np.mean([history[k].carbon_intensity_g_kwh for k in range(6)])),
        }

        for r in RegionName:
            state[f"region_{r.value}"] = 1.0 if r == region else 0.0

        return state

    def predict_horizons(
        self,
        region: RegionName,
        origin_hour: int,
        horizons: Iterable[int],
    ) -> dict[int, dict]:
        """
        Vectorized batch forecast for multiple future lead times k >= 1
        using only telemetry observed at or before origin_hour.
        """
        horizon_list = sorted({int(k) for k in horizons if int(k) >= 1})
        if not horizon_list:
            return {}

        base_state = self._build_origin_state(region, origin_hour)

        rows = []
        for k in horizon_list:
            target_hour = origin_hour + k
            target_hod = target_hour % 24
            row = dict(base_state)
            # Clamp horizon feature at max trained lead time while keeping exact target clock phase
            row["horizon"] = float(min(k, self.max_horizon_hrs))
            row["target_sin_hour"] = float(np.sin(2 * np.pi * target_hod / 24.0))
            row["target_cos_hour"] = float(np.cos(2 * np.pi * target_hod / 24.0))
            rows.append(row)

        df_batch = pd.DataFrame(rows)
        pred_twbs = self.twb_model.predict(df_batch[self.twb_features])
        pred_cis = self.ci_model.predict(df_batch[self.ci_features])

        results: dict[int, dict] = {}
        for k, raw_twb, raw_ci in zip(horizon_list, pred_twbs, pred_cis):
            pred_twb = round(float(raw_twb), 2)
            pred_ci = round(max(10.0, float(raw_ci)), 2)
            results[origin_hour + k] = {
                "region": region.value,
                "current_hour": origin_hour,
                "forecast_hour": origin_hour + k,
                "horizon_hrs": k,
                "predicted_wet_bulb_temp_c": pred_twb,
                "predicted_carbon_intensity_g_kwh": pred_ci,
                "predicted_pue": EnvironmentalDigitalTwin.calculate_pue(pred_twb),
                "predicted_wue_site": EnvironmentalDigitalTwin.calculate_wue_site(pred_twb),
            }
        return results

    def predict_ahead(
        self,
        region: RegionName,
        current_hour: int,
        horizon: int | None = None,
    ) -> dict:
        """Single-horizon forecast (defaults to +6h for /telemetry/forecast compatibility)."""
        k = self.default_horizon_hrs if horizon is None else max(1, int(horizon))
        return self.predict_horizons(region, current_hour, [k])[current_hour + k]