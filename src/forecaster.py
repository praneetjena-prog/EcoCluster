from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.env_twin import EnvironmentalDigitalTwin
from src.schemas import RegionName

DEFAULT_MODEL_PATH = Path("models/forecaster.joblib")


class EcoForecaster:
    """Loads the trained HistGradientBoosting models and predicts +6h Twb, CI, PUE, and WUE."""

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
        self.horizon_hrs: int = artifact["horizon_hrs"]

    @staticmethod
    def _history_hour(current_hour: int, offset: int) -> int:
        target = current_hour - offset
        return target if target >= 0 else target % 24

    def predict_ahead(self, region: RegionName, current_hour: int) -> dict:
        """Builds identical lag/rolling/cyclical features as training and predicts t + horizon_hrs."""
        # Fetch past observations needed for lags (1, 3, 24) and 6-hour rolling window (h-5..h)
        offsets = {0, 1, 2, 3, 4, 5, 24}
        history = {
            k: EnvironmentalDigitalTwin.get_environment(region, self._history_hour(current_hour, k))
            for k in offsets
        }

        hour_of_day = current_hour % 24
        base_features = {
            "sin_hour": float(np.sin(2 * np.pi * hour_of_day / 24.0)),
            "cos_hour": float(np.cos(2 * np.pi * hour_of_day / 24.0)),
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
            base_features[f"region_{r.value}"] = 1.0 if r == region else 0.0

        # Enforce exact training column order to prevent training-serving skew
        X_twb = pd.DataFrame([[base_features[col] for col in self.twb_features]], columns=self.twb_features)
        X_ci = pd.DataFrame([[base_features[col] for col in self.ci_features]], columns=self.ci_features)

        pred_twb = round(float(self.twb_model.predict(X_twb)[0]), 2)
        pred_ci = round(max(10.0, float(self.ci_model.predict(X_ci)[0])), 2)

        # Feed predicted wet-bulb temperature through your physics equations
        pred_pue = EnvironmentalDigitalTwin.calculate_pue(pred_twb)
        pred_wue = EnvironmentalDigitalTwin.calculate_wue_site(pred_twb)

        return {
            "region": region.value,
            "current_hour": current_hour,
            "forecast_hour": current_hour + self.horizon_hrs,
            "horizon_hrs": self.horizon_hrs,
            "predicted_wet_bulb_temp_c": pred_twb,
            "predicted_carbon_intensity_g_kwh": pred_ci,
            "predicted_pue": pred_pue,
            "predicted_wue_site": pred_wue,
        }