import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.env_twin import EnvironmentalDigitalTwin
from src.forecaster import DEFAULT_MODEL_PATH, EcoForecaster
from src.schemas import RegionName

SAMPLE_JOB = {
    "job_id": "TEST-ML-01",
    "arrival_time_hr": 0,
    "duration_hrs": 4,
    "energy_per_hr_kwh": 250.0,
    "deadline_hrs": 14,
    "priority": 3,
}


class _StubForecaster:
    """Minimal deterministic forecaster so CI can test Predict-then-Optimize without a .joblib file."""

    def predict_horizons(self, region: RegionName, origin_hour: int, horizons):
        results = {}
        for k in horizons:
            future_hr = origin_hour + int(k)
            # Slightly perturb ground truth to simulate realistic forecast error
            env = EnvironmentalDigitalTwin.get_environment(region, future_hr)
            pred_twb = round(env.wet_bulb_temp_c + 1.5, 2)
            pred_ci = round(env.carbon_intensity_g_kwh + 12.0, 2)
            results[future_hr] = {
                "region": region.value,
                "current_hour": origin_hour,
                "forecast_hour": future_hr,
                "horizon_hrs": int(k),
                "predicted_wet_bulb_temp_c": pred_twb,
                "predicted_carbon_intensity_g_kwh": pred_ci,
                "predicted_pue": EnvironmentalDigitalTwin.calculate_pue(pred_twb),
                "predicted_wue_site": EnvironmentalDigitalTwin.calculate_wue_site(pred_twb),
            }
        return results

    def predict_ahead(self, region: RegionName, current_hour: int, horizon: int = 6):
        return self.predict_horizons(region, current_hour, [horizon])[current_hour + horizon]


# ---------------------------------------------------------------------------
# 1. CI-SAFE TESTS (Always run, even when models/forecaster.joblib is absent)
# ---------------------------------------------------------------------------

def test_graceful_503_when_model_missing():
    """ML endpoints return 503 if model isn't loaded, while Oracle scheduling still works."""
    with TestClient(app) as client:
        original = getattr(app.state, "forecaster", None)
        app.state.forecaster = None
        try:
            fc_res = client.get("/telemetry/forecast?region=stockholm&hour=0")
            assert fc_res.status_code == 503

            ml_sched_res = client.post("/schedule/single?mode=ml_forecast", json=SAMPLE_JOB)
            assert ml_sched_res.status_code == 503

            # Core Oracle scheduler must remain unaffected
            oracle_res = client.post("/schedule/single?mode=oracle", json=SAMPLE_JOB)
            assert oracle_res.status_code == 200
            assert oracle_res.json()["ml_audit"] is None
        finally:
            app.state.forecaster = original


def test_predict_then_optimize_regret_math_with_stub():
    """Verifies Decision Regret = realized_score - oracle_score and is always >= 0."""
    with TestClient(app) as client:
        original = getattr(app.state, "forecaster", None)
        app.state.forecaster = _StubForecaster()
        try:
            res = client.post("/schedule/single?mode=ml_forecast", json=SAMPLE_JOB)
            assert res.status_code == 200
            body = res.json()

            assert body["mode"] == "ml_forecast"
            audit = body["ml_audit"]
            assert audit is not None

            realized_score = body["pareto"]["pareto_score"]
            oracle_score = audit["oracle"]["pareto_score"]
            expected_regret = round(realized_score - oracle_score, 2)

            assert audit["regret_score"] == expected_regret
            assert audit["regret_score"] >= 0.0
        finally:
            app.state.forecaster = original


# ---------------------------------------------------------------------------
# 2. REAL MODEL TESTS (Run whenever models/forecaster.joblib is trained)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.exists(),
    reason="models/forecaster.joblib not found; run scripts/train_forecaster.py locally",
)
def test_real_forecaster_multi_horizon_batch():
    """Batched multi-horizon prediction returns valid physics bounds for every requested lead time."""
    forecaster = EcoForecaster()
    preds = forecaster.predict_horizons(RegionName.RAJASTHAN, origin_hour=0, horizons=[1, 6, 12, 24])

    assert set(preds.keys()) == {1, 6, 12, 24}
    for hr, fc in preds.items():
        assert fc["forecast_hour"] == hr
        assert fc["predicted_carbon_intensity_g_kwh"] >= 10.0
        assert fc["predicted_pue"] >= 1.10
        assert fc["predicted_wue_site"] >= 0.05


@pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.exists(),
    reason="models/forecaster.joblib not found; run scripts/train_forecaster.py locally",
)
def test_domain_isolation_under_stockholm_heatwave():
    """
    Heating Stockholm by +20 C must raise predicted Twb and WUE,
    while leaving predicted grid carbon intensity completely unchanged.
    """
    with TestClient(app) as client:
        base_res = client.get("/telemetry/forecast?region=stockholm&hour=0&horizon=6")
        hot_res = client.get(
            "/telemetry/forecast?region=stockholm&hour=0&horizon=6&temp_offset_c=20&heatwave_region=stockholm"
        )

        assert base_res.status_code == 200
        assert hot_res.status_code == 200

        base = base_res.json()
        hot = hot_res.json()

        assert hot["predicted_wet_bulb_temp_c"] > base["predicted_wet_bulb_temp_c"]
        assert hot["predicted_wue_site"] > base["predicted_wue_site"]
        assert hot["predicted_carbon_intensity_g_kwh"] == base["predicted_carbon_intensity_g_kwh"]


@pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.exists(),
    reason="models/forecaster.joblib not found; run scripts/train_forecaster.py locally",
)
def test_live_ml_forecast_schedule_end_to_end():
    """End-to-end Predict-then-Optimize run with the real trained model produces valid audit metrics."""
    with TestClient(app) as client:
        res = client.post(
            "/schedule/single?mode=ml_forecast&weight_carbon=1.5&weight_water=0.05&weight_cost=0.20",
            json=SAMPLE_JOB,
        )
        assert res.status_code == 200
        body = res.json()

        audit = body["ml_audit"]
        assert audit is not None
        assert body["pareto"]["sla_met"] is True
        assert audit["regret_score"] >= 0.0
        assert audit["regret_pct"] >= 0.0