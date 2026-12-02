import pytest
from src.schemas import Job, RegionName
from src.env_twin import EnvironmentalDigitalTwin
from src.schedulers.pareto import ParetoEcoScheduler


@pytest.mark.parametrize(
    "twb, expected_pue, expected_wue",
    [
        (-5.0, 1.10, 0.05),      # Sub-zero: locked at free-cooling floor
        (10.0, 1.10, 0.05),      # Cold ambient: free-cooling floor
        (15.0, 1.10, 0.05),      # Exact economizer cutoff boundary
        (25.0, 1.22, 1.55),      # Warm: linear PUE + quadratic WUE (+10C delta)
        (35.0, 1.34, 6.05),      # Extreme heatwave: severe water spike (+20C delta)
    ],
)
def test_thermodynamic_regimes(twb, expected_pue, expected_wue):
    """Verifies PUE and WUE respond accurately across freezing, boundary, and heatwave temps."""
    assert EnvironmentalDigitalTwin.calculate_pue(twb) == pytest.approx(expected_pue, abs=1e-3)
    assert EnvironmentalDigitalTwin.calculate_wue_site(twb) == pytest.approx(expected_wue, abs=1e-3)


def test_diurnal_cycle_changes_temperature():
    """Verifies that advancing hours actually changes wet-bulb temp in hot regions."""
    temps = [
        EnvironmentalDigitalTwin.get_environment(RegionName.RAJASTHAN, h).wet_bulb_temp_c
        for h in range(24)
    ]
    assert max(temps) > min(temps), "Diurnal temperature is static across 24 hours!"


def test_heatwave_forces_scheduler_reroute(monkeypatch):
    """
    Injects a 38C heatwave into Stockholm while keeping Oregon cool at 10C.
    Proves the Pareto scheduler reacts to live temperature changes rather than
    always picking Stockholm.
    """
    original_get_env = EnvironmentalDigitalTwin.get_environment

    def mock_heatwave_env(region: RegionName, hour: int):
        env = original_get_env(region, hour)
        if region == RegionName.STOCKHOLM:
            env.wet_bulb_temp_c = 38.0
            env.pue = EnvironmentalDigitalTwin.calculate_pue(38.0)
            env.wue_site = EnvironmentalDigitalTwin.calculate_wue_site(38.0)
        elif region == RegionName.OREGON:
            env.wet_bulb_temp_c = 10.0
            env.pue = EnvironmentalDigitalTwin.calculate_pue(10.0)
            env.wue_site = EnvironmentalDigitalTwin.calculate_wue_site(10.0)
        return env

    monkeypatch.setattr(EnvironmentalDigitalTwin, "get_environment", staticmethod(mock_heatwave_env))

    job = Job(
        job_id="HEATWAVE-TEST",
        arrival_time_hr=0,
        duration_hrs=4,
        energy_per_hr_kwh=250.0,
        deadline_hrs=8,
    )
    # Use strong water weight so the 38C Stockholm heatwave is heavily penalized
    scheduler = ParetoEcoScheduler(weight_carbon=1.0, weight_water=0.15, weight_cost=0.20)
    decision = scheduler.schedule(job)

    assert decision.selected_region != RegionName.STOCKHOLM, (
        "Scheduler failed to reroute away from Stockholm during a 38C heatwave!"
    )