from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.database import get_recent_decisions, init_db, log_decision
from src.env_twin import REGIONS, EnvironmentalDigitalTwin
from src.forecaster import EcoForecaster
from src.schedulers.baseline import BaselineSchedulers, get_all_valid_windows
from src.schedulers.pareto import ParetoEcoScheduler
from src.schemas import HourlyEnvironment, Job, RegionName, ScheduleDecision
from src.simulator import ClusterSimulator, SimulationMetrics

# Request-scoped state: heatwave offset & ML forecast overrides
_heatwave_ctx: ContextVar[tuple[float, str]] = ContextVar("heatwave_ctx", default=(0.0, "all"))
_forecast_override_ctx: ContextVar[Optional[dict[tuple[RegionName, int], HourlyEnvironment]]] = ContextVar(
    "forecast_override_ctx", default=None
)

if not getattr(EnvironmentalDigitalTwin, "_heatwave_wrapped", False):
    _orig_get_env = EnvironmentalDigitalTwin.get_environment

    def _get_env_with_contexts(region: RegionName, hour: int) -> HourlyEnvironment:
        # 1. If running Predict-then-Optimize, serve ML-predicted future hours
        overrides = _forecast_override_ctx.get()
        if overrides is not None and (region, hour) in overrides:
            return overrides[(region, hour)]

        # 2. Otherwise read ground-truth physics + any request-scoped heatwave offset
        env = _orig_get_env(region, hour)
        offset_c, target_region = _heatwave_ctx.get()
        if offset_c > 0.0 and (target_region == "all" or target_region == region.value):
            env = env.model_copy(deep=True)
            env.wet_bulb_temp_c = round(env.wet_bulb_temp_c + offset_c, 2)
            if hasattr(env, "ambient_temp_c") and env.ambient_temp_c is not None:
                env.ambient_temp_c = round(env.ambient_temp_c + offset_c, 2)
            env.pue = EnvironmentalDigitalTwin.calculate_pue(env.wet_bulb_temp_c)
            env.wue_site = EnvironmentalDigitalTwin.calculate_wue_site(env.wet_bulb_temp_c)
        return env

    EnvironmentalDigitalTwin.get_environment = staticmethod(_get_env_with_contexts)
    EnvironmentalDigitalTwin._heatwave_wrapped = True


@contextmanager
def apply_heatwave_offset(temp_offset_c: float, heatwave_region: str = "all"):
    token = _heatwave_ctx.set((temp_offset_c, heatwave_region.strip().lower()))
    try:
        yield
    finally:
        _heatwave_ctx.reset(token)


@contextmanager
def apply_ml_forecast_overrides(overrides: dict[tuple[RegionName, int], HourlyEnvironment]):
    token = _forecast_override_ctx.set(overrides)
    try:
        yield
    finally:
        _forecast_override_ctx.reset(token)


def _compute_pareto_score(
    decision: ScheduleDecision,
    weight_carbon: float,
    weight_water: float,
    weight_cost: float,
) -> float:
    wsi = REGIONS[decision.selected_region].water_stress
    return round(
        (decision.total_carbon_kg * weight_carbon)
        + (decision.total_water_liters * wsi * weight_water)
        + (decision.total_cost_usd * weight_cost),
        2,
    )


def _build_ml_forecast_map(
    forecaster: EcoForecaster,
    origin_hour: int,
    deadline_hour: int,
) -> dict[tuple[RegionName, int], HourlyEnvironment]:
    """
    Forecasts every future hour (origin_hour + 1 .. deadline_hour - 1) across all regions
    strictly from observations <= origin_hour (zero future leakage).
    """
    horizons = list(range(1, max(1, deadline_hour - origin_hour)))
    if not horizons:
        return {}

    overrides: dict[tuple[RegionName, int], HourlyEnvironment] = {}
    for region in RegionName:
        preds = forecaster.predict_horizons(region, origin_hour, horizons)
        for future_hour, fc in preds.items():
            # Preserve static regional metadata (tariffs, WSI) and replace dynamic physics with ML predictions
            fc_env = EnvironmentalDigitalTwin.get_environment(region, future_hour).model_copy(deep=True)
            fc_env.wet_bulb_temp_c = fc["predicted_wet_bulb_temp_c"]
            fc_env.carbon_intensity_g_kwh = fc["predicted_carbon_intensity_g_kwh"]
            fc_env.pue = fc["predicted_pue"]
            fc_env.wue_site = fc["predicted_wue_site"]
            overrides[(region, future_hour)] = fc_env
    return overrides


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    try:
        app.state.forecaster = EcoForecaster()
        print("EcoCluster Multi-Horizon ML Forecaster loaded successfully.")
    except FileNotFoundError as exc:
        app.state.forecaster = None
        print(f"WARNING: {exc} (ML endpoints disabled until trained)")

    yield

    app.state.forecaster = None


app = FastAPI(
    title="EcoCluster Telemetry & Pareto Engine",
    description="Carbon- and water-aware trace scheduling engine for geo-distributed clusters",
    version="1.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class BenchmarkRequest(BaseModel):
    jobs: List[Job]
    regional_capacity_kw: Optional[float] = 500.0
    weight_carbon: float = Field(1.5, ge=0.0, le=10.0)
    weight_water: float = Field(0.05, ge=0.0, le=2.0)
    weight_cost: float = Field(0.20, ge=0.0, le=5.0)
    temp_offset_c: float = Field(0.0, ge=0.0, le=25.0)
    heatwave_region: str = "all"


class ForecastResponse(BaseModel):
    region: str
    current_hour: int
    forecast_hour: int
    horizon_hrs: int
    predicted_wet_bulb_temp_c: float
    predicted_carbon_intensity_g_kwh: float
    predicted_pue: float
    predicted_wue_site: float


@app.get("/")
def root(request: Request):
    ml_ready = getattr(request.app.state, "forecaster", None) is not None
    return {
        "service": "Eco-Cluster Scheduler",
        "status": "operational",
        "ml_forecaster_loaded": ml_ready,
        "dashboard_url": "http://127.0.0.1:8000/dashboard",
        "explorer_url": "http://127.0.0.1:8000/explorer",
        "supported_regions": [r.value for r in RegionName],
        "endpoints": [
            "/dashboard",
            "/explorer",
            "/telemetry/environment",
            "/telemetry/forecast",
            "/schedule/single",
            "/simulate/batch",
            "/reports/audit",
        ],
    }


@app.get("/dashboard", include_in_schema=False)
def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="src/static/index.html not found")
    return FileResponse(index_file)


@app.get("/explorer", include_in_schema=False)
def serve_explorer():
    explorer_file = STATIC_DIR / "explorer.html"
    if not explorer_file.exists():
        raise HTTPException(status_code=404, detail="src/static/explorer.html not found")
    return FileResponse(explorer_file)


@app.get("/telemetry/environment", response_model=HourlyEnvironment)
def get_environment_telemetry(
    region: RegionName = Query(..., description="Target data center region"),
    hour: int = Query(0, ge=0, le=8760, description="Simulated hour (0-8760)"),
    temp_offset_c: float = Query(0.0, ge=0.0, le=25.0, description="Heatwave wet-bulb offset (°C)"),
    heatwave_region: str = Query("all", description="Region affected by heatwave offset ('all' or region name)"),
):
    """Returns dynamic wet-bulb temperature, carbon intensity, PUE, and WUE for a region."""
    with apply_heatwave_offset(temp_offset_c, heatwave_region):
        return EnvironmentalDigitalTwin.get_environment(region, hour)


@app.get("/telemetry/forecast", response_model=ForecastResponse)
def get_ml_forecast(
    request: Request,
    region: RegionName = Query(..., description="Target data center region"),
    hour: int = Query(0, ge=0, le=8760, description="Current simulated hour"),
    horizon: int = Query(6, ge=1, le=24, description="Forecast lead time in hours (1-24)"),
    temp_offset_c: float = Query(0.0, ge=0.0, le=25.0, description="Optional heatwave offset (°C)"),
    heatwave_region: str = Query("all", description="Region affected by heatwave offset"),
):
    """Predicts +k hours wet-bulb temperature, grid carbon intensity, PUE, and WUE via ML."""
    forecaster: Optional[EcoForecaster] = getattr(request.app.state, "forecaster", None)
    if forecaster is None:
        raise HTTPException(
            status_code=503,
            detail="ML forecaster not loaded. Run `python scripts/train_forecaster.py` and restart the server.",
        )

    with apply_heatwave_offset(temp_offset_c, heatwave_region):
        return forecaster.predict_ahead(region, hour, horizon=horizon)


@app.post("/schedule/single")
def schedule_single_job(
    request: Request,
    job: Job,
    weight_carbon: float = Query(1.5, ge=0.0, le=10.0),
    weight_water: float = Query(0.05, ge=0.0, le=2.0),
    weight_cost: float = Query(0.20, ge=0.0, le=5.0),
    temp_offset_c: float = Query(0.0, ge=0.0, le=25.0),
    heatwave_region: str = Query("all"),
    mode: str = Query("oracle", pattern="^(oracle|ml_forecast)$"),
):
    """
    Evaluates all 4 policies side-by-side for a single job.
    In `ml_forecast` mode, schedules blind using multi-horizon ML predictions
    and audits realized Decision Regret against the ground-truth Oracle.
    """
    with apply_heatwave_offset(temp_offset_c, heatwave_region):
        custom_pareto = ParetoEcoScheduler(
            weight_carbon=weight_carbon,
            weight_water=weight_water,
            weight_cost=weight_cost,
        )

        # 1. Ground-truth Oracle evaluation
        oracle_candidates = get_all_valid_windows(job)
        if not oracle_candidates:
            raise HTTPException(status_code=422, detail="No valid window found that meets SLA deadline")

        for c in oracle_candidates:
            c.pareto_score = _compute_pareto_score(c, weight_carbon, weight_water, weight_cost)

        oracle_frontier = custom_pareto.find_pareto_frontier(oracle_candidates)
        oracle_choice = min(oracle_frontier, key=lambda d: d.pareto_score)

        baselines = {
            "greedy": BaselineSchedulers.greedy(job),
            "carbon_only": BaselineSchedulers.carbon_only(job),
            "water_only": BaselineSchedulers.water_only(job),
        }
        for b in baselines.values():
            if b is not None:
                b.pareto_score = _compute_pareto_score(b, weight_carbon, weight_water, weight_cost)

        selected_pareto = oracle_choice
        frontier_count = len(oracle_frontier)
        ml_audit = None

        # 2. Optional Predict-then-Optimize ML Scheduling + Decision Regret Audit
        if mode == "ml_forecast":
            forecaster: Optional[EcoForecaster] = getattr(request.app.state, "forecaster", None)
            if forecaster is None:
                raise HTTPException(
                    status_code=503,
                    detail="ML forecaster not loaded. Run `python scripts/train_forecaster.py` first.",
                )

            forecast_overrides = _build_ml_forecast_map(
                forecaster, job.arrival_time_hr, job.deadline_hrs
            )

            with apply_ml_forecast_overrides(forecast_overrides):
                ml_candidates = get_all_valid_windows(job)
                for c in ml_candidates:
                    c.pareto_score = _compute_pareto_score(c, weight_carbon, weight_water, weight_cost)
                ml_frontier = custom_pareto.find_pareto_frontier(ml_candidates)
                ml_predicted_choice = min(ml_frontier, key=lambda d: d.pareto_score)

            # Evaluate the ML-committed (region, start_hour) against ground-truth physics
            oracle_lookup = {(c.selected_region, c.start_hour): c for c in oracle_candidates}
            ml_realized = oracle_lookup[(ml_predicted_choice.selected_region, ml_predicted_choice.start_hour)]

            regret_score = round(ml_realized.pareto_score - oracle_choice.pareto_score, 2)
            regret_pct = (
                round((regret_score / oracle_choice.pareto_score) * 100.0, 2)
                if oracle_choice.pareto_score > 0
                else 0.0
            )

            selected_pareto = ml_realized
            frontier_count = len(ml_frontier)
            ml_audit = {
                "mode": "ml_forecast",
                "ml_predicted": ml_predicted_choice,
                "oracle": oracle_choice,
                "regret_score": regret_score,
                "regret_pct": regret_pct,
                "matched_oracle_region": ml_realized.selected_region == oracle_choice.selected_region,
                "matched_oracle_window": (
                    ml_realized.selected_region == oracle_choice.selected_region
                    and ml_realized.start_hour == oracle_choice.start_hour
                ),
            }

        log_decision(selected_pareto, policy="pareto_ml" if mode == "ml_forecast" else "pareto")

        return {
            **baselines,
            "pareto": selected_pareto,
            "frontier_count": frontier_count,
            "total_windows": len(oracle_candidates),
            "mode": mode,
            "ml_audit": ml_audit,
        }


@app.post("/schedule/candidates")
def get_schedule_candidates(
    request: Request,
    job: Job,
    weight_carbon: float = Query(1.5, ge=0.0, le=10.0),
    weight_water: float = Query(0.05, ge=0.0, le=2.0),
    weight_cost: float = Query(0.20, ge=0.0, le=5.0),
    temp_offset_c: float = Query(0.0, ge=0.0, le=25.0),
    heatwave_region: str = Query("all"),
    mode: str = Query("oracle", pattern="^(oracle|ml_forecast)$"),
):
    """Returns all valid SLA candidate windows tagged by Pareto frontier status for 3D visualization."""
    with apply_heatwave_offset(temp_offset_c, heatwave_region):
        custom_pareto = ParetoEcoScheduler(
            weight_carbon=weight_carbon,
            weight_water=weight_water,
            weight_cost=weight_cost,
        )

        if mode == "ml_forecast":
            forecaster: Optional[EcoForecaster] = getattr(request.app.state, "forecaster", None)
            if forecaster is None:
                raise HTTPException(
                    status_code=503,
                    detail="ML forecaster not loaded. Run `python scripts/train_forecaster.py` first.",
                )
            overrides = _build_ml_forecast_map(forecaster, job.arrival_time_hr, job.deadline_hrs)
            with apply_ml_forecast_overrides(overrides):
                candidates = get_all_valid_windows(job)
        else:
            candidates = get_all_valid_windows(job)

        if not candidates:
            raise HTTPException(status_code=422, detail="No valid window found that meets SLA deadline")

        for c in candidates:
            c.pareto_score = _compute_pareto_score(c, weight_carbon, weight_water, weight_cost)

        frontier = custom_pareto.find_pareto_frontier(candidates)
        selected = min(frontier, key=lambda d: d.pareto_score)

        frontier_keys = {(f.selected_region, f.start_hour) for f in frontier}
        selected_key = (selected.selected_region, selected.start_hour)

        points = []
        for c in candidates:
            key = (c.selected_region, c.start_hour)
            points.append({
                "region": c.selected_region.value,
                "start_hour": c.start_hour,
                "finish_hour": c.finish_hour,
                "total_energy_kwh": c.total_energy_kwh,
                "total_carbon_kg": c.total_carbon_kg,
                "total_water_liters": c.total_water_liters,
                "total_cost_usd": c.total_cost_usd,
                "pareto_score": c.pareto_score,
                "is_frontier": key in frontier_keys,
                "is_selected": key == selected_key,
            })

        return {
            "mode": mode,
            "total_windows": len(points),
            "frontier_count": len(frontier),
            "selected": selected,
            "candidates": points,
        }


@app.post("/simulate/batch", response_model=List[SimulationMetrics])
def simulate_batch(http_request: Request, request: BenchmarkRequest):
    """Runs a multi-job comparative trace simulation across policies under capacity caps."""
    forecaster: Optional[EcoForecaster] = getattr(http_request.app.state, "forecaster", None)
    forecast_cache: dict[tuple[int, int], dict[tuple[RegionName, int], HourlyEnvironment]] = {}

    def ml_candidates_for_job(job: Job) -> List[ScheduleDecision]:
        assert forecaster is not None
        cache_key = (job.arrival_time_hr, job.deadline_hrs)
        if cache_key not in forecast_cache:
            forecast_cache[cache_key] = _build_ml_forecast_map(
                forecaster, job.arrival_time_hr, job.deadline_hrs
            )
        with apply_ml_forecast_overrides(forecast_cache[cache_key]):
            return get_all_valid_windows(job)

    with apply_heatwave_offset(request.temp_offset_c, request.heatwave_region):
        custom_pareto = ParetoEcoScheduler(
            weight_carbon=request.weight_carbon,
            weight_water=request.weight_water,
            weight_cost=request.weight_cost,
        )
        sim = ClusterSimulator(
            regional_capacity_kw=request.regional_capacity_kw or 500.0,
            pareto_scheduler=custom_pareto,
            ml_candidates_fn=ml_candidates_for_job if forecaster is not None else None,
        )
        policies = ["greedy", "carbon_only", "water_only", "pareto"]
        if forecaster is not None:
            policies.append("pareto_ml")
        return [sim.run_simulation(request.jobs, policy=p) for p in policies]


@app.get("/reports/audit")
def fetch_audit_log(limit: int = Query(50, ge=1, le=500)):
    """Returns recent persisted scheduling decisions from SQLite."""
    records = get_recent_decisions(limit)
    return {"count": len(records), "records": records}