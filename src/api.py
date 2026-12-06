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

# Request-scoped heatwave stress-test state: (offset_c, target_region)
_heatwave_ctx: ContextVar[tuple[float, str]] = ContextVar("heatwave_ctx", default=(0.0, "all"))

if not getattr(EnvironmentalDigitalTwin, "_heatwave_wrapped", False):
    _orig_get_env = EnvironmentalDigitalTwin.get_environment

    def _get_env_with_heatwave(region: RegionName, hour: int) -> HourlyEnvironment:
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

    EnvironmentalDigitalTwin.get_environment = staticmethod(_get_env_with_heatwave)
    EnvironmentalDigitalTwin._heatwave_wrapped = True


@contextmanager
def apply_heatwave_offset(temp_offset_c: float, heatwave_region: str = "all"):
    token = _heatwave_ctx.set((temp_offset_c, heatwave_region.strip().lower()))
    try:
        yield
    finally:
        _heatwave_ctx.reset(token)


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialize SQLite ledger and load ML forecaster once into RAM
    init_db()
    try:
        app.state.forecaster = EcoForecaster()
        print("EcoCluster ML Forecaster loaded successfully.")
    except FileNotFoundError as exc:
        app.state.forecaster = None
        print(f"WARNING: {exc} (/telemetry/forecast disabled until trained)")

    yield

    # Shutdown: release in-memory model reference
    app.state.forecaster = None


app = FastAPI(
    title="EcoCluster Telemetry & Pareto Engine",
    description="Carbon- and water-aware trace scheduling engine for geo-distributed clusters",
    version="1.1.0",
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
    temp_offset_c: float = Query(0.0, ge=0.0, le=25.0, description="Optional heatwave offset (°C)"),
    heatwave_region: str = Query("all", description="Region affected by heatwave offset"),
):
    """Predicts +6h wet-bulb temperature, grid carbon intensity, PUE, and WUE using HistGradientBoosting."""
    forecaster: Optional[EcoForecaster] = getattr(request.app.state, "forecaster", None)
    if forecaster is None:
        raise HTTPException(
            status_code=503,
            detail="ML forecaster not loaded. Run `python scripts/train_forecaster.py` and restart the server.",
        )

    with apply_heatwave_offset(temp_offset_c, heatwave_region):
        return forecaster.predict_ahead(region, hour)


@app.post("/schedule/single")
def schedule_single_job(
    job: Job,
    weight_carbon: float = Query(1.5, ge=0.0, le=10.0),
    weight_water: float = Query(0.05, ge=0.0, le=2.0),
    weight_cost: float = Query(0.20, ge=0.0, le=5.0),
    temp_offset_c: float = Query(0.0, ge=0.0, le=25.0),
    heatwave_region: str = Query("all"),
):
    """Evaluates all 4 policies side-by-side for a single job with live Pareto weights and heatwave offset."""
    with apply_heatwave_offset(temp_offset_c, heatwave_region):
        custom_pareto = ParetoEcoScheduler(
            weight_carbon=weight_carbon,
            weight_water=weight_water,
            weight_cost=weight_cost,
        )

        candidates = get_all_valid_windows(job)
        if not candidates:
            raise HTTPException(status_code=422, detail="No valid window found that meets SLA deadline")

        for c in candidates:
            c.pareto_score = _compute_pareto_score(c, weight_carbon, weight_water, weight_cost)

        frontier = custom_pareto.find_pareto_frontier(candidates)
        pareto_choice = min(frontier, key=lambda d: d.pareto_score)

        baselines = {
            "greedy": BaselineSchedulers.greedy(job),
            "carbon_only": BaselineSchedulers.carbon_only(job),
            "water_only": BaselineSchedulers.water_only(job),
        }
        for b in baselines.values():
            if b is not None:
                b.pareto_score = _compute_pareto_score(b, weight_carbon, weight_water, weight_cost)

        log_decision(pareto_choice, policy="pareto")

        return {
            **baselines,
            "pareto": pareto_choice,
            "frontier_count": len(frontier),
            "total_windows": len(candidates),
        }


@app.post("/simulate/batch", response_model=List[SimulationMetrics])
def simulate_batch(request: BenchmarkRequest):
    """Runs a multi-job comparative trace simulation across all 4 policies under capacity caps."""
    with apply_heatwave_offset(request.temp_offset_c, request.heatwave_region):
        custom_pareto = ParetoEcoScheduler(
            weight_carbon=request.weight_carbon,
            weight_water=request.weight_water,
            weight_cost=request.weight_cost,
        )
        sim = ClusterSimulator(
            regional_capacity_kw=request.regional_capacity_kw or 500.0,
            pareto_scheduler=custom_pareto,
        )
        policies = ["greedy", "carbon_only", "water_only", "pareto"]
        return [sim.run_simulation(request.jobs, policy=p) for p in policies]


@app.get("/reports/audit")
def fetch_audit_log(limit: int = Query(50, ge=1, le=500)):
    """Returns recent persisted scheduling decisions from SQLite."""
    records = get_recent_decisions(limit)
    return {"count": len(records), "records": records}