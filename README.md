# EcoCluster: Geo-Distributed Carbon- and Water-Aware Cluster Scheduler

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com)
[![EcoCluster CI](https://github.com/praneetjena-prog/EcoCluster/actions/workflows/ci.yml/badge.svg)](https://github.com/praneetjena-prog/EcoCluster/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

EcoCluster is a discrete-event trace simulator, ML-assisted predict-then-optimize engine, and multi-objective scheduler designed for geo-distributed data centers. It tackles the **Carbon-Water Ecological Conflict**: shifting computing workloads to regions rich in midday solar energy often incurs severe evaporative cooling water loss in arid, high-temperature climates.

By modeling ambient wet-bulb temperatures ($T_{wb}$), dynamic $PUE$, non-linear $WUE_{\text{site}}$, and regional Water Stress Indexes ($WSI$), EcoCluster co-optimizes operational carbon emissions, freshwater evaporation, electricity costs, and SLA deadlines.

---

## Key Features

- **Environmental Digital Twin**: Evaluates dynamic hourly dry-bulb, relative humidity, wet-bulb psychrometrics (Stull's equation), power usage effectiveness ($PUE$), and on-site water usage effectiveness ($WUE_{\text{site}}$), with support for regional heatwave stress-testing ($\Delta T_{wb}$).
- **Regions Modeled**:
  - **Mumbai, India**: Coal-dominant baseload, moderate cooling demand.
  - **Rajasthan, India**: High midday solar surplus, extreme ambient heat and drought vulnerability ($WSI = 5.0$).
  - **Stockholm, Sweden**: Low-carbon hydro/nuclear grid with free ambient dry cooling.
  - **Oregon, USA**: Pacific Northwest hydro-rich grid with seasonal cooling variations.
- **Pareto-Optimal Engine**: Filters non-dominated execution candidates across $CO_2$, water, cost, and latency dimensions.
- **ML Predict-Then-Optimize & Regret Audit**: Multi-horizon ML forecaster (`HistGradientBoostingRegressor` / `Ridge` via `scikit-learn`) predicting +1h to +24h wet-bulb temperature and grid carbon intensity, paired with a Decision Regret Audit comparing ML-predicted, realized, and ground-truth Oracle schedules.
- **Interactive Web Consoles**:
  - **Telemetry & Pareto Console (`/dashboard`)**: Live diurnal clock, heatwave stress-test controls, Oracle vs. ML Forecast mode toggle, Decision Regret Audit banner, and 25-job cluster queue simulation (including live `PARETO_ML` comparison).
  - **3D Pareto Surface Explorer (`/explorer`)**: Self-hosted Three.js (`/static/vendor/`) 3D visualization of all valid SLA windows, Pareto frontier curve, vertical drop-lines, and weight sensitivities.
- **Trace Ingestion & Audit Persistence**: Normalizes cluster workloads (e.g., Alibaba PAI / Google cluster traces) into compressed Parquet/CSV datasets and logs scheduling decisions to SQLite (`data/audit.db`).
- **Production-Ready API & Containerization**: FastAPI backend with Swagger UI, Docker support, and GitHub Actions CI.

---

## System Architecture

```text
+-----------------------------------------------------------------------------------+
|                                 Trace Ingestion                                   |
|   (Alibaba PAI / Google Trace Normalization into Parquet: Arrival, Runtime, SLA)  |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                            Physical Digital Twin                                  |
|   - Reanalysis Telemetry: Open-Meteo dry-bulb (Ta) & relative humidity (RH)       |
|   - Psychrometric Modeling: Stull wet-bulb formula (Twb) + Heatwave Offset        |
|   - Thermodynamic Curves: Dynamic PUE(Twb) & Non-linear WUEsite                   |
|   - Grid Signals: Diurnal solar/wind carbon intensity (CI) & drought weight (WSI) |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                   Multi-Horizon ML Forecaster & Pareto Engine                     |
|   - Direct Multi-Horizon Forecast (1-24h): Predicted Twb, CI, PUE, WUEsite        |
|   - Feasibility Filter: t_start + d_j <= D_j                                      |
|   - Non-Dominated Sorting: Pareto frontier extraction across (CO2, Water, Cost)   |
|   - Predict-Then-Optimize Regret Audit vs. Ground-Truth Oracle                    |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        Capacity-Constrained Simulator                             |
|   - Temporal Resource Grid: Dynamic load reservation (kW <= Cap_r)                |
|   - Discrete-Event Clock & SLA Enforcement                                        |
|   - Telemetry Output: FastAPI, /dashboard, /explorer & SQLite Audit Log           |
+-----------------------------------------------------------------------------------+
```

---

## Core Formulas

### 1. Ambient Wet-Bulb Psychrometrics (Stull's Equation)
$$T_{wb} = T_a \cdot \arctan\left(0.151977 \sqrt{RH + 8.313659}\right) + \arctan(T_a + RH) - \arctan(RH - 1.676331) + 0.00391838 \cdot (RH)^{1.5} \cdot \arctan(0.023101 \cdot RH) - 4.686035$$

### 2. Cooling Thermodynamics (PUE and WUE<sub>site</sub>)
$$PUE(T_{wb}) = \begin{cases} 
1.10, & T_{wb} \le 15^{\circ}\text{C} \\
1.10 + 0.012 \cdot (T_{wb} - 15.0), & T_{wb} > 15^{\circ}\text{C}
\end{cases}$$

$$WUE_{\text{site}}(T_{wb}) = \begin{cases} 
0.05 \text{ L/kWh}, & T_{wb} \le 15^{\circ}\text{C} \\
0.05 + 0.015 \cdot (T_{wb} - 15.0)^2 \text{ L/kWh}, & T_{wb} > 15^{\circ}\text{C}
\end{cases}$$

### 3. Pareto Selection Scoring
$$\min_{(r, t) \in \mathcal{P}_j} \left[ w_{\text{carbon}} \cdot C_{j,r,t} + \Big(w_{\text{water}} \cdot WSI_r \cdot W_{j,r,t}\Big) + w_{\text{cost}} \cdot \$_{j,r,t} + w_{\text{wait}} \cdot (t - a_j) \right]$$

![Cooling Tower Thermodynamics](reports/figures/thermodynamic_cooling_curves.png)

---

## Regional Telemetry & Carbon Profiles

![Regional Telemetry Profiles](reports/figures/regional_telemetry_profiles.png)

---

## Benchmark Results (150 Trace Jobs, 500 kW/Region Cap)

| Policy | SLA Met (%) | Total CO₂ (kg) | Total Water (L) | Total Cost ($) | Δ CO₂ vs. Greedy | Δ Water vs. Greedy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy (Run-Now)** | 92.0% | 42,744.89 | 156,184.30 | 9,657.09 | Baseline | Baseline |
| **Carbon-Only** | 90.0% | 25,617.49 | 110,066.26 | 7,374.45 | **-40.1%** | -29.5% |
| **Water-Only** | 88.7% | 25,699.36 | 66,321.48 | 7,286.26 | -39.9% | **-57.5%** |
| **Pareto Eco (Ours)** | **90.7%** | **29,470.87** | **77,017.72** | **7,705.12** | **-31.1%** | **-50.7%** |

![Benchmark Comparison](reports/figures/pareto_benchmark_comparison.png)

---

## Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/praneetjena-prog/EcoCluster.git
cd EcoCluster
python -m venv venv

# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Ingest Workload Traces, Weather Telemetry & Train ML Forecaster
```powershell
# Fetch reanalysis hourly weather (Open-Meteo) and carbon profiles
python scripts/fetch_weather_carbon.py

# Ingest and normalize cluster traces (Alibaba PAI / Google) to Parquet & CSV
python scripts/ingest_traces.py

# Train multi-horizon ML forecaster (saved to models/forecaster.joblib)
python scripts/train_forecaster.py
```

### 3. Run Benchmark & Sensitivity Simulations
Run trace simulations comparing Greedy, Carbon-Only, Water-Only, and Pareto Eco policies under a 500 kW regional concurrency cap, or sweep heatwave temperature offsets:
```powershell
python scripts/run_benchmark.py
python scripts/sensitivity_sweep.py
```

### 4. Plot Pareto Trade-off Curves
Generate trade-off visualizations and regional job allocation plots:
```powershell
python scripts/plot_pareto_curves.py
```
Outputs are saved to `reports/figures/pareto_benchmark_comparison.png`.

### 5. Launch FastAPI Service & Interactive Consoles
Start the FastAPI service:
```powershell
uvicorn src.api:app --reload
```
- **Interactive Telemetry & Pareto Console**: `http://localhost:8000/dashboard`
- **3D Pareto Surface Explorer**: `http://localhost:8000/explorer`
- **OpenAPI Swagger Docs**: `http://localhost:8000/docs`

Key API endpoints:
- `GET /telemetry/environment`: Query hourly weather, wet-bulb temp ($T_{wb}$), dynamic $PUE$, $WUE_{\text{site}}$, and carbon intensity (supports `temp_offset_c` and `heatwave_region`).
- `GET /telemetry/forecast`: Predict +1h to +24h regional $T_{wb}$, carbon intensity, $PUE$, and $WUE_{\text{site}}$ via the trained ML forecaster.
- `POST /schedule/single`: Evaluate all 4 policies with custom Pareto weights, heatwave offsets, and `mode` (`oracle` or `ml_forecast` with Decision Regret Audit).
- `POST /schedule/candidates`: Return all valid SLA candidate windows tagged with `is_frontier` and `is_selected` for 3D Pareto visualization.
- `POST /simulate/batch`: Run comparative trace simulations across `greedy`, `carbon_only`, `water_only`, `pareto`, and (when the forecaster is loaded) `pareto_ml` with forecast caching and regional capacity constraints.
- `GET /reports/audit`: Retrieve persisted scheduling decisions from the SQLite audit log.

### 6. Run with Docker
The `Dockerfile` trains `models/forecaster.joblib` during the image build (ensuring matching `scikit-learn` versions) and respects platform-injected `$PORT` (default `8000`) for Render, Railway, or Cloud Run:
```powershell
docker build -t ecocluster .
docker run -p 8000:8000 ecocluster
```

### 7. Run Test Suite
```powershell
python -m pytest
```

---

## Project Structure

```text
eco-cluster-scheduler/
├── .github/workflows/
│   └── ci.yml                      # Automated pytest CI workflow
├── data/
│   ├── audit.db                    # SQLite scheduling decision audit log
│   ├── carbon/                     # Regional grid carbon intensity profiles
│   ├── traces/                     # Ingested cluster trace workloads (Parquet/CSV)
│   └── weather/                    # Hourly wet-bulb and dry-bulb weather data
├── models/
│   └── forecaster.joblib           # Trained multi-horizon ML forecaster artifact
├── reports/
│   ├── figures/                    # Pareto, telemetry & thermodynamic charts
│   └── sensitivity_results.csv     # Heatwave sensitivity sweep output
├── scripts/
│   ├── fetch_weather_carbon.py     # Weather and carbon telemetry ingestion
│   ├── generate_charts.py          # Regional telemetry & cooling curve plots
│   ├── ingest_traces.py            # Alibaba PAI / Google trace normalization
│   ├── inspect_forecaster.py       # ML forecaster diagnostics
│   ├── plot_pareto_curves.py       # Pareto frontier & distribution visualization
│   ├── run_benchmark.py            # Comparative 4-policy trace simulator
│   ├── sensitivity_sweep.py        # Heatwave temperature sensitivity sweep
│   └── train_forecaster.py         # Multi-horizon ML forecaster training script
├── src/
│   ├── schedulers/
│   │   ├── baseline.py             # Greedy, Carbon-Only, and Water-Only schedulers
│   │   └── pareto.py               # Multi-objective Pareto scheduler
│   ├── static/
│   │   ├── vendor/                 # Self-hosted Three.js & OrbitControls modules
│   │   ├── explorer.html           # 3D Pareto Surface & Trade-off Explorer UI
│   │   └── index.html              # Telemetry & Pareto Console UI (/dashboard)
│   ├── api.py                      # FastAPI service, ML predict-then-optimize & UI routes
│   ├── database.py                 # SQLite audit persistence layer
│   ├── env_twin.py                 # Physical digital twin (Stull Twb, PUE, WUEsite)
│   ├── forecaster.py               # Multi-horizon ML forecaster inference wrapper
│   ├── schemas.py                  # Pydantic data contracts
│   └── simulator.py                # Discrete-event capacity-constrained simulator
├── tests/
│   ├── test_ml_forecaster.py       # ML forecaster, domain isolation & regret tests
│   ├── test_scheduler.py           # Core scheduler & Pareto unit tests
│   └── test_temperature_response.py # Thermodynamic & heatwave response tests
├── .dockerignore                   # Docker build context exclusions
├── Dockerfile                      # Container image definition (trains ML model at build)
├── LICENSE                         # Apache License 2.0
├── pyproject.toml                  # Pytest configuration
├── requirements.txt                # Locked Python dependencies
└── SECURITY.md                     # Vulnerability disclosure & security notes
```

---

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
