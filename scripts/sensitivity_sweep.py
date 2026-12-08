import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schemas import Job
from src.schedulers.pareto import ParetoEcoScheduler
from src.simulator import ClusterSimulator

def main():
    trace_path = "data/traces/cluster_workload.parquet"
    df_raw = pd.read_parquet(trace_path)
    jobs = [Job(**row) for row in df_raw.to_dict(orient="records")]

    # Sweep grid: 5 carbon weights x 4 water weights = 20 configurations
    carbon_weights = [0.5, 1.0, 1.5, 2.5, 4.0]
    water_weights = [0.0, 0.05, 0.15, 0.30]

    sweep_records = []
    print("Executing sensitivity grid sweep (20 iterations)...")

    for wc in carbon_weights:
        for ww in water_weights:
            custom_pareto = ParetoEcoScheduler(weight_carbon=wc, weight_water=ww, weight_cost=0.20)
            sim = ClusterSimulator(regional_capacity_kw=500.0, pareto_scheduler=custom_pareto)
            metric = sim.run_simulation(jobs, policy="pareto")

            sweep_records.append({
                "w_carbon": wc,
                "w_water": ww,
                "co2_kg": round(metric.total_carbon_kg, 2),
                "water_liters": round(metric.total_water_liters, 2),
                "cost_usd": round(metric.total_cost_usd, 2),
                "sla_pct": metric.sla_success_rate_pct,
                "rajasthan_jobs": metric.regional_job_distribution.get("rajasthan", 0),
                "stockholm_jobs": metric.regional_job_distribution.get("stockholm", 0),
            })

    df_sweep = pd.DataFrame(sweep_records)
    output_path = "reports/sensitivity_results.csv"
    df_sweep.to_csv(output_path, index=False)
    print(f"Sweep complete. Saved to {output_path}")

    # Display key tipping points
    print("\nSample Tipping Point Transitions (w_carbon vs. w_water):")
    print(df_sweep[["w_carbon", "w_water", "co2_kg", "water_liters", "rajasthan_jobs", "stockholm_jobs"]].to_string(index=False))

if __name__ == "__main__":
    main()