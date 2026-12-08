import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.env_twin import EnvironmentalDigitalTwin
from src.schemas import RegionName

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.dpi": 300,
})

REGION_COLORS = {
    RegionName.MUMBAI: "#d62828",
    RegionName.RAJASTHAN: "#f77f00",
    RegionName.STOCKHOLM: "#2a9d8f",
    RegionName.OREGON: "#457b9d",
}


def plot_regional_telemetry(output_dir: Path) -> None:
    hours = list(range(72))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    for region in RegionName:
        envs = [EnvironmentalDigitalTwin.get_environment(region, h) for h in hours]
        twb = [e.wet_bulb_temp_c for e in envs]
        ci = [e.carbon_intensity_g_kwh for e in envs]
        color = REGION_COLORS[region]
        label = region.value.capitalize()

        ax1.plot(hours, twb, label=label, color=color, linewidth=2.0)
        ax2.plot(hours, ci, label=label, color=color, linewidth=2.0)

    ax1.axhline(15.0, color="#0e0e10", linestyle="--", linewidth=1.3, label="Dry-Cooling Cutoff (15°C)")
    ax1.set_title("72-Hour Regional Wet-Bulb Temperature (T_wb)")
    ax1.set_xlabel("Simulated Hour")
    ax1.set_ylabel("Ambient Wet-Bulb Temperature (°C)")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.set_title("72-Hour Diurnal Grid Carbon Intensity")
    ax2.set_xlabel("Simulated Hour")
    ax2.set_ylabel("Carbon Intensity (gCO2eq / kWh)")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle("EcoCluster Digital Twin: Regional Psychrometric & Grid Carbon Profiles", fontweight="bold", fontsize=13)
    plt.tight_layout()
    out_path = output_dir / "regional_telemetry_profiles.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_thermodynamic_curves(output_dir: Path) -> None:
    twb_range = np.linspace(0.0, 35.0, 200)
    pue_vals = [EnvironmentalDigitalTwin.calculate_pue(float(t)) for t in twb_range]
    wue_vals = [EnvironmentalDigitalTwin.calculate_wue_site(float(t)) for t in twb_range]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    ax1.plot(twb_range, pue_vals, color="#0e0e10", linewidth=2.4, label="Dynamic PUE(T_wb)")
    ax1.axvline(15.0, color="#e63946", linestyle="--", linewidth=1.3, label="15°C Threshold")
    ax1.set_title("Power Usage Effectiveness vs. Wet-Bulb Temp")
    ax1.set_xlabel("Wet-Bulb Temperature T_wb (°C)")
    ax1.set_ylabel("PUE (Total Power / IT Power)")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(twb_range, wue_vals, color="#0057ff", linewidth=2.4, label="Non-Linear WUE_site(T_wb)")
    ax2.axvline(15.0, color="#e63946", linestyle="--", linewidth=1.3, label="15°C Threshold")
    ax2.fill_between(twb_range, wue_vals, color="#0057ff", alpha=0.10)
    ax2.set_title("Evaporative Cooling Water Intensity vs. Wet-Bulb Temp")
    ax2.set_xlabel("Wet-Bulb Temperature T_wb (°C)")
    ax2.set_ylabel("WUE_site (Liters / kWh)")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle("Cooling Tower Thermodynamics: Linear PUE & Quadratic Evaporative Water Loss", fontweight="bold", fontsize=13)
    plt.tight_layout()
    out_path = output_dir / "thermodynamic_cooling_curves.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    output_dir = Path("reports/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_regional_telemetry(output_dir)
    plot_thermodynamic_curves(output_dir)


if __name__ == "__main__":
    main()
