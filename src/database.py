import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src.schemas import ScheduleDecision

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "audit.db"


def init_db() -> None:
    """Initializes the SQLite audit database and creates the schedule_audit table if needed."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schedule_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                policy TEXT NOT NULL,
                job_id TEXT NOT NULL,
                selected_region TEXT NOT NULL,
                start_hour INTEGER NOT NULL,
                finish_hour INTEGER NOT NULL,
                sla_met INTEGER NOT NULL,
                total_energy_kwh REAL NOT NULL,
                total_carbon_kg REAL NOT NULL,
                total_water_liters REAL NOT NULL,
                total_cost_usd REAL NOT NULL,
                pareto_score REAL NOT NULL
            )
            """
        )
        conn.commit()


def log_decision(decision: ScheduleDecision, policy: str = "pareto") -> None:
    """Persists a scheduling decision record into the SQLite audit log."""
    region_val = (
        decision.selected_region.value
        if hasattr(decision.selected_region, "value")
        else str(decision.selected_region)
    )
    timestamp = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO schedule_audit (
                timestamp,
                policy,
                job_id,
                selected_region,
                start_hour,
                finish_hour,
                sla_met,
                total_energy_kwh,
                total_carbon_kg,
                total_water_liters,
                total_cost_usd,
                pareto_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                policy,
                decision.job_id,
                region_val,
                decision.start_hour,
                decision.finish_hour,
                int(decision.sla_met),
                decision.total_energy_kwh,
                decision.total_carbon_kg,
                decision.total_water_liters,
                decision.total_cost_usd,
                decision.pareto_score,
            ),
        )
        conn.commit()


def get_recent_decisions(limit: int = 50) -> list[dict]:
    """Retrieves the most recent scheduling decisions from the SQLite audit log."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM schedule_audit ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        results = []
        for row in rows:
            record = dict(row)
            record["sla_met"] = bool(record["sla_met"])
            results.append(record)
        return results
