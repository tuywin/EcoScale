"""EcoScale canlı karbon-bilinçli zamanlama motoru (APScheduler).

Streamlit sürecinden bağımsız arka plan servisi olarak çalışır; her adımda bir
simülasyon saati ilerler, seçili ML modeliyle trafik tahmini yaparak proaktif
sunucu sayısını hesaplar ve bekleyen arka plan görevlerini karbon sinyaline göre
çalıştırır veya erteler. Durumunu `.state/live_state.json` dosyasına yazar.

Çalıştırma:
    python -m ecoscale.live_engine --tick-seconds 3 --traffic-source wikipedia_real --carbon-source uk_real
"""

import argparse
import os
import signal
import sys
from collections import deque
from datetime import datetime, timezone

import numpy as np
from apscheduler.schedulers.blocking import BlockingScheduler

from ecoscale import (
    azure_traces,
    carbon_model,
    entsoe_data,
    epias_data,
    live_state,
    optimizer,
    power_model,
    queueing,
    real_data,
    real_traffic,
)
from ecoscale.data import generate_carbon_series, generate_dataset
from ecoscale.forecasting import FEATURE_COLUMNS, train_forecaster

HISTORY_MAXLEN = 300

TASK_TEMPLATES = [
    {"name": "Veritabani Yedekleme", "every_hours": 18, "deadline_window_hours": 10, "duration_hours": 2, "power_kw": 4.0},
    {"name": "Buyuk Veri Isleme (ETL)", "every_hours": 14, "deadline_window_hours": 12, "duration_hours": 3, "power_kw": 6.0},
    {"name": "Batch Raporlama", "every_hours": 10, "deadline_window_hours": 8, "duration_hours": 1, "power_kw": 2.5},
]


def _load_live_dataset(days: int, traffic_source: str, carbon_source: str):
    if traffic_source == "wikipedia_real":
        df = real_traffic.build_traffic_dataset(days)
    elif traffic_source == "azure_traces":
        df = azure_traces.build_azure_trace_dataset(days)
    else:
        df = generate_dataset(days=days)

    if carbon_source == "uk_real":
        carbon = real_data.get_carbon_series(len(df))
    elif carbon_source == "turkey_epias":
        carbon = epias_data.get_turkey_carbon_series(len(df))
    elif carbon_source.startswith("entsoe_"):
        country_code = carbon_source.split("_")[1].upper()
        carbon = entsoe_data.get_entsoe_carbon_series(country_code, len(df))
    else:
        carbon = generate_carbon_series(len(df))

    df = df.copy()
    df["carbon_intensity"] = carbon
    return df


class LiveEngine:
    def __init__(
        self,
        capacity: float,
        power_kw: float,
        cost_hour: float,
        alpha: float,
        train_days: int = 120,
        pool_days: int = 180,
        traffic_source: str = "synthetic",
        carbon_source: str = "synthetic",
        model_type: str = "random_forest",
        pue: float = 1.20,
        use_dynamic_power: bool = True,
    ):
        self.capacity = capacity
        self.power_kw = power_kw
        self.cost_hour = cost_hour
        self.alpha = alpha
        self.beta = 1.0 - alpha
        self.traffic_source = traffic_source
        self.carbon_source = carbon_source
        self.model_type = model_type
        self.pue = pue
        self.use_dynamic_power = use_dynamic_power

        full = _load_live_dataset(pool_days, traffic_source, carbon_source)
        split_idx = max(48, int(len(full) * (train_days / pool_days)))
        train_slice_end = min(len(full), split_idx + max(24, int(len(full) * 0.15)))
        forecast = train_forecaster(
            full.iloc[:train_slice_end].reset_index(drop=True),
            model_type=model_type,
            run_benchmark=(model_type == "best"),
        )
        self.model = forecast.model
        self.selected_model_name = forecast.selected_model_name

        self.pool = full.iloc[split_idx:].reset_index(drop=True).copy()
        if self.pool.empty:
            self.pool = full.tail(24 * 7).reset_index(drop=True).copy()
        self.pool["traffic_pct"] = self.pool["traffic_rps"].rank(pct=True)
        self.pool["carbon_pct"] = self.pool["carbon_intensity"].rank(pct=True)
        self.cursor = 0

        self.history = deque(maxlen=HISTORY_MAXLEN)
        self.pending_tasks = []
        self.task_hour_counters = {t["name"]: 0 for t in TASK_TEMPLATES}
        self.next_task_id = 1
        self.sim_hour = 0

        self.cumulative_cost = 0.0
        self.cumulative_carbon_g = 0.0
        self.cumulative_scope3_g = 0.0
        self.tasks_run_immediately = 0
        self.tasks_shifted = 0
        self.embodied_rate_g = carbon_model.embodied_carbon_rate_g_per_hour()

    def _row(self, offset=0):
        idx = (self.cursor + offset) % len(self.pool)
        return self.pool.iloc[idx]

    def _spawn_tasks(self):
        for tpl in TASK_TEMPLATES:
            self.task_hour_counters[tpl["name"]] += 1
            if self.task_hour_counters[tpl["name"]] >= tpl["every_hours"]:
                self.task_hour_counters[tpl["name"]] = 0
                self.pending_tasks.append(
                    {
                        "id": self.next_task_id,
                        "name": tpl["name"],
                        "remaining_deadline": tpl["deadline_window_hours"],
                        "duration_hours": tpl["duration_hours"],
                        "power_kw": tpl["power_kw"],
                        "spawned_at_hour": self.sim_hour,
                    }
                )
                self.next_task_id += 1

    def _green_threshold(self):
        if len(self.history) < 6:
            return float("inf")
        recent_carbon = [h["carbon_intensity"] for h in self.history]
        return float(np.percentile(recent_carbon, 35))

    def _process_tasks(self, current_carbon):
        decisions = []
        threshold = self._green_threshold()
        still_pending = []
        for task in self.pending_tasks:
            task["remaining_deadline"] -= 1
            must_run_now = task["remaining_deadline"] <= task["duration_hours"]
            is_green_now = current_carbon <= threshold

            if must_run_now or is_green_now:
                energy = task["power_kw"] * task["duration_hours"]
                carbon_g = current_carbon * energy
                reason = "SON TESLIM TARIHI" if must_run_now and not is_green_now else "TEMIZ ENERJI PENCERESI"
                decisions.append(
                    {"task": task["name"], "reason": reason, "carbon_intensity": round(float(current_carbon), 1)}
                )
                self.cumulative_carbon_g += carbon_g
                if reason == "TEMIZ ENERJI PENCERESI":
                    self.tasks_shifted += 1
                else:
                    self.tasks_run_immediately += 1
            else:
                still_pending.append(task)

        self.pending_tasks = still_pending
        return decisions

    def tick(self):
        current = self._row(0)
        next_row = self._row(1)

        predicted_next_traffic = float(self.model.predict(next_row[FEATURE_COLUMNS].to_frame().T)[0])
        active_servers = int(optimizer.proactive_schedule(np.array([predicted_next_traffic]), self.capacity)[0])

        # Dinamik veya sabit guc + PUE
        current_traffic = float(current["traffic_rps"])
        if self.use_dynamic_power:
            p_cfg = power_model.PowerConfig(peak_power_w=self.power_kw * 1000.0, pue=self.pue)
            power_eval = power_model.compute_energy_breakdown(
                np.array([current_traffic]),
                np.array([active_servers]),
                self.capacity,
                p_cfg,
            )
            consumption = float(power_eval["facility_total_kwh"][0])
            cpu_util_pct = float(power_eval["utilization"][0]) * 100.0
        else:
            consumption = float(active_servers * self.power_kw * self.pue)
            cpu_util_pct = float(
                power_model.calculate_cpu_utilization(
                    np.array([current_traffic]), np.array([active_servers]), self.capacity
                )[0]
                * 100.0
            )

        cost_tick = self.cost_hour * active_servers
        carbon_tick = float(current["carbon_intensity"]) * consumption
        scope3_tick = active_servers * self.embodied_rate_g

        self.cumulative_cost += cost_tick
        self.cumulative_carbon_g += carbon_tick
        self.cumulative_scope3_g += scope3_tick

        # Kuyruk gecikmesi (M/M/c)
        q_m = queueing.compute_hourly_queue_metrics(
            current_traffic, active_servers, self.capacity
        )

        self._spawn_tasks()
        task_events = self._process_tasks(float(current["carbon_intensity"]))
        scenario, decision, outcome = optimizer.classify_scenario(current["traffic_pct"], current["carbon_pct"])

        entry = {
            "sim_hour": self.sim_hour,
            "timestamp": str(current["timestamp"]),
            "traffic_rps": round(current_traffic, 1),
            "predicted_next_traffic": round(predicted_next_traffic, 1),
            "carbon_intensity": round(float(current["carbon_intensity"]), 1),
            "active_servers": active_servers,
            "cpu_utilization_pct": round(cpu_util_pct, 1),
            "p95_latency_ms": round(q_m["p95_latency_ms"], 1),
            "cost_tick": round(cost_tick, 4),
            "carbon_tick_g": round(carbon_tick, 2),
            "scope3_tick_g": round(scope3_tick, 2),
            "scenario": scenario,
            "decision": decision,
            "expected_outcome": outcome,
            "task_events": task_events,
            "pending_task_count": len(self.pending_tasks),
        }
        self.history.append(entry)
        self.cursor = (self.cursor + 1) % len(self.pool)
        self.sim_hour += 1

        state = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            "config": {
                "capacity": self.capacity,
                "power_kw": self.power_kw,
                "cost_hour": self.cost_hour,
                "alpha": self.alpha,
                "beta": self.beta,
                "traffic_source": self.traffic_source,
                "carbon_source": self.carbon_source,
                "model_type": self.model_type,
                "selected_model_name": self.selected_model_name,
                "pue": self.pue,
                "use_dynamic_power": self.use_dynamic_power,
            },
            "current": entry,
            "cumulative": {
                "total_cost": round(self.cumulative_cost, 2),
                "total_carbon_kg": round((self.cumulative_carbon_g + self.cumulative_scope3_g) / 1000, 2),
                "scope2_carbon_kg": round(self.cumulative_carbon_g / 1000, 2),
                "scope3_carbon_kg": round(self.cumulative_scope3_g / 1000, 2),
                "tasks_run_immediately": self.tasks_run_immediately,
                "tasks_shifted": self.tasks_shifted,
            },
            "pending_tasks": self.pending_tasks,
            "history": list(self.history),
        }
        live_state.write_state(state)


def main():
    parser = argparse.ArgumentParser(description="EcoScale canli karbon-bilincli zamanlama motoru")
    parser.add_argument("--tick-seconds", type=float, default=3.0, help="Her tick'in gercek sure karsiligi (1 simulasyon saati)")
    parser.add_argument("--capacity", type=float, default=60.0)
    parser.add_argument("--power-kw", type=float, default=0.35)
    parser.add_argument("--cost-hour", type=float, default=0.12)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--traffic-source", type=str, default="synthetic")
    parser.add_argument("--carbon-source", type=str, default="synthetic")
    parser.add_argument("--model-type", type=str, default="random_forest")
    parser.add_argument("--pue", type=float, default=1.20)
    parser.add_argument("--no-dynamic-power", action="store_true")
    args = parser.parse_args()

    live_state.write_pid(os.getpid())

    try:
        engine = LiveEngine(
            capacity=args.capacity,
            power_kw=args.power_kw,
            cost_hour=args.cost_hour,
            alpha=args.alpha,
            traffic_source=args.traffic_source,
            carbon_source=args.carbon_source,
            model_type=args.model_type,
            pue=args.pue,
            use_dynamic_power=not args.no_dynamic_power,
        )
        # Ilk tick'i hemen calistirarak baslangic durumunu olustur
        engine.tick()

        scheduler = BlockingScheduler()
        scheduler.add_job(engine.tick, "interval", seconds=args.tick_seconds, id="ecoscale_tick", max_instances=1, coalesce=True)

        def handle_exit(signum, frame):
            scheduler.shutdown(wait=False)
            live_state.clear_pid()
            sys.exit(0)

        signal.signal(signal.SIGTERM, handle_exit)
        signal.signal(signal.SIGINT, handle_exit)

        print(
            f"EcoScale canli motor baslatildi (PID={os.getpid()}, tick={args.tick_seconds}s, "
            f"traffic={args.traffic_source}, carbon={args.carbon_source}, model={engine.selected_model_name})",
            flush=True,
        )
        scheduler.start()
    except Exception as e:
        live_state.clear_pid()
        print(f"EcoScale canli motor hatasi: {e}", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
