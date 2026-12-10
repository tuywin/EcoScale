"""Tüm katmanları (veri, tahmin, optimizasyon, güç, karbon LCA, kuyruk)
tek bir simülasyon akışında birleştirir.
"""

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from ecoscale import (
    azure_traces,
    carbon_model,
    entsoe_data,
    epias_data,
    multi_region,
    optimizer,
    pareto,
    power_model,
    queueing,
    real_data,
    real_traffic,
    task_scheduler,
)
from ecoscale.data import generate_carbon_series, generate_dataset
from ecoscale.forecasting import ForecastResult, train_forecaster

DEFAULT_TASKS = [
    {"name": "Veritabanı Yedekleme", "start_hour_idx": 0, "deadline_window_hours": 10, "duration_hours": 2, "power_kw": 4.0},
    {"name": "Büyük Veri İşleme (ETL)", "start_hour_idx": 24, "deadline_window_hours": 12, "duration_hours": 3, "power_kw": 6.0},
    {"name": "Batch Raporlama", "start_hour_idx": 48, "deadline_window_hours": 8, "duration_hours": 1, "power_kw": 2.5},
]


@dataclass
class SimulationConfig:
    days: int = 120
    capacity_per_server: float = 60.0   # Bir sunucunun karşılayabildiği req/sn
    power_per_server_kw: float = 0.35   # Sunucu başına tepe güç tüketimi (kW)
    cost_per_server_hour: float = 0.12  # C_birim ($/saat)
    alpha: float = 0.5
    beta: float = 0.5
    carbon_source: str = "synthetic"    # "synthetic" | "uk_real" | "turkey_epias" | "entsoe_*"
    traffic_source: str = "synthetic"   # "synthetic" | "wikipedia_real" | "azure_traces"
    model_type: str = "random_forest"   # "random_forest" | "gradient_boosting" | "ridge" | "mlp" | "best"
    use_quantile_risk: bool = False     # P90 üst sınır risk-bilinçli ölçeklendirme
    use_dynamic_power: bool = True      # CPU kullanımına bağlı dinamik güç modeli
    pue: float = 1.20                   # PUE soğutma katsayısı
    idle_power_w: float = 100.0         # Boşta çekilen güç (W)
    embodied_carbon_kg: float = 1200.0  # Sunucu başına gömülü üretim karbonu (kg CO2e)
    sla_target_ms: float = 120.0        # Hedef P95 yanıt süresi (ms)


@dataclass
class SimulationResult:
    dataset: pd.DataFrame
    forecast: ForecastResult
    test_df: pd.DataFrame
    reactive_servers: np.ndarray
    proactive_servers: np.ndarray
    reactive_obj: optimizer.ObjectiveBreakdown
    proactive_obj: optimizer.ObjectiveBreakdown
    reactive_sla_violations: int
    proactive_sla_violations: int
    task_shift_df: pd.DataFrame
    scenario_df: pd.DataFrame
    # Ek modelleme çıktıları
    benchmark_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    pareto_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    queue_reactive: dict = field(default_factory=dict)
    queue_proactive: dict = field(default_factory=dict)
    constrained_tasks_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    spatial_routing_result: dict = field(default_factory=dict)
    power_reactive: dict = field(default_factory=dict)
    power_proactive: dict = field(default_factory=dict)
    carbon_reactive: dict = field(default_factory=dict)
    carbon_proactive: dict = field(default_factory=dict)


def run_simulation(config: SimulationConfig) -> SimulationResult:
    # 1. Veri toplama (trafik / iş yükü)
    if config.traffic_source == "wikipedia_real":
        dataset = real_traffic.build_traffic_dataset(config.days)
    elif config.traffic_source == "azure_traces":
        dataset = azure_traces.build_azure_trace_dataset(config.days)
    else:
        dataset = generate_dataset(days=config.days)

    # 1b. Veri toplama (karbon yoğunluğu sinyali)
    if config.carbon_source == "uk_real":
        carbon_series = real_data.get_carbon_series(len(dataset))
    elif config.carbon_source == "turkey_epias":
        carbon_series = epias_data.get_turkey_carbon_series(len(dataset))
    elif config.carbon_source.startswith("entsoe_"):
        country_code = config.carbon_source.split("_")[1].upper()
        carbon_series = entsoe_data.get_entsoe_carbon_series(country_code, len(dataset))
    else:
        carbon_series = generate_carbon_series(len(dataset))

    dataset = dataset.copy()
    dataset["carbon_intensity"] = carbon_series

    # 2. Tahmin ve benchmark
    forecast = train_forecaster(dataset, model_type=config.model_type, run_benchmark=True)
    test_df = forecast.test_df.reset_index(drop=True)

    actual_traffic = test_df["traffic_rps"].to_numpy()
    predicted_traffic = test_df["predicted_traffic"].to_numpy()
    p90_traffic = test_df["predicted_p90"].to_numpy() if "predicted_p90" in test_df else predicted_traffic * 1.15
    carbon = test_df["carbon_intensity"].to_numpy()

    # 3. Ölçeklendirme kararları
    reactive_servers = optimizer.reactive_schedule(actual_traffic, config.capacity_per_server)
    proactive_servers = optimizer.proactive_schedule(
        predicted_traffic,
        config.capacity_per_server,
        safety_margin=1.15,
        p90_traffic=p90_traffic,
        use_quantile_risk=config.use_quantile_risk,
    )

    # 4. Fiziksel güç modellemesi (CPU dinamik güç + PUE + cold-start)
    power_cfg = power_model.PowerConfig(
        idle_power_w=config.idle_power_w,
        peak_power_w=config.power_per_server_kw * 1000.0,
        pue=config.pue,
    )
    if config.use_dynamic_power:
        power_react = power_model.compute_energy_breakdown(actual_traffic, reactive_servers, config.capacity_per_server, power_cfg)
        power_proact = power_model.compute_energy_breakdown(actual_traffic, proactive_servers, config.capacity_per_server, power_cfg)
        reactive_consumption = power_react["facility_total_kwh"]
        proactive_consumption = power_proact["facility_total_kwh"]
    else:
        react_util = power_model.calculate_cpu_utilization(actual_traffic, reactive_servers, config.capacity_per_server)
        proact_util = power_model.calculate_cpu_utilization(actual_traffic, proactive_servers, config.capacity_per_server)
        reactive_consumption = optimizer.energy_consumption(reactive_servers, config.power_per_server_kw) * config.pue
        proactive_consumption = optimizer.energy_consumption(proactive_servers, config.power_per_server_kw) * config.pue
        power_react = {
            "utilization": react_util,
            "avg_utilization": float(np.mean(react_util)),
            "facility_total_kwh": reactive_consumption,
            "total_facility_kwh_sum": float(np.sum(reactive_consumption)),
        }
        power_proact = {
            "utilization": proact_util,
            "avg_utilization": float(np.mean(proact_util)),
            "facility_total_kwh": proactive_consumption,
            "total_facility_kwh_sum": float(np.sum(proactive_consumption)),
        }

    # 5. Karbon LCA modellemesi (Kapsam 2 operasyonel + Kapsam 3 gömülü + GSF SCI)
    carbon_cfg = carbon_model.CarbonModelConfig(embodied_carbon_kg_per_server=config.embodied_carbon_kg)
    carbon_react = carbon_model.compute_carbon_breakdown(reactive_consumption, reactive_servers, carbon, actual_traffic, carbon_cfg)
    carbon_proact = carbon_model.compute_carbon_breakdown(proactive_consumption, proactive_servers, carbon, actual_traffic, carbon_cfg)

    # 6. Kuyruk teorisi ve SLA gecikme modeli (M/M/c)
    q_cfg = queueing.QueueConfig(sla_target_ms=config.sla_target_ms)
    queue_react = queueing.evaluate_schedule_queue(actual_traffic, reactive_servers, config.capacity_per_server, q_cfg)
    queue_proact = queueing.evaluate_schedule_queue(actual_traffic, proactive_servers, config.capacity_per_server, q_cfg)

    # 7. Amaç fonksiyonu
    reactive_obj = optimizer.objective_function(
        config.cost_per_server_hour,
        reactive_servers,
        carbon,
        reactive_consumption,
        config.alpha,
        config.beta,
        scope3_carbon_g=carbon_react["scope3_total_kg"] * 1000.0,
        sci_per_10k_requests_g=carbon_react["sci_per_10k_requests_g"],
        mean_p95_latency_ms=float(queue_react["mean_p95_latency_ms"]),
        p95_sla_violations=int(queue_react["sla_violation_hours"]),
    )
    proactive_obj = optimizer.objective_function(
        config.cost_per_server_hour,
        proactive_servers,
        carbon,
        proactive_consumption,
        config.alpha,
        config.beta,
        scope3_carbon_g=carbon_proact["scope3_total_kg"] * 1000.0,
        sci_per_10k_requests_g=carbon_proact["sci_per_10k_requests_g"],
        mean_p95_latency_ms=float(queue_proact["mean_p95_latency_ms"]),
        p95_sla_violations=int(queue_proact["sla_violation_hours"]),
    )

    # Klasik kapasite SLA saatleri
    reactive_sla = optimizer.sla_violation_hours(actual_traffic, reactive_servers, config.capacity_per_server)
    proactive_sla = optimizer.sla_violation_hours(actual_traffic, proactive_servers, config.capacity_per_server)

    # 8. Görev kaydırma ve kısıtlı çizelgeleme
    task_shift_df = optimizer.shift_background_tasks(dataset, DEFAULT_TASKS)
    scenario_df = optimizer.classify_all(dataset.tail(24 * 7).reset_index(drop=True))

    constrained_task_list = [
        task_scheduler.BackgroundTask("T1", "Büyük Veri ETL", 2, 16, 3, 6.0, priority=4),
        task_scheduler.BackgroundTask("T2", "Veritabanı Yedekleme", 0, 10, 2, 4.0, priority=3),
        task_scheduler.BackgroundTask("T3", "Yapay Zeka Batch Eğitimi", 12, 23, 4, 12.0, priority=5),
        task_scheduler.BackgroundTask("T4", "Haftalık Raporlama", 20, 36, 2, 3.0, priority=2),
    ]
    constrained_tasks_df = task_scheduler.schedule_constrained_tasks(
        constrained_task_list, test_df["carbon_intensity"].head(48).to_numpy()
    )

    # 9. Pareto frontier taraması (maliyet vs karbon diz noktası)
    pareto_df = pareto.compute_pareto_frontier(
        predicted_traffic=predicted_traffic,
        actual_traffic=actual_traffic,
        carbon_intensity=carbon,
        capacity_per_server=config.capacity_per_server,
        cost_per_server_hour=config.cost_per_server_hour,
        power_kw=config.power_per_server_kw,
        n_points=25,
    )

    # 10. Çoklu bölge coğrafi karbon yönlendirmesi
    spatial_routing_result = multi_region.route_workload_spatially(
        job_size_kwh=100.0,
        data_size_gb=15.0,
        current_hour=14,
        home_region="germanywestcentral",
        alpha=config.alpha,
    )

    return SimulationResult(
        dataset=dataset,
        forecast=forecast,
        test_df=test_df,
        reactive_servers=reactive_servers,
        proactive_servers=proactive_servers,
        reactive_obj=reactive_obj,
        proactive_obj=proactive_obj,
        reactive_sla_violations=reactive_sla,
        proactive_sla_violations=proactive_sla,
        task_shift_df=task_shift_df,
        scenario_df=scenario_df,
        benchmark_df=forecast.benchmark_df,
        pareto_df=pareto_df,
        queue_reactive=queue_react,
        queue_proactive=queue_proact,
        constrained_tasks_df=constrained_tasks_df,
        spatial_routing_result=spatial_routing_result,
        power_reactive=power_react,
        power_proactive=power_proact,
        carbon_reactive=carbon_react,
        carbon_proactive=carbon_proact,
    )
