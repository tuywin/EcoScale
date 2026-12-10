"""Optimizasyon katmanı: hibrit amaç fonksiyonu, proaktif ölçeklendirme ve
karbon-bilinçli görev kaydırma (Carbon-Aware Task Shifting).

Amaç fonksiyonu:
    Z = alpha * sum(C_birim * S_aktif(t)) + beta * sum(I_karbon(t) * E_tuketim(t))
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


def required_servers(traffic: np.ndarray, capacity_per_server: float) -> np.ndarray:
    return np.maximum(1, np.ceil(traffic / capacity_per_server)).astype(int)


def reactive_schedule(
    actual_traffic: np.ndarray,
    capacity_per_server: float,
    warmup_hours: int = 1,
    utilization_target: float = 0.7,
) -> np.ndarray:
    """Geleneksel eşik tabanlı auto-scaling.

    İki pratik kısıt modellenir: (1) karar `warmup_hours` önce gözlemlenen trafiğe
    göre verilir (cold-start gecikmesi), (2) flapping'i önlemek için hedef doluluk
    oranı düşük (ör. %70) tutulur.
    """
    delayed_traffic = np.concatenate([np.full(warmup_hours, actual_traffic[0]), actual_traffic[:-warmup_hours]])
    effective_capacity = capacity_per_server * utilization_target
    return required_servers(delayed_traffic, effective_capacity)


def proactive_schedule(
    predicted_traffic: np.ndarray,
    capacity_per_server: float,
    safety_margin: float = 1.15,
    p90_traffic: np.ndarray | None = None,
    use_quantile_risk: bool = False,
) -> np.ndarray:
    """ML tahminine göre sunucuları trafik gelmeden önce ölçekler.

    `use_quantile_risk=True` olduğunda P90 üst sınır tahmini baz alınır.
    """
    if use_quantile_risk and p90_traffic is not None:
        target_traffic = p90_traffic
    else:
        target_traffic = predicted_traffic * safety_margin
    return required_servers(target_traffic, capacity_per_server)


def sla_violation_hours(actual_traffic: np.ndarray, servers: np.ndarray, capacity_per_server: float) -> int:
    return int(np.sum(servers * capacity_per_server < actual_traffic))


def energy_consumption(servers: np.ndarray, power_per_server_kw: float) -> np.ndarray:
    return servers * power_per_server_kw


@dataclass
class ObjectiveBreakdown:
    z_score: float
    total_cost: float
    total_carbon_g: float
    scope2_carbon_g: float = 0.0
    scope3_carbon_g: float = 0.0
    total_facility_kwh: float = 0.0
    sci_per_10k_requests_g: float = 0.0
    mean_p95_latency_ms: float = 0.0
    p95_sla_violations: int = 0


def objective_function(
    cost_per_server_hour: float,
    servers: np.ndarray,
    carbon_intensity: np.ndarray,
    consumption_kwh: np.ndarray,
    alpha: float,
    beta: float,
    scope3_carbon_g: float = 0.0,
    sci_per_10k_requests_g: float = 0.0,
    mean_p95_latency_ms: float = 0.0,
    p95_sla_violations: int = 0,
) -> ObjectiveBreakdown:
    total_cost = float(np.sum(cost_per_server_hour * servers))
    scope2_carbon_g = float(np.sum(carbon_intensity * consumption_kwh))
    total_carbon_g = scope2_carbon_g + scope3_carbon_g
    total_facility_kwh = float(np.sum(consumption_kwh))
    z_score = alpha * total_cost + beta * total_carbon_g
    return ObjectiveBreakdown(
        z_score=z_score,
        total_cost=total_cost,
        total_carbon_g=total_carbon_g,
        scope2_carbon_g=scope2_carbon_g,
        scope3_carbon_g=scope3_carbon_g,
        total_facility_kwh=total_facility_kwh,
        sci_per_10k_requests_g=sci_per_10k_requests_g,
        mean_p95_latency_ms=mean_p95_latency_ms,
        p95_sla_violations=p95_sla_violations,
    )


def find_greenest_slot(carbon_window: np.ndarray, duration_hours: int) -> tuple[int, float]:
    """`duration_hours` uzunluğundaki pencerede en düşük ortalama karbon yoğunluğuna sahip başlangıç saatini bulur."""
    best_idx, best_avg = 0, float("inf")
    last_start = len(carbon_window) - duration_hours
    for start in range(max(last_start, 0) + 1):
        avg = carbon_window[start:start + duration_hours].mean()
        if avg < best_avg:
            best_avg, best_idx = avg, start
    return best_idx, best_avg


def shift_background_tasks(df: pd.DataFrame, tasks: list[dict]) -> pd.DataFrame:
    """Düşük öncelikli arka plan görevlerini deadline penceresi içinde en temiz saatlere kaydırır."""
    rows = []
    carbon = df["carbon_intensity"].to_numpy()
    for task in tasks:
        start = task["start_hour_idx"]
        window = task["deadline_window_hours"]
        duration = task["duration_hours"]
        power_kw = task["power_kw"]

        window_carbon = carbon[start:start + window]
        immediate_avg = window_carbon[:duration].mean()
        best_offset, best_avg = find_greenest_slot(window_carbon, duration)

        energy = power_kw * duration
        immediate_carbon_g = immediate_avg * energy
        shifted_carbon_g = best_avg * energy

        rows.append(
            {
                "task": task["name"],
                "immediate_start": df["timestamp"].iloc[start],
                "shifted_start": df["timestamp"].iloc[start + best_offset],
                "immediate_carbon_intensity": round(immediate_avg, 1),
                "shifted_carbon_intensity": round(best_avg, 1),
                "carbon_saved_g": round(immediate_carbon_g - shifted_carbon_g, 1),
                "carbon_saved_pct": round((1 - shifted_carbon_g / immediate_carbon_g) * 100, 1) if immediate_carbon_g else 0.0,
            }
        )
    return pd.DataFrame(rows)


def classify_scenario(traffic_pct: float, carbon_pct: float) -> tuple[str, str, str]:
    """S1-S5 karar senaryolarına göre persentil tabanlı sınıflandırma."""
    traffic_level = "Düşük" if traffic_pct < 0.33 else ("Yüksek" if traffic_pct > 0.66 else "Orta")
    carbon_level = "Düşük" if carbon_pct < 0.33 else ("Yüksek" if carbon_pct > 0.66 else "Orta")

    if traffic_level == "Düşük" and carbon_level == "Düşük":
        return "S1", "Minimum sunucu çalıştır", "Enerji tasarrufu"
    if traffic_level == "Yüksek" and carbon_level == "Düşük":
        return "S2", "Ölçeklendirme yap", "Performans korunur"
    if traffic_level == "Düşük" and carbon_level == "Yüksek":
        return "S3", "Görevleri ertele", "Karbon azaltılır"
    if traffic_level == "Yüksek" and carbon_level == "Yüksek":
        return "S4", "Kısmi ölçeklendirme ve görev kaydırma", "Dengeli optimizasyon"
    return "S5", "Standart çalışma modu", "Kararlı sistem davranışı"


def classify_all(df: pd.DataFrame) -> pd.DataFrame:
    traffic_pct = df["traffic_rps"].rank(pct=True)
    carbon_pct = df["carbon_intensity"].rank(pct=True)
    labels = [classify_scenario(t, c) for t, c in zip(traffic_pct, carbon_pct)]
    out = df[["timestamp", "traffic_rps", "carbon_intensity"]].copy()
    out["scenario"], out["decision"], out["expected_outcome"] = zip(*labels)
    return out
