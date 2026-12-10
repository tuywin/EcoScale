"""Çok Amaçlı Optimizasyon ve Pareto Analiz Katmanı (Tez Faz 2 Deney 5).

Maliyet ve Karbon arasındaki temel ödünleşimi (Trade-off Frontier) modeller:
    Min Z = [Maliyet, Karbon]

alpha (0.0 -> 1.0, adımlarla) taranarak:
1. Pareto Frontier (Baskın Olmayan Çözümler Kümesi) oluşturulur.
2. Ütopya Noktası (Utopia Point) ve Diz Noktası (Knee Point) tespit edilir.
3. Karbon Azaltımının Marjinal Maliyeti (Marginal Abatement Cost Curve - MACC)
   ($/kg CO2e engellenen) türetilir.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from ecoscale import optimizer, power_model, carbon_model


@dataclass
class ParetoPoint:
    alpha: float
    beta: float
    safety_margin: float
    cost_usd: float
    carbon_kg: float
    z_score: float
    sla_violations: int
    is_knee_point: bool = False
    marginal_abatement_cost: float = 0.0  # $/kg CO2e


def compute_pareto_frontier(
    predicted_traffic: np.ndarray,
    actual_traffic: np.ndarray,
    carbon_intensity: np.ndarray,
    capacity_per_server: float,
    cost_per_server_hour: float,
    power_kw: float = 0.35,
    n_points: int = 21,
) -> pd.DataFrame:
    """alpha in [0, 1] aralığında Pareto frontier oluşturur."""
    alphas = np.linspace(0.0, 1.0, n_points)
    points = []

    # alpha maliyet odaklılığı, beta karbon/güvenilirlik odaklılığını temsil eder
    # alpha=1.0 iken agresif minimal sunucu (marj=1.02), alpha=0.0 iken yüksek tampon (marj=1.30)
    for a in alphas:
        b = 1.0 - a
        # Karbon-bilinçli dinamik güvenlik marjı
        margin = 1.02 + 0.28 * b

        # Proaktif sunucu planı
        servers = optimizer.required_servers(predicted_traffic * margin, capacity_per_server)

        # Güç ve karbon hesabı
        energy_dict = power_model.compute_energy_breakdown(
            actual_traffic, servers, capacity_per_server,
            power_model.PowerConfig(peak_power_w=power_kw * 1000)
        )
        total_energy_kwh = energy_dict["facility_total_kwh"]

        c_dict = carbon_model.compute_carbon_breakdown(
            total_energy_kwh, servers, carbon_intensity, actual_traffic
        )

        cost = float(np.sum(servers * cost_per_server_hour))
        carbon_kg = float(c_dict["total_carbon_kg"])
        sla_viols = optimizer.sla_violation_hours(actual_traffic, servers, capacity_per_server)
        z = a * cost + b * (carbon_kg * 1000.0)

        points.append(
            {
                "alpha": round(float(a), 3),
                "beta": round(float(b), 3),
                "safety_margin": round(float(margin), 3),
                "cost_usd": round(cost, 2),
                "carbon_kg": round(carbon_kg, 2),
                "z_score": round(z, 2),
                "sla_violations": sla_viols,
            }
        )

    df = pd.DataFrame(points)

    # Diz Noktası (Knee Point) Hesabı:
    # Maliyet ve karbonu [0, 1] aralığına normalize edip (0, 0) Ütopya noktasına en yakın noktayı bulma
    c_norm = (df["cost_usd"] - df["cost_usd"].min()) / max(1e-6, (df["cost_usd"].max() - df["cost_usd"].min()))
    carb_norm = (df["carbon_kg"] - df["carbon_kg"].min()) / max(1e-6, (df["carbon_kg"].max() - df["carbon_kg"].min()))
    dist_to_utopia = np.sqrt(c_norm ** 2 + carb_norm ** 2)
    knee_idx = int(np.argmin(dist_to_utopia))

    df["is_knee_point"] = False
    df.loc[knee_idx, "is_knee_point"] = True

    # Marjinal Azaltım Maliyeti (MACC):
    # Bir sonraki adıma geçerken azaltılan her kg CO2 için katlanılan maliyet ($/kg)
    macs = [0.0]
    for i in range(1, len(df)):
        d_cost = df.loc[i, "cost_usd"] - df.loc[i - 1, "cost_usd"]
        d_carb = df.loc[i - 1, "carbon_kg"] - df.loc[i, "carbon_kg"]
        mac = (d_cost / d_carb) if abs(d_carb) > 1e-3 else 0.0
        macs.append(round(mac, 2))
    df["marginal_abatement_cost"] = macs

    return df
