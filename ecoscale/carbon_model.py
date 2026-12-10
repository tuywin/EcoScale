"""Karbon Emisyon ve Yaşam Döngüsü (LCA) Katmanı.

Green Software Foundation (GSF) Software Carbon Intensity (SCI) standardı
ve sera gazı protokolü (GHG Protocol) Kapsam 2 ve Kapsam 3 ilkelerini modeller.

Formülasyon:
    SCI = (O + M) / R
    O (Scope 2): Operasyonel emisyon = E_elektrik(t) * I_karbon(t)
    M (Scope 3): Gömülü karbon (Donanım üretim, nakliye, bertaraf amortismanı)
                 M = (C_uretim * S_aktif(t) * dt) / Kullanim_Omru_Saat
    R : Fonksiyonel birim (örn. 10.000 web isteği)
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class CarbonModelConfig:
    # Scope 3: Sunucu başına üretim ve yaşam döngüsü karbonu (Dell / HPE LCA raporları)
    embodied_carbon_kg_per_server: float = 1200.0  # kg CO2e
    server_lifespan_years: float = 4.0              # Donanım yenileme periyodu (yıl)
    # Scope 2: Marjinal emisyon çarpanı (Pik saatlerde devreye giren marjinal santraller için)
    marginal_multiplier: float = 1.25


def embodied_carbon_rate_g_per_hour(config: CarbonModelConfig = CarbonModelConfig()) -> float:
    """Sunucu-saat başına düşen donanım üretim amortisman karbonu (gram CO2e/saat)."""
    lifespan_hours = config.server_lifespan_years * 365.25 * 24.0
    return (config.embodied_carbon_kg_per_server * 1000.0) / lifespan_hours


def compute_carbon_breakdown(
    facility_energy_kwh: np.ndarray,
    servers: np.ndarray,
    carbon_intensity: np.ndarray,
    traffic_rps: np.ndarray,
    config: CarbonModelConfig = CarbonModelConfig(),
) -> dict[str, np.ndarray | float]:
    """Operasyonel (Scope 2), Gömülü (Scope 3) ve GSF SCI metriklerini hesaplar."""
    # Scope 2 (Operasyonel)
    scope2_hourly_g = facility_energy_kwh * carbon_intensity
    scope2_marginal_hourly_g = scope2_hourly_g * config.marginal_multiplier

    # Scope 3 (Gömülü donanım amortismanı)
    hourly_rate_g = embodied_carbon_rate_g_per_hour(config)
    scope3_hourly_g = servers * hourly_rate_g

    # Toplam karbon
    total_carbon_hourly_g = scope2_hourly_g + scope3_hourly_g

    # Toplam kümülatifler
    scope2_total_kg = float(np.sum(scope2_hourly_g) / 1000.0)
    scope3_total_kg = float(np.sum(scope3_hourly_g) / 1000.0)
    total_carbon_kg = scope2_total_kg + scope3_total_kg

    # Fonksiyonel birim: Toplam işlenen istek sayısı (1 saat = 3600 sn)
    total_requests = float(np.sum(traffic_rps * 3600.0))
    # SCI: 10.000 istek başına düşen gram CO2e
    sci_per_10k_req = (float(np.sum(total_carbon_hourly_g)) / total_requests * 10000.0) if total_requests > 0 else 0.0

    return {
        "scope2_hourly_g": scope2_hourly_g,
        "scope3_hourly_g": scope3_hourly_g,
        "total_carbon_hourly_g": total_carbon_hourly_g,
        "scope2_total_kg": scope2_total_kg,
        "scope3_total_kg": scope3_total_kg,
        "total_carbon_kg": total_carbon_kg,
        "embodied_share_pct": (scope3_total_kg / total_carbon_kg * 100.0) if total_carbon_kg > 0 else 0.0,
        "total_requests": total_requests,
        "sci_per_10k_requests_g": sci_per_10k_req,
    }
