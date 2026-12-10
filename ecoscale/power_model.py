"""Fiziksel Güç ve Enerji Tüketim Katmanı.

Gerçekçi bulut sunucusu donanım güç dinamiklerini (SPECpower / Fan et al. 2007)
ve veri merkezi altyapı verimliliğini (PUE) modeller.

Modellenen bileşenler:
1. Dinamik CPU Kullanımına Bağlı Güç Tüketimi:
   P_IT(u) = P_idle + (P_peak - P_idle) * (2*u - u^r) veya u^gamma
   Sunucu boşta (idle) iken bile baz güç çeker, yük arttıkça non-lineer artar.
2. PUE (Power Usage Effectiveness):
   Soğutma, UPS ve tesis güç kayıplarını hesaba katar: E_toplam = E_IT * PUE
3. Cold-Start / Başlatma Enerjisi Cezası:
   Yeni açılan sunucuların boot aşamasındaki enerji sıçramasını modeller.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class PowerConfig:
    idle_power_w: float = 100.0        # Sunucunun boşta çektiği güç (Watt)
    peak_power_w: float = 350.0        # Sunucunun %100 yükte çektiği güç (Watt)
    pue: float = 1.20                  # Veri merkezi PUE katsayısı (Modern yeşil veri merkezi: 1.15-1.25)
    power_curve_exponent: float = 1.3  # Güç eğrisi üssü (SPECpower benchmark uyumlu)
    cold_start_kwh: float = 0.04       # Her yeni sunucu başlatıldığında boot enerji maliyeti (kWh)


def calculate_cpu_utilization(
    traffic: np.ndarray,
    servers: np.ndarray,
    capacity_per_server: float,
) -> np.ndarray:
    """Her saatteki ortalama CPU kullanım oranını (0.0 - 1.0) hesaplar."""
    total_capacity = np.maximum(servers * capacity_per_server, 1e-6)
    utilization = traffic / total_capacity
    return np.clip(utilization, 0.0, 1.0)


def calculate_server_power_kw(
    utilization: np.ndarray,
    config: PowerConfig = PowerConfig(),
) -> np.ndarray:
    """Tek bir sunucunun kullanım oranına bağlı anlık güç tüketimi (kW)."""
    p_idle = config.idle_power_w / 1000.0
    p_peak = config.peak_power_w / 1000.0
    u_gamma = np.power(utilization, config.power_curve_exponent)
    return p_idle + (p_peak - p_idle) * u_gamma


def compute_energy_breakdown(
    traffic: np.ndarray,
    servers: np.ndarray,
    capacity_per_server: float,
    config: PowerConfig = PowerConfig(),
) -> dict[str, np.ndarray | float]:
    """Tüm simülasyon boyunca saatlik IT enerjisi, tesis enerjisi ve soğutma yükünü hesaplar."""
    utilization = calculate_cpu_utilization(traffic, servers, capacity_per_server)
    power_per_srv_kw = calculate_server_power_kw(utilization, config)
    it_energy_kwh = servers * power_per_srv_kw

    # Cold start: bir önceki saate göre sunucu sayısı arttıysa boot cezası
    server_diff = np.diff(servers, prepend=servers[0])
    servers_started = np.maximum(0, server_diff)
    cold_start_kwh = servers_started * config.cold_start_kwh

    total_it_kwh = it_energy_kwh + cold_start_kwh
    facility_total_kwh = total_it_kwh * config.pue
    cooling_overhead_kwh = facility_total_kwh - total_it_kwh

    return {
        "utilization": utilization,
        "power_per_server_kw": power_per_srv_kw,
        "it_energy_kwh": total_it_kwh,
        "facility_total_kwh": facility_total_kwh,
        "cooling_overhead_kwh": cooling_overhead_kwh,
        "cold_start_energy_kwh": cold_start_kwh,
        "avg_utilization": float(np.mean(utilization)),
        "total_it_kwh_sum": float(np.sum(total_it_kwh)),
        "total_facility_kwh_sum": float(np.sum(facility_total_kwh)),
    }
