"""Çoklu Bölge Coğrafi Karbon Yönlendirmesi (Spatial Load Shifting / Follow-the-Green).

Gecikmeye toleranslı iş yüklerinin (büyük veri işleme, yapay zeka model eğitimi,
analitik batch işleri), Avrupa genelindeki 11 gerçek Azure veri merkezi bölgesi
arasında en temiz ve uygun maliyetli bölgeye dinamik yönlendirilmesini modeller.

Modellenen bileşenler:
1. 11 Azure Bölgesi Gerçek $/saat fiyatları (Azure Retail Prices API)
2. Gerçek Ülke Şebeke Karbon Yoğunlukları (Ember) ve Saatlik Yenilenebilir Enerji Profilleri
3. Ağ Transferi Veri Maliyeti ($/GB) ve Veri İletim Karbon Ayak İzi (gCO2e/GB)
4. Coğrafi Çok Amaçlı Yönlendirme Fonksiyonu:
   Score(r) = alpha * Maliyet(r) + beta * (Islem_Karbonu(r) + Ag_Transfer_Karbonu(r))
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from ecoscale import cloud_pricing, country_carbon


@dataclass
class NetworkTransferConfig:
    network_cost_usd_per_gb: float = 0.02       # Azure bölgeler arası ağ transfer maliyeti ($/GB)
    network_carbon_g_per_gb: float = 4.5        # Veri iletimi şebeke karbon ayak izi (gCO2e/GB)


def build_regional_carbon_matrix(hours: int = 24) -> pd.DataFrame:
    """11 Azure bölgesi için saatlik karbon yoğunluğu profilini simüle eder."""
    prices_df = cloud_pricing.fetch_all()
    countries_df = country_carbon.load_or_fetch()[["iso3", "carbon_intensity"]]
    merged = prices_df.merge(countries_df, on="iso3", how="left")

    # Eksik karbon değerlerini doldurma (örn. Katar)
    merged["carbon_intensity"] = merged["carbon_intensity"].fillna(450.0)

    # Her bölgenin yerel saatine ve yenilenebilir enerji kaynağına göre saatlik eğri
    time_steps = np.arange(hours)
    records = []

    for _, row in merged.iterrows():
        base_carbon = float(row["carbon_intensity"])
        region_code = row["region"]
        country_name = row["country"]
        price = float(row["price_usd_hour"])

        # Ülkeye özgü yenilenebilir enerji karakteristiği
        # İspanya/Katar: Güneş piki (öğle saatleri ciddi düşüş)
        # İsveç: Sabit hidro/nükleer (düşük varyans)
        # Almanya/İngiltere: Rüzgar dalgalanması
        if "sweden" in region_code:
            diurnal = 0.05 * np.sin(time_steps / 24.0 * 2 * np.pi)
        elif "spain" in region_code or "qatar" in region_code:
            diurnal = -0.35 * np.exp(-((time_steps % 24 - 13) ** 2) / (2 * 3.5 ** 2))
        elif "france" in region_code:
            diurnal = 0.08 * np.sin(time_steps / 24.0 * 2 * np.pi)
        else:
            diurnal = -0.20 * np.exp(-((time_steps % 24 - 13) ** 2) / (2 * 4.0 ** 2)) + 0.10 * np.sin(time_steps / 12.0 * np.pi)

        hourly_carbon = np.clip(base_carbon * (1.0 + diurnal), 20.0, 900.0)

        for h, c_val in enumerate(hourly_carbon):
            records.append(
                {
                    "hour": h,
                    "region": region_code,
                    "country": country_name,
                    "price_usd_hour": price,
                    "carbon_intensity": round(float(c_val), 1),
                }
            )

    return pd.DataFrame(records)


def route_workload_spatially(
    job_size_kwh: float,
    data_size_gb: float,
    current_hour: int,
    home_region: str = "germanywestcentral",
    alpha: float = 0.5,
    net_config: NetworkTransferConfig = NetworkTransferConfig(),
) -> dict:
    """Belirli bir iş yükünün hangi Azure bölgesinde çalıştırılmasının en uygun olduğunu hesaplar."""
    beta = 1.0 - alpha
    matrix = build_regional_carbon_matrix(hours=24)
    current_slots = matrix[matrix["hour"] == (current_hour % 24)].copy()

    # Ev sahibi bölge (varsayılan)
    home_row = current_slots[current_slots["region"] == home_region]
    if home_row.empty:
        home_row = current_slots.iloc[0:1]
    home_price = float(home_row["price_usd_hour"].iloc[0])
    home_carbon_intensity = float(home_row["carbon_intensity"].iloc[0])

    # Ev sahibi bölgede çalıştırma maliyeti ve karbonu
    home_compute_cost = home_price * (job_size_kwh / 0.35)  # Standart sunucu eşdeğeri
    home_compute_carbon = home_carbon_intensity * job_size_kwh

    evaluations = []
    for _, row in current_slots.iterrows():
        reg = row["region"]
        country = row["country"]
        price = float(row["price_usd_hour"])
        c_intensity = float(row["carbon_intensity"])

        is_home = (reg == home_region)
        transfer_cost = 0.0 if is_home else (data_size_gb * net_config.network_cost_usd_per_gb)
        transfer_carbon = 0.0 if is_home else (data_size_gb * net_config.network_carbon_g_per_gb)

        compute_cost = price * (job_size_kwh / 0.35)
        compute_carbon = c_intensity * job_size_kwh

        total_cost = compute_cost + transfer_cost
        total_carbon = compute_carbon + transfer_carbon

        score = alpha * total_cost + beta * (total_carbon / 1000.0)

        evaluations.append(
            {
                "region": reg,
                "country": country,
                "is_home": is_home,
                "hourly_price_usd": price,
                "carbon_intensity": c_intensity,
                "compute_cost_usd": round(compute_cost, 3),
                "transfer_cost_usd": round(transfer_cost, 3),
                "total_cost_usd": round(total_cost, 3),
                "compute_carbon_g": round(compute_carbon, 1),
                "transfer_carbon_g": round(transfer_carbon, 1),
                "total_carbon_g": round(total_carbon, 1),
                "carbon_saved_g": round(home_compute_carbon - total_carbon, 1),
                "carbon_saved_pct": round((1.0 - total_carbon / home_compute_carbon) * 100.0, 1) if home_compute_carbon > 0 else 0.0,
                "composite_score": round(score, 4),
            }
        )

    eval_df = pd.DataFrame(evaluations).sort_values("composite_score").reset_index(drop=True)
    best_region = eval_df.iloc[0]

    return {
        "home_region": home_region,
        "home_cost_usd": round(home_compute_cost, 3),
        "home_carbon_g": round(home_compute_carbon, 1),
        "selected_region": best_region["region"],
        "selected_country": best_region["country"],
        "selected_cost_usd": best_region["total_cost_usd"],
        "selected_carbon_g": best_region["total_carbon_g"],
        "carbon_saved_g": best_region["carbon_saved_g"],
        "carbon_saved_pct": best_region["carbon_saved_pct"],
        "cost_saved_usd": round(home_compute_cost - best_region["total_cost_usd"], 3),
        "ranking_df": eval_df,
    }
