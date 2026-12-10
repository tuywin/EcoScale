"""EPİAŞ Şeffaflık Platformu ve Türkiye saatlik şebeke karbon yoğunluğu modülü.

Gerçek zamanlı üretim (GZÜ) verilerini ve IPCC/TEİAŞ kaynak bazlı emisyon
faktörlerini kullanarak saatlik karbon yoğunluğunu (gCO2eq/kWh) hesaplar:
    I_TR(t) = sum(MW_k(t) * EF_k) / sum(MW_k(t))

`EPIAS_API_KEY` (veya `api_key`) sağlandığında canlı EPİAŞ API yanıtı ayrıştırılır;
aksi halde TEİAŞ üretim dağılımına göre kalibre edilmiş saatlik Türkiye profili kullanılır.
"""

from datetime import datetime, timedelta
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_real"
CACHE_FILE = CACHE_DIR / "turkey_epias_hourly_carbon.csv"

# Kaynak bazlı emisyon faktörleri (gCO2eq/kWh) - IPCC & TEİAŞ referansları
EMISSION_FACTORS = {
    "lignite_mw": 1080.0,
    "imported_coal_mw": 890.0,
    "hard_coal_mw": 920.0,
    "natural_gas_mw": 410.0,
    "fuel_oil_mw": 820.0,
    "geothermal_mw": 120.0,
    "solar_mw": 35.0,
    "wind_mw": 12.0,
    "hydro_mw": 15.0,
    "biomass_mw": 180.0,
}


def _compute_carbon_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Kaynak bazlı MW sütunlarından toplam üretim ve ağırlıklı karbon yoğunluğu hesaplar."""
    out = df.copy()
    mw_cols = [c for c in EMISSION_FACTORS if c in out.columns]
    total_mw = out[mw_cols].sum(axis=1)
    weighted_carbon = sum(out[col] * EMISSION_FACTORS[col] for col in mw_cols)
    out["total_generation_mw"] = np.round(total_mw, 1)
    safe_total = np.where(total_mw > 0, total_mw, np.nan)
    out["carbon_intensity"] = np.round(weighted_carbon / safe_total, 1)
    return out.dropna(subset=["carbon_intensity"]).reset_index(drop=True)


def parse_epias_generation_items(items: list[dict[str, Any]]) -> pd.DataFrame:
    """EPİAŞ Gerçek Zamanlı Üretim (realtime-generation) JSON öğelerini DataFrame'e dönüştürür."""
    rows = []
    for item in items:
        ts = item.get("date") or item.get("timestamp")
        if not ts:
            continue
        hydro_total = float(item.get("dammedHydro", 0.0) or 0.0) + float(item.get("river", 0.0) or 0.0)
        if hydro_total == 0.0 and "hydro" in item:
            hydro_total = float(item.get("hydro", 0.0) or 0.0)
        rows.append(
            {
                "timestamp": pd.to_datetime(ts),
                "natural_gas_mw": float(item.get("naturalGas", 0.0) or 0.0),
                "imported_coal_mw": float(item.get("importCoal", 0.0) or 0.0),
                "lignite_mw": float(item.get("lignite", 0.0) or 0.0),
                "hard_coal_mw": float(item.get("blackCoal", 0.0) or 0.0)
                + float(item.get("asphaltiteCoal", 0.0) or 0.0),
                "fuel_oil_mw": float(item.get("fueloil", 0.0) or 0.0)
                + float(item.get("naphta", 0.0) or 0.0),
                "hydro_mw": hydro_total,
                "wind_mw": float(item.get("wind", 0.0) or 0.0),
                "solar_mw": float(item.get("sun", 0.0) or 0.0),
                "geothermal_mw": float(item.get("geothermal", 0.0) or 0.0),
                "biomass_mw": float(item.get("biomass", 0.0) or 0.0),
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("timestamp").drop_duplicates(subset="timestamp")
    df = _compute_carbon_columns(df)
    df["data_origin"] = "epias_api"
    return df


def build_calibrated_turkey_profile(periods: int = 720) -> pd.DataFrame:
    """API anahtarı olmadığında TEİAŞ/IPCC parametreleriyle kalibre edilmiş sentetik Türkiye profili üretir."""
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2024-05-01 00:00:00", periods=periods, freq="h")
    hours = timestamps.hour.values

    # Türkiye elektrik tüketim ve üretim paterni (Pik talep: ~32.000 - 45.000 MW)
    daily_demand = np.sin((hours - 8) / 24.0 * 2 * np.pi)
    base_demand = 34000.0 + 7000.0 * daily_demand + rng.normal(0, 500, periods)

    # Güneş: 07:00 - 19:00 arası çan eğrisi
    solar_shape = np.clip(np.sin((hours - 6) / 13.0 * np.pi), 0, None)
    solar_mw = np.where((hours >= 6) & (hours <= 19), 3500.0 * solar_shape + rng.normal(0, 100, periods), 0.0)
    solar_mw = np.clip(solar_mw, 0.0, None)

    # Rüzgar: Akşam ve gece artan dalgalı üretim
    wind_mw = np.clip(4500.0 + 2000.0 * np.sin(hours / 12.0 * np.pi) + rng.normal(0, 400, periods), 800, 8500)

    # Hidro: Gündüz talep saatlerinde baraj kapakları açılır
    hydro_mw = np.clip(5000.0 + 3500.0 * daily_demand + rng.normal(0, 300, periods), 1500, 11000)

    # Jeotermal ve Biyokütle: Sabit taban yük
    geothermal_mw = np.full(periods, 1350.0) + rng.normal(0, 30, periods)
    biomass_mw = np.full(periods, 1100.0) + rng.normal(0, 20, periods)

    # Baz yük kömür
    lignite_mw = np.full(periods, 5200.0) + rng.normal(0, 150, periods)
    imported_coal_mw = np.full(periods, 7500.0) + rng.normal(0, 200, periods)
    hard_coal_mw = np.full(periods, 800.0) + rng.normal(0, 50, periods)
    fuel_oil_mw = np.full(periods, 200.0)

    # Kalan pik yük doğal gaz santralleri tarafından karşılanır
    renewable_and_coal = (
        solar_mw + wind_mw + hydro_mw + geothermal_mw + biomass_mw
        + lignite_mw + imported_coal_mw + hard_coal_mw + fuel_oil_mw
    )
    natural_gas_mw = np.maximum(2000.0, base_demand - renewable_and_coal)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "natural_gas_mw": np.round(natural_gas_mw, 1),
        "imported_coal_mw": np.round(imported_coal_mw, 1),
        "lignite_mw": np.round(lignite_mw, 1),
        "hard_coal_mw": np.round(hard_coal_mw, 1),
        "fuel_oil_mw": np.round(fuel_oil_mw, 1),
        "hydro_mw": np.round(hydro_mw, 1),
        "wind_mw": np.round(wind_mw, 1),
        "solar_mw": np.round(solar_mw, 1),
        "geothermal_mw": np.round(geothermal_mw, 1),
        "biomass_mw": np.round(biomass_mw, 1),
    })
    df = _compute_carbon_columns(df)
    df["data_origin"] = "calibrated_synthetic"
    return df


# Geriye dönük uyumluluk takma adı
build_synthetic_or_cached_epias = build_calibrated_turkey_profile


def is_live_api_data(df: pd.DataFrame | None = None) -> bool:
    """Yüklü Türkiye saatlik verisinin canlı EPİAŞ API'den gelip gelmediğini döndürür."""
    if df is None:
        df = load_or_fetch()
    return "data_origin" in df.columns and bool((df["data_origin"] == "epias_api").all())


def load_or_fetch(api_key: str | None = None, force_refresh: bool = False) -> pd.DataFrame:
    """Önbellekten Türkiye saatlik karbon verisini yükler; API anahtarı varsa canlı EPİAŞ sorgusu yapar."""
    effective_key = api_key or os.environ.get("EPIAS_API_KEY")

    if CACHE_FILE.exists() and not force_refresh and not effective_key:
        df = pd.read_csv(CACHE_FILE)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        if "data_origin" not in df.columns:
            df["data_origin"] = "calibrated_synthetic"
        return df

    if effective_key:
        try:
            headers = {"TGT": effective_key, "Content-Type": "application/json", "User-Agent": "EcoScale/1.0"}
            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)
            url = "https://seffaflik.epias.com.tr/electricity-service/v1/generation/data/realtime-generation"
            payload = {
                "startDate": start_date.strftime("%Y-%m-%dT00:00:00+03:00"),
                "endDate": end_date.strftime("%Y-%m-%dT23:00:00+03:00"),
            }
            resp = requests.post(url, json=payload, headers=headers, timeout=20)
            if resp.status_code == 200:
                items = resp.json().get("items", [])
                parsed = parse_epias_generation_items(items)
                if not parsed.empty:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    parsed.to_csv(CACHE_FILE, index=False)
                    return parsed
        except Exception:
            pass

    if CACHE_FILE.exists() and not force_refresh:
        df = pd.read_csv(CACHE_FILE)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        if "data_origin" not in df.columns:
            df["data_origin"] = "calibrated_synthetic"
        return df

    df = build_calibrated_turkey_profile(periods=720)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE_FILE, index=False)
    return df


def get_turkey_carbon_series(n_hours: int) -> np.ndarray:
    """Simülasyonda doğrudan kullanılacak Türkiye saatlik karbon yoğunluğu serisi."""
    df = load_or_fetch()
    series = df["carbon_intensity"].to_numpy()
    if len(series) >= n_hours:
        return series[:n_hours]
    repeats = int(np.ceil(n_hours / len(series)))
    return np.tile(series, repeats)[:n_hours]
