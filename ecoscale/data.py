"""Veri toplama katmanı: sentetik trafik ve şebeke karbon yoğunluğu üretimi.

Simülasyon ortamında trafik (mesai saatleri piki, hafta sonu düşüşü) ve
şebeke karbon yoğunluğu (öğle güneş üretimi düşüşü, akşam piki) serilerini üretir.
"""

import numpy as np
import pandas as pd


def generate_carbon_series(n_hours: int, seed: int = 42, start_hour_of_day: int = 0) -> np.ndarray:
    """Sentetik şebeke karbon yoğunluğu serisi üretir."""
    rng = np.random.default_rng(seed)
    hour = (np.arange(n_hours) + start_hour_of_day) % 24

    solar_dip = np.exp(-((hour - 13) ** 2) / (2 * 3.0 ** 2))
    evening_peak = np.exp(-((hour - 20) ** 2) / (2 * 2.0 ** 2))
    weather_drift = 40 * np.sin(np.arange(n_hours) / (24 * 7) * 2 * np.pi + 1.0)
    carbon = 420 - 180 * solar_dip + 90 * evening_peak + weather_drift
    carbon += rng.normal(0, 15, n_hours)
    return np.clip(carbon, 60, 650).round(1)


def generate_dataset(days: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    periods = days * 24
    timestamps = pd.date_range("2026-01-01", periods=periods, freq="h")

    hour = timestamps.hour.values
    dow = timestamps.dayofweek.values
    is_weekend = (dow >= 5).astype(float)

    # Trafik: mesai saatleri piki (10-18), hafta sonu düşüşü, kademeli büyüme trendi
    daily_shape = np.exp(-((hour - 14) ** 2) / (2 * 4.5 ** 2))
    weekday_factor = np.where(is_weekend == 1, 0.55, 1.0)
    trend = 1.0 + np.arange(periods) / periods * 0.25
    noise = rng.normal(0, 0.05, periods)
    spikes = (rng.random(periods) < 0.01) * rng.uniform(0.3, 0.8, periods)
    traffic = (200 + 800 * daily_shape) * weekday_factor * trend + noise * 200 + spikes * 400
    traffic = np.clip(traffic, 50, None)

    carbon = generate_carbon_series(periods, seed=seed)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "hour": hour,
            "day_of_week": dow,
            "is_weekend": is_weekend,
            "traffic_rps": traffic.round(1),
            "carbon_intensity": carbon.round(1),
        }
    )

    # Kısa vadeli tahmin için lag ve hareketli ortalama öznitelikleri
    df["traffic_lag_1h"] = df["traffic_rps"].shift(1)
    df["traffic_lag_24h"] = df["traffic_rps"].shift(24)
    df["traffic_rolling_6h"] = df["traffic_rps"].rolling(6).mean()
    df = df.dropna().reset_index(drop=True)
    return df


if __name__ == "__main__":
    data = generate_dataset()
    data.to_csv("ecoscale_dataset.csv", index=False)
    print(f"{len(data)} satır üretildi -> ecoscale_dataset.csv")
