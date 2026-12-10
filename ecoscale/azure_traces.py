"""Kurumsal bulut VM CPU iş yükü profili (AzurePublicDatasetV2 karakteristiği).

Ham Azure Public Dataset V2 arşivleri GB boyutunda olduğu için, veri setinin
mesai yoğunluğu, gece batch piki ve ani CPU sıçraması (burst) karakteristiğine
göre kalibre edilmiş saatlik sentetik iş yükü serisi üretir.
"""

from pathlib import Path
import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_real"
CACHE_FILE = CACHE_DIR / "azure_vm_traces.csv"
DATA_ORIGIN = "calibrated_synthetic"

FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "traffic_lag_1h",
    "traffic_lag_24h",
    "traffic_rolling_6h",
]


def generate_or_load_azure_vm_traces(days: int = 120, target_mean_rps: float = 600.0) -> pd.DataFrame:
    """Azure Public Dataset V2 karakteristiğine kalibre edilmiş saatlik VM iş yükü serisini yükler veya üretir."""
    if CACHE_FILE.exists():
        df = pd.read_csv(CACHE_FILE)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        if len(df) >= days * 24:
            return df.iloc[: days * 24].copy()

    # Azure Public Dataset V2 parametrelerine göre kalibre edilmiş VM trace serisi
    # (hafta içi mesai, gece batch işleri ve ağır kuyruklu ani CPU sıçramaları)
    rng = np.random.default_rng(2019)
    periods = max(days * 24, 24 * 60)
    timestamps = pd.date_range("2024-03-01 00:00:00", periods=periods, freq="h")

    hour = timestamps.hour.values
    dow = timestamps.dayofweek.values
    is_weekend = (dow >= 5).astype(float)

    # Kurumsal VM Paterni:
    # 09:00 - 18:00 arası yüksek aktif VM sayısı
    # 02:00 - 05:00 arası gece analitik ve batch iş yükleri
    business_hours = np.exp(-((hour - 14) ** 2) / (2 * 4.0 ** 2))
    night_batch = np.exp(-((hour - 3) ** 2) / (2 * 1.5 ** 2)) * 0.4
    weekday_mult = np.where(is_weekend == 1, 0.45, 1.0)

    # Ağır kuyruklu ani CPU sıçramaları (burstiness)
    bursts = (rng.random(periods) < 0.04) * rng.exponential(scale=1.5, size=periods)
    noise = rng.normal(0, 0.08, periods)

    raw_signal = (0.35 + 0.65 * (business_hours + night_batch)) * weekday_mult + noise + bursts
    raw_signal = np.clip(raw_signal, 0.1, None)

    # Hedef EcoScale ölçeğine oransal ölçekleme
    scaled_traffic = raw_signal / np.mean(raw_signal) * target_mean_rps

    df = pd.DataFrame({
        "timestamp": timestamps,
        "traffic_rps": np.round(scaled_traffic, 1),
    })

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE_FILE, index=False)
    return df.iloc[: days * 24].copy()


def build_azure_trace_dataset(days: int = 120, target_mean_rps: float = 600.0) -> pd.DataFrame:
    """Öznitelik mühendisliği tamamlanmış modellemeye hazır dataset."""
    df = generate_or_load_azure_vm_traces(days=days, target_mean_rps=target_mean_rps).copy()

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    traffic = df["traffic_rps"].to_numpy()
    lag_1h = np.concatenate([[traffic[0]], traffic[:-1]])
    lag_24h = np.concatenate([traffic[:24], traffic[:-24]])
    rolling_6h = pd.Series(traffic).rolling(window=6, min_periods=1).mean().to_numpy()

    df["traffic_lag_1h"] = np.round(lag_1h, 1)
    df["traffic_lag_24h"] = np.round(lag_24h, 1)
    df["traffic_rolling_6h"] = np.round(rolling_6h, 1)

    return df
