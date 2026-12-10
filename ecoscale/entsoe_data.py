"""ENTSO-E Transparency Platform saatlik Avrupa/Türkiye karbon yoğunluğu modülü.

`ENTSOE_API_TOKEN` (veya `token`) sağlandığında ENTSO-E A75 (Actual Generation
per Type) XML verisini çekip IPCC PSR emisyon faktörleriyle saatlik gCO2eq/kWh
hesaplar. Token sağlanmadığında Ember ülke ortalamalarına kalibre edilmiş
saatlik profili kullanır.
"""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_real"
CACHE_FILE = CACHE_DIR / "entsoe_hourly_carbon.csv"

COUNTRY_DOMAINS = {
    "DE": ("Germany", "10Y1001A1001A83F", 350.0),
    "FR": ("France", "10YFR-RTE------C", 58.0),
    "SE": ("Sweden", "10YSE-1--------K", 35.0),
    "PL": ("Poland", "10YPL-AREA-----S", 590.0),
    "ES": ("Spain", "10YES-REE------0", 145.0),
    "IT": ("Italy", "10YIT-GRTN-----B", 280.0),
    "TR": ("Türkiye", "10YTR-TEIAS----W", 480.0),
}

# ENTSO-E PSR (Production Source) kodları -> IPCC LCA emisyon faktörleri (gCO2eq/kWh)
PSR_EMISSION_FACTORS = {
    "B01": 230.0,   # Biomass
    "B02": 1080.0,  # Fossil Brown coal/Lignite
    "B03": 500.0,   # Fossil Coal-derived gas
    "B04": 410.0,   # Fossil Gas
    "B05": 890.0,   # Fossil Hard coal
    "B06": 820.0,   # Fossil Oil
    "B07": 900.0,   # Fossil Oil shale
    "B08": 1060.0,  # Fossil Peat
    "B09": 120.0,   # Geothermal
    "B10": 24.0,    # Hydro Pumped Storage
    "B11": 15.0,    # Hydro Run-of-river and poundage
    "B12": 18.0,    # Hydro Water Reservoir
    "B13": 15.0,    # Marine
    "B14": 12.0,    # Nuclear
    "B15": 30.0,    # Other renewable
    "B16": 35.0,    # Solar
    "B17": 550.0,   # Waste
    "B18": 12.0,    # Wind Offshore
    "B19": 11.0,    # Wind Onshore
    "B20": 450.0,   # Other
}


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _resolution_minutes(res: str) -> int:
    mapping = {"PT15M": 15, "PT30M": 30, "PT60M": 60}
    return mapping.get(res.strip(), 60)


def parse_entsoe_a75_xml(xml_text: str) -> pd.Series:
    """ENTSO-E A75 (Actual Generation per Type) XML yanıtından saatlik karbon yoğunluğu türetir."""
    root = ET.fromstring(xml_text)
    records: list[tuple[pd.Timestamp, float, float]] = []

    for ts_elem in root.iter():
        if _strip_ns(ts_elem.tag) != "TimeSeries":
            continue

        psr_type = None
        for child in ts_elem.iter():
            if _strip_ns(child.tag) == "psrType" and child.text:
                psr_type = child.text.strip()
                break
        if psr_type not in PSR_EMISSION_FACTORS:
            continue
        ef = PSR_EMISSION_FACTORS[psr_type]

        for period in ts_elem:
            if _strip_ns(period.tag) != "Period":
                continue
            start_text = None
            res_text = "PT60M"
            points: list[tuple[int, float]] = []

            for p_child in period:
                name = _strip_ns(p_child.tag)
                if name == "timeInterval":
                    for ti_child in p_child:
                        if _strip_ns(ti_child.tag) == "start" and ti_child.text:
                            start_text = ti_child.text.strip()
                elif name == "resolution" and p_child.text:
                    res_text = p_child.text.strip()
                elif name == "Point":
                    pos = None
                    qty = None
                    for pt_child in p_child:
                        pt_name = _strip_ns(pt_child.tag)
                        if pt_name == "position" and pt_child.text:
                            pos = int(pt_child.text.strip())
                        elif pt_name == "quantity" and pt_child.text:
                            qty = float(pt_child.text.strip())
                    if pos is not None and qty is not None:
                        points.append((pos, qty))

            if not start_text or not points:
                continue
            start_ts = pd.to_datetime(start_text, utc=True)
            step_min = _resolution_minutes(res_text)
            for pos, qty in points:
                t = start_ts + pd.Timedelta(minutes=(pos - 1) * step_min)
                records.append((t.floor("h"), qty, qty * ef))

    if not records:
        return pd.Series(dtype=float)

    df = pd.DataFrame(records, columns=["timestamp", "mw", "weighted_carbon"])
    grouped = df.groupby("timestamp", as_index=True).sum()
    grouped = grouped[grouped["mw"] > 0]
    intensity = (grouped["weighted_carbon"] / grouped["mw"]).round(1)
    return intensity.sort_index()


def build_entsoe_benchmark_dataset(periods: int = 720) -> pd.DataFrame:
    """Token olmadığında 7 Avrupa ülkesi + Türkiye için kalibre edilmiş sentetik benchmark profili üretir."""
    rng = np.random.default_rng(2024)
    timestamps = pd.date_range("2024-05-01 00:00:00", periods=periods, freq="h")
    hours = timestamps.hour.values

    records: dict[str, object] = {"timestamp": timestamps}

    for code, (_country, _domain, base_carb) in COUNTRY_DOMAINS.items():
        if code in ["ES", "TR"]:
            # Güneş odaklı öğle düşüşü
            diurnal = -0.30 * np.exp(-((hours - 13) ** 2) / (2 * 3.5 ** 2))
        elif code in ["DE", "PL"]:
            # Rüzgar ve kömür dalgalanması
            diurnal = -0.15 * np.sin(hours / 24.0 * 2 * np.pi) + 0.10 * rng.normal(0, 0.5, periods)
        elif code == "FR":
            # Nükleer taban yük (çok düşük varyans)
            diurnal = 0.05 * np.sin(hours / 24.0 * 2 * np.pi)
        elif code == "SE":
            # Hidro ve nükleer (çok temiz ve kararlı)
            diurnal = 0.04 * np.sin(hours / 24.0 * 2 * np.pi)
        else:
            diurnal = -0.10 * np.sin(hours / 24.0 * 2 * np.pi)

        noise = rng.normal(0, 0.03, periods)
        vals = np.clip(base_carb * (1.0 + diurnal + noise), 20.0, 950.0)
        records[f"carbon_{code.lower()}"] = np.round(vals, 1)

    records["data_origin"] = "calibrated_synthetic"
    return pd.DataFrame(records)


def is_live_api_data(df: pd.DataFrame | None = None) -> bool:
    """Yüklü ENTSO-E verisinin canlı API'den gelip gelmediğini döndürür."""
    if df is None:
        df = load_or_fetch_entsoe()
    return "data_origin" in df.columns and bool((df["data_origin"] == "entsoe_api").all())


def load_or_fetch_entsoe(token: str | None = None, force_refresh: bool = False, days: int = 30) -> pd.DataFrame:
    """Önbellekten ENTSO-E Avrupa karbon verisini yükler; token varsa canlı API'den çekip ayrıştırır."""
    effective_token = token or os.environ.get("ENTSOE_API_TOKEN")

    if CACHE_FILE.exists() and not force_refresh and not effective_token:
        df = pd.read_csv(CACHE_FILE)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        if "data_origin" not in df.columns:
            df["data_origin"] = "calibrated_synthetic"
        return df

    if effective_token:
        try:
            end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
            start_dt = end_dt - timedelta(days=days)
            p_start = start_dt.strftime("%Y%m%d%H%M")
            p_end = end_dt.strftime("%Y%m%d%H%M")
            country_series: dict[str, pd.Series] = {}

            for code, (_country, domain, _base) in COUNTRY_DOMAINS.items():
                url = (
                    "https://web-api.tp.entsoe.eu/api"
                    f"?securityToken={effective_token}&documentType=A75&processType=A16"
                    f"&in_Domain={domain}&periodStart={p_start}&periodEnd={p_end}"
                )
                resp = requests.get(url, timeout=20)
                if resp.status_code == 200:
                    s = parse_entsoe_a75_xml(resp.text)
                    if not s.empty:
                        country_series[f"carbon_{code.lower()}"] = s

            if country_series:
                live_df = pd.DataFrame(country_series).sort_index().ffill().bfill().reset_index()
                live_df = live_df.rename(columns={"index": "timestamp"})
                live_df["data_origin"] = "entsoe_api"
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                live_df.to_csv(CACHE_FILE, index=False)
                return live_df
        except Exception:
            pass

    if CACHE_FILE.exists() and not force_refresh:
        df = pd.read_csv(CACHE_FILE)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        if "data_origin" not in df.columns:
            df["data_origin"] = "calibrated_synthetic"
        return df

    df = build_entsoe_benchmark_dataset(periods=720)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE_FILE, index=False)
    return df


def get_entsoe_carbon_series(country_code: str = "DE", n_hours: int = 720) -> np.ndarray:
    """Seçilen ülkenin saatlik karbon yoğunluğu serisini döndürür."""
    df = load_or_fetch_entsoe()
    col = f"carbon_{country_code.lower()}"
    if col not in df.columns:
        col = "carbon_de"
    series = df[col].to_numpy()
    if len(series) >= n_hours:
        return series[:n_hours]
    repeats = int(np.ceil(n_hours / len(series)))
    return np.tile(series, repeats)[:n_hours]
