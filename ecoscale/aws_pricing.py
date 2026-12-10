"""AWS EC2 bölgesel Linux On-Demand referans fiyat kataloğu.

AWS Price List Bulk dosyaları bölge başına yüzlerce MB boyutunda olduğu ve
sunucu tarafında filtrelenemediği için, Azure fiyatlarıyla kıyaslama amacıyla
resmi Linux On-Demand liste fiyatlarından oluşturulan referans katalog kullanılır.
"""

from pathlib import Path
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_real"
CACHE_FILE = CACHE_DIR / "aws_regional_prices.csv"
DATA_ORIGIN = "reference_catalog"

# AWS Bölgesi -> Resmi Linux On-Demand referans saatlik fiyatları ($/saat)
AWS_REGION_CATALOG = [
    {"region": "eu-central-1", "country": "Germany", "iso3": "DEU", "price_t3_medium": 0.0464, "price_m5_large": 0.107, "currency": "USD"},
    {"region": "eu-west-1", "country": "Ireland", "iso3": "IRL", "price_t3_medium": 0.0416, "price_m5_large": 0.096, "currency": "USD"},
    {"region": "eu-west-2", "country": "United Kingdom", "iso3": "GBR", "price_t3_medium": 0.0440, "price_m5_large": 0.102, "currency": "USD"},
    {"region": "eu-west-3", "country": "France", "iso3": "FRA", "price_t3_medium": 0.0448, "price_m5_large": 0.104, "currency": "USD"},
    {"region": "eu-north-1", "country": "Sweden", "iso3": "SWE", "price_t3_medium": 0.0376, "price_m5_large": 0.087, "currency": "USD"},
    {"region": "eu-south-1", "country": "Italy", "iso3": "ITA", "price_t3_medium": 0.0460, "price_m5_large": 0.106, "currency": "USD"},
    {"region": "eu-south-2", "country": "Spain", "iso3": "ESP", "price_t3_medium": 0.0454, "price_m5_large": 0.105, "currency": "USD"},
    {"region": "me-central-1", "country": "Türkiye (en yakın AWS)", "iso3": "TUR", "price_t3_medium": 0.0482, "price_m5_large": 0.111, "currency": "USD"},
]


def fetch_or_load_aws_prices(force_refresh: bool = False) -> pd.DataFrame:
    """AWS EC2 On-Demand referans fiyat tablosunu yükler veya önbelleğe yazar."""
    if CACHE_FILE.exists() and not force_refresh:
        df = pd.read_csv(CACHE_FILE)
        if "data_origin" not in df.columns:
            df["data_origin"] = DATA_ORIGIN
        return df

    df = pd.DataFrame(AWS_REGION_CATALOG)
    # Varsayılan simülasyon sunucu fiyatı olarak m5.large (2 vCPU, 8GB RAM) kullanılır
    df["price_usd_hour"] = df["price_m5_large"]
    df["data_origin"] = DATA_ORIGIN

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE_FILE, index=False)
    return df
