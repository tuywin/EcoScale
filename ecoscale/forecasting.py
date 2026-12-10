"""Tahmin Katmanı: Çoklu ML Benchmark'ı, İş Yükü Tahmini ve Belirsizlik Kestirimi.

Tez Bölüm 2.6 ve Tablo 2.1'de öngörülen modellerin (Random Forest, Gradient Boosting,
Ridge ve Çok Katmanlı Algılayıcı - MLP) aynı test kümesi üzerinde adil ve kapsamlı
kıyaslamasını (Benchmark) yapar.

Ayrıca kaynak ölçeklendirmede SLA garantisi sağlamak için Quantile Regresyon
ile P10 (alt sınır), P50 (medyan) ve P90 (güvenli üst sınır) belirsizlik
aralıklarını hesaplar.
"""

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "traffic_lag_1h",
    "traffic_lag_24h",
    "traffic_rolling_6h",
]
TARGET_COLUMN = "traffic_rps"


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (MAPE)."""
    mask = y_true > 1e-3
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


@dataclass
class ForecastResult:
    model: Any
    test_df: pd.DataFrame
    r2: float
    mae: float
    rmse: float
    mape: float = 0.0
    benchmark_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    selected_model_name: str = "Random Forest"


def train_forecaster(
    df: pd.DataFrame,
    test_ratio: float = 0.15,
    model_type: str = "random_forest",
    run_benchmark: bool = True,
) -> ForecastResult:
    """Modelleri eğitir, test kümesinde tahmin üretir ve benchmark tablosu oluşturur."""
    split_idx = int(len(df) * (1 - test_ratio))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:].copy()

    x_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].to_numpy()
    x_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    # Modeller sözlüğü (ölçekleme gerektiren modeller Pipeline ile sarılır,
    # böylece ForecastResult.model ham öznitelik DataFrame'i üzerinde doğrudan çalışır)
    candidates = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        ),
        "Gradient Boosting (GBDT)": HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=8,
            random_state=42,
        ),
        "Ridge Regresyon": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        "Yapay Sinir Ağı (MLP)": make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                max_iter=1000,
                tol=1e-3,
                n_iter_no_change=15,
                random_state=42,
                early_stopping=True,
            ),
        ),
    }

    benchmark_rows = []
    models_fitted = {}

    if run_benchmark:
        for name, mdl in candidates.items():
            t0 = time.perf_counter()
            mdl.fit(x_train, y_train)
            train_time_ms = (time.perf_counter() - t0) * 1000.0

            preds = mdl.predict(x_test)
            r2 = r2_score(y_test, preds)
            mae = mean_absolute_error(y_test, preds)
            rmse = mean_squared_error(y_test, preds) ** 0.5
            mape = calculate_mape(y_test, preds)

            models_fitted[name] = (mdl, preds)
            benchmark_rows.append(
                {
                    "Model": name,
                    "R² Skoru": round(r2, 4),
                    "MAE (req/sn)": round(mae, 2),
                    "RMSE": round(rmse, 2),
                    "MAPE (%)": round(mape, 2),
                    "Eğitim Süresi (ms)": round(train_time_ms, 1),
                }
            )

        # Naive Baseline: Lag 1
        naive_preds = test_df["traffic_lag_1h"].to_numpy()
        benchmark_rows.append(
            {
                "Model": "Baseline (Lag-1)",
                "R² Skoru": round(r2_score(y_test, naive_preds), 4),
                "MAE (req/sn)": round(mean_absolute_error(y_test, naive_preds), 2),
                "RMSE": round(mean_squared_error(y_test, naive_preds) ** 0.5, 2),
                "MAPE (%)": round(calculate_mape(y_test, naive_preds), 2),
                "Eğitim Süresi (ms)": 0.0,
            }
        )

    if benchmark_rows:
        benchmark_df = pd.DataFrame(benchmark_rows).sort_values("RMSE").reset_index(drop=True)
    else:
        benchmark_df = pd.DataFrame(columns=["Model", "R² Skoru", "MAE (req/sn)", "RMSE", "MAPE (%)", "Eğitim Süresi (ms)"])

    # Seçilen ana modelin belirlenmesi
    if model_type == "best" and not benchmark_df.empty:
        # Baseline harici en iyi model
        non_baseline = benchmark_df[benchmark_df["Model"] != "Baseline (Lag-1)"]
        chosen_name = non_baseline.iloc[0]["Model"]
    elif "gradient" in model_type.lower() or "gbdt" in model_type.lower():
        chosen_name = "Gradient Boosting (GBDT)"
    elif "mlp" in model_type.lower() or "sinir" in model_type.lower():
        chosen_name = "Yapay Sinir Ağı (MLP)"
    elif "ridge" in model_type.lower():
        chosen_name = "Ridge Regresyon"
    else:
        chosen_name = "Random Forest"

    if chosen_name in models_fitted:
        active_model, active_preds = models_fitted[chosen_name]
    else:
        active_model = candidates[chosen_name]
        active_model.fit(x_train, y_train)
        active_preds = active_model.predict(x_test)

    test_df["predicted_traffic"] = active_preds
    if run_benchmark:
        # Belirsizlik kestirimi (Quantile Regression): P10 ve P90
        q_lower = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_iter=80, random_state=42)
        q_upper = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_iter=80, random_state=42)
        q_lower.fit(x_train, y_train)
        q_upper.fit(x_train, y_train)
        raw_p10 = np.maximum(0.0, q_lower.predict(x_test))
        raw_p90 = np.maximum(0.0, q_upper.predict(x_test))
        # Quantile kesişimini (crossing) önlemek için P10 <= tahmin <= P90 garantisi
        test_df["predicted_p10"] = np.minimum(raw_p10, active_preds)
        test_df["predicted_p90"] = np.maximum(raw_p90, active_preds)
    else:
        residual_std = float(np.std(y_test - active_preds))
        test_df["predicted_p10"] = np.maximum(0, active_preds - 1.28 * residual_std)
        test_df["predicted_p90"] = active_preds + 1.28 * residual_std

    r2 = r2_score(y_test, active_preds)
    mae = mean_absolute_error(y_test, active_preds)
    rmse = mean_squared_error(y_test, active_preds) ** 0.5
    mape = calculate_mape(y_test, active_preds)

    return ForecastResult(
        model=active_model,
        test_df=test_df,
        r2=r2,
        mae=mae,
        rmse=rmse,
        mape=mape,
        benchmark_df=benchmark_df,
        selected_model_name=chosen_name,
    )
