"""EcoScale - Karbon Ayak İzi ve Maliyet Odaklı Bulut Kaynak Yönetimi Simülasyonu.

Streamlit arayüzü. Çalıştırmak için:
    streamlit run app.py
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ecoscale import (
    aws_pricing,
    azure_traces,
    cloud_pricing,
    country_carbon,
    entsoe_data,
    epias_data,
    live_state,
)
from ecoscale.simulation import SimulationConfig, run_simulation

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="EcoScale - Karbon & Maliyet Bulut Yönetimi", layout="wide")


@st.cache_data(show_spinner="Simülasyon çalıştırılıyor (ML benchmark, optimizasyon ve kuyruk modelleri)...")
def cached_simulation(
    days: int,
    capacity: float,
    power_kw: float,
    cost_hour: float,
    alpha: float,
    carbon_source: str,
    traffic_source: str,
    model_type: str,
    use_quantile_risk: bool,
    use_dynamic_power: bool,
    pue: float,
):
    config = SimulationConfig(
        days=days,
        capacity_per_server=capacity,
        power_per_server_kw=power_kw,
        cost_per_server_hour=cost_hour,
        alpha=alpha,
        beta=1.0 - alpha,
        carbon_source=carbon_source,
        traffic_source=traffic_source,
        model_type=model_type,
        use_quantile_risk=use_quantile_risk,
        use_dynamic_power=use_dynamic_power,
        pue=pue,
    )
    return run_simulation(config)


st.title("EcoScale: Karbon ve Maliyet Odaklı Bulut Kaynak Yönetimi")
st.caption("Karbon Ayak İzi ve Maliyet Odaklı Çok Boyutlu Bulut Kaynak Optimizasyonu ve Simülasyonu")

with st.sidebar:
    st.header("Sistem Parametreleri")
    days = st.slider("Simüle edilen gün sayısı", 30, 180, 90, step=10)
    
    traffic_source_label = st.radio(
        "Trafik / İş Yükü Verisi",
        [
            "Sentetik (Düzgün Periyodik)",
            "Gerçek API (Wikipedia Pageviews)",
            "Kalibre Profil (Azure VM Trace Karakteristiği)",
        ],
        help="Gerçek Wikipedia saatlik web trafiği, sentetik periyodik seri veya AzurePublicDatasetV2 karakteristiğine kalibre edilmiş ani sıçramalı (bursty) VM profili.",
    )
    if "Wikipedia" in traffic_source_label:
        traffic_source = "wikipedia_real"
    elif "Azure" in traffic_source_label:
        traffic_source = "azure_traces"
    else:
        traffic_source = "synthetic"

    epias_is_live = epias_data.is_live_api_data()
    entsoe_is_live = entsoe_data.is_live_api_data()
    epias_label = (
        "Gerçek API — Türkiye Saatlik (EPİAŞ)"
        if epias_is_live
        else "Kalibre Profil — Türkiye Saatlik (EPİAŞ/TEİAŞ)"
    )
    entsoe_label = (
        "Gerçek API — Avrupa Saatlik (ENTSO-E)"
        if entsoe_is_live
        else "Kalibre Profil — Avrupa Saatlik (ENTSO-E)"
    )

    carbon_source_label = st.radio(
        "Karbon Yoğunluğu Verisi",
        [
            "Sentetik",
            "Gerçek API — İngiltere (UK Carbon Intensity)",
            epias_label,
            entsoe_label,
        ],
        help="UK Carbon Intensity kayıt gerektirmeyen gerçek API verisidir. EPİAŞ ve ENTSO-E, API anahtarı/token tanımlandığında canlı veri çeker; aksi halde kalibre edilmiş saatlik profili kullanır.",
    )
    if "UK Carbon" in carbon_source_label or "İngiltere" in carbon_source_label:
        carbon_source = "uk_real"
    elif "EPİAŞ" in carbon_source_label or "Türkiye" in carbon_source_label:
        carbon_source = "turkey_epias"
    elif "ENTSO-E" in carbon_source_label or "Avrupa" in carbon_source_label:
        entsoe_country = st.selectbox(
            "ENTSO-E Bidding Zone / Ülke",
            ["Almanya (DE)", "Fransa (FR)", "İsveç (SE)", "Polonya (PL)", "İspanya (ES)", "İtalya (IT)", "Türkiye (TR)"],
            index=0,
        )
        entsoe_code_map = {
            "Almanya (DE)": "entsoe_de",
            "Fransa (FR)": "entsoe_fr",
            "İsveç (SE)": "entsoe_se",
            "Polonya (PL)": "entsoe_pl",
            "İspanya (ES)": "entsoe_es",
            "İtalya (IT)": "entsoe_it",
            "Türkiye (TR)": "entsoe_tr",
        }
        carbon_source = entsoe_code_map[entsoe_country]
    else:
        carbon_source = "synthetic"

    capacity = st.slider("Sunucu kapasitesi (req/sn)", 20, 150, 60, step=5)
    power_kw = st.slider("Sunucu tepe güç tüketimi (kW)", 0.1, 1.0, 0.35, step=0.05)

    cost_source_label = st.radio(
        "Bulut Fiyatlandırma Sağlayıcısı (C_birim)",
        [
            "Manuel",
            "Gerçek API — Azure (Retail Prices API)",
            "Referans Katalog — AWS (EC2 On-Demand)",
        ],
        help="Azure Retail Prices API canlı sorgulanır; AWS tarafında resmi Linux On-Demand referans fiyat kataloğu kullanılır.",
    )
    if "Azure" in cost_source_label:
        prices_df = cloud_pricing.fetch_all()
        region_label = st.selectbox("Azure Bölgesi (Standard_D2s_v5)", prices_df["region"] + " — " + prices_df["country"])
        cost_hour = float(prices_df.loc[prices_df["region"] + " — " + prices_df["country"] == region_label, "price_usd_hour"].iloc[0])
        st.metric("Azure C_birim ($/saat)", f"${cost_hour:.4f}")
    elif "AWS" in cost_source_label:
        aws_df = aws_pricing.fetch_or_load_aws_prices()
        aws_region_label = st.selectbox("AWS Bölgesi (m5.large)", aws_df["region"] + " — " + aws_df["country"])
        cost_hour = float(aws_df.loc[aws_df["region"] + " — " + aws_df["country"] == aws_region_label, "price_usd_hour"].iloc[0])
        st.metric("AWS C_birim ($/saat)", f"${cost_hour:.4f}")
    else:
        cost_hour = st.slider("Sunucu maliyeti ($/saat) — C_birim", 0.02, 0.50, 0.12, step=0.01)

    st.divider()
    alpha = st.slider("α — Maliyet ağırlığı", 0.0, 1.0, 0.5, step=0.05)
    st.metric("β — Karbon ağırlığı", f"{1.0 - alpha:.2f}")

    with st.expander("Gelişmiş Modelleme Ayarları", expanded=False):
        model_choice = st.selectbox(
            "Tahmin Modeli (ML Benchmark)",
            ["Random Forest", "Gradient Boosting (GBDT)", "Ridge Regresyon", "Yapay Sinir Ağı (MLP)", "En İyisi (AutoML)"],
            index=0,
        )
        model_type_map = {
            "Random Forest": "random_forest",
            "Gradient Boosting (GBDT)": "gradient_boosting",
            "Ridge Regresyon": "ridge",
            "Yapay Sinir Ağı (MLP)": "mlp",
            "En İyisi (AutoML)": "best",
        }
        model_type = model_type_map[model_choice]

        use_quantile_risk = st.checkbox("Risk-Bilinçli Ölçeklendirme (P90 Quantile)", value=False, help="Tahmin üst güvenlik sınırını baz alarak SLA garantisi sağlar.")
        use_dynamic_power = st.checkbox("Dinamik CPU Güç Modeli", value=True, help="CPU kullanım oranına bağlı SPECpower doğrusal olmayan tüketim modeli.")
        pue = st.slider("Veri Merkezi PUE Katsayısı", 1.05, 1.60, 1.20, step=0.05)

    st.divider()
    st.header("Canlı Motor (APScheduler)")
    engine_running = live_state.is_running()
    tick_seconds = st.slider("Tick süresi (sn) — 1 simülasyon saati", 0.5, 5.0, 2.0, step=0.5, disabled=engine_running)

    if engine_running:
        st.success(f"Çalışıyor (PID {live_state.read_pid()})")
        if st.button("Motoru Durdur", width="stretch"):
            pid = live_state.read_pid()
            if pid:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
            live_state.clear_pid()
            st.rerun()
    else:
        st.warning("Çalışmıyor")
        if st.button("Motoru Başlat", width="stretch"):
            state_dir = PROJECT_ROOT / ".state"
            state_dir.mkdir(exist_ok=True)
            log_path = state_dir / "live_engine.log"

            env = os.environ.copy()
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{PROJECT_ROOT}:{existing_pp}".strip(":")

            cmd = [
                sys.executable, "-m", "ecoscale.live_engine",
                "--tick-seconds", str(tick_seconds),
                "--capacity", str(capacity),
                "--power-kw", str(power_kw),
                "--cost-hour", str(cost_hour),
                "--alpha", str(alpha),
                "--traffic-source", traffic_source,
                "--carbon-source", carbon_source,
                "--model-type", model_type,
                "--pue", str(pue),
            ]
            if not use_dynamic_power:
                cmd.append("--no-dynamic-power")

            with open(log_path, "a") as log_file:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    env=env,
                    stdout=log_file,
                    stderr=log_file,
                    start_new_session=True,
                )
            live_state.write_pid(proc.pid)
            for _ in range(20):
                time.sleep(0.3)
                st_data = live_state.read_state()
                if st_data and st_data.get("pid") == proc.pid:
                    break
            st.rerun()

    live_autorefresh = st.checkbox("Canlı görünümü otomatik yenile", value=engine_running)


# Simülasyonu çalıştır
result = cached_simulation(
    days, capacity, power_kw, cost_hour, alpha,
    carbon_source, traffic_source, model_type,
    use_quantile_risk, use_dynamic_power, pue
)

# Seçili veri kaynağı bilgi kutuları
if carbon_source == "uk_real":
    st.info("Karbon yoğunluğu verisi: **Gerçek API (UK Carbon Intensity / NESO)** saatlik şebeke verisi.")
elif carbon_source == "turkey_epias":
    if epias_is_live:
        st.info("Karbon yoğunluğu verisi: **Canlı EPİAŞ API** (Türkiye gerçek zamanlı üretim dağılımı ve IPCC emisyon faktörleri).")
    else:
        st.warning("Karbon yoğunluğu verisi: **Kalibre Edilmiş Türkiye Profili (TEİAŞ/IPCC)** — Canlı EPİAŞ verisi için `EPIAS_API_KEY` ortam değişkeni tanımlanabilir.")
elif carbon_source.startswith("entsoe_"):
    c_code = carbon_source.split("_")[1].upper()
    if entsoe_is_live:
        st.info(f"Karbon yoğunluğu verisi: **Canlı ENTSO-E API** ({c_code} bölgesi gerçek saatlik üretim verisi).")
    else:
        st.warning(f"Karbon yoğunluğu verisi: **Kalibre Edilmiş Avrupa Profili ({c_code})** — Canlı ENTSO-E verisi için `ENTSOE_API_TOKEN` ortam değişkeni tanımlanabilir.")

if traffic_source == "wikipedia_real":
    st.info("Trafik verisi: **Gerçek API (Wikipedia Pageviews)** saatlik web görüntülenme serisi (oransal ölçekli).")
elif traffic_source == "azure_traces":
    st.warning("Trafik verisi: **Kalibre Edilmiş Kurumsal VM Profili (AzurePublicDatasetV2 karakteristiği)** — Ani rastgele CPU sıçramaları içerdiğinden nokta tahmin R² düşer; SLA koruması için sol menüden **P90 Quantile** açılması önerilir.")

# --- Yönetici Özeti (KPI Satırı) ---
cost_saved = result.reactive_obj.total_cost - result.proactive_obj.total_cost
cost_saved_pct = (cost_saved / result.reactive_obj.total_cost * 100.0) if result.reactive_obj.total_cost else 0.0

carbon_saved_kg = (result.reactive_obj.total_carbon_g - result.proactive_obj.total_carbon_g) / 1000.0
carbon_saved_pct = (
    (result.reactive_obj.total_carbon_g - result.proactive_obj.total_carbon_g) / result.reactive_obj.total_carbon_g * 100.0
    if result.reactive_obj.total_carbon_g else 0.0
)

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Model R² Skoru", f"{result.forecast.r2 * 100.0:.1f}%", f"MAE: {result.forecast.mae:.1f}")
col2.metric("Tasarruf Edilen Maliyet", f"${cost_saved:,.2f}", f"{cost_saved_pct:.1f}%")
col3.metric("Engellenen Karbon (Toplam)", f"{carbon_saved_kg:,.1f} kg", f"{carbon_saved_pct:.1f}%")
col4.metric("Kapsam 3 Gömülü Karbon Payı", f"{result.carbon_proactive.get('embodied_share_pct', 0.0):.1f}%", "Donanım LCA")
col5.metric("GSF Yazılım Karbonu (SCI)", f"{result.carbon_proactive.get('sci_per_10k_requests_g', 0.0):.2f} g", "10k İstek Başına")
col6.metric("P95 Yanıt Süresi (Kuyruk)", f"{result.queue_proactive.get('mean_p95_latency_ms', 0.0):.1f} ms", f"SLA: {result.proactive_sla_violations} saat")

st.divider()

# Modelleme sekmeleri
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "Genel Simülasyon",
    "ML Benchmark",
    "Pareto & Diz Noktası",
    "Kuyruk Teorisi (M/M/c)",
    "Güç & Kapsam 3",
    "Coğrafi Yönlendirme",
    "Görev Çizelgeleme",
    "Canlı İzleme & Ülkeler",
])

test_df = result.test_df

# Tab 1: Genel Simülasyon & Ölçeklendirme
with tab1:
    st.subheader("1. Trafik Tahmini ve Belirsizlik Tüneli (P10 - P90)")
    fig_forecast = go.Figure()
    fig_forecast.add_trace(go.Scatter(x=test_df["timestamp"], y=test_df["traffic_rps"], name="Gerçek Trafik", line=dict(color="#4C78A8", width=2)))
    fig_forecast.add_trace(go.Scatter(x=test_df["timestamp"], y=test_df["predicted_traffic"], name="ML Nokta Tahmini", line=dict(color="#F58518", dash="dot", width=2)))
    
    if "predicted_p90" in test_df and "predicted_p10" in test_df:
        fig_forecast.add_trace(go.Scatter(x=test_df["timestamp"], y=test_df["predicted_p90"], name="P90 Güvenlik Tavanı", line=dict(width=0), showlegend=False))
        fig_forecast.add_trace(go.Scatter(x=test_df["timestamp"], y=test_df["predicted_p10"], name="P10-P90 Belirsizlik Tüneli", fill="tonexty", fillcolor="rgba(245, 133, 24, 0.15)", line=dict(width=0)))

    fig_forecast.update_layout(height=360, margin=dict(t=10, b=10), yaxis_title="req/sn", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_forecast, width="stretch")
    st.caption(f"Seçilen Model: **{result.forecast.selected_model_name}** — R²={result.forecast.r2:.3f}, MAE={result.forecast.mae:.1f}, RMSE={result.forecast.rmse:.1f}, MAPE=%{result.forecast.mape:.1f}")

    st.subheader("2. Reaktif vs. Proaktif Ölçeklendirme Karşılaştırması")
    fig_scale = go.Figure()
    fig_scale.add_trace(go.Scatter(x=test_df["timestamp"], y=result.reactive_servers, name="Aktif Sunucu (Geleneksel Reaktif)", line=dict(color="#B0B0B0", width=1.5)))
    fig_scale.add_trace(go.Scatter(x=test_df["timestamp"], y=result.proactive_servers, name="Aktif Sunucu (EcoScale Proaktif)", line=dict(color="#54A24B", width=2)))
    fig_scale.add_trace(go.Scatter(x=test_df["timestamp"], y=test_df["carbon_intensity"], name="Şebeke Karbon Yoğunluğu", yaxis="y2", line=dict(color="#E45756", width=1, dash="dot")))
    fig_scale.update_layout(
        height=380,
        margin=dict(t=10, b=10),
        yaxis=dict(title="Aktif Sunucu Sayısı"),
        yaxis2=dict(title="Karbon Yoğunluğu (gCO₂eq/kWh)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig_scale, width="stretch")

    st.subheader("3. Karar Senaryoları Dağılımı (S1-S5)")
    scenario_counts = result.scenario_df["scenario"].value_counts().reset_index()
    scenario_counts.columns = ["Senaryo", "Saat Sayısı"]
    fig_scen = px.bar(scenario_counts, x="Senaryo", y="Saat Sayısı", color="Senaryo", color_discrete_map={"S1": "#B7E1CD", "S2": "#FCE8B2", "S3": "#F4C7C3", "S4": "#D9D2E9", "S5": "#E8EAED"})
    fig_scen.update_layout(height=280, margin=dict(t=10, b=10))
    st.plotly_chart(fig_scen, width="stretch")

# Tab 2: ML Model Benchmark
with tab2:
    st.subheader("Çoklu Model Başarı Kıyaslaması (Forecasting Benchmark)")
    st.caption("Tez Bölüm 2.6 ve Tablo 2.1 gereksinimleri: Random Forest, Gradient Boosting, Ridge, Yapay Sinir Ağı (MLP) ve Naive Baseline modellerinin aynı test kümesindeki adil kıyaslaması.")

    bench_df = result.benchmark_df
    st.dataframe(bench_df, width="stretch", hide_index=True)

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        fig_bench_rmse = px.bar(bench_df, x="Model", y="RMSE", color="Model", title="Hata Büyüklüğü (RMSE — Düşük Olması İyidir)")
        fig_bench_rmse.update_layout(height=340, showlegend=False)
        st.plotly_chart(fig_bench_rmse, width="stretch")
    with b_col2:
        fig_bench_mape = px.bar(bench_df, x="Model", y="MAPE (%)", color="Model", title="Yüzdesel Hata (MAPE % — Düşük Olması İyidir)")
        fig_bench_mape.update_layout(height=340, showlegend=False)
        st.plotly_chart(fig_bench_mape, width="stretch")

# Tab 3: Pareto Frontier & Diz Noktası
with tab3:
    st.subheader("Çok Amaçlı Optimizasyon ve Pareto Frontier Eğrisi")
    st.caption("Maliyet ve Karbon arasındaki temel ödünleşimi gösteren baskın olmayan çözümler sınırı. α katsayısı 0'dan 1'e taranarak en ideal dengeyi kuran 'Diz Noktası' (Knee Point) matematiksel olarak belirlenmiştir.")

    pareto_df = result.pareto_df
    knee_row = pareto_df[pareto_df["is_knee_point"]].iloc[0]

    fig_pareto = go.Figure()
    fig_pareto.add_trace(go.Scatter(
        x=pareto_df["cost_usd"],
        y=pareto_df["carbon_kg"],
        mode="lines+markers",
        name="Pareto Frontier",
        line=dict(color="#4C78A8", width=3),
        marker=dict(size=8),
        hovertext=[f"α={row.alpha:.2f}, β={row.beta:.2f}<br>Maliyet: ${row.cost_usd}<br>Karbon: {row.carbon_kg} kg" for row in pareto_df.itertuples()],
    ))
    fig_pareto.add_trace(go.Scatter(
        x=[knee_row["cost_usd"]],
        y=[knee_row["carbon_kg"]],
        mode="markers+text",
        name="Diz Noktası (Knee Point / İdeal Denge)",
        text=["★ Optimal Denge Noktası"],
        textposition="top right",
        marker=dict(size=16, color="#E45756", symbol="star"),
    ))
    fig_pareto.update_layout(
        height=420,
        margin=dict(t=10, b=10),
        xaxis_title="Toplam Maliyet ($)",
        yaxis_title="Toplam Karbon Ayak İzi (kg CO₂e)",
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig_pareto, width="stretch")

    pk1, pk2, pk3 = st.columns(3)
    pk1.metric("İdeal Diz Noktası Maliyeti", f"${knee_row['cost_usd']:.2f}")
    pk2.metric("İdeal Diz Noktası Karbonu", f"{knee_row['carbon_kg']:.1f} kg")
    pk3.metric("Önerilen Güvenlik Marjı", f"%{(knee_row['safety_margin'] - 1) * 100:.1f}")

    st.subheader("Marjinal Karbon Azaltım Maliyeti (MACC)")
    fig_macc = px.line(pareto_df[pareto_df["marginal_abatement_cost"] > 0], x="alpha", y="marginal_abatement_cost", markers=True, title="Karbon Azaltımının Marjinal Maliyet Eğrisi ($/kg CO₂e)")
    fig_macc.update_layout(height=300, xaxis_title="α (Maliyet Ağırlığı)", yaxis_title="Marjinal Maliyet ($/kg CO₂e)")
    st.plotly_chart(fig_macc, width="stretch")

# Tab 4: Kuyruk Teorisi (M/M/c) & Gecikme Modeli
with tab4:
    st.subheader("M/M/c Çok Sunuculu Kuyruk ve Gecikme Modellemesi")
    st.caption("Klasik eşik aşımı yerine, kuyruk teorisi ile ortalama bekleme süresi, Erlang-C gecikme olasılığı ve P95 tail latency dinamik olarak hesaplanır.")

    q_react = result.queue_reactive
    q_proact = result.queue_proactive

    qc1, qc2, qc3 = st.columns(3)
    qc1.metric("Reaktif Ortalama P95 Gecikme", f"{q_react['mean_p95_latency_ms']:.1f} ms")
    qc2.metric("EcoScale Ortalama P95 Gecikme", f"{q_proact['mean_p95_latency_ms']:.1f} ms", f"{q_react['mean_p95_latency_ms'] - q_proact['mean_p95_latency_ms']:.1f} ms İyileşme")
    qc3.metric("Maksimum Gözlenen P95 Gecikme", f"{q_proact['max_p95_latency_ms']:.1f} ms", "SLA Sınırı: 120 ms")

    fig_queue = go.Figure()
    fig_queue.add_trace(go.Scatter(x=test_df["timestamp"], y=q_react["p95_latency_ms"], name="P95 Gecikme (Reaktif)", line=dict(color="#B0B0B0", width=1.5)))
    fig_queue.add_trace(go.Scatter(x=test_df["timestamp"], y=q_proact["p95_latency_ms"], name="P95 Gecikme (EcoScale Proaktif)", line=dict(color="#54A24B", width=2)))
    fig_queue.add_hline(y=120.0, line_dash="dash", line_color="#E45756", annotation_text="Kritik SLA Eşiği (120 ms)")
    fig_queue.update_layout(height=380, margin=dict(t=10, b=10), yaxis_title="Milisaniye (ms)", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_queue, width="stretch")

# Tab 5: Donanım Güç Modeli & Kapsam 3 Gömülü Karbon
with tab5:
    st.subheader("SPECpower Dinamik Güç ve Kapsam 3 Gömülü Karbon Modellemesi")
    st.caption("Sunucuların CPU kullanımına bağlı dinamik tüketimi (SPECpower), PUE veri merkezi kayıpları ve donanım üretim amortismanı (Green Software Foundation SCI standardı).")

    p_react = result.power_reactive
    p_proact = result.power_proactive
    c_proact = result.carbon_proactive

    hw1, hw2, hw3 = st.columns(3)
    hw1.metric("Ortalama CPU Doluluk Oranı", f"{p_proact.get('avg_utilization', 0.0) * 100:.1f}%")
    hw2.metric("Veri Merkezi PUE Katsayısı", f"{pue:.2f}", "Soğutma Kaybı")
    hw3.metric("Donanım Üretim Amortismanı", f"{c_proact.get('scope3_total_kg', 0.0):.1f} kg CO₂e", "Kapsam 3 (Embodied)")

    fig_carb_pie = go.Figure(data=[go.Pie(
        labels=["Kapsam 2 (Operasyonel Şebeke Elektriği)", "Kapsam 3 (Donanım Üretim Amortismanı)"],
        values=[c_proact.get("scope2_total_kg", 0.0), c_proact.get("scope3_total_kg", 0.0)],
        hole=.4,
        marker=dict(colors=["#54A24B", "#4C78A8"])
    )])
    fig_carb_pie.update_layout(height=340, margin=dict(t=10, b=10), title="Karbon Ayak İzi Kaynak Dağılımı")
    st.plotly_chart(fig_carb_pie, width="stretch")

# Tab 6: Çoklu Bölge Coğrafi Karbon Yönlendirmesi
with tab6:
    st.subheader("Çoklu Bölge Coğrafi Karbon Yönlendirmesi (Follow-the-Green)")
    st.caption("11 gerçek Azure veri merkezi bölgesi arasında gecikmeye toleranslı iş yüklerinin en temiz ve ucuz bölgeye yönlendirilmesi (Ağ iletim karbonu ve transfer maliyeti dahil).")

    sp_res = result.spatial_routing_result
    st.success(
        f"Görev Yönlendirme Kararı: Varsayılan **{sp_res['home_region']}** yerine en yeşil bölge olan "
        f"**{sp_res['selected_country']} ({sp_res['selected_region']})** seçildi. "
        f"Sağlanan net karbon tasarrufu: **%{sp_res['carbon_saved_pct']:.1f}** ({sp_res['carbon_saved_g']:.0f} g CO₂e)."
    )

    rank_df = sp_res["ranking_df"]
    fig_spatial = px.bar(
        rank_df,
        x="country",
        y="total_carbon_g",
        color="carbon_saved_pct",
        color_continuous_scale="Greens",
        title="Bölgeler Arası Görev Çalıştırma Karbon Ayak İzi (Ağ İletim Karbonu Dahil)",
    )
    fig_spatial.update_layout(height=380, xaxis_title="Ülke / Veri Merkezi", yaxis_title="Toplam Karbon (g CO₂e)")
    st.plotly_chart(fig_spatial, width="stretch")

# Tab 7: Kısıtlı Görev Çizelgeleme
with tab7:
    st.subheader("Gelişmiş Kısıtlı Görev Çizelgeleme (Constrained Scheduling)")
    st.caption("Son teslim tarihi (deadline), öncelik sırası ve azami eşzamanlılık kısıtları altında arka plan iş yüklerinin en temiz saatlere yerleştirilmesi.")

    st.dataframe(result.constrained_tasks_df, width="stretch", hide_index=True)

    fig_tasks = px.bar(
        result.constrained_tasks_df,
        x="task_name",
        y="carbon_saved_pct",
        color="carbon_saved_pct",
        color_continuous_scale="Viridis",
        title="Görev Bazında Karbon Tasarrufu (%)",
    )
    fig_tasks.update_layout(height=320, yaxis_title="Tasarruf (%)")
    st.plotly_chart(fig_tasks, width="stretch")

# Tab 8: Canlı Motor (APScheduler) & Ülkeler
with tab8:
    st.subheader("Canlı APScheduler Karbon-Bilinçli Zamanlama Motoru")
    live = live_state.read_state()
    engine_alive = live_state.is_running()

    if not engine_alive or live is None:
        st.info("Canlı motor şu anda çalışmıyor. Sol menüden **Motoru Başlat** butonuna basarak APScheduler motorunu başlatabilirsiniz.")
    else:
        cur = live["current"]
        cum = live["cumulative"]
        live_cfg = live.get("config", {})
        st.caption(
            f"Aktif Motor Yapılandırması — Trafik: **{live_cfg.get('traffic_source', 'synthetic')}** | "
            f"Karbon: **{live_cfg.get('carbon_source', 'synthetic')}** | "
            f"Model: **{live_cfg.get('selected_model_name', live_cfg.get('model_type', 'Random Forest'))}** | "
            f"PUE: **{live_cfg.get('pue', 1.20):.2f}**"
        )

        lc1, lc2, lc3, lc4, lc5 = st.columns(5)
        lc1.metric("Simülasyon Saati", f"#{cur['sim_hour']}", cur["timestamp"])
        lc2.metric("Aktif Sunucu", cur["active_servers"], f"CPU %{cur.get('cpu_utilization_pct', 0.0):.0f}")
        lc3.metric("P95 Gecikme", f"{cur.get('p95_latency_ms', 0.0):.1f} ms")
        lc4.metric("Kümülatif Maliyet", f"${cum['total_cost']:.2f}")
        lc5.metric("Kümülatif Karbon", f"{cum['total_carbon_kg']:.2f} kg", f"Kapsam 3: {cum.get('scope3_carbon_kg', 0.0):.2f} kg")

        hist_df = pd.DataFrame(live["history"])
        if not hist_df.empty:
            fig_live = go.Figure()
            fig_live.add_trace(go.Scatter(x=hist_df["sim_hour"], y=hist_df["traffic_rps"], name="Trafik (req/sn)", line=dict(color="#4C78A8")))
            fig_live.add_trace(go.Scatter(x=hist_df["sim_hour"], y=hist_df["active_servers"], name="Aktif Sunucu", yaxis="y2", line=dict(color="#54A24B")))
            fig_live.add_trace(go.Scatter(x=hist_df["sim_hour"], y=hist_df["carbon_intensity"], name="Karbon Yoğunluğu", yaxis="y3", line=dict(color="#E45756", dash="dot")))
            fig_live.update_layout(
                height=360,
                margin=dict(t=10, b=10),
                xaxis_title="Simülasyon Saati",
                yaxis=dict(title="req/sn"),
                yaxis2=dict(title="Sunucu", overlaying="y", side="right"),
                yaxis3=dict(overlaying="y", side="right", anchor="free", position=1.0, showticklabels=False),
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_live, width="stretch")

    st.divider()
    st.subheader("Ülke Karşılaştırması — Türkiye ve AB Şebeke Karbon Yoğunluğu (Ember)")
    country_df = country_carbon.load_or_fetch()
    bar_colors = ["#E45756" if row.is_turkey else ("#F58518" if not row.is_eu_member else "#54A24B") for row in country_df.itertuples()]
    fig_countries = go.Figure(go.Bar(
        x=country_df["carbon_intensity"],
        y=country_df["country"],
        orientation="h",
        marker_color=bar_colors,
        text=country_df["carbon_intensity"].round(0),
        textposition="outside",
    ))
    fig_countries.update_layout(height=650, margin=dict(t=10, b=10, l=10), xaxis_title="Karbon Yoğunluğu (gCO₂e/kWh, yıllık ortalama)", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig_countries, width="stretch")

if engine_alive and live_autorefresh:
    time.sleep(2)
    st.rerun()
