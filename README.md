# EcoScale

Karbon ayak izi ve maliyet odaklı bulut kaynak yönetimi simülasyonu.

Bu proje, Manisa Celal Bayar Üniversitesi Yazılım Mühendisliği Bölümü lisans bitirme tezi kapsamında geliştirilmiştir. Sistem, geleneksel reaktif ölçeklendirme yerine makine öğrenmesi tabanlı trafik tahmini ve şebeke karbon yoğunluğu verilerini birleştirerek sunucu planlama, görev kaydırma ve bölge yönlendirme kararlarını simüle eder.

## Genel Mimari

Uygulama dört ana katman etrafında yapılandırılmıştır:

1. **Veri Katmanı:** Trafik, şebeke karbon yoğunluğu ve bulut sunucu fiyatlandırma verilerini API'lerden veya yerel önbellekten (`data_real/`) sağlar.
2. **Tahmin Katmanı (`ecoscale/forecasting.py`):** Random Forest, HistGradientBoosting (GBDT), Ridge Regresyon, MLP ve Lag-1 baseline modellerini aynı test kümesinde kıyaslar; P10/P90 quantile regresyon ile tahmin belirsizliğini hesaplar.
3. **Optimizasyon ve Modelleme Katmanı:**
   - `ecoscale/optimizer.py`: Reaktif/proaktif ölçeklendirme, hibrit amaç fonksiyonu ve S1-S5 senaryo sınıflandırması.
   - `ecoscale/power_model.py`: CPU kullanımına bağlı dinamik güç tüketimi (SPECpower yaklaşımı), PUE katsayısı ve cold-start maliyeti.
   - `ecoscale/carbon_model.py`: Kapsam 2 (operasyonel) ve Kapsam 3 (donanım üretim amortismanı) karbon hesabı, GSF SCI metriği.
   - `ecoscale/queueing.py`: M/M/c Erlang-C kuyruk gecikmesi, ortalama yanıt süresi ve P95/P99 gecikme tahmini.
   - `ecoscale/pareto.py`: Maliyet-karbon Pareto frontier taraması, diz noktası (knee point) ve marjinal azaltım maliyeti (MACC).
   - `ecoscale/task_scheduler.py`: Deadline, öncelik ve eşzamanlılık kısıtları altında arka plan görev çizelgeleme.
   - `ecoscale/multi_region.py`: Ağ transfer maliyeti ve iletim karbonu dahil bölgeler arası iş yükü yönlendirme.
4. **Arayüz ve Canlı Zamanlayıcı (`app.py`, `ecoscale/live_engine.py`):** 8 sekmeli Streamlit arayüzü ve bağımsız arka plan süreci olarak çalışan APScheduler zamanlama motoru.

## Veri Kaynakları

Projede kullanılan veriler iki grupta yer alır. Çevrimdışı tekrar üretilebilirlik için tüm CSV önbellekleri `data_real/` klasöründe tutulur.

### Açık API / Gerçek Veri Setleri (Kayıt Gerektirmez)

| Kaynak | Modül | Önbellek | Açıklama |
|---|---|---|---|
| UK Carbon Intensity API (NESO) | `ecoscale/real_data.py` | `data_real/uk_carbon_intensity.csv` | İngiltere şebekesi saatlik karbon yoğunluğu (gCO2eq/kWh) |
| Wikimedia Pageviews API | `ecoscale/real_traffic.py` | `data_real/wikipedia_hourly_pageviews.csv` | İngilizce Wikipedia saatlik görüntülenme trafiği (oransal ölçekli) |
| Azure Retail Prices API | `ecoscale/cloud_pricing.py` | `data_real/azure_regional_prices.csv` | 11 Azure bölgesinin `Standard_D2s_v5` Linux saatlik fiyatları |
| Ember Yearly Electricity Data | `ecoscale/country_carbon.py` | `data_real/ember_country_carbon_intensity.csv` | Türkiye, İngiltere ve 27 AB ülkesinin 2025 yıllık ortalama karbon yoğunluğu |

### Kalibre Edilmiş / Kişisel API Anahtarı ile Canlı Çalışan Kaynaklar

| Kaynak | Modül | Önbellek | Açıklama |
|---|---|---|---|
| EPİAŞ Şeffaflık Platformu | `ecoscale/epias_data.py` | `data_real/turkey_epias_hourly_carbon.csv` | `EPIAS_API_KEY` verildiğinde canlı GZÜ verisini ayrıştırır; anahtar yokken TEİAŞ/IPCC parametreleriyle kalibre edilmiş saatlik Türkiye profilini kullanır. |
| ENTSO-E Transparency Platform | `ecoscale/entsoe_data.py` | `data_real/entsoe_hourly_carbon.csv` | `ENTSOE_API_TOKEN` verildiğinde A75 XML üretim verisini ayrıştırır; token yokken Ember ülke ortalamalarına kalibre edilmiş Avrupa profilini kullanır. |
| AWS EC2 Bölgesel Fiyatları | `ecoscale/aws_pricing.py` | `data_real/aws_regional_prices.csv` | Bulk API dosyaları bölge başına yüzlerce MB olduğu için resmi Linux On-Demand referans fiyat tablosu (`m5.large` / `t3.medium`) kullanılır. |
| Kurumsal VM CPU İzleri | `ecoscale/azure_traces.py` | `data_real/azure_vm_traces.csv` | AzurePublicDatasetV2 istatistiksel karakteristiğine (mesai piki, gece batch, ani burst) göre kalibre edilmiş sentetik iş yükü serisi. |

## Kurulum ve Çalıştırma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Canlı Motor (APScheduler)

Sol menüdeki "Canlı Motor" bölümünden arayüz üzerinden başlatılabilir veya terminalden doğrudan çalıştırılabilir:

```bash
python -m ecoscale.live_engine --tick-seconds 2 --traffic-source wikipedia_real --carbon-source uk_real
```

### Önbellek Yenileme ve Opsiyonel API Anahtarları

Açık API önbelleklerini elle güncellemek için:

```bash
python -m ecoscale.real_data
python -m ecoscale.real_traffic
python -m ecoscale.cloud_pricing
python -m ecoscale.country_carbon
```

Kişisel EPİAŞ veya ENTSO-E erişim anahtarı olan ortamlarda ilgili ortam değişkenleri tanımlandığında canlı veri çekilir:

```bash
export EPIAS_API_KEY="..."
export ENTSOE_API_TOKEN="..."
```

## Testler

Birim ve entegrasyon testleri `tests/` klasöründedir (veri kaynakları, EPİAŞ/ENTSO-E ayrıştırıcıları, ML modelleri, fiziksel/kuyruk/Pareto katmanları ve canlı motor):

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
```

## Kapsam Notu

Bu depo tez kapsamındaki simülasyon ve karar destek prototipini içerir; doğrudan AWS, Azure veya Kubernetes üzerinde canlı sunucu oluşturma/kapatma işlemi yapmaz.
