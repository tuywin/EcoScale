"""Gelişmiş Görev Çizelgeleme ve Karbon-Bilinçli Kısıtlı Optimizasyon Katmanı.

Gecikmeye toleranslı arka plan iş yüklerinin (Batch processing, AI model eğitimi,
veritabanı yedekleme, büyük veri analitiği) son teslim tarihi (deadline) ve
kaynak kısıtları altında en yeşil zaman dilimlerine çizelgelenmesini modeller.

Modellenen kısıtlar:
1. Serbest Bırakılma Zamanı (Release Time - r_i): Görevin sisteme girdiği an
2. Son Teslim Tarihi (Deadline - d_i): Görevin tamamlanması gereken son saat
3. Süre (Duration - L_i): Görevin kesintisiz kaç saat süreceği
4. Güç İhtiyacı (Power - P_i kW): Görevin tükettiği donanım gücü
5. Eşzamanlılık Sınırı (Max Concurrency): Aynı anda çalışabilecek azami görev sayısı
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class BackgroundTask:
    id: str
    name: str
    release_hour: int
    deadline_hour: int
    duration_hours: int
    power_kw: float
    priority: int = 1  # 1 (düşük) - 5 (yüksek)


def schedule_constrained_tasks(
    tasks: list[BackgroundTask],
    carbon_intensity: np.ndarray,
    cost_per_kwh: float = 0.15,
    max_concurrency: int = 2,
) -> pd.DataFrame:
    """Kısıtları (deadline, max concurrency) gözeterek karbonu minimize eden optimal slotu seçer."""
    total_hours = len(carbon_intensity)
    concurrency_counter = np.zeros(total_hours, dtype=int)
    results = []

    # Önceliğe göre sırala (yüksek öncelikli görevler ilk yerleşir)
    sorted_tasks = sorted(tasks, key=lambda t: (-t.priority, t.deadline_hour))

    for task in sorted_tasks:
        r = min(task.release_hour, total_hours - 1)
        d = min(task.deadline_hour, total_hours)
        dur = task.duration_hours
        pwr = task.power_kw

        # Görevin sığabileceği geçerli başlangıç slotları
        latest_start = d - dur
        if latest_start < r:
            latest_start = r

        # 1. Hemen Çalıştırma (Immediate Baseline)
        imm_end = min(r + dur, total_hours)
        imm_carbon_window = carbon_intensity[r:imm_end]
        imm_avg_carbon = float(np.mean(imm_carbon_window)) if len(imm_carbon_window) > 0 else 0.0
        imm_total_energy = pwr * dur
        imm_carbon_g = imm_avg_carbon * imm_total_energy

        # 2. Karbon-Bilinçli Optimal Slot Arama (Kapasite kısıtı altında)
        best_start = r
        best_avg_carbon = float("inf")

        for s in range(r, latest_start + 1):
            if s + dur > total_hours:
                break
            # Eşzamanlılık kontrolü
            if np.all(concurrency_counter[s : s + dur] < max_concurrency):
                window = carbon_intensity[s : s + dur]
                avg_c = float(np.mean(window))
                if avg_c < best_avg_carbon:
                    best_avg_carbon = avg_c
                    best_start = s

        # Eğer kısıt nedeniyle hiç boş slot bulunamazsa, en az yoğun olanı seç
        if best_avg_carbon == float("inf"):
            best_start = r
            best_avg_carbon = imm_avg_carbon

        # Seçilen slotta eşzamanlılığı artır
        concurrency_counter[best_start : min(best_start + dur, total_hours)] += 1

        opt_total_energy = pwr * dur
        opt_carbon_g = best_avg_carbon * opt_total_energy
        carbon_saved_g = max(0.0, imm_carbon_g - opt_carbon_g)
        carbon_saved_pct = (carbon_saved_g / imm_carbon_g * 100.0) if imm_carbon_g > 0 else 0.0

        results.append(
            {
                "task_id": task.id,
                "task_name": task.name,
                "priority": task.priority,
                "power_kw": pwr,
                "duration_h": dur,
                "release_h": r,
                "deadline_h": d,
                "immediate_start_h": r,
                "optimal_start_h": best_start,
                "hours_delayed": best_start - r,
                "immediate_carbon_intensity": round(imm_avg_carbon, 1),
                "optimal_carbon_intensity": round(best_avg_carbon, 1),
                "carbon_saved_g": round(carbon_saved_g, 1),
                "carbon_saved_pct": round(carbon_saved_pct, 1),
                "total_energy_kwh": round(opt_total_energy, 2),
            }
        )

    return pd.DataFrame(results).sort_values("optimal_start_h").reset_index(drop=True)
