"""Kuyruk Teorisi (M/M/c) ve Hizmet Kalitesi (QoS / SLA) Katmanı.

Bulut sistemlerinde yanıt süresi (latency) ve bekleme kuyruklarını
klasik Erlang-C çok sunuculu M/M/c kuyruk modeli ile modeller.

Formülasyon:
    - İstek geliş hızı: lambda (req/sn)
    - Aktif sunucu sayısı: c
    - Sunucu başına servis hızı: mu (kapasite, req/sn)
    - Sistem doluluk oranı: rho = lambda / (c * mu)
    - Erlang-C gecikme olasılığı: C(c, lambda/mu)
    - Ortalama yanıt süresi: W = 1/mu + W_q
    - Kuyruk gecikmesi: W_q = C(c, a) / (c*mu - lambda)
    - P95 ve P99 kuyruk gecikmeleri (Tail Latency)
    - Olasılıksal SLA İhlali: P(W > SLA_Esigi)
"""

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class QueueConfig:
    sla_target_ms: float = 120.0  # Hedef maksimum yanıt süresi (milisaniye)
    base_service_time_ms: float = 12.0  # Sunucunun saf CPU işlem süresi (ms)


def _log_factorial(n: int) -> float:
    return math.lgamma(n + 1)


def erlang_c_probability(c: int, a: float) -> float:
    """Erlang-C gecikme olasılığı C(c, a).

    c: sunucu sayısı
    a: trafik yükü (lambda / mu)
    rho = a / c
    """
    if c <= 0 or a <= 0:
        return 0.0
    rho = a / float(c)
    if rho >= 1.0:
        return 1.0  # Sistem doymuş, kuyruk sonsuza uzar

    # Log uzayında stabil Erlang-C hesabı
    # sum_{k=0}^{c-1} a^k / k!
    terms = [k * math.log(a) - _log_factorial(k) for k in range(c)]
    max_term = max(terms)
    sum_terms = sum(math.exp(t - max_term) for t in terms)

    # son terim: a^c / (c! * (1 - rho))
    last_term_log = c * math.log(a) - _log_factorial(c) - math.log(1.0 - rho)
    last_term = math.exp(last_term_log - max_term)

    p0_inv = sum_terms + last_term
    c_prob = last_term / p0_inv
    return float(np.clip(c_prob, 0.0, 1.0))


def compute_hourly_queue_metrics(
    traffic_rps: float,
    servers: int,
    capacity_per_server: float,
    config: QueueConfig = QueueConfig(),
) -> dict[str, float]:
    """Tek bir saat için kuyruk gecikmesi, ortalama yanıt süresi ve SLA ihlal riskini hesaplar."""
    if servers <= 0:
        return {
            "utilization": 1.0,
            "wait_prob": 1.0,
            "avg_latency_ms": 10000.0,
            "p95_latency_ms": 20000.0,
            "p99_latency_ms": 30000.0,
            "sla_violated": 1.0,
        }

    mu = capacity_per_server
    lam = max(0.1, float(traffic_rps))
    c = max(1, int(servers))
    total_capacity = c * mu
    rho = lam / total_capacity

    base_service_s = config.base_service_time_ms / 1000.0
    sla_target_s = config.sla_target_ms / 1000.0

    if rho >= 0.999:
        # Sistem aşırı yük altında
        return {
            "utilization": 1.0,
            "wait_prob": 1.0,
            "avg_latency_ms": 5000.0,
            "p95_latency_ms": 8000.0,
            "p99_latency_ms": 12000.0,
            "sla_violated": 1.0,
        }

    a = lam / mu
    c_prob = erlang_c_probability(c, a)
    denom = total_capacity - lam

    avg_wait_s = c_prob / max(denom, 1e-6)
    avg_response_s = base_service_s + avg_wait_s

    # P95 ve P99 kuyruk gecikmesi
    wait_p95_s = max(0.0, math.log(max(1e-9, c_prob / 0.05)) / denom) if c_prob > 0.05 else 0.0
    wait_p99_s = max(0.0, math.log(max(1e-9, c_prob / 0.01)) / denom) if c_prob > 0.01 else 0.0

    p95_response_s = base_service_s * 2.5 + wait_p95_s
    p99_response_s = base_service_s * 4.0 + wait_p99_s

    avg_latency_ms = avg_response_s * 1000.0
    p95_latency_ms = p95_response_s * 1000.0
    p99_latency_ms = p99_response_s * 1000.0

    sla_violated = 1.0 if p95_latency_ms > config.sla_target_ms else 0.0

    return {
        "utilization": float(rho),
        "wait_prob": float(c_prob),
        "avg_latency_ms": float(avg_latency_ms),
        "p95_latency_ms": float(p95_latency_ms),
        "p99_latency_ms": float(p99_latency_ms),
        "sla_violated": sla_violated,
    }


def evaluate_schedule_queue(
    traffic: np.ndarray,
    servers: np.ndarray,
    capacity_per_server: float,
    config: QueueConfig = QueueConfig(),
) -> dict[str, np.ndarray | float | int]:
    """Tüm zaman serisi boyunca kuyruk metriklerini hesaplar."""
    n = len(traffic)
    utilization = np.zeros(n)
    wait_prob = np.zeros(n)
    avg_latency_ms = np.zeros(n)
    p95_latency_ms = np.zeros(n)
    sla_violated = np.zeros(n)

    for i in range(n):
        m = compute_hourly_queue_metrics(traffic[i], servers[i], capacity_per_server, config)
        utilization[i] = m["utilization"]
        wait_prob[i] = m["wait_prob"]
        avg_latency_ms[i] = m["avg_latency_ms"]
        p95_latency_ms[i] = m["p95_latency_ms"]
        sla_violated[i] = m["sla_violated"]

    return {
        "utilization": utilization,
        "wait_prob": wait_prob,
        "avg_latency_ms": avg_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "sla_violation_hours": int(np.sum(sla_violated)),
        "mean_latency_ms": float(np.mean(avg_latency_ms)),
        "mean_p95_latency_ms": float(np.mean(p95_latency_ms)),
        "max_p95_latency_ms": float(np.max(p95_latency_ms)),
    }
