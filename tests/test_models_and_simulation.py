"""ML tahmin, fiziksel güç, karbon LCA, kuyruk, Pareto, çizelgeleme ve uçtan uca simülasyon testleri."""

import unittest
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from ecoscale import (
    carbon_model,
    data,
    forecasting,
    multi_region,
    optimizer,
    pareto,
    power_model,
    queueing,
    real_traffic,
    simulation,
    task_scheduler,
)


class TestModelsAndSimulation(unittest.TestCase):
    def test_forecasting_models_pipeline_and_no_convergence_warning(self):
        wiki_df = real_traffic.build_traffic_dataset(n_days=40)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            res = forecasting.train_forecaster(wiki_df, model_type="mlp", run_benchmark=True)

        conv_warnings = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
        self.assertEqual(len(conv_warnings), 0, f"MLP yakınsama uyarısı verdi: {conv_warnings}")

        # Pipeline sarmalaması sayesinde ham DataFrame üzerinde doğrudan predict çalışmalı
        sample_row = res.test_df[forecasting.FEATURE_COLUMNS].iloc[:5]
        preds = res.model.predict(sample_row)
        self.assertEqual(len(preds), 5)
        self.assertTrue(np.allclose(preds, res.test_df["predicted_traffic"].iloc[:5].to_numpy(), rtol=1e-4))
        self.assertTrue((res.test_df["predicted_p90"] >= res.test_df["predicted_p10"]).all())

        # Random Forest Wikipedia gerçek verisinde yüksek doğruluk elde etmeli
        rf_res = forecasting.train_forecaster(wiki_df, model_type="random_forest", run_benchmark=False)
        self.assertGreater(rf_res.r2, 0.85)

    def test_power_and_carbon_models(self):
        traffic = np.array([120.0, 240.0, 300.0])
        servers = np.array([4, 6, 6])
        p_cfg = power_model.PowerConfig(idle_power_w=100.0, peak_power_w=350.0, pue=1.20)
        p_res = power_model.compute_energy_breakdown(traffic, servers, 60.0, p_cfg)

        self.assertGreater(p_res["total_facility_kwh_sum"], p_res["total_it_kwh_sum"])
        # 2. saatte 2 sunucu eklendiği için cold-start enerjisi > 0 olmalı
        self.assertGreater(float(p_res["cold_start_energy_kwh"][1]), 0.0)
        self.assertEqual(float(p_res["cold_start_energy_kwh"][2]), 0.0)

        carbon_intensity = np.array([200.0, 250.0, 300.0])
        c_res = carbon_model.compute_carbon_breakdown(
            p_res["facility_total_kwh"], servers, carbon_intensity, traffic
        )
        self.assertAlmostEqual(
            c_res["scope2_total_kg"] + c_res["scope3_total_kg"],
            c_res["total_carbon_kg"],
            places=6,
        )
        self.assertGreater(c_res["sci_per_10k_requests_g"], 0.0)

    def test_queueing_model(self):
        self.assertEqual(queueing.erlang_c_probability(5, 5.0), 1.0)
        self.assertEqual(queueing.erlang_c_probability(5, 0.0), 0.0)
        m = queueing.compute_hourly_queue_metrics(180.0, 5, 60.0)
        self.assertGreater(m["p95_latency_ms"], m["avg_latency_ms"])
        self.assertLess(m["utilization"], 1.0)

        sat = queueing.compute_hourly_queue_metrics(400.0, 5, 60.0)
        self.assertEqual(sat["sla_violated"], 1.0)

    def test_pareto_and_task_scheduler_and_multi_region(self):
        df = data.generate_dataset(days=20)
        traffic = df["traffic_rps"].to_numpy()
        carbon = df["carbon_intensity"].to_numpy()

        p_df = pareto.compute_pareto_frontier(traffic, traffic, carbon, 60.0, 0.12, n_points=11)
        self.assertEqual(len(p_df), 11)
        self.assertEqual(int(p_df["is_knee_point"].sum()), 1)

        tasks = [
            task_scheduler.BackgroundTask("T1", "ETL", 0, 12, 2, 5.0, priority=5),
            task_scheduler.BackgroundTask("T2", "Backup", 0, 12, 2, 4.0, priority=3),
            task_scheduler.BackgroundTask("T3", "Report", 0, 12, 2, 3.0, priority=2),
        ]
        sched = task_scheduler.schedule_constrained_tasks(tasks, carbon[:24], max_concurrency=2)
        self.assertEqual(len(sched), 3)
        self.assertTrue((sched["carbon_saved_g"] >= 0).all())

        sp = multi_region.route_workload_spatially(100.0, 10.0, 14, home_region="germanywestcentral", alpha=0.3)
        self.assertIn("selected_region", sp)
        self.assertGreater(len(sp["ranking_df"]), 5)

    def test_end_to_end_simulation_real_and_static_power(self):
        cfg_real = simulation.SimulationConfig(
            days=30,
            traffic_source="wikipedia_real",
            carbon_source="uk_real",
            model_type="best",
            use_quantile_risk=True,
            use_dynamic_power=True,
        )
        res_real = simulation.run_simulation(cfg_real)
        self.assertGreater(res_real.forecast.r2, 0.85)
        self.assertGreater(res_real.proactive_obj.mean_p95_latency_ms, 0.0)
        self.assertGreater(res_real.power_proactive["avg_utilization"], 0.0)

        cfg_static = simulation.SimulationConfig(
            days=30,
            traffic_source="synthetic",
            carbon_source="synthetic",
            use_dynamic_power=False,
        )
        res_static = simulation.run_simulation(cfg_static)
        # Dinamik güç kapalıyken de ortalama CPU kullanımı hesaplanmış olmalı
        self.assertGreater(res_static.power_proactive["avg_utilization"], 0.0)


if __name__ == "__main__":
    unittest.main()
