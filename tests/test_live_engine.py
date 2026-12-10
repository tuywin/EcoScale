"""APScheduler Canlı Motor (LiveEngine) testleri."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ecoscale import live_engine, live_state


class TestLiveEngine(unittest.TestCase):
    def test_live_engine_tick_with_real_sources_and_pipeline_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_state = Path(tmpdir) / "live_state.json"
            with mock.patch.object(live_state, "STATE_FILE", tmp_state):
                engine = live_engine.LiveEngine(
                    capacity=60.0,
                    power_kw=0.35,
                    cost_hour=0.102,
                    alpha=0.5,
                    train_days=20,
                    pool_days=30,
                    traffic_source="wikipedia_real",
                    carbon_source="uk_real",
                    model_type="ridge",
                    pue=1.25,
                    use_dynamic_power=True,
                )
                engine.tick()
                engine.tick()

                state = live_state.read_state()
                self.assertIsNotNone(state)
                self.assertEqual(state["config"]["traffic_source"], "wikipedia_real")
                self.assertEqual(state["config"]["carbon_source"], "uk_real")
                self.assertEqual(state["config"]["selected_model_name"], "Ridge Regresyon")
                self.assertEqual(state["config"]["pue"], 1.25)
                self.assertEqual(len(state["history"]), 2)
                self.assertGreater(state["cumulative"]["total_cost"], 0.0)
                self.assertGreater(state["cumulative"]["total_carbon_kg"], 0.0)

    def test_live_engine_static_power_mode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_state = Path(tmpdir) / "live_state.json"
            with mock.patch.object(live_state, "STATE_FILE", tmp_state):
                engine = live_engine.LiveEngine(
                    capacity=60.0,
                    power_kw=0.35,
                    cost_hour=0.12,
                    alpha=0.5,
                    train_days=20,
                    pool_days=30,
                    traffic_source="synthetic",
                    carbon_source="turkey_epias",
                    model_type="random_forest",
                    pue=1.30,
                    use_dynamic_power=False,
                )
                engine.tick()
                state = live_state.read_state()
                self.assertIsNotNone(state)
                self.assertFalse(state["config"]["use_dynamic_power"])
                self.assertGreater(state["current"]["cpu_utilization_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
