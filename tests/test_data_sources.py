"""Veri kaynakları, önbellek bütünlüğü ve EPİAŞ / ENTSO-E ayrıştırıcı birim testleri."""

import unittest

import numpy as np

from ecoscale import (
    aws_pricing,
    azure_traces,
    cloud_pricing,
    country_carbon,
    data,
    entsoe_data,
    epias_data,
    real_data,
    real_traffic,
)


class TestDataSources(unittest.TestCase):
    def test_synthetic_dataset_and_carbon(self):
        df = data.generate_dataset(days=15)
        self.assertGreater(len(df), 300)
        for col in [
            "timestamp",
            "hour",
            "day_of_week",
            "is_weekend",
            "traffic_rps",
            "carbon_intensity",
            "traffic_lag_1h",
            "traffic_lag_24h",
            "traffic_rolling_6h",
        ]:
            self.assertIn(col, df.columns)
        self.assertTrue((df["traffic_rps"] > 0).all())
        self.assertTrue((df["carbon_intensity"] > 0).all())

        carbon = data.generate_carbon_series(48)
        self.assertEqual(len(carbon), 48)

    def test_real_cached_sources_load(self):
        uk_series = real_data.get_carbon_series(72)
        self.assertEqual(len(uk_series), 72)
        self.assertTrue(all(v >= 0 for v in uk_series))

        wiki_df = real_traffic.build_traffic_dataset(n_days=30)
        self.assertGreater(len(wiki_df), 600)
        self.assertAlmostEqual(float(wiki_df["traffic_rps"].mean()), 560.0, delta=20.0)

        azure_prices = cloud_pricing.fetch_all()
        self.assertGreaterEqual(len(azure_prices), 10)
        self.assertTrue((azure_prices["price_usd_hour"] > 0).all())

        ember_df = country_carbon.load_or_fetch()
        self.assertGreaterEqual(len(ember_df), 28)
        self.assertIn("Türkiye", set(ember_df["country"]))

    def test_aws_and_azure_traces_origin_metadata(self):
        aws_df = aws_pricing.fetch_or_load_aws_prices()
        self.assertGreaterEqual(len(aws_df), 8)
        self.assertTrue((aws_df["data_origin"] == "reference_catalog").all())

        az_df = azure_traces.build_azure_trace_dataset(days=20)
        self.assertEqual(len(az_df), 20 * 24)
        self.assertEqual(azure_traces.DATA_ORIGIN, "calibrated_synthetic")

    def test_epias_json_parser_computes_weighted_carbon(self):
        mock_items = [
            {
                "date": "2026-05-01T12:00:00+03:00",
                "naturalGas": 1000.0,   # 410
                "wind": 1000.0,         # 12
                "sun": 0.0,
                "lignite": 0.0,
                "importCoal": 0.0,
                "blackCoal": 0.0,
                "fueloil": 0.0,
                "dammedHydro": 0.0,
                "river": 0.0,
                "geothermal": 0.0,
                "biomass": 0.0,
            }
        ]
        parsed = epias_data.parse_epias_generation_items(mock_items)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed["data_origin"].iloc[0], "epias_api")
        self.assertTrue(epias_data.is_live_api_data(parsed))
        # (1000 * 410 + 1000 * 12) / 2000 = 211.0
        self.assertAlmostEqual(float(parsed["carbon_intensity"].iloc[0]), 211.0, places=1)

        # Varsayılan önbellekteki kalibre profil doğru tespit edilmeli
        calibrated = epias_data.build_calibrated_turkey_profile(periods=24)
        self.assertFalse(epias_data.is_live_api_data(calibrated))
        self.assertEqual(len(epias_data.get_turkey_carbon_series(48)), 48)

    def test_entsoe_a75_xml_parser_computes_weighted_carbon(self):
        sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">
          <TimeSeries>
            <MktPSRType><psrType>B04</psrType></MktPSRType>
            <Period>
              <timeInterval><start>2026-05-01T00:00Z</start><end>2026-05-01T02:00Z</end></timeInterval>
              <resolution>PT60M</resolution>
              <Point><position>1</position><quantity>500</quantity></Point>
              <Point><position>2</position><quantity>1000</quantity></Point>
            </Period>
          </TimeSeries>
          <TimeSeries>
            <MktPSRType><psrType>B19</psrType></MktPSRType>
            <Period>
              <timeInterval><start>2026-05-01T00:00Z</start><end>2026-05-01T02:00Z</end></timeInterval>
              <resolution>PT60M</resolution>
              <Point><position>1</position><quantity>500</quantity></Point>
              <Point><position>2</position><quantity>0</quantity></Point>
            </Period>
          </TimeSeries>
        </GL_MarketDocument>
        """
        series = entsoe_data.parse_entsoe_a75_xml(sample_xml)
        self.assertEqual(len(series), 2)
        # Hour 0: (500*410 + 500*11) / 1000 = 210.5
        self.assertAlmostEqual(float(series.iloc[0]), 210.5, places=1)
        # Hour 1: (1000*410) / 1000 = 410.0
        self.assertAlmostEqual(float(series.iloc[1]), 410.0, places=1)

        benchmark = entsoe_data.build_entsoe_benchmark_dataset(periods=24)
        self.assertFalse(entsoe_data.is_live_api_data(benchmark))
        self.assertEqual(len(entsoe_data.get_entsoe_carbon_series("DE", 36)), 36)


if __name__ == "__main__":
    unittest.main()
