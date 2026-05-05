"""Tests for feature engineering pipeline."""

import pytest
import numpy as np
from src.features.engineering import FeatureEngineer
from src.sensors.simulator import EnvironmentSimulator


@pytest.fixture
def ready_feature_engineer():
    """Return a FeatureEngineer with enough data to extract features."""
    fe = FeatureEngineer(window_size=10)
    sim = EnvironmentSimulator(seed=42)
    for i in range(12):
        data = sim.step()
        data["timestamp"] = f"2026-01-01T12:{i:02d}:00+00:00"
        fe.update(data)
    return fe


class TestFeatureEngineer:
    def test_not_ready_until_window_filled(self):
        fe = FeatureEngineer(window_size=5)
        sim = EnvironmentSimulator(seed=42)
        for i in range(4):
            data = sim.step()
            data["timestamp"] = "2026-01-01T12:00:00+00:00"
            fe.update(data)
            assert not fe.is_ready

        data = sim.step()
        data["timestamp"] = "2026-01-01T12:00:00+00:00"
        fe.update(data)
        assert fe.is_ready

    def test_extract_returns_dict(self, ready_feature_engineer):
        features = ready_feature_engineer.extract()
        assert isinstance(features, dict)
        assert len(features) > 50  # Should have 60+ features

    def test_has_current_values(self, ready_feature_engineer):
        features = ready_feature_engineer.extract()
        assert "current_temperature_c" in features
        assert "current_humidity_pct" in features
        assert "current_pressure_hpa" in features
        assert "current_co2_ppm" in features
        assert "current_light_lux" in features

    def test_has_rolling_stats(self, ready_feature_engineer):
        features = ready_feature_engineer.extract()
        assert "temperature_c_roll_mean" in features
        assert "temperature_c_roll_std" in features
        assert "humidity_pct_roll_skew" in features

    def test_has_derivatives(self, ready_feature_engineer):
        features = ready_feature_engineer.extract()
        assert "temperature_c_velocity" in features
        assert "co2_ppm_acceleration" in features

    def test_has_correlations(self, ready_feature_engineer):
        features = ready_feature_engineer.extract()
        assert "temp_humidity_corr" in features
        assert "temp_pressure_corr" in features

    def test_has_comfort_deviation(self, ready_feature_engineer):
        features = ready_feature_engineer.extract()
        assert "temperature_c_comfort_dev" in features
        assert "humidity_pct_comfort_dev" in features

    def test_has_temporal_features(self, ready_feature_engineer):
        features = ready_feature_engineer.extract()
        assert "hour_sin" in features
        assert "hour_cos" in features
        assert "day_sin" in features

    def test_has_energy_features(self, ready_feature_engineer):
        features = ready_feature_engineer.extract()
        assert "temperature_c_energy" in features

    def test_no_nan_values(self, ready_feature_engineer):
        features = ready_feature_engineer.extract()
        for key, val in features.items():
            assert not np.isnan(val), f"NaN found in feature: {key}"

    def test_extract_array_shape(self, ready_feature_engineer):
        arr = ready_feature_engineer.extract_array()
        features = ready_feature_engineer.extract()
        assert arr.shape == (len(features),)
        assert arr.dtype == np.float64