"""Tests for sensor system — simulator, Kalman filter, and base class."""

import unittest
import numpy as np
from src.sensors.base import KalmanFilter1D, SensorReading
from src.sensors.simulator import EnvironmentSimulator, SimulatedSensorArray


class TestKalmanFilter(unittest.TestCase):
    """Test the 1-D Kalman filter for sensor noise reduction."""

    def test_initialization(self):
        kf = KalmanFilter1D(process_variance=0.01, measurement_variance=0.1)
        self.assertIsNone(kf.x_hat)
        self.assertEqual(kf.P, 1.0)

    def test_first_measurement_sets_state(self):
        kf = KalmanFilter1D()
        result = kf.update(25.0)
        self.assertEqual(result, 25.0)
        self.assertEqual(kf.x_hat, 25.0)

    def test_smoothing_noisy_signal(self):
        """Kalman filter should reduce variance of a noisy signal."""
        kf = KalmanFilter1D(process_variance=0.01, measurement_variance=1.0)
        np.random.seed(42)
        true_value = 22.0
        noisy = true_value + np.random.normal(0, 1.0, 100)

        filtered = [kf.update(m) for m in noisy]
        raw_error = np.mean(np.abs(noisy - true_value))
        filtered_error = np.mean(np.abs(np.array(filtered) - true_value))

        self.assertLess(filtered_error, raw_error,
                        "Filtered signal should be closer to true value than raw")

    def test_reset(self):
        kf = KalmanFilter1D()
        kf.update(10.0)
        kf.reset()
        self.assertIsNone(kf.x_hat)


class TestEnvironmentSimulator(unittest.TestCase):
    """Test the physics-inspired environment simulator."""

    def test_step_returns_all_fields(self):
        sim = EnvironmentSimulator(seed=42)
        data = sim.step()
        required = ["temperature_c", "humidity_pct", "pressure_hpa", "co2_ppm", "light_lux", "occupancy"]
        for key in required:
            self.assertIn(key, data)

    def test_values_in_realistic_ranges(self):
        sim = EnvironmentSimulator(seed=42)
        for _ in range(200):
            d = sim.step()
            self.assertGreaterEqual(d["temperature_c"], -15.0)
            self.assertLessEqual(d["temperature_c"], 55.0)
            self.assertGreaterEqual(d["humidity_pct"], 5.0)
            self.assertLessEqual(d["humidity_pct"], 100.0)
            self.assertGreaterEqual(d["pressure_hpa"], 950.0)
            self.assertLessEqual(d["pressure_hpa"], 1070.0)
            self.assertGreaterEqual(d["co2_ppm"], 200.0)
            self.assertGreaterEqual(d["light_lux"], 0.0)

    def test_deterministic_with_seed(self):
        sim1 = EnvironmentSimulator(seed=99)
        sim2 = EnvironmentSimulator(seed=99)
        for _ in range(50):
            d1 = sim1.step()
            d2 = sim2.step()
            self.assertEqual(d1["temperature_c"], d2["temperature_c"])


class TestSimulatedSensorArray(unittest.TestCase):
    """Test the virtual sensor array wrapper."""

    def test_read_returns_sensor_reading(self):
        sa = SimulatedSensorArray(seed=42)
        reading = sa.read()
        self.assertIsInstance(reading, SensorReading)
        self.assertTrue(reading.is_valid)
        self.assertIn("temperature_c", reading.values)
        self.assertIn("co2_ppm", reading.values)

    def test_health_tracking(self):
        sa = SimulatedSensorArray(seed=42)
        for _ in range(10):
            sa.read()
        health = sa.health
        self.assertEqual(health["total_reads"], 10)
        self.assertEqual(health["errors"], 0)
        self.assertEqual(health["status"], "HEALTHY")


if __name__ == "__main__":
    unittest.main()