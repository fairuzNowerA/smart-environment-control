"""
High-fidelity sensor simulator with realistic environmental dynamics.
Models diurnal cycles, weather patterns, occupancy effects, and sensor noise.
Used for development, testing, and demo without hardware.
"""

import math
import time
import numpy as np
from datetime import datetime, timezone
from typing import Optional

from src.sensors.base import BaseSensor, SensorReading


class EnvironmentSimulator:
    """
    Physics-inspired environment model that generates realistic sensor data.

    Models:
    - Diurnal temperature cycle (day/night)
    - Humidity inverse correlation with temperature
    - Barometric pressure with weather fronts
    - CO2 buildup from simulated occupancy
    - Light intensity from sun position model
    - Gaussian sensor noise
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self._start_time = time.time()

        self._base_temp = 22.0
        self._base_humidity = 50.0
        self._base_pressure = 1013.25
        self._base_co2 = 450.0
        self._base_light = 300.0

        self._temp_momentum = 0.0
        self._humidity_momentum = 0.0
        self._pressure_momentum = 0.0
        self._co2_momentum = 0.0

        self._occupancy = 0
        self._occupancy_change_timer = 0

    def _elapsed_hours(self) -> float:
        return (time.time() - self._start_time) / 3600.0

    def _diurnal_factor(self, hour: float) -> float:
        """Sinusoidal day/night temperature variation (±5°C)."""
        return 5.0 * math.sin((hour - 6.0) * math.pi / 12.0)

    def _sun_intensity(self, hour: float) -> float:
        """Approximate solar illumination curve (0 at night, peak at noon)."""
        solar = math.sin((hour - 6.0) * math.pi / 12.0)
        return max(0.0, solar) * 80000

    def step(self) -> dict[str, float]:
        """Advance the simulation by one time step and return sensor values."""
        elapsed = self._elapsed_hours()
        hour_of_day = (datetime.now().hour + elapsed) % 24

        self._occupancy_change_timer += 1
        if self._occupancy_change_timer >= 20:
            self._occupancy_change_timer = 0
            if 8 <= hour_of_day <= 18:
                self._occupancy = int(self.rng.integers(2, 8))
            else:
                self._occupancy = int(self.rng.integers(0, 2))

        diurnal = self._diurnal_factor(hour_of_day)
        occupancy_heat = self._occupancy * 0.3
        self._temp_momentum = 0.95 * self._temp_momentum + self.rng.normal(0, 0.1)
        self._base_temp = 20.0 + diurnal + occupancy_heat + self._temp_momentum
        temperature = float(np.clip(
            self._base_temp + self.rng.normal(0, 0.15), -10.0, 50.0
        ))

        temp_humidity_coupling = -1.5 * (temperature - 22.0)
        self._humidity_momentum = 0.95 * self._humidity_momentum + self.rng.normal(0, 0.2)
        self._base_humidity = 50.0 + temp_humidity_coupling + self._humidity_momentum
        humidity = float(np.clip(
            self._base_humidity + self.rng.normal(0, 0.5), 10.0, 95.0
        ))

        self._pressure_momentum = 0.998 * self._pressure_momentum + self.rng.normal(0, 0.02)
        self._base_pressure = 1013.25 + self._pressure_momentum * 10
        pressure = float(np.clip(
            self._base_pressure + self.rng.normal(0, 0.1), 960.0, 1060.0
        ))

        co2_from_people = self._occupancy * 25.0
        ventilation_decay = -0.05 * (self._base_co2 - 400.0)
        self._co2_momentum = 0.9 * self._co2_momentum + self.rng.normal(0, 2.0)
        self._base_co2 += (co2_from_people * 0.01 + ventilation_decay * 0.01
                           + self._co2_momentum * 0.1)
        self._base_co2 = max(380.0, self._base_co2)
        co2 = float(np.clip(
            self._base_co2 + self.rng.normal(0, 5.0), 300.0, 5000.0
        ))

        sun = self._sun_intensity(hour_of_day)
        indoor_factor = 0.01
        artificial_light = 400.0 if 7 <= hour_of_day <= 22 else 20.0
        light = float(np.clip(
            sun * indoor_factor + artificial_light + self.rng.normal(0, 10),
            0.0, 100000.0,
        ))

        return {
            "temperature_c": round(temperature, 2),
            "humidity_pct": round(humidity, 2),
            "pressure_hpa": round(pressure, 2),
            "co2_ppm": round(co2, 1),
            "light_lux": round(light, 1),
            "occupancy": self._occupancy,
        }


class SimulatedSensorArray(BaseSensor):
    """
    Virtual sensor array that wraps the EnvironmentSimulator.
    Provides the same interface as real hardware sensors.
    """

    def __init__(self, sensor_id: str = "sim_array", seed: Optional[int] = None):
        super().__init__(sensor_id=sensor_id, sensor_type="SIMULATED", enable_filter=True)
        self.simulator = EnvironmentSimulator(seed=seed)

        self._setup_filters(
            ["temperature_c", "humidity_pct", "pressure_hpa", "co2_ppm", "light_lux"],
            process_var=0.01,
            measurement_var=0.5,
        )

    def _raw_read(self) -> dict[str, float]:
        data = self.simulator.step()
        data.pop("occupancy", None)
        return data

    def _get_valid_ranges(self) -> dict[str, tuple[float, float]]:
        return {
            "temperature_c": (-40.0, 85.0),
            "humidity_pct": (0.0, 100.0),
            "pressure_hpa": (300.0, 1100.0),
            "co2_ppm": (100.0, 10000.0),
            "light_lux": (0.0, 120000.0),
        }

    def _get_units(self) -> dict[str, str]:
        return {
            "temperature_c": "°C",
            "humidity_pct": "%RH",
            "pressure_hpa": "hPa",
            "co2_ppm": "ppm",
            "light_lux": "lux",
        }