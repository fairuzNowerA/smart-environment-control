"""
Abstract base class for all sensors.
Implements the Template Method and Strategy patterns for clean extensibility.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
import numpy as np


@dataclass
class SensorReading:
    """Immutable sensor reading with metadata."""
    sensor_id: str
    sensor_type: str
    timestamp: str
    values: dict[str, float]
    unit_map: dict[str, str]
    is_valid: bool = True
    quality_score: float = 1.0  

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


class KalmanFilter1D:
    """
    1-D Kalman filter for sensor noise reduction.
    The same algorithm NASA uses for spacecraft state estimation.

    State model: x_k = x_{k-1} + w_k  (random walk)
    Measurement: z_k = x_k + v_k

    Parameters:
        process_variance (Q): How much the true value can change between readings
        measurement_variance (R): How noisy the sensor is
    """

    def __init__(self, process_variance: float = 0.01, measurement_variance: float = 0.1):
        self.Q = process_variance
        self.R = measurement_variance
        self.x_hat: Optional[float] = None  # State estimate
        self.P: float = 1.0                  # Estimate covariance

    def update(self, measurement: float) -> float:
        """Process a new measurement and return the filtered estimate."""
        if self.x_hat is None:
            self.x_hat = measurement
            self.P = self.R
            return self.x_hat

        # Predict step
        x_hat_minus = self.x_hat
        P_minus = self.P + self.Q

        # Update step (Kalman gain)
        K = P_minus / (P_minus + self.R)
        self.x_hat = x_hat_minus + K * (measurement - x_hat_minus)
        self.P = (1 - K) * P_minus

        return self.x_hat

    def reset(self):
        self.x_hat = None
        self.P = 1.0


class BaseSensor(ABC):
    """
    Abstract sensor with built-in Kalman filtering, validation, and health monitoring.
    All concrete sensor implementations must inherit from this.
    """

    def __init__(self, sensor_id: str, sensor_type: str, enable_filter: bool = True):
        self.sensor_id = sensor_id
        self.sensor_type = sensor_type
        self.enable_filter = enable_filter
        self._filters: dict[str, KalmanFilter1D] = {}
        self._read_count: int = 0
        self._error_count: int = 0
        self._last_reading: Optional[SensorReading] = None
        self._calibration_offset: dict[str, float] = {}

    @abstractmethod
    def _raw_read(self) -> dict[str, float]:
        """Read raw values from the sensor hardware. Must be implemented by subclasses."""
        ...

    @abstractmethod
    def _get_valid_ranges(self) -> dict[str, tuple[float, float]]:
        """Return valid (min, max) ranges for each measurement. For validation."""
        ...

    @abstractmethod
    def _get_units(self) -> dict[str, str]:
        """Return unit labels for each measurement."""
        ...

    def calibrate(self, offsets: dict[str, float]):
        """Apply calibration offsets to correct systematic sensor errors."""
        self._calibration_offset = offsets

    def _setup_filters(self, keys: list[str],
                       process_var: float = 0.01, measurement_var: float = 0.1):
        """Initialize Kalman filters for each measurement channel."""
        for key in keys:
            self._filters[key] = KalmanFilter1D(process_var, measurement_var)

    def _validate(self, values: dict[str, float]) -> tuple[bool, float]:
        """Validate readings against expected ranges. Returns (is_valid, quality_score)."""
        ranges = self._get_valid_ranges()
        total = len(values)
        valid_count = 0

        for key, val in values.items():
            if key in ranges:
                lo, hi = ranges[key]
                if lo <= val <= hi:
                    valid_count += 1
            else:
                valid_count += 1 

        quality = valid_count / total if total > 0 else 0.0
        return quality >= 0.5, quality

    def read(self) -> SensorReading:
        """
        Full sensor read pipeline:
        1. Raw read from hardware
        2. Apply calibration offsets
        3. Kalman filter smoothing
        4. Validation and quality scoring
        """
        self._read_count += 1
        try:
            raw = self._raw_read()
        except Exception as e:
            self._error_count += 1
            raise SensorReadError(self.sensor_id, self.sensor_type, str(e)) from e

        # Apply calibration
        calibrated = {}
        for key, val in raw.items():
            offset = self._calibration_offset.get(key, 0.0)
            calibrated[key] = val + offset

        # Kalman filtering
        filtered = {}
        for key, val in calibrated.items():
            if self.enable_filter and key in self._filters:
                filtered[key] = round(self._filters[key].update(val), 4)
            else:
                filtered[key] = round(val, 4)

        # Validate
        is_valid, quality = self._validate(filtered)

        reading = SensorReading(
            sensor_id=self.sensor_id,
            sensor_type=self.sensor_type,
            timestamp=datetime.now(timezone.utc).isoformat(),
            values=filtered,
            unit_map=self._get_units(),
            is_valid=is_valid,
            quality_score=quality,
        )
        self._last_reading = reading
        return reading

    @property
    def health(self) -> dict:
        """Return sensor health statistics."""
        error_rate = self._error_count / max(self._read_count, 1)
        return {
            "sensor_id": self.sensor_id,
            "type": self.sensor_type,
            "total_reads": self._read_count,
            "errors": self._error_count,
            "error_rate": round(error_rate, 4),
            "status": "HEALTHY" if error_rate < 0.05 else "DEGRADED" if error_rate < 0.2 else "FAILING",
        }


class SensorReadError(Exception):
    """Raised when a sensor read fails."""
    def __init__(self, sensor_id: str, sensor_type: str, detail: str):
        self.sensor_id = sensor_id
        self.sensor_type = sensor_type
        super().__init__(f"[{sensor_type}:{sensor_id}] Read failed: {detail}")