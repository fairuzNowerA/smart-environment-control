"""
Real-time data ingestion engine with buffering, validation, and persistence.
Implements the Producer-Consumer pattern with thread-safe queues.
"""

from __future__ import annotations
import asyncio
from collections import deque
from datetime import datetime, timezone
from typing import Optional, Callable
import numpy as np

from src.sensors.base import BaseSensor, SensorReading
from src.utils.metrics import DATA_POINTS_INGESTED, SENSOR_READ_ERRORS


class DataIngestionEngine:
    """
    Manages continuous sensor data acquisition with:
    - Circular buffer for real-time windowed access
    - Async-compatible streaming
    - Callback hooks for downstream consumers
    - Automatic error recovery
    """

    def __init__(self, buffer_size: int = 1000, max_retries: int = 3):
        self.buffer_size = buffer_size
        self.max_retries = max_retries
        self._buffer: deque[dict] = deque(maxlen=buffer_size)
        self._callbacks: list[Callable] = []
        self._running = False
        self._total_ingested = 0
        self._total_errors = 0

    def register_callback(self, callback: Callable[[dict], None]):
        """Register a function to be called on each new data point."""
        self._callbacks.append(callback)

    def ingest(self, sensor: BaseSensor) -> Optional[dict]:
        """
        Read from a sensor, flatten into a dict, buffer it,
        and notify all callbacks.
        """
        for attempt in range(self.max_retries):
            try:
                reading = sensor.read()
                flat = self._flatten_reading(reading)
                self._buffer.append(flat)
                self._total_ingested += 1
                DATA_POINTS_INGESTED.inc()

                for cb in self._callbacks:
                    try:
                        cb(flat)
                    except Exception:
                        pass  # Don't let callback errors crash ingestion

                return flat

            except Exception as e:
                self._total_errors += 1
                SENSOR_READ_ERRORS.labels(
                    sensor_type=sensor.sensor_type,
                    error_type=type(e).__name__,
                ).inc()
                if attempt == self.max_retries - 1:
                    return None

        return None

    def get_window(self, size: int) -> list[dict]:
        """Get the last N data points from the buffer."""
        if size >= len(self._buffer):
            return list(self._buffer)
        return list(self._buffer)[-size:]

    def get_latest(self) -> Optional[dict]:
        """Get the most recent data point."""
        return self._buffer[-1] if self._buffer else None

    @property
    def buffer_length(self) -> int:
        return len(self._buffer)

    @property
    def stats(self) -> dict:
        return {
            "total_ingested": self._total_ingested,
            "total_errors": self._total_errors,
            "buffer_usage": f"{len(self._buffer)}/{self.buffer_size}",
            "error_rate": round(
                self._total_errors / max(self._total_ingested + self._total_errors, 1), 4
            ),
        }

    @staticmethod
    def _flatten_reading(reading: SensorReading) -> dict:
        """Convert a SensorReading into a flat dictionary."""
        flat = {
            "timestamp": reading.timestamp,
            "sensor_id": reading.sensor_id,
            "sensor_type": reading.sensor_type,
            "is_valid": reading.is_valid,
            "quality_score": reading.quality_score,
        }
        flat.update(reading.values)
        return flat