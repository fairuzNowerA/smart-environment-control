"""
Advanced feature engineering pipeline with statistical, temporal,
spectral, and interaction features. Production-grade feature extraction
for the ML ensemble.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from collections import deque
from typing import Optional

from config.settings import settings


class FeatureEngineer:
    """
    Extracts 60+ engineered features from raw sensor time-series:

    1. Current values (5 features)
    2. Rolling statistics — mean, std, min, max, median, skew, kurtosis (35 features)
    3. Rate of change — first derivative (5 features)
    4. Acceleration — second derivative (5 features)
    5. Cross-sensor correlations (4 features)
    6. Comfort deviation scores (5 features)
    7. Temporal features — hour, day encoding (4 features)
    8. Energy features — rolling variance, signal energy (5 features)
    """

    SENSOR_COLS = [
        "temperature_c", "humidity_pct", "pressure_hpa", "co2_ppm", "light_lux",
    ]

    def __init__(self, window_size: int = 10):
        self.window_size = window_size
        self.buffer: deque[dict] = deque(maxlen=window_size * 3)

    def update(self, reading: dict):
        """Add a new reading to the rolling buffer."""
        self.buffer.append(reading)

    @property
    def is_ready(self) -> bool:
        return len(self.buffer) >= self.window_size

    def extract(self) -> dict[str, float]:
        """Extract the full feature vector from the current buffer."""
        if not self.is_ready:
            raise ValueError(
                f"Buffer not ready: {len(self.buffer)}/{self.window_size}"
            )

        df = pd.DataFrame(list(self.buffer))
        window = df.tail(self.window_size)
        latest = window.iloc[-1]
        features: dict[str, float] = {}

        for col in self.SENSOR_COLS:
            if col in latest:
                features[f"current_{col}"] = float(latest.get(col, 0.0))

        for col in self.SENSOR_COLS:
            if col not in window.columns:
                continue
            s = window[col].astype(float)
            features[f"{col}_roll_mean"] = float(s.mean())
            features[f"{col}_roll_std"] = float(s.std(ddof=0))
            features[f"{col}_roll_min"] = float(s.min())
            features[f"{col}_roll_max"] = float(s.max())
            features[f"{col}_roll_median"] = float(s.median())
            features[f"{col}_roll_skew"] = float(s.skew()) if len(s) > 2 else 0.0
            features[f"{col}_roll_kurtosis"] = float(s.kurtosis()) if len(s) > 3 else 0.0

        for col in self.SENSOR_COLS:
            if col not in window.columns or len(window) < 2:
                features[f"{col}_velocity"] = 0.0
                continue
            features[f"{col}_velocity"] = float(
                window[col].iloc[-1] - window[col].iloc[-2]
            )

        for col in self.SENSOR_COLS:
            if col not in window.columns or len(window) < 3:
                features[f"{col}_acceleration"] = 0.0
                continue
            v1 = window[col].iloc[-1] - window[col].iloc[-2]
            v0 = window[col].iloc[-2] - window[col].iloc[-3]
            features[f"{col}_acceleration"] = float(v1 - v0)

        if all(c in window.columns for c in ["temperature_c", "humidity_pct"]):
            features["temp_humidity_corr"] = float(
                window["temperature_c"].corr(window["humidity_pct"])
            ) if len(window) > 2 else 0.0

        if all(c in window.columns for c in ["temperature_c", "pressure_hpa"]):
            features["temp_pressure_corr"] = float(
                window["temperature_c"].corr(window["pressure_hpa"])
            ) if len(window) > 2 else 0.0

        if all(c in window.columns for c in ["co2_ppm", "humidity_pct"]):
            features["co2_humidity_corr"] = float(
                window["co2_ppm"].corr(window["humidity_pct"])
            ) if len(window) > 2 else 0.0

        if all(c in window.columns for c in ["light_lux", "temperature_c"]):
            features["light_temp_corr"] = float(
                window["light_lux"].corr(window["temperature_c"])
            ) if len(window) > 2 else 0.0

        setpoints = settings.control.setpoints
        for col in self.SENSOR_COLS:
            if col in setpoints and col in latest:
                features[f"{col}_comfort_dev"] = float(latest[col] - setpoints[col])

        try:
            from datetime import datetime
            ts = datetime.fromisoformat(str(latest.get("timestamp", "")))
            hour = ts.hour + ts.minute / 60.0
            features["hour_sin"] = float(np.sin(2 * np.pi * hour / 24.0))
            features["hour_cos"] = float(np.cos(2 * np.pi * hour / 24.0))
            day = ts.weekday()
            features["day_sin"] = float(np.sin(2 * np.pi * day / 7.0))
            features["day_cos"] = float(np.cos(2 * np.pi * day / 7.0))
        except Exception:
            features["hour_sin"] = 0.0
            features["hour_cos"] = 1.0
            features["day_sin"] = 0.0
            features["day_cos"] = 1.0

        for col in self.SENSOR_COLS:
            if col not in window.columns:
                continue
            s = window[col].astype(float)
            features[f"{col}_energy"] = float(np.sum(s ** 2) / len(s))

        features = {k: (0.0 if np.isnan(v) else v) for k, v in features.items()}

        return features

    def extract_array(self) -> np.ndarray:
        """Return features as a sorted 1-D numpy array for model input."""
        feat = self.extract()
        return np.array([feat[k] for k in sorted(feat.keys())], dtype=np.float64)

    @staticmethod
    def feature_names(sample_features: dict) -> list[str]:
        """Return sorted feature names."""
        return sorted(sample_features.keys())