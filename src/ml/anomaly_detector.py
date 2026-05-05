"""
Isolation Forest anomaly detection for sensor fault detection,
gas leak alerts, and environmental hazard identification.
"""

from __future__ import annotations
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime, timezone
from sklearn.ensemble import IsolationForest
from typing import Optional

from config.settings import settings
from src.utils.metrics import ANOMALIES_DETECTED


class AnomalyDetector:
    """
    Detects anomalous sensor readings using Isolation Forest.

    Use cases:
    - Sensor malfunction detection (stuck values, drift)
    - Gas leak detection (sudden CO2 spikes)
    - Environmental hazards (extreme temperature/humidity)
    - Data quality monitoring
    """

    ANOMALY_TYPES = {
        "sensor_fault": "Sensor reading outside normal operating pattern",
        "gas_leak": "Abnormal CO2 concentration spike detected",
        "extreme_temp": "Temperature outside safe operating range",
        "extreme_humidity": "Humidity at dangerous levels",
        "pressure_anomaly": "Rapid barometric pressure change",
    }

    def __init__(self):
        self.model: Optional[IsolationForest] = None
        self.scaler = None
        self._fitted = False
        self._alert_history: list[dict] = []
        self._consecutive_anomalies: int = 0

    def fit(self, X: np.ndarray, scaler=None):
        """Train the Isolation Forest on normal operating data."""
        self.scaler = scaler
        X_scaled = scaler.transform(X) if scaler else X

        self.model = IsolationForest(
            n_estimators=200,
            contamination=settings.ml.anomaly_contamination,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(X_scaled)
        self._fitted = True

    def detect(self, feature_array: np.ndarray, raw_values: Optional[dict] = None) -> dict:
        """
        Check a feature vector for anomalies.

        Returns:
            dict with keys: is_anomaly, anomaly_score, anomaly_type, severity, description
        """
        if not self._fitted:
            return {"is_anomaly": False, "anomaly_score": 0.0}

        X = feature_array.reshape(1, -1)
        X_scaled = self.scaler.transform(X) if self.scaler else X

        prediction = self.model.predict(X_scaled)[0]
        score = float(self.model.score_samples(X_scaled)[0])

        is_anomaly = prediction == -1

        anomaly_type = "unknown"
        severity = "LOW"
        description = ""

        if is_anomaly and raw_values:
            anomaly_type, severity, description = self._classify_anomaly(raw_values, score)

        if is_anomaly:
            self._consecutive_anomalies += 1
            ANOMALIES_DETECTED.labels(anomaly_type=anomaly_type).inc()

            if self._consecutive_anomalies >= 5:
                severity = "CRITICAL"
            elif self._consecutive_anomalies >= 3:
                severity = "HIGH"
        else:
            self._consecutive_anomalies = 0

        result = {
            "is_anomaly": is_anomaly,
            "anomaly_score": round(score, 4),
            "anomaly_type": anomaly_type if is_anomaly else None,
            "severity": severity if is_anomaly else None,
            "description": description if is_anomaly else None,
            "consecutive_count": self._consecutive_anomalies,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if is_anomaly:
            self._alert_history.append(result)

        return result

    def _classify_anomaly(self, values: dict, score: float) -> tuple[str, str, str]:
        """Classify the anomaly type based on sensor values."""
        temp = values.get("temperature_c") or values.get("current_temperature_c", 22.0)
        hum = values.get("humidity_pct") or values.get("current_humidity_pct", 50.0)
        co2 = values.get("co2_ppm") or values.get("current_co2_ppm", 400.0)

        if co2 > 2000:
            return "gas_leak", "CRITICAL", f"CO2 at {co2:.0f} ppm — possible gas leak or ventilation failure"
        if temp > 40 or temp < 0:
            return "extreme_temp", "HIGH", f"Temperature at {temp:.1f}°C — outside safe range"
        if hum > 85 or hum < 15:
            return "extreme_humidity", "HIGH", f"Humidity at {hum:.1f}% — equipment damage risk"
        if score < -0.5:
            return "sensor_fault", "MEDIUM", f"Anomaly score {score:.3f} — possible sensor malfunction"

        return "pressure_anomaly", "LOW", f"Unusual environmental pattern detected (score: {score:.3f})"

    @property
    def alert_count(self) -> int:
        return len(self._alert_history)

    def save(self, path: Optional[str] = None):
        model_path = Path(path or settings.ml.model_dir) / "anomaly_detector.joblib"
        joblib.dump(self.model, model_path)

    def load(self, path: Optional[str] = None):
        model_path = Path(path or settings.ml.model_dir) / "anomaly_detector.joblib"
        if model_path.exists():
            self.model = joblib.load(model_path)
            self._fitted = True