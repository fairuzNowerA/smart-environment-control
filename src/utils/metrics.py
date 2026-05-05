"""
Prometheus metrics exporter for real-time system observability.
Tracks sensor readings, model performance, control actions, and system health.
"""

from prometheus_client import (
    Gauge,
    Counter,
    Histogram,
    Summary,
    Info,
    start_http_server,
)
from config.settings import settings


# ─── Sensor Metrics ───
SENSOR_TEMPERATURE = Gauge(
    "atmosphere_temperature_celsius",
    "Current temperature reading",
    ["sensor_id", "location"],
)
SENSOR_HUMIDITY = Gauge(
    "atmosphere_humidity_percent",
    "Current relative humidity",
    ["sensor_id"],
)
SENSOR_PRESSURE = Gauge(
    "atmosphere_pressure_hpa",
    "Atmospheric pressure in hectopascals",
    ["sensor_id"],
)
SENSOR_CO2 = Gauge(
    "atmosphere_co2_ppm",
    "CO2 concentration in parts per million",
    ["sensor_id"],
)
SENSOR_LIGHT = Gauge(
    "atmosphere_light_lux",
    "Ambient light intensity in lux",
    ["sensor_id"],
)
SENSOR_READ_ERRORS = Counter(
    "atmosphere_sensor_read_errors_total",
    "Total sensor read failures",
    ["sensor_type", "error_type"],
)

# ─── ML Metrics ───
PREDICTION_LATENCY = Histogram(
    "atmosphere_prediction_latency_seconds",
    "Time to generate ML prediction",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
)
PREDICTION_CONFIDENCE = Summary(
    "atmosphere_prediction_confidence",
    "Confidence score of predictions",
)
MODEL_ACCURACY = Gauge(
    "atmosphere_model_accuracy",
    "Current model accuracy on validation set",
    ["model_name"],
)
ANOMALIES_DETECTED = Counter(
    "atmosphere_anomalies_detected_total",
    "Total anomalies detected by isolation forest",
    ["anomaly_type"],
)

# ─── Control Metrics ───
CONTROL_ACTIONS = Counter(
    "atmosphere_control_actions_total",
    "Total control actions executed",
    ["action_type", "subsystem"],
)
PID_OUTPUT = Gauge(
    "atmosphere_pid_output",
    "Current PID controller output",
    ["channel"],
)
ENERGY_CONSUMPTION = Counter(
    "atmosphere_energy_wh_total",
    "Estimated energy consumption in watt-hours",
    ["subsystem"],
)

# ─── System Metrics ───
SYSTEM_INFO = Info("atmosphere_system", "System build information")
UPTIME_SECONDS = Gauge("atmosphere_uptime_seconds", "System uptime")
DATA_POINTS_INGESTED = Counter(
    "atmosphere_data_points_ingested_total",
    "Total sensor data points ingested",
)


def start_metrics_server():
    """Start the Prometheus metrics HTTP server."""
    if settings.metrics.enabled:
        start_http_server(settings.metrics.port)
        SYSTEM_INFO.info({
            "version": "2.0.0",
            "mode": settings.mode.value,
            "python": "3.10+",
        })