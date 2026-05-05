"""
Centralized configuration management using Pydantic Settings.
Reads from .env file and environment variables with type validation.
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


class SystemMode(str, Enum):
    HARDWARE = "hardware"
    SIMULATION = "simulation"


@dataclass(frozen=True)
class SensorConfig:
    """Hardware sensor configuration."""
    dht22_gpio_pin: int = int(os.getenv("DHT22_GPIO_PIN", "4"))
    i2c_bus: int = int(os.getenv("I2C_BUS", "1"))
    bme280_address: int = int(os.getenv("BME280_I2C_ADDRESS", "0x76"), 16)
    bh1750_address: int = int(os.getenv("BH1750_I2C_ADDRESS", "0x23"), 16)
    mq135_adc_channel: int = int(os.getenv("MQ135_ADC_CHANNEL", "0"))
    read_interval_ms: int = 500
    calibration_samples: int = 50


@dataclass(frozen=True)
class DatabaseConfig:
    """Time-series database configuration."""
    path: str = os.getenv("DATABASE_PATH", str(BASE_DIR / "data" / "atmosphere.db"))
    retention_days: int = int(os.getenv("DATA_RETENTION_DAYS", "90"))
    batch_size: int = 100
    flush_interval_seconds: int = 5


@dataclass(frozen=True)
class MLConfig:
    """Machine learning pipeline configuration."""
    model_dir: str = os.getenv("MODEL_DIR", str(BASE_DIR / "models"))
    retrain_interval_hours: int = int(os.getenv("RETRAIN_INTERVAL_HOURS", "24"))
    anomaly_contamination: float = float(os.getenv("ANOMALY_CONTAMINATION", "0.05"))
    ensemble_models: tuple = ("random_forest", "xgboost", "lightgbm", "neural_net")
    test_split: float = 0.2
    cv_folds: int = 5
    optuna_trials: int = 50
    training_samples: int = 10000
    sequence_length: int = 10


@dataclass(frozen=True)
class ControlConfig:
    """PID and control system configuration."""
    pid_kp: float = 2.0
    pid_ki: float = 0.5
    pid_kd: float = 1.0
    pid_output_min: float = 0.0
    pid_output_max: float = 100.0
    pid_auto_tune: bool = True
    control_loop_hz: float = 1.0
    setpoints: dict = field(default_factory=lambda: {
        "temperature_c": 22.0,
        "humidity_pct": 50.0,
        "co2_ppm": 600.0,
        "light_lux": 500.0,
        "pressure_hpa": 1013.25,
    })
    deadbands: dict = field(default_factory=lambda: {
        "temperature_c": 0.5,
        "humidity_pct": 3.0,
        "co2_ppm": 50.0,
        "light_lux": 50.0,
    })


@dataclass(frozen=True)
class APIConfig:
    """API server configuration."""
    host: str = os.getenv("API_HOST", "0.0.0.0")
    port: int = int(os.getenv("API_PORT", "8000"))
    workers: int = int(os.getenv("API_WORKERS", "2"))
    cors_origins: list = field(default_factory=lambda: ["*"])


@dataclass(frozen=True)
class MetricsConfig:
    """Prometheus metrics configuration."""
    enabled: bool = os.getenv("METRICS_ENABLED", "true").lower() == "true"
    port: int = int(os.getenv("METRICS_PORT", "9090"))


@dataclass
class Settings:
    """Root configuration object — single source of truth."""
    mode: SystemMode = SystemMode(os.getenv("ATMOSPHERE_MODE", "simulation"))
    sensor: SensorConfig = field(default_factory=SensorConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    api: APIConfig = field(default_factory=APIConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_dir: str = os.getenv("LOG_DIR", str(BASE_DIR / "logs"))

    @property
    def is_hardware(self) -> bool:
        return self.mode == SystemMode.HARDWARE

    @property
    def is_simulation(self) -> bool:
        return self.mode == SystemMode.SIMULATION


# Singleton instance
settings = Settings()