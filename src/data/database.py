"""
Async SQLite time-series database for persistent sensor data storage.
Implements automatic schema creation, batch inserts, and retention policies.
"""

from __future__ import annotations
import asyncio
import sqlite3
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

from config.settings import settings


class TimeSeriesDB:
    """
    Lightweight time-series database backed by SQLite.
    Designed for edge deployment on Raspberry Pi.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS sensor_readings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        sensor_id TEXT NOT NULL,
        sensor_type TEXT NOT NULL,
        temperature_c REAL,
        humidity_pct REAL,
        pressure_hpa REAL,
        co2_ppm REAL,
        light_lux REAL,
        is_valid INTEGER DEFAULT 1,
        quality_score REAL DEFAULT 1.0,
        created_at TEXT DEFAULT (datetime('now'))
    );

    CREATE INDEX IF NOT EXISTS idx_timestamp ON sensor_readings(timestamp);
    CREATE INDEX IF NOT EXISTS idx_sensor_id ON sensor_readings(sensor_id);

    CREATE TABLE IF NOT EXISTS control_actions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        predicted_state TEXT NOT NULL,
        confidence REAL,
        hvac_mode TEXT,
        hvac_power_pct REAL,
        humidifier TEXT,
        ventilation TEXT,
        co2_management TEXT,
        lighting TEXT,
        created_at TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS model_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        model_name TEXT NOT NULL,
        accuracy REAL,
        f1_score REAL,
        training_samples INTEGER,
        training_duration_s REAL,
        created_at TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS anomaly_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        anomaly_type TEXT NOT NULL,
        severity TEXT NOT NULL,
        sensor_values TEXT,
        description TEXT,
        created_at TEXT DEFAULT (datetime('now'))
    );
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or settings.database.path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._batch_buffer: list[dict] = []

    def connect(self):
        """Open connection and initialize schema."""
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")  # Write-ahead logging
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(self.SCHEMA)
        self._conn.commit()

    def close(self):
        if self._conn:
            self.flush_batch()
            self._conn.close()

    def insert_reading(self, data: dict):
        """Buffer a reading for batch insert."""
        self._batch_buffer.append(data)
        if len(self._batch_buffer) >= settings.database.batch_size:
            self.flush_batch()

    def flush_batch(self):
        """Write all buffered readings to the database."""
        if not self._batch_buffer or not self._conn:
            return

        self._conn.executemany(
            """INSERT INTO sensor_readings
               (timestamp, sensor_id, sensor_type, temperature_c, humidity_pct,
                pressure_hpa, co2_ppm, light_lux, is_valid, quality_score)
               VALUES (:timestamp, :sensor_id, :sensor_type,
                       :temperature_c, :humidity_pct, :pressure_hpa,
                       :co2_ppm, :light_lux, :is_valid, :quality_score)""",
            self._batch_buffer,
        )
        self._conn.commit()
        self._batch_buffer.clear()

    def insert_control_action(self, action: dict):
        """Log a control action."""
        if not self._conn:
            return
        self._conn.execute(
            """INSERT INTO control_actions
               (timestamp, predicted_state, confidence, hvac_mode,
                hvac_power_pct, humidifier, ventilation, co2_management, lighting)
               VALUES (:timestamp, :predicted_state, :confidence, :hvac_mode,
                       :hvac_power_pct, :humidifier, :ventilation,
                       :co2_management, :lighting)""",
            action,
        )
        self._conn.commit()

    def insert_anomaly(self, anomaly: dict):
        """Log a detected anomaly."""
        if not self._conn:
            return
        self._conn.execute(
            """INSERT INTO anomaly_log
               (timestamp, anomaly_type, severity, sensor_values, description)
               VALUES (:timestamp, :anomaly_type, :severity,
                       :sensor_values, :description)""",
            anomaly,
        )
        self._conn.commit()

    def get_recent_readings(self, limit: int = 100) -> list[dict]:
        """Fetch recent sensor readings."""
        if not self._conn:
            return []
        cursor = self._conn.execute(
            "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT ?", (limit,)
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_readings_since(self, hours: int = 24) -> list[dict]:
        """Fetch readings from the last N hours."""
        if not self._conn:
            return []
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        cursor = self._conn.execute(
            "SELECT * FROM sensor_readings WHERE timestamp >= ? ORDER BY timestamp",
            (since,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def enforce_retention(self):
        """Delete data older than the configured retention period."""
        if not self._conn:
            return
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=settings.database.retention_days)
        ).isoformat()
        self._conn.execute(
            "DELETE FROM sensor_readings WHERE timestamp < ?", (cutoff,)
        )
        self._conn.execute(
            "DELETE FROM control_actions WHERE timestamp < ?", (cutoff,)
        )
        self._conn.execute(
            "DELETE FROM anomaly_log WHERE timestamp < ?", (cutoff,)
        )
        self._conn.commit()

    @property
    def reading_count(self) -> int:
        if not self._conn:
            return 0
        cursor = self._conn.execute("SELECT COUNT(*) FROM sensor_readings")
        return cursor.fetchone()[0]