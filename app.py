"""
AtmosphereML — Main Application Entry Point

Orchestrates the full real-time pipeline:
  Sensors → Ingestion → Features → ML Ensemble → Anomaly Detection → PID Control → Actuators → Dashboard

Usage:
  python app.py                  # Run with default settings
  ATMOSPHERE_MODE=hardware python app.py   # Run with real sensors
"""

import sys
import os
import time
import signal
import threading
import asyncio
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import settings
from src.utils.logger import logger
from src.utils.metrics import start_metrics_server
from src.sensors.simulator import SimulatedSensorArray
from src.data.ingestion import DataIngestionEngine
from src.data.database import TimeSeriesDB
from src.features.engineering import FeatureEngineer
from src.ml.ensemble import StackingEnsemble
from src.ml.anomaly_detector import AnomalyDetector
from src.control.strategy import ControlStrategy
from src.control.actuators import ActuatorDriver


class AtmosphereMLEngine:
    """
    Main engine that orchestrates all subsystems.
    Runs the control loop and serves the API/dashboard.
    """

    def __init__(self):
        self._running = False
        self._cycle = 0
        self._start_time = None

        self.sensor = None
        self.ingestion = DataIngestionEngine(buffer_size=2000)
        self.database = TimeSeriesDB()
        self.features = FeatureEngineer(window_size=10)
        self.ensemble = StackingEnsemble()
        self.anomaly_detector = AnomalyDetector()
        self.control = ControlStrategy()
        self.actuators = ActuatorDriver()

        self._ws_manager = None
        self._system_state = {}

    def initialize(self):
        """Initialize all subsystems."""
        print("\n" + "█" * 60)
        print("  🌍 AtmosphereML — AI Environment Control System v2.0")
        print("█" * 60)
        print(f"  Mode: {settings.mode.value.upper()}")
        print(f"  Log Level: {settings.log_level}")
        print()

        model_dir = Path(settings.ml.model_dir)
        if not (model_dir / "best_model.joblib").exists():
            print("  ⚠️  No trained models found. Running training pipeline...\n")
            from src.ml.trainer import ModelTrainer
            trainer = ModelTrainer()
            results = trainer.train()

            self._train_anomaly_detector(trainer)
        else:
            print("  ✅ Loading trained models...")

        self.ensemble.load()
        print(f"  ✅ Loaded {len(self.ensemble.models)} ensemble models: {list(self.ensemble.models.keys())}")

        self.anomaly_detector.load()
        if self.anomaly_detector._fitted:
            self.anomaly_detector.scaler = self.ensemble.scaler
            print("  ✅ Anomaly detector loaded")
        else:
            print("  ⚠️  Anomaly detector not available")

        if settings.is_hardware:
            print("  🔧 Initializing hardware sensors...")
            try:
                from src.sensors.dht22 import DHT22Sensor
                from src.sensors.bme280 import BME280Sensor
                print("  ✅ Hardware sensors initialized")
            except RuntimeError:
                print("  ⚠️  Hardware not available, falling back to simulation")
                self.sensor = SimulatedSensorArray(seed=None)
        else:
            self.sensor = SimulatedSensorArray(seed=None)
            print("  ✅ Simulation sensor array initialized")

        self.database.connect()
        print(f"  ✅ Database connected ({self.database.reading_count} existing records)")

        self.ingestion.register_callback(
            lambda data: self.database.insert_reading(data)
        )

        try:
            start_metrics_server()
            if settings.metrics.enabled:
                print(f"  ✅ Prometheus metrics on port {settings.metrics.port}")
        except Exception:
            print("  ⚠️  Metrics server could not start (port may be in use)")

        print()
        logger.info("system_initialized", mode=settings.mode.value)

    def _train_anomaly_detector(self, trainer):
        """Train anomaly detector using the training data."""
        import numpy as np
        from src.sensors.simulator import EnvironmentSimulator

        print("  🔍 Training anomaly detector...")
        sim = EnvironmentSimulator(seed=42)
        fe = FeatureEngineer(window_size=10)

        X = []
        for _ in range(12):
            data = sim.step()
            data["timestamp"] = "2026-01-01T12:00:00+00:00"
            fe.update(data)

        for i in range(2000):
            data = sim.step()
            data["timestamp"] = f"2026-01-01T{i % 24:02d}:{i % 60:02d}:00+00:00"
            fe.update(data)
            if fe.is_ready:
                X.append(fe.extract_array())

            if i % 300 == 0 and i > 0:
                sim = EnvironmentSimulator(seed=i)
                fe_tmp = FeatureEngineer(window_size=10)
                for _ in range(12):
                    d = sim.step()
                    d["timestamp"] = "2026-01-01T12:00:00+00:00"
                    fe_tmp.update(d)
                fe = fe_tmp

        X = np.array(X)
        self.anomaly_detector.fit(X, trainer.scaler)
        self.anomaly_detector.save()
        print(f"  ✅ Anomaly detector trained ({len(X)} samples)")

    def run_control_loop(self):
        """Main real-time control loop."""
        self._running = True
        self._start_time = time.time()
        interval = 1.0 / settings.control.control_loop_hz

        print("═" * 60)
        print("  🚀 Control loop started (Ctrl+C to stop)")
        print("═" * 60 + "\n")

        while self._running:
            try:
                self._cycle += 1
                cycle_start = time.time()

                data = self.ingestion.ingest(self.sensor)
                if data is None:
                    logger.warning("sensor_read_failed", cycle=self._cycle)
                    time.sleep(interval)
                    continue

                self.features.update(data)

                if not self.features.is_ready:
                    print(f"  [Cycle {self._cycle:>4}] Buffering... "
                          f"({len(self.features.buffer)}/{self.features.window_size})")
                    time.sleep(0.3)
                    continue

                features = self.features.extract()
                feature_array = self.features.extract_array()

                predicted_state, confidence, all_proba = \
                    self.ensemble.predict_with_confidence(feature_array)

                anomaly_result = {"is_anomaly": False}
                if self.anomaly_detector._fitted:
                    anomaly_result = self.anomaly_detector.detect(feature_array, data)

                    if anomaly_result["is_anomaly"]:
                        self.database.insert_anomaly({
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "anomaly_type": anomaly_result["anomaly_type"],
                            "severity": anomaly_result["severity"],
                            "sensor_values": str(data),
                            "description": anomaly_result["description"],
                        })

                sensor_values = {
                    "temperature_c": data.get("temperature_c", 22.0),
                    "humidity_pct": data.get("humidity_pct", 50.0),
                    "co2_ppm": data.get("co2_ppm", 450.0),
                    "light_lux": data.get("light_lux", 500.0),
                    "pressure_hpa": data.get("pressure_hpa", 1013.0),
                }

                cmd = self.control.compute(predicted_state, confidence, sensor_values)

                self.actuators.execute(cmd)

                self.database.insert_control_action({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "predicted_state": predicted_state,
                    "confidence": confidence,
                    "hvac_mode": cmd.hvac_mode,
                    "hvac_power_pct": cmd.hvac_power_pct,
                    "humidifier": cmd.humidifier,
                    "ventilation": cmd.ventilation,
                    "co2_management": cmd.co2_management,
                    "lighting": cmd.lighting,
                })

                cycle_time_ms = (time.time() - cycle_start) * 1000
                self._system_state = {
                    "sensors": sensor_values,
                    "quality": data.get("quality_score", 1.0),
                    "prediction": {
                        "state": predicted_state,
                        "confidence": confidence,
                        "probabilities": all_proba,
                        "ensemble_size": len(self.ensemble.models),
                    },
                    "control": cmd.to_dict(),
                    "pid": {
                        "temperature": self.control.pid_temp._state.output,
                        "humidity": self.control.pid_humidity._state.output,
                        "co2": self.control.pid_co2._state.output,
                        "lighting": self.control.pid_light._state.output,
                    },
                    "anomaly": anomaly_result,
                    "cycle": self._cycle,
                    "cycle_time_ms": round(cycle_time_ms, 2),
                }

                if self._ws_manager:
                    try:
                        asyncio.run(self._ws_manager.broadcast(self._system_state))
                    except RuntimeError:
                        pass

                anomaly_flag = " ⚠️  ANOMALY!" if anomaly_result.get("is_anomaly") else ""
                print(
                    f"  [{self._cycle:>5}] "
                    f"T:{sensor_values['temperature_c']:5.1f}°C | "
                    f"H:{sensor_values['humidity_pct']:5.1f}% | "
                    f"P:{sensor_values['pressure_hpa']:7.1f}hPa | "
                    f"CO2:{sensor_values['co2_ppm']:6.0f}ppm | "
                    f"L:{sensor_values['light_lux']:6.0f}lux | "
                    f"→ {predicted_state:20s} ({confidence:5.1%}) | "
                    f"{cycle_time_ms:5.1f}ms{anomaly_flag}"
                )

                if self._cycle % 10 == 0:
                    print(self.control.display(cmd))
                    print()

                if self._cycle % 500 == 0:
                    self.database.flush_batch()
                    self.database.enforce_retention()
                    logger.info("maintenance_complete",
                                cycle=self._cycle,
                                db_records=self.database.reading_count)

                elapsed = time.time() - cycle_start
                sleep_time = max(0, interval - elapsed)
                time.sleep(sleep_time)

            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error("control_loop_error", error=str(e), cycle=self._cycle)
                time.sleep(1)

        self.shutdown()

    def run_with_api(self):
        """Run the control loop alongside the FastAPI server."""
        import uvicorn
        from src.api.routes import app as fastapi_app, set_system_state, ws_manager

        self._ws_manager = ws_manager

        control_thread = threading.Thread(target=self.run_control_loop, daemon=True)
        control_thread.start()

        def state_updater():
            while self._running:
                set_system_state(self._system_state)
                time.sleep(0.5)

        state_thread = threading.Thread(target=state_updater, daemon=True)
        state_thread.start()

        print(f"\n  🌐 Dashboard: http://localhost:{settings.api.port}")
        print(f"  📡 API: http://localhost:{settings.api.port}/api/v1/status")
        print(f"  🔌 WebSocket: ws://localhost:{settings.api.port}/ws/live\n")

        uvicorn.run(
            fastapi_app,
            host=settings.api.host,
            port=settings.api.port,
            log_level="warning",
        )

    def shutdown(self):
        """Graceful shutdown."""
        self._running = False
        print(f"\n{'═' * 60}")
        print(f"  🛑 Shutting down AtmosphereML...")
        print(f"  Total cycles: {self._cycle}")
        print(f"  Data points ingested: {self.ingestion.stats['total_ingested']}")
        print(f"  Anomalies detected: {self.anomaly_detector.alert_count}")
        print(f"  Control actions: {self.actuators.command_count}")
        if self._start_time:
            uptime = time.time() - self._start_time
            print(f"  Uptime: {uptime:.1f}s")
        print(f"{'═' * 60}\n")

        self.database.flush_batch()
        self.database.close()
        self.actuators.cleanup()
        logger.info("system_shutdown", cycles=self._cycle)


def main():
    engine = AtmosphereMLEngine()
    engine.initialize()

    def signal_handler(sig, frame):
        engine.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    if "--api" in sys.argv or "--dashboard" in sys.argv:
        engine.run_with_api()
    else:
        engine.run_control_loop()


if __name__ == "__main__":
    main()