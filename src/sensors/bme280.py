"""
BME280 Environmental Sensor Driver (I2C).
Measures temperature, humidity, and barometric pressure.
"""

from config.settings import settings
from src.sensors.base import BaseSensor


class BME280Sensor(BaseSensor):
    """
    Bosch BME280 — precision environmental sensor via I2C.
    - Temperature: -40°C to 85°C (±1.0°C)
    - Humidity: 0-100% RH (±3%)
    - Pressure: 300-1100 hPa (±1.0 hPa)
    """

    def __init__(self, sensor_id: str = "bme280_primary", i2c_address: int = None):
        super().__init__(sensor_id=sensor_id, sensor_type="BME280")
        self.i2c_address = i2c_address or settings.sensor.bme280_address
        self._device = None

        self._setup_filters(
            ["temperature_c", "humidity_pct", "pressure_hpa"],
            process_var=0.002,
            measurement_var=0.1,
        )

        if settings.is_hardware:
            self._init_hardware()

    def _init_hardware(self):
        """Initialize BME280 over I2C bus."""
        try:
            import board
            import busio
            from adafruit_bme280 import basic as adafruit_bme280

            i2c = busio.I2C(board.SCL, board.SDA)
            self._device = adafruit_bme280.Adafruit_BME280_I2C(
                i2c, address=self.i2c_address
            )
            self._device.sea_level_pressure = 1013.25
        except ImportError:
            raise RuntimeError(
                "BME280 hardware libraries not found. "
                "Install: pip install adafruit-circuitpython-bme280"
            )

    def _raw_read(self) -> dict[str, float]:
        if settings.is_hardware and self._device:
            return {
                "temperature_c": float(self._device.temperature),
                "humidity_pct": float(self._device.relative_humidity),
                "pressure_hpa": float(self._device.pressure),
            }
        else:
            raise RuntimeError("BME280 raw_read called but not in hardware mode")

    def _get_valid_ranges(self) -> dict[str, tuple[float, float]]:
        return {
            "temperature_c": (-40.0, 85.0),
            "humidity_pct": (0.0, 100.0),
            "pressure_hpa": (300.0, 1100.0),
        }

    def _get_units(self) -> dict[str, str]:
        return {
            "temperature_c": "°C",
            "humidity_pct": "%RH",
            "pressure_hpa": "hPa",
        }