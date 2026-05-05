"""
DHT22 Temperature & Humidity Sensor Driver.
Supports real Raspberry Pi GPIO and simulation mode.
"""

from config.settings import settings, SystemMode
from src.sensors.base import BaseSensor


class DHT22Sensor(BaseSensor):
    """
    DHT22 (AM2302) digital temperature and humidity sensor.
    - Temperature range: -40°C to 80°C (±0.5°C accuracy)
    - Humidity range: 0-100% RH (±2-5% accuracy)
    - Sampling rate: 0.5 Hz (one read every 2 seconds)
    """

    def __init__(self, sensor_id: str = "dht22_primary", gpio_pin: int = None):
        super().__init__(sensor_id=sensor_id, sensor_type="DHT22")
        self.gpio_pin = gpio_pin or settings.sensor.dht22_gpio_pin
        self._device = None

        self._setup_filters(
            ["temperature_c", "humidity_pct"],
            process_var=0.005,
            measurement_var=0.25,
        )

        if settings.is_hardware:
            self._init_hardware()

    def _init_hardware(self):
        """Initialize real DHT22 hardware via adafruit-circuitpython-dht."""
        try:
            import board
            import adafruit_dht

            pin_map = {
                4: board.D4, 17: board.D17, 18: board.D18,
                22: board.D22, 23: board.D23, 24: board.D24,
                25: board.D25, 27: board.D27,
            }
            pin = pin_map.get(self.gpio_pin, board.D4)
            self._device = adafruit_dht.DHT22(pin, use_pulseio=False)
        except ImportError:
            raise RuntimeError(
                "DHT22 hardware libraries not found. "
                "Install: pip install adafruit-circuitpython-dht"
            )

    def _raw_read(self) -> dict[str, float]:
        if settings.is_hardware and self._device:
            temperature = self._device.temperature
            humidity = self._device.humidity
            if temperature is None or humidity is None:
                raise ValueError("DHT22 returned None — sensor not ready")
            return {
                "temperature_c": float(temperature),
                "humidity_pct": float(humidity),
            }
        else:
            raise RuntimeError("DHT22 raw_read called but not in hardware mode")

    def _get_valid_ranges(self) -> dict[str, tuple[float, float]]:
        return {
            "temperature_c": (-40.0, 80.0),
            "humidity_pct": (0.0, 100.0),
        }

    def _get_units(self) -> dict[str, str]:
        return {
            "temperature_c": "°C",
            "humidity_pct": "%RH",
        }

    def cleanup(self):
        """Release GPIO resources."""
        if self._device:
            self._device.exit()