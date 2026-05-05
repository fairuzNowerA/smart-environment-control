"""
MQ-135 Air Quality Gas Sensor Driver (Analog via ADC).
Detects NH3, NOx, alcohol, benzene, smoke, CO2.
Uses Ro/Rs ratio calibration for PPM estimation.
"""

import math
from config.settings import settings
from src.sensors.base import BaseSensor

MQ135_CO2_CURVE = {"a": -2.890, "b": 2.055}
MQ135_NH3_CURVE = {"a": -2.199, "b": 1.696}
MQ135_CLEAN_AIR_FACTOR = 3.59


class MQ135Sensor(BaseSensor):
    """
    MQ-135 gas sensor with analog-to-digital conversion.
    Provides calibrated CO2 PPM estimation using the sensor's
    logarithmic resistance-ratio characteristic curve.
    """

    def __init__(self, sensor_id: str = "mq135_primary",
                 adc_channel: int = None, load_resistance_ohm: float = 10000.0):
        super().__init__(sensor_id=sensor_id, sensor_type="MQ135")
        self.adc_channel = adc_channel or settings.sensor.mq135_adc_channel
        self.RL = load_resistance_ohm
        self.Ro: float = 10000.0
        self._spi = None

        self._setup_filters(
            ["co2_ppm", "raw_resistance_ohm", "gas_ratio"],
            process_var=1.0,
            measurement_var=25.0,
        )

        if settings.is_hardware:
            self._init_hardware()

    def _init_hardware(self):
        """Initialize SPI for MCP3008 ADC."""
        try:
            import spidev
            self._spi = spidev.SpiDev()
            self._spi.open(0, 0)
            self._spi.max_speed_hz = 1350000
            self._spi.mode = 0
        except ImportError:
            raise RuntimeError("SPI libraries not found. Install: pip install spidev")

    def _read_adc(self, channel: int) -> int:
        """Read a single channel from MCP3008 ADC (10-bit, 0-1023)."""
        if self._spi is None:
            raise RuntimeError("SPI not initialized")
        cmd = [1, (8 + channel) << 4, 0]
        result = self._spi.xfer2(cmd)
        value = ((result[1] & 3) << 8) + result[2]
        return value

    def calibrate_clean_air(self, samples: int = 50) -> float:
        """
        Calibrate Ro by averaging readings in clean air.
        Run this once in a well-ventilated room.
        """
        total_rs = 0.0
        for _ in range(samples):
            adc_val = self._read_adc(self.adc_channel)
            voltage = adc_val * (3.3 / 1023.0)
            rs = self.RL * (3.3 - voltage) / max(voltage, 0.001)
            total_rs += rs

        avg_rs = total_rs / samples
        self.Ro = avg_rs / MQ135_CLEAN_AIR_FACTOR
        return self.Ro

    @staticmethod
    def _calculate_ppm(rs_ro_ratio: float, curve: dict) -> float:
        """Convert Rs/Ro ratio to PPM using the log-log characteristic curve."""
        if rs_ro_ratio <= 0:
            return 0.0
        log_ppm = curve["a"] * math.log10(rs_ro_ratio) + curve["b"]
        return math.pow(10, log_ppm)

    def _raw_read(self) -> dict[str, float]:
        if settings.is_hardware and self._spi:
            adc_val = self._read_adc(self.adc_channel)
            voltage = adc_val * (3.3 / 1023.0)
            rs = self.RL * (3.3 - voltage) / max(voltage, 0.001)
            rs_ro = rs / max(self.Ro, 1.0)
            co2_ppm = self._calculate_ppm(rs_ro, MQ135_CO2_CURVE)

            return {
                "co2_ppm": co2_ppm,
                "raw_resistance_ohm": rs,
                "gas_ratio": rs_ro,
            }
        else:
            raise RuntimeError("MQ135 raw_read called but not in hardware mode")

    def _get_valid_ranges(self) -> dict[str, tuple[float, float]]:
        return {
            "co2_ppm": (100.0, 10000.0),
            "raw_resistance_ohm": (1000.0, 1000000.0),
            "gas_ratio": (0.1, 100.0),
        }

    def _get_units(self) -> dict[str, str]:
        return {
            "co2_ppm": "ppm",
            "raw_resistance_ohm": "Ω",
            "gas_ratio": "ratio",
        }

    def cleanup(self):
        if self._spi:
            self._spi.close()