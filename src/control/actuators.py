"""
Actuator abstraction layer. Maps control signals to physical devices.
Supports GPIO (Raspberry Pi), PWM, and relay outputs.
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from config.settings import settings


@dataclass
class ActuatorCommand:
    """Represents commands for all actuators in the system."""
    timestamp: str = ""
    hvac_mode: str = "OFF"           # OFF | COOL | HEAT
    hvac_power_pct: float = 0.0      # 0-100 (PWM duty cycle)
    humidifier: str = "OFF"          # OFF | HUMIDIFY | DEHUMIDIFY
    humidifier_power_pct: float = 0.0
    ventilation: str = "OFF"         # OFF | LOW | MEDIUM | HIGH
    ventilation_power_pct: float = 0.0
    co2_management: str = "OFF"      # OFF | VENTILATE | SCRUB
    lighting: str = "OFF"            # OFF | DIM | BRIGHT | AUTO
    lighting_level_pct: float = 0.0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "hvac_mode": self.hvac_mode,
            "hvac_power_pct": self.hvac_power_pct,
            "humidifier": self.humidifier,
            "humidifier_power_pct": self.humidifier_power_pct,
            "ventilation": self.ventilation,
            "ventilation_power_pct": self.ventilation_power_pct,
            "co2_management": self.co2_management,
            "lighting": self.lighting,
            "lighting_level_pct": self.lighting_level_pct,
        }


class ActuatorDriver:
    """
    Abstraction over physical actuator hardware.
    In simulation mode, logs commands. In hardware mode, drives GPIO/PWM.
    """

    GPIO_MAP = {
        "hvac_cool_relay": 17,
        "hvac_heat_relay": 27,
        "hvac_pwm": 12,
        "humidifier_relay": 22,
        "dehumidifier_relay": 23,
        "ventilation_relay": 24,
        "ventilation_pwm": 13,
        "lighting_pwm": 18,
    }

    def __init__(self):
        self._initialized = False
        self._gpio = None
        self._pwm_channels: dict = {}
        self._command_log: list[ActuatorCommand] = []

        if settings.is_hardware:
            self._init_gpio()

    def _init_gpio(self):
        """Initialize Raspberry Pi GPIO pins."""
        try:
            import RPi.GPIO as GPIO
            self._gpio = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)

            for name, pin in self.GPIO_MAP.items():
                if "pwm" in name:
                    GPIO.setup(pin, GPIO.OUT)
                    self._pwm_channels[name] = GPIO.PWM(pin, 1000)
                    self._pwm_channels[name].start(0)
                else:
                    GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)

            self._initialized = True
        except ImportError:
            pass

    def execute(self, command: ActuatorCommand):
        """Execute an actuator command."""
        self._command_log.append(command)

        if settings.is_hardware and self._initialized:
            self._execute_hardware(command)

    def _execute_hardware(self, cmd: ActuatorCommand):
        """Drive real GPIO pins based on the command."""
        GPIO = self._gpio

        if cmd.hvac_mode == "COOL":
            GPIO.output(self.GPIO_MAP["hvac_cool_relay"], GPIO.HIGH)
            GPIO.output(self.GPIO_MAP["hvac_heat_relay"], GPIO.LOW)
            self._pwm_channels["hvac_pwm"].ChangeDutyCycle(cmd.hvac_power_pct)
        elif cmd.hvac_mode == "HEAT":
            GPIO.output(self.GPIO_MAP["hvac_cool_relay"], GPIO.LOW)
            GPIO.output(self.GPIO_MAP["hvac_heat_relay"], GPIO.HIGH)
            self._pwm_channels["hvac_pwm"].ChangeDutyCycle(cmd.hvac_power_pct)
        else:
            GPIO.output(self.GPIO_MAP["hvac_cool_relay"], GPIO.LOW)
            GPIO.output(self.GPIO_MAP["hvac_heat_relay"], GPIO.LOW)
            self._pwm_channels["hvac_pwm"].ChangeDutyCycle(0)

        if cmd.humidifier == "HUMIDIFY":
            GPIO.output(self.GPIO_MAP["humidifier_relay"], GPIO.HIGH)
            GPIO.output(self.GPIO_MAP["dehumidifier_relay"], GPIO.LOW)
        elif cmd.humidifier == "DEHUMIDIFY":
            GPIO.output(self.GPIO_MAP["humidifier_relay"], GPIO.LOW)
            GPIO.output(self.GPIO_MAP["dehumidifier_relay"], GPIO.HIGH)
        else:
            GPIO.output(self.GPIO_MAP["humidifier_relay"], GPIO.LOW)
            GPIO.output(self.GPIO_MAP["dehumidifier_relay"], GPIO.LOW)

        vent_duty = {"OFF": 0, "LOW": 33, "MEDIUM": 66, "HIGH": 100}
        duty = cmd.ventilation_power_pct or vent_duty.get(cmd.ventilation, 0)
        if duty > 0:
            GPIO.output(self.GPIO_MAP["ventilation_relay"], GPIO.HIGH)
            self._pwm_channels["ventilation_pwm"].ChangeDutyCycle(duty)
        else:
            GPIO.output(self.GPIO_MAP["ventilation_relay"], GPIO.LOW)
            self._pwm_channels["ventilation_pwm"].ChangeDutyCycle(0)

        self._pwm_channels["lighting_pwm"].ChangeDutyCycle(cmd.lighting_level_pct)

    @property
    def last_command(self) -> Optional[ActuatorCommand]:
        return self._command_log[-1] if self._command_log else None

    @property
    def command_count(self) -> int:
        return len(self._command_log)

    def cleanup(self):
        """Release GPIO resources."""
        if self._initialized and self._gpio:
            for pwm in self._pwm_channels.values():
                pwm.stop()
            self._gpio.cleanup()