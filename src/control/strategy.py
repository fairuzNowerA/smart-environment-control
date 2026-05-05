"""
Control strategy engine that combines ML predictions with PID controllers
to generate precise actuator commands. Implements the Strategy pattern.
"""

from __future__ import annotations
from datetime import datetime, timezone

from config.settings import settings
from src.control.pid_controller import PIDController
from src.control.actuators import ActuatorCommand
from src.utils.metrics import CONTROL_ACTIONS, PID_OUTPUT


class ControlStrategy:
    """
    Multi-channel PID-based control strategy.

    Each environmental variable (temperature, humidity, CO2, light)
    has its own PID controller. The ML model's prediction selects
    the active control mode, while PID determines the intensity.
    """

    def __init__(self):
        sp = settings.control.setpoints

        self.pid_temp = PIDController(
            kp=2.0, ki=0.3, kd=1.0,
            output_min=0, output_max=100,
            channel_name="temperature",
        )
        self.pid_temp.setpoint = sp["temperature_c"]

        self.pid_humidity = PIDController(
            kp=1.5, ki=0.2, kd=0.5,
            output_min=0, output_max=100,
            channel_name="humidity",
        )
        self.pid_humidity.setpoint = sp["humidity_pct"]

        self.pid_co2 = PIDController(
            kp=1.0, ki=0.1, kd=0.3,
            output_min=0, output_max=100,
            channel_name="co2",
        )
        self.pid_co2.setpoint = sp["co2_ppm"]

        self.pid_light = PIDController(
            kp=1.0, ki=0.4, kd=0.2,
            output_min=0, output_max=100,
            channel_name="lighting",
        )
        self.pid_light.setpoint = sp["light_lux"]

        self.action_history: list[ActuatorCommand] = []

    def compute(self, predicted_state: str, confidence: float,
                sensor_values: dict) -> ActuatorCommand:
        """
        Generate actuator commands using ML prediction + PID control.

        The ML model decides WHAT to do (mode).
        The PID controllers decide HOW MUCH (intensity).
        """
        temp = sensor_values.get("temperature_c", 22.0)
        hum = sensor_values.get("humidity_pct", 50.0)
        co2 = sensor_values.get("co2_ppm", 450.0)
        light = sensor_values.get("light_lux", 500.0)

        # Compute PID outputs
        temp_output = self.pid_temp.compute(temp)
        hum_output = self.pid_humidity.compute(hum)
        co2_output = self.pid_co2.compute(co2)
        light_output = self.pid_light.compute(light)

        # Record metrics
        PID_OUTPUT.labels(channel="temperature").set(temp_output)
        PID_OUTPUT.labels(channel="humidity").set(hum_output)
        PID_OUTPUT.labels(channel="co2").set(co2_output)
        PID_OUTPUT.labels(channel="lighting").set(light_output)

        # Scale by ML confidence
        confidence_factor = max(0.3, confidence)

        # Build command based on predicted state
        cmd = self._build_command(
            predicted_state, confidence_factor,
            temp_output, hum_output, co2_output, light_output,
        )

        self.action_history.append(cmd)

        CONTROL_ACTIONS.labels(
            action_type=predicted_state,
            subsystem="main",
        ).inc()

        return cmd

    def _build_command(self, state: str, conf: float,
                       temp_out: float, hum_out: float,
                       co2_out: float, light_out: float) -> ActuatorCommand:
        """Map ML state + PID outputs to actuator commands."""

        cmd = ActuatorCommand()

        strategies = {
            "IDLE": lambda: cmd,
            "COOLING": lambda: self._set(cmd,
                hvac_mode="COOL", hvac_power=temp_out * conf,
                ventilation="LOW", vent_power=30),
            "HEATING": lambda: self._set(cmd,
                hvac_mode="HEAT", hvac_power=temp_out * conf),
            "HUMIDIFY": lambda: self._set(cmd,
                humidifier="HUMIDIFY", hum_power=hum_out * conf,
                ventilation="LOW", vent_power=25),
            "DEHUMIDIFY": lambda: self._set(cmd,
                humidifier="DEHUMIDIFY", hum_power=hum_out * conf,
                ventilation="LOW", vent_power=30),
            "VENTILATE": lambda: self._set(cmd,
                ventilation="HIGH", vent_power=co2_out * conf,
                co2_mgmt="VENTILATE"),
            "LIGHTING_UP": lambda: self._set(cmd,
                lighting="BRIGHT", light_level=light_out * conf),
            "LIGHTING_DOWN": lambda: self._set(cmd,
                lighting="DIM", light_level=max(10, 100 - light_out * conf)),
            "COOLING_DEHUMIDIFY": lambda: self._set(cmd,
                hvac_mode="COOL", hvac_power=temp_out * conf,
                humidifier="DEHUMIDIFY", hum_power=hum_out * conf,
                ventilation="LOW", vent_power=30),
            "HEATING_HUMIDIFY": lambda: self._set(cmd,
                hvac_mode="HEAT", hvac_power=temp_out * conf,
                humidifier="HUMIDIFY", hum_power=hum_out * conf),
        }

        builder = strategies.get(state, strategies["IDLE"])
        return builder()

    @staticmethod
    def _set(cmd: ActuatorCommand, hvac_mode: str = "OFF", hvac_power: float = 0,
             humidifier: str = "OFF", hum_power: float = 0,
             ventilation: str = "OFF", vent_power: float = 0,
             co2_mgmt: str = "OFF",
             lighting: str = "OFF", light_level: float = 0) -> ActuatorCommand:
        cmd.hvac_mode = hvac_mode
        cmd.hvac_power_pct = min(100, max(0, hvac_power))
        cmd.humidifier = humidifier
        cmd.humidifier_power_pct = min(100, max(0, hum_power))
        cmd.ventilation = ventilation
        cmd.ventilation_power_pct = min(100, max(0, vent_power))
        cmd.co2_management = co2_mgmt
        cmd.lighting = lighting
        cmd.lighting_level_pct = min(100, max(0, light_level))
        return cmd

    def display(self, cmd: ActuatorCommand) -> str:
        """Format command for console output."""
        lines = [
            f"  ┌─────────── Control Output ───────────┐",
            f"  │ HVAC     : {cmd.hvac_mode:12s} ({cmd.hvac_power_pct:5.1f}%) │",
            f"  │ Humidity : {cmd.humidifier:12s} ({cmd.humidifier_power_pct:5.1f}%) │",
            f"  │ Ventilat : {cmd.ventilation:12s} ({cmd.ventilation_power_pct:5.1f}%) │",
            f"  │ CO2 Mgmt : {cmd.co2_management:12s}           │",
            f"  │ Lighting : {cmd.lighting:12s} ({cmd.lighting_level_pct:5.1f}%) │",
            f"  └────────────────────────────────────────┘",
        ]
        return "\n".join(lines)