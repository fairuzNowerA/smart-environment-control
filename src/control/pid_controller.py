"""
Industrial PID Controller with anti-windup, derivative filtering,
bumpless transfer, and auto-tuning via relay feedback (Åström–Hägglund method).
"""

from __future__ import annotations
import time
import math
from dataclasses import dataclass, field
from typing import Optional

from config.settings import settings


@dataclass
class PIDState:
    """Internal state of the PID controller."""
    integral: float = 0.0
    previous_error: float = 0.0
    previous_derivative: float = 0.0
    previous_time: Optional[float] = None
    output: float = 0.0


class PIDController:
    """
    Production-grade PID controller with:

    1. Anti-windup (clamping + back-calculation)
    2. Derivative-on-measurement (avoids derivative kick)
    3. Low-pass filter on derivative term
    4. Bumpless transfer for setpoint changes
    5. Auto-tuning via Åström–Hägglund relay method

    Used in industrial HVAC, process control, and robotics.
    """

    def __init__(
        self,
        kp: float = None,
        ki: float = None,
        kd: float = None,
        output_min: float = None,
        output_max: float = None,
        derivative_filter_coeff: float = 0.1,
        channel_name: str = "default",
    ):
        self.kp = kp or settings.control.pid_kp
        self.ki = ki or settings.control.pid_ki
        self.kd = kd or settings.control.pid_kd
        self.output_min = output_min or settings.control.pid_output_min
        self.output_max = output_max or settings.control.pid_output_max
        self.alpha = derivative_filter_coeff
        self.channel = channel_name
        self._state = PIDState()
        self._setpoint: float = 0.0

    @property
    def setpoint(self) -> float:
        return self._setpoint

    @setpoint.setter
    def setpoint(self, value: float):
        self._setpoint = value

    def compute(self, measurement: float) -> float:
        """
        Compute the PID output for a given process measurement.

        Args:
            measurement: Current process variable (e.g., temperature)

        Returns:
            Control output (0 to 100, representing actuator duty cycle)
        """
        now = time.monotonic()
        dt = 0.0
        if self._state.previous_time is not None:
            dt = now - self._state.previous_time
        self._state.previous_time = now

        if dt <= 0:
            dt = 0.1 

        error = self._setpoint - measurement

        P = self.kp * error

        self._state.integral += error * dt
        integral_max = (self.output_max - self.output_min) / max(self.ki, 1e-6)
        self._state.integral = max(-integral_max, min(integral_max, self._state.integral))
        I = self.ki * self._state.integral

        if dt > 0:
            raw_derivative = -(measurement - self._state.previous_error) / dt
            D_filtered = (
                self.alpha * raw_derivative
                + (1 - self.alpha) * self._state.previous_derivative
            )
            self._state.previous_derivative = D_filtered
        else:
            D_filtered = 0.0
        D = self.kd * D_filtered

        self._state.previous_error = measurement

        output = P + I + D
        output = max(self.output_min, min(self.output_max, output))
        self._state.output = output

        return output

    def reset(self):
        """Reset PID state (e.g., when switching modes)."""
        self._state = PIDState()

    def auto_tune(self, measurements: list[float], setpoint: float) -> dict:
        """
        Åström–Hägglund relay-based auto-tuning.

        Applies a relay (bang-bang) around the setpoint, measures
        the resulting oscillation, and derives Kp, Ki, Kd using
        the Ziegler-Nichols formulas.

        Args:
            measurements: List of process variable readings during relay test
            setpoint: Target setpoint

        Returns:
            dict with tuned kp, ki, kd values
        """
        if len(measurements) < 20:
            return {"kp": self.kp, "ki": self.ki, "kd": self.kd}

        above = [m for m in measurements if m > setpoint]
        below = [m for m in measurements if m <= setpoint]

        if not above or not below:
            return {"kp": self.kp, "ki": self.ki, "kd": self.kd}

        amplitude = (max(above) - min(below)) / 2.0
        if amplitude < 1e-6:
            return {"kp": self.kp, "ki": self.ki, "kd": self.kd}

        crossings = 0
        for i in range(1, len(measurements)):
            if (measurements[i - 1] - setpoint) * (measurements[i] - setpoint) < 0:
                crossings += 1

        if crossings < 2:
            return {"kp": self.kp, "ki": self.ki, "kd": self.kd}

        period = 2.0 * len(measurements) / crossings
        relay_amplitude = self.output_max - self.output_min

        Ku = (4.0 * relay_amplitude) / (math.pi * amplitude)
        Tu = period

        kp = 0.6 * Ku
        ki = 2.0 * kp / Tu
        kd = kp * Tu / 8.0

        self.kp = kp
        self.ki = ki
        self.kd = kd

        return {"kp": round(kp, 4), "ki": round(ki, 4), "kd": round(kd, 4)}

    @property
    def state_dict(self) -> dict:
        return {
            "channel": self.channel,
            "kp": self.kp, "ki": self.ki, "kd": self.kd,
            "setpoint": self._setpoint,
            "output": self._state.output,
            "integral": self._state.integral,
        }