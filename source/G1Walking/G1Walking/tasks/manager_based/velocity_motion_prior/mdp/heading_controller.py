"""Deployment-layer heading controller.

The locomotion policy tracks instantaneous ``[vx, vy, yaw_rate]`` commands and knows
nothing about a target heading. This proportional controller converts a desired heading
into yaw-rate commands for the policy:

    heading_error = wrap_to_pi(target_heading - current_heading)
    yaw_rate_cmd  = clip(kp * heading_error, -max_yaw_rate, max_yaw_rate)
    yaw_rate_cmd  = 0 if |heading_error| < deadband

Intentionally dependency-free (math only) so it can run on the robot and in plain
pytest (``tests/test_heading_controller.py``) without Isaac Lab.
"""

from __future__ import annotations

import math


def wrap_to_pi(angle: float) -> float:
    """Wrap an angle in radians to (-pi, pi]."""
    wrapped = math.fmod(angle + math.pi, 2.0 * math.pi)
    if wrapped <= 0.0:
        wrapped += 2.0 * math.pi
    return wrapped - math.pi


class HeadingController:
    """Proportional heading-to-yaw-rate controller with deadband and saturation."""

    def __init__(self, kp: float = 2.0, max_yaw_rate: float = 1.5, deadband: float = 0.05):
        if kp <= 0.0 or max_yaw_rate <= 0.0 or deadband < 0.0:
            raise ValueError("kp and max_yaw_rate must be positive, deadband non-negative")
        self.kp = kp
        self.max_yaw_rate = max_yaw_rate
        self.deadband = deadband

    def compute(self, target_heading: float, current_heading: float) -> float:
        """Return the yaw-rate command for the locomotion policy."""
        heading_error = wrap_to_pi(target_heading - current_heading)
        if abs(heading_error) < self.deadband:
            return 0.0
        yaw_rate = self.kp * heading_error
        return max(-self.max_yaw_rate, min(self.max_yaw_rate, yaw_rate))
