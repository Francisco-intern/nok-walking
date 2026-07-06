"""Pure logic for the stalling termination and the performance-gated curriculum.

Torch-only (no Isaac Lab imports) so both behaviors are unit-testable without the
simulator (``tests/test_stall_and_gating.py``). Wrapped by ``terminations.py`` and
``curriculum.py``.
"""

from __future__ import annotations

import torch


def update_stall_timer(
    timer: torch.Tensor,
    command: torch.Tensor,
    lin_speed: torch.Tensor,
    yaw_speed: torch.Tensor,
    dt: float,
    cmd_threshold: float = 0.2,
    lin_speed_threshold: float = 0.1,
    yaw_speed_threshold: float = 0.1,
    grace_period: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance per-env stall timers; return (new_timer, terminated).

    An env is *stalling* when it is commanded to move but barely moves:
    - linear command active (||cmd_xy|| > cmd_threshold) and planar speed below
      lin_speed_threshold, or
    - only the yaw command active (|cmd_z| > cmd_threshold) and yaw speed below
      yaw_speed_threshold (turn-in-place has ~zero planar speed legitimately).

    Timer semantics (v2): accumulate while stalling, **hold** during standing
    commands, reset only when the robot genuinely moves under a motion command.
    The original reset-when-not-stalling version was toothless in training: commands
    persist only 1.5-4 s, so an interleaved standing window absolved a freezing
    policy before the grace period could ever elapse (0 stalling terminations in 793
    iterations while the policy stood still under every motion command). Termination
    only fires while actually stalled, so a held-over-grace timer never kills an env
    that is correctly standing under a standing command.
    """
    lin_cmd_active = torch.norm(command[:, :2], dim=1) > cmd_threshold
    yaw_cmd_active = command[:, 2].abs() > cmd_threshold
    motion_cmd = lin_cmd_active | yaw_cmd_active
    lin_stalled = lin_cmd_active & (lin_speed < lin_speed_threshold)
    yaw_stalled = ~lin_cmd_active & yaw_cmd_active & (yaw_speed < yaw_speed_threshold)
    stalling = lin_stalled | yaw_stalled
    # stalled -> accumulate; moving under a motion command -> reset; standing -> hold
    new_timer = torch.where(
        stalling, timer + dt, torch.where(motion_cmd, torch.zeros_like(timer), timer)
    )
    return new_timer, stalling & (new_timer > grace_period)


class StageGate:
    """Advance-only curriculum stage gate driven by tracking-error and survival EMAs.

    ``update`` is fed batch means at every environment-reset event. The gate advances
    to the next stage only when all EMAs meet their thresholds AND the current stage
    has been active for at least ``min_dwell_steps`` env steps. EMAs restart on
    advance (the new stage is a new difficulty; old statistics are stale).
    """

    def __init__(
        self,
        num_stages: int,
        lin_error_threshold: float = 0.25,
        yaw_error_threshold: float = 0.30,
        survival_threshold: float = 0.5,
        min_dwell_steps: int = 150 * 24,
        ema_alpha: float = 0.1,
    ):
        self.num_stages = num_stages
        self.lin_error_threshold = lin_error_threshold
        self.yaw_error_threshold = yaw_error_threshold
        self.survival_threshold = survival_threshold
        self.min_dwell_steps = min_dwell_steps
        self.ema_alpha = ema_alpha
        self.stage = 0
        self.stage_start_step = 0
        self.ema_lin = None
        self.ema_yaw = None
        self.ema_survival = None

    def _ema(self, prev: float | None, value: float) -> float:
        return value if prev is None else (1.0 - self.ema_alpha) * prev + self.ema_alpha * value

    def update(self, step: int, lin_error: float, yaw_error: float, survival_frac: float) -> int:
        """Feed reset-batch means; returns the (possibly advanced) stage index."""
        self.ema_lin = self._ema(self.ema_lin, lin_error)
        self.ema_yaw = self._ema(self.ema_yaw, yaw_error)
        self.ema_survival = self._ema(self.ema_survival, survival_frac)
        can_advance = (
            self.stage < self.num_stages - 1
            and step - self.stage_start_step >= self.min_dwell_steps
            and self.ema_lin is not None
            and self.ema_lin < self.lin_error_threshold
            and self.ema_yaw < self.yaw_error_threshold
            and self.ema_survival > self.survival_threshold
        )
        if can_advance:
            self.stage += 1
            self.stage_start_step = step
            self.ema_lin = self.ema_yaw = self.ema_survival = None
        return self.stage
