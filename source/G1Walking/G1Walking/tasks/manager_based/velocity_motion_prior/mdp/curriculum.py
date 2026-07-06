"""Performance-gated command-range curriculum.

The command space grows in stages (A: standing + forward ... E: full mixed commands),
but a stage only advances when the policy has *earned* it: EMAs of the velocity
tracking errors and of episode survival must meet thresholds, and a minimum dwell time
in the stage must have passed. The first (step-gated) version of this curriculum
advanced to the full command space on schedule while the policy still could not walk —
see the 2026-07-03 post-mortem in docs/training_stages.md.

Gate logic lives in ``gating.StageGate`` (torch-free, unit-tested). This term mutates
the command generator's ``cfg.ranges`` in place; ``StructuredVelocityCommand`` reads
the ranges at every resample.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .gating import StageGate

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import CurriculumTermCfg

# Stage ranges: (lin_vel_x, lin_vel_y, ang_vel_z).
# Stage A spans up to 0.8 m/s on purpose: with the exp(-err²/0.25) tracking reward,
# standing still under a ≤0.5 m/s command still collects ~70% of the tracking reward,
# which trains a "freeze and lean" local optimum. At 0.8 m/s standing pays only ~8%.
DEFAULT_COMMAND_STAGES: list[dict] = [
    # A: standing + forward walk
    {"lin_vel_x": (0.0, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (0.0, 0.0)},
    # B: + backward
    {"lin_vel_x": (-0.5, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (0.0, 0.0)},
    # C: + turn in place
    {"lin_vel_x": (-0.5, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
    # D: + lateral
    {"lin_vel_x": (-0.5, 0.8), "lin_vel_y": (-0.3, 0.3), "ang_vel_z": (-1.0, 1.0)},
    # E: full mixed command space
    {"lin_vel_x": (-0.8, 1.2), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.5, 1.5)},
]


class command_velocity_stages(ManagerTermBase):
    """Advance the command ranges when tracking quality and survival earn it.

    Called by the curriculum manager for envs that are resetting — at that point the
    command term's accumulated error metrics and ``episode_length_buf`` for those envs
    still hold the just-finished episode (curriculum runs first in ``_reset_idx``).
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        stages = p.get("stages") or DEFAULT_COMMAND_STAGES
        self._stages = stages
        self._gate = StageGate(
            num_stages=len(stages),
            lin_error_threshold=p.get("lin_error_threshold", 0.25),
            yaw_error_threshold=p.get("yaw_error_threshold", 0.30),
            survival_threshold=p.get("survival_threshold", 0.5),
            min_dwell_steps=p.get("min_dwell_steps", 150 * 24),
            ema_alpha=p.get("ema_alpha", 0.1),
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        command_name: str = "base_velocity",
        stages: list[dict] | None = None,
        lin_error_threshold: float = 0.25,
        yaw_error_threshold: float = 0.30,
        survival_threshold: float = 0.5,
        min_dwell_steps: int = 150 * 24,
        ema_alpha: float = 0.1,
    ) -> torch.Tensor:
        term = env.command_manager.get_term(command_name)
        ep_len = env.episode_length_buf[env_ids].float()
        # ignore degenerate resets (startup / instant terminations): no signal in them
        valid = ep_len > 10
        if valid.any():
            # metrics accumulate err/max_command_step per step -> undo the normalization
            max_command_step = term.cfg.resampling_time_range[1] / env.step_dt
            scale = max_command_step / ep_len[valid]
            lin_err = (term.metrics["error_vel_xy"][env_ids][valid] * scale).mean().item()
            yaw_err = (term.metrics["error_vel_yaw"][env_ids][valid] * scale).mean().item()
            survival = (ep_len[valid] / env.max_episode_length).mean().item()
            self._gate.update(env.common_step_counter, lin_err, yaw_err, survival)
        # apply (possibly advanced) stage ranges
        stage = self._stages[self._gate.stage]
        term.cfg.ranges.lin_vel_x = stage["lin_vel_x"]
        term.cfg.ranges.lin_vel_y = stage["lin_vel_y"]
        term.cfg.ranges.ang_vel_z = stage["ang_vel_z"]
        return torch.tensor(float(self._gate.stage), device=env.device)
