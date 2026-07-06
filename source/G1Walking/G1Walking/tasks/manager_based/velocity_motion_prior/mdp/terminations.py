"""Termination terms for the G1 velocity task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .gating import update_stall_timer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import TerminationTermCfg


class stalling(ManagerTermBase):
    """Terminate envs that are commanded to move but stay (almost) stationary.

    Ends the freeze-and-lean exploit at the mechanism level (proven in the previous
    locomotion project): if the survival/tracking rewards make standing under a motion
    command attractive, the episode simply ends after ``grace_period`` seconds of it.
    Yaw-only commands are judged on yaw rate (turn-in-place has ~zero planar speed).
    Timer logic lives in ``gating.update_stall_timer`` (torch-only, unit-tested).
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._timer = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            self._timer.zero_()
        else:
            self._timer[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str = "base_velocity",
        cmd_threshold: float = 0.2,
        lin_speed_threshold: float = 0.1,
        yaw_speed_threshold: float = 0.1,
        grace_period: float = 4.0,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        lin_speed = torch.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
        yaw_speed = asset.data.root_ang_vel_b[:, 2].abs()
        self._timer, terminated = update_stall_timer(
            self._timer,
            command,
            lin_speed,
            yaw_speed,
            env.step_dt,
            cmd_threshold=cmd_threshold,
            lin_speed_threshold=lin_speed_threshold,
            yaw_speed_threshold=yaw_speed_threshold,
            grace_period=grace_period,
        )
        return terminated
