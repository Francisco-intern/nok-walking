"""Structured velocity command sampling for command-conditioned locomotion.

Instead of sampling ``[vx, vy, yaw_rate]`` uniformly (which almost never produces pure
standing, pure-yaw, or pure-lateral commands), each resample first draws a command
*category* and then samples the surviving components uniformly from the configured
ranges. This guarantees the policy sees enough of every motion mode to learn all of
them from one network.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass

from .structured_sampling import (
    CAT_FORWARD_BACKWARD,
    CAT_LATERAL_ONLY,
    CAT_MIXED,
    CAT_STANDING,
    CAT_YAW_ONLY,
    sample_structured_commands,
    validate_category_probs,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class StructuredVelocityCommand(UniformVelocityCommand):
    """Velocity command generator with structured category sampling.

    Categories: standing (all zero), forward/backward (vx only), yaw-only, lateral-only
    (vy only), mixed (all three). The sampled ranges are read from ``cfg.ranges`` at every
    resample, so a curriculum term may mutate the ranges at runtime.
    """

    cfg: StructuredVelocityCommandCfg

    def __init__(self, cfg: StructuredVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._category_probs = validate_category_probs(cfg.category_probs).to(self.device)
        self.category = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        # sample from the (possibly curriculum-scaled) ranges; the category
        # distribution adapts to which ranges are non-degenerate (structured_sampling.py)
        cmd, cat = sample_structured_commands(
            len(env_ids),
            self.cfg.ranges.lin_vel_x,
            self.cfg.ranges.lin_vel_y,
            self.cfg.ranges.ang_vel_z,
            self._category_probs,
            self.device,
        )
        self.vel_command_b[env_ids] = cmd
        self.category[env_ids] = cat
        # standing envs (used by the base class to force zero commands in _update_command)
        self.is_standing_env[env_ids] = cat == CAT_STANDING


@configclass
class StructuredVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the structured velocity command generator."""

    class_type: type = StructuredVelocityCommand

    ranges: UniformVelocityCommandCfg.Ranges = MISSING

    category_probs: tuple[float, float, float, float, float] = (0.20, 0.25, 0.20, 0.15, 0.20)
    """Sampling probabilities for (standing, forward/backward, yaw-only, lateral-only, mixed)."""

    def __post_init__(self):
        # structured sampling replaces the base class' standing/heading machinery
        self.heading_command = False
        self.rel_standing_envs = 0.0
        self.rel_heading_envs = 0.0
