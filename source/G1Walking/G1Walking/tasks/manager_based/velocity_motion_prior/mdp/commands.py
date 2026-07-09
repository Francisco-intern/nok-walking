"""Structured velocity command sampling for command-conditioned locomotion.

Instead of sampling ``[vx, vy, yaw_rate]`` uniformly (which almost never produces pure
standing, pure-yaw, or pure-lateral commands), each resample first draws a command
*category* and then samples the surviving components uniformly from the configured
ranges. This guarantees the policy sees enough of every motion mode to learn all of
them from one network.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG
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

    # -- debug visualization: add an orange yaw-command arrow on top of the base class'
    #    green (goal) + blue (current) linear-velocity arrows.
    def _set_debug_vis_impl(self, debug_vis: bool):
        super()._set_debug_vis_impl(debug_vis)
        if debug_vis:
            if not hasattr(self, "yaw_vel_visualizer"):
                self.yaw_vel_visualizer = VisualizationMarkers(self.cfg.yaw_vel_visualizer_cfg)
            self.yaw_vel_visualizer.set_visibility(True)
        elif hasattr(self, "yaw_vel_visualizer"):
            self.yaw_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        super()._debug_vis_callback(event)
        if not self.robot.is_initialized:
            return
        # orange yaw arrow floats above the two linear arrows; points to the robot's LEFT
        # for +wz (CCW) and RIGHT for -wz (CW); length grows with |wz| and collapses to
        # ~0 (invisible) when there is no turn command.
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.8
        yaw_scale, yaw_quat = self._resolve_yaw_to_arrow(self.command[:, 2])
        self.yaw_vel_visualizer.visualize(base_pos_w, yaw_quat, yaw_scale)

    def _resolve_yaw_to_arrow(self, yaw_command: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts the yaw-rate command to a left/right arrow (sign) with |wz| length."""
        default_scale = self.yaw_vel_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(yaw_command.shape[0], 1)
        # length ~ |wz|; zero it out below the yaw threshold so the arrow disappears
        turning = (yaw_command.abs() > 0.1).float()
        arrow_scale[:, 0] *= yaw_command.abs() * 3.0 * turning
        # base-frame heading: +pi/2 -> +y (robot's left) for +wz (CCW); -pi/2 -> right for -wz
        heading_angle = torch.sign(yaw_command) * (math.pi / 2.0)
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        # back to world frame
        arrow_quat = math_utils.quat_mul(self.robot.data.root_quat_w, arrow_quat)
        return arrow_scale, arrow_quat


@configclass
class StructuredVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the structured velocity command generator."""

    class_type: type = StructuredVelocityCommand

    ranges: UniformVelocityCommandCfg.Ranges = MISSING

    category_probs: tuple[float, float, float, float, float] = (0.20, 0.25, 0.20, 0.15, 0.20)
    """Sampling probabilities for (standing, forward/backward, yaw-only, lateral-only, mixed)."""

    yaw_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_yaw"
    )
    """Orange arrow marking the yaw command: points left for CCW (+wz), right for CW (-wz)."""

    # orange, matched in size to the base green/blue linear-velocity arrows
    yaw_vel_visualizer_cfg.markers["arrow"].visual_material.diffuse_color = (1.0, 0.5, 0.0)
    yaw_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)

    def __post_init__(self):
        # structured sampling replaces the base class' standing/heading machinery
        self.heading_command = False
        self.rel_standing_envs = 0.0
        self.rel_heading_envs = 0.0
