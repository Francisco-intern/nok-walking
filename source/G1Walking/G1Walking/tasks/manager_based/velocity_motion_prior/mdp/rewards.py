"""Reward terms with standing/moving command masks.

The masks follow the project convention:

    linear_active  = ||command[:, :2]|| > lin_threshold
    yaw_active     = |command[:, 2]|   > yaw_threshold
    standing       = ~(linear_active | yaw_active)

Standing-shaping terms are masked so they never fight the tracking terms while a motion
command is active, and gait-shaping terms are masked so they never force stepping while
the robot is commanded to stand. Full per-term documentation (formula, weight,
activation, expected behavior, failure mode) lives in ``docs/training_stages.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _command_masks(
    env: ManagerBasedRLEnv, command_name: str, lin_threshold: float, yaw_threshold: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (linear_active, yaw_active, standing) boolean masks."""
    command = env.command_manager.get_command(command_name)
    linear_active = torch.norm(command[:, :2], dim=1) > lin_threshold
    yaw_active = command[:, 2].abs() > yaw_threshold
    return linear_active, yaw_active, ~(linear_active | yaw_active)


def feet_air_time_on_touchdown(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.3,
    bonus_cap: float = 0.2,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward completed swing duration, paid once per touchdown event.

    ``sum_feet first_contact * clamp(last_air_time - threshold, max=bonus_cap)`` —
    the upstream quadruped ``feet_air_time`` pattern, command-masked including yaw.
    Short stutter steps earn a *negative* value (air time below threshold), long
    ballistic leaps are capped. Replaces the continuous single-stance reward, which
    paid its maximum indefinitely for hanging one leg in the air without ever
    stepping (the previous project hit exactly this exploit and moved to
    touchdown-event rewards).
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold).clamp(max=bonus_cap) * first_contact, dim=1)
    linear_active, yaw_active, _ = _command_masks(env, command_name, lin_threshold, yaw_threshold)
    return reward * (linear_active | yaw_active)


def feet_air_time_positive_biped_cmd(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Biped single-stance air/contact time reward, active for *any* motion command.

    Same shaping as upstream ``feet_air_time_positive_biped`` but the activity mask also
    includes the yaw command: the upstream version masks only on the linear command norm,
    which gives zero stepping incentive for yaw-in-place commands.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    linear_active, yaw_active, _ = _command_masks(env, command_name, lin_threshold, yaw_threshold)
    return reward * (linear_active | yaw_active)


def feet_flight_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize a flight phase (both feet airborne) while a motion command is active.

    The direct anti-pronk term: proper walking always keeps at least one foot on the
    ground, whereas the in-phase hop that symmetry augmentation collapses to has a long
    both-feet-airborne phase (the 3000-iter run showed 15-26% flight, ~1% single
    support). Masked to motion commands so standing (feet planted) is unaffected; the
    term is naturally left/right symmetric, so it is compatible with symmetry aug.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    flight = (~in_contact.any(dim=1)).float()
    linear_active, yaw_active, _ = _command_masks(env, command_name, lin_threshold, yaw_threshold)
    return flight * (linear_active | yaw_active)


def feet_clearance_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height: float = 0.12,
    std: float = 0.05,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward swing-foot clearance toward a target height (anti-shuffle shaping).

    Ported from the previous locomotion project where it was the decisive term against
    ground-hugging gaits. A foot only earns the Gaussian height reward while it is in
    swing AND the contralateral foot is in stance (so both-feet-air hopping earns
    nothing), and only while a motion command is active.
    """
    asset = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    foot_height = (
        asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    )
    in_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    # single-support swing: this foot airborne, the other planted
    other_planted = in_contact.flip(dims=[1])
    in_swing = (~in_contact) & other_planted
    height_reward = torch.exp(-torch.square(foot_height - target_height) / std**2) * in_swing.float()
    linear_active, yaw_active, _ = _command_masks(env, command_name, lin_threshold, yaw_threshold)
    return height_reward.mean(dim=1) * (linear_active | yaw_active)


def stand_still_joint_deviation_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize joint offsets from the default pose while commanded to stand.

    Unlike the upstream helper, the standing mask also requires the yaw command to be
    zero, so yaw-in-place commands are not penalized for stepping.
    """
    _, _, standing = _command_masks(env, command_name, lin_threshold, yaw_threshold)
    return mdp.joint_deviation_l1(env, asset_cfg) * standing


def stand_still_base_motion_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize residual planar drift and yaw rate while commanded to stand."""
    asset = env.scene[asset_cfg.name]
    _, _, standing = _command_masks(env, command_name, lin_threshold, yaw_threshold)
    lin = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1)
    yaw = torch.square(asset.data.root_ang_vel_b[:, 2])
    return (lin + yaw) * standing


def stand_still_both_feet_contact(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    lin_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward keeping both feet planted while commanded to stand (discourages stepping)."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    both_planted = torch.all(in_contact, dim=1).float()
    _, _, standing = _command_masks(env, command_name, lin_threshold, yaw_threshold)
    return both_planted * standing
