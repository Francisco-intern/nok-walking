"""Startup events for the G1 velocity task."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def print_joint_audit(
    env: ManagerBasedEnv,
    env_ids,
    action_joint_names: list[str],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Print the resolved joint table: sim order, action-enabled flag, hand flag.

    Runs once at startup so every training/eval log records the exact 29/14 split as
    resolved from the spawned articulation (not from assumptions about the USD).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    action_set = set(action_joint_names)
    default_pos = asset.data.default_joint_pos[0]
    limits = asset.data.joint_pos_limits[0]
    header = f"{'idx':>3}  {'joint name':<32} {'action':>6} {'hand':>5} {'default':>8} {'lower':>8} {'upper':>8}"
    lines = ["", "G1 joint audit (simulation order):", header, "-" * len(header)]
    n_action = n_hand = 0
    for i, name in enumerate(asset.joint_names):
        is_action = name in action_set
        is_hand = "_hand_" in name
        n_action += is_action
        n_hand += is_hand
        lines.append(
            f"{i:>3}  {name:<32} {str(is_action):>6} {str(is_hand):>5}"
            f" {default_pos[i].item():>8.3f} {limits[i, 0].item():>8.3f} {limits[i, 1].item():>8.3f}"
        )
    lines.append(f"total: {asset.num_joints} joints | action-enabled: {n_action} | hand (excluded): {n_hand}")
    print("\n".join(lines))
    if n_action != 29 or n_hand != 14:
        raise RuntimeError(
            f"Joint audit failed: expected 29 action joints and 14 hand joints, got {n_action}/{n_hand}."
        )
