"""Bilateral (sagittal) symmetry augmentation for the G1 velocity policy.

Wired into RSL-RL as ``RslRlSymmetryCfg.data_augmentation_func`` on the **feedforward**
runner only. Recurrent PPO keeps ``symmetry_cfg=None``: the stock rsl_rl symmetry paths
assume flat 2D batches and corrupt padded LSTM trajectories.

The robot is a biped, so there is a single non-trivial symmetry — the sagittal (x-z
plane) mirror (x forward, y left, z up). Augmentation is therefore 2× (original +
mirrored), not the quadruped's 4×.

Layout facts this module depends on (all verified, see docs/g1_asset_audit.md and the
env cfg):
- The 29 action joints, the ``joint_pos``/``joint_vel`` obs, and the action tensor are
  all in the same articulation (sim) order — ``find_joints`` resolves to sim order.
- Policy obs is term-major, each term history-flattened frame-major (H frames):
  [ang_vel 3, projected_gravity 3, velocity_commands 3, joint_pos 29, joint_vel 29,
  actions 29] per frame. Critic obs is [base_lin_vel 3, base_height 1], no history.

The pure tensor logic (``build_joint_mirror``, ``mirror_*``) takes no env and is
unit-tested in ``tests/test_symmetry.py`` (round-trips, bijectivity, 2× batch).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tensordict import TensorDict

    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states", "build_joint_mirror", "mirror_policy_obs", "mirror_command"]

# per-frame sign flips for the fixed 3-vector obs terms under a sagittal mirror
_ANG_VEL_SIGN = (-1.0, 1.0, -1.0)  # roll & yaw rates flip, pitch rate keeps
_GRAVITY_SIGN = (1.0, -1.0, 1.0)  # y component flips
_COMMAND_SIGN = (1.0, -1.0, -1.0)  # vx keeps, vy flips, yaw-rate flips
_LIN_VEL_SIGN = (1.0, -1.0, 1.0)  # base linear velocity (critic): y flips

# policy-obs term spec: (kind, per-frame dim). "joints" terms use the L/R joint mirror.
_POLICY_TERMS = [
    ("ang_vel", 3),
    ("gravity", 3),
    ("command", 3),
    ("joints", 29),  # joint_pos
    ("joints", 29),  # joint_vel
    ("joints", 29),  # last actions
]
_FRAME_DIM = sum(dim for _, dim in _POLICY_TERMS)  # 96


# ---------------------------------------------------------------------
# pure joint-mirror construction


def build_joint_mirror(joint_names: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (swap_idx, sign) for a sagittal mirror over the given joint order.

    ``mirror(x)[..., i] = sign[i] * x[..., swap_idx[i]]``: swap each left joint with its
    right partner (and vice versa; midline waist joints map to themselves) and flip the
    sign of roll/yaw-axis joints (antisymmetric about the sagittal plane). Pitch, knee,
    and elbow joints lie in the sagittal plane and keep their sign.
    """
    n = len(joint_names)
    index = {name: i for i, name in enumerate(joint_names)}
    swap_idx = torch.zeros(n, dtype=torch.long)
    sign = torch.ones(n, dtype=torch.float)
    for i, name in enumerate(joint_names):
        if name.startswith("left_"):
            partner = "right_" + name[len("left_"):]
        elif name.startswith("right_"):
            partner = "left_" + name[len("right_"):]
        else:  # midline (waist_*)
            partner = name
        if partner not in index:
            raise ValueError(f"joint '{name}' has no mirror partner '{partner}' in the action set")
        swap_idx[i] = index[partner]
        # roll/yaw axes are antisymmetric under a sagittal mirror
        if "_roll_joint" in name or "_yaw_joint" in name:
            sign[i] = -1.0
    return swap_idx, sign


def mirror_joint_vector(x: torch.Tensor, swap_idx: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    """Mirror a [..., n] joint vector: swap L/R and flip roll/yaw signs."""
    return x.index_select(-1, swap_idx) * sign


def _mirror_fixed(x: torch.Tensor, sign: tuple[float, ...]) -> torch.Tensor:
    return x * torch.tensor(sign, device=x.device, dtype=x.dtype)


def mirror_command(cmd: torch.Tensor) -> torch.Tensor:
    """Mirror a [vx, vy, yaw_rate] command: vx keeps, vy and yaw-rate flip."""
    return _mirror_fixed(cmd, _COMMAND_SIGN)


# ---------------------------------------------------------------------
# obs / action mirrors


def mirror_policy_obs(
    obs: torch.Tensor, swap_idx: torch.Tensor, sign: torch.Tensor, history_length: int
) -> torch.Tensor:
    """Mirror the flattened, history-stacked policy observation.

    Each term occupies a contiguous ``history_length * dim`` block (frame-major within);
    every frame of every term is mirrored per its kind.
    """
    expected = _FRAME_DIM * history_length
    if obs.shape[-1] != expected:
        raise ValueError(f"policy obs width {obs.shape[-1]} != expected {expected} ({history_length} frames)")
    out = torch.empty_like(obs)
    off = 0
    for kind, dim in _POLICY_TERMS:
        block = dim * history_length
        seg = obs[..., off:off + block].reshape(*obs.shape[:-1], history_length, dim)
        if kind == "joints":
            seg = mirror_joint_vector(seg, swap_idx, sign)
        elif kind == "ang_vel":
            seg = _mirror_fixed(seg, _ANG_VEL_SIGN)
        elif kind == "gravity":
            seg = _mirror_fixed(seg, _GRAVITY_SIGN)
        elif kind == "command":
            seg = _mirror_fixed(seg, _COMMAND_SIGN)
        out[..., off:off + block] = seg.reshape(*obs.shape[:-1], block)
        off += block
    return out


def mirror_critic_obs(obs: torch.Tensor) -> torch.Tensor:
    """Mirror the critic-only extras: base_lin_vel (y flips) + base_height (unchanged)."""
    out = obs.clone()
    out[..., 0:3] = _mirror_fixed(obs[..., 0:3], _LIN_VEL_SIGN)
    # out[..., 3] base_height: unchanged
    return out


def mirror_action(action: torch.Tensor, swap_idx: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    """Mirror the 29-DoF joint-position action (same joint mirror as the obs)."""
    return mirror_joint_vector(action, swap_idx, sign)


# ---------------------------------------------------------------------
# rsl_rl entry point


def _get_mirror(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Build and cache the (swap_idx, sign) joint mirror from the env on first use.

    ``env`` is the RSL-RL vec-env wrapper; the managers live on ``env.unwrapped``.
    """
    base = env.unwrapped
    cache = getattr(base, "_g1_symmetry_cache", None)
    if cache is not None:
        return cache
    action_term = base.action_manager.get_term("joint_pos")
    joint_names = list(action_term._joint_names)  # sim-order 29 action joints
    swap_idx, sign = build_joint_mirror(joint_names)
    cache = (swap_idx.to(base.device), sign.to(base.device))
    base._g1_symmetry_cache = cache
    return cache


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    """RSL-RL data-augmentation func: append the sagittal mirror (2× batch).

    Returns (obs_aug, actions_aug); either is None if its input was None. The mirrored
    half is concatenated after the original so per-sample bookkeeping (values,
    advantages, log-probs) can be tiled by ``repeat(2, ...)``.
    """
    swap_idx, sign = _get_mirror(env)

    obs_aug = None
    if obs is not None:
        b = obs.batch_size[0]
        # history length derived from the actual obs width (no dependence on cfg internals)
        history_length = obs["policy"].shape[-1] // _FRAME_DIM
        obs_aug = obs.repeat(2)
        obs_aug["policy"][:b] = obs["policy"]
        obs_aug["policy"][b:] = mirror_policy_obs(obs["policy"], swap_idx, sign, history_length)
        if "critic" in obs.keys():
            obs_aug["critic"][:b] = obs["critic"]
            obs_aug["critic"][b:] = mirror_critic_obs(obs["critic"])

    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat([actions, mirror_action(actions, swap_idx, sign)], dim=0)

    return obs_aug, actions_aug
