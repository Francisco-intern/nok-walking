"""Shared helpers and constants for the Kimodo motion-library tooling.

Facts verified by ``inspect_kimodo_motion.py`` (2026-07-02):
- CSV layout: [T, 36] = root pos (3) + root quat wxyz (4) + 29 joint angles (rad)
- CSV joint ordering: G1 29-DoF URDF chain order (0 joint-limit violations; the
  simulation BFS order produces ~470 violations per clip, so it is ruled out)
- default frame rate 30 fps (plausible speeds: fwd 0.97 m/s, bwd 0.73 m/s,
  clockwise yaw -1.04 rad/s; 50 fps would imply a 1.6 m/s walk)
- NPZ files are a 34-node retarget skeleton; only their 4-column foot_contacts
  (2 markers per foot) are used here.
"""

import numpy as np

# canonical joint ordering of the motion library = CSV (URDF chain) order
KIMODO_CSV_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

DEG = np.pi / 180.0
# joint limits (rad) from the USD audit (docs/g1_asset_audit.md)
JOINT_LIMITS = {
    "left_hip_pitch_joint": (-145 * DEG, 165 * DEG),
    "right_hip_pitch_joint": (-145 * DEG, 165 * DEG),
    "waist_yaw_joint": (-150 * DEG, 150 * DEG),
    "left_hip_roll_joint": (-30 * DEG, 170 * DEG),
    "right_hip_roll_joint": (-170 * DEG, 30 * DEG),
    "waist_roll_joint": (-29.8 * DEG, 29.8 * DEG),
    "left_hip_yaw_joint": (-158 * DEG, 158 * DEG),
    "right_hip_yaw_joint": (-158 * DEG, 158 * DEG),
    "waist_pitch_joint": (-29.8 * DEG, 29.8 * DEG),
    "left_knee_joint": (-5 * DEG, 165 * DEG),
    "right_knee_joint": (-5 * DEG, 165 * DEG),
    "left_shoulder_pitch_joint": (-177 * DEG, 153 * DEG),
    "right_shoulder_pitch_joint": (-177 * DEG, 153 * DEG),
    "left_ankle_pitch_joint": (-50 * DEG, 30 * DEG),
    "right_ankle_pitch_joint": (-50 * DEG, 30 * DEG),
    "left_shoulder_roll_joint": (-91 * DEG, 129 * DEG),
    "right_shoulder_roll_joint": (-129 * DEG, 91 * DEG),
    "left_ankle_roll_joint": (-15 * DEG, 15 * DEG),
    "right_ankle_roll_joint": (-15 * DEG, 15 * DEG),
    "left_shoulder_yaw_joint": (-150 * DEG, 150 * DEG),
    "right_shoulder_yaw_joint": (-150 * DEG, 150 * DEG),
    "left_elbow_joint": (-60 * DEG, 120 * DEG),
    "right_elbow_joint": (-60 * DEG, 120 * DEG),
    "left_wrist_roll_joint": (-113 * DEG, 113 * DEG),
    "right_wrist_roll_joint": (-113 * DEG, 113 * DEG),
    "left_wrist_pitch_joint": (-92.5 * DEG, 92.5 * DEG),
    "right_wrist_pitch_joint": (-92.5 * DEG, 92.5 * DEG),
    "left_wrist_yaw_joint": (-92.5 * DEG, 92.5 * DEG),
    "right_wrist_yaw_joint": (-92.5 * DEG, 92.5 * DEG),
}


# ---------------------------------------------------------------------
# quaternion helpers (w-first convention throughout)


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world-frame vectors v into the frame described by quaternion q."""
    v_quat = np.concatenate([np.zeros_like(v[..., :1]), v], axis=-1)
    out = quat_mul(quat_mul(quat_conj(q), v_quat), q)
    return out[..., 1:]


def quat_to_yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """Axis-angle vectors from w-first quaternions (angle * axis)."""
    q = np.where(q[..., :1] < 0.0, -q, q)  # shortest arc
    sin_half = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(sin_half, q[..., :1])
    axis = np.divide(q[..., 1:], sin_half, out=np.zeros_like(q[..., 1:]), where=sin_half > 1e-9)
    return angle * axis


def body_angular_velocity(quat_wxyz: np.ndarray, fps: float) -> np.ndarray:
    """Body-frame angular velocity [T,3] from a quaternion trajectory (backward diff, first repeated)."""
    q_t, q_next = quat_wxyz[:-1], quat_wxyz[1:]
    q_rel_body = quat_mul(quat_conj(q_t), q_next)  # rotation expressed in the body frame
    omega = quat_to_axis_angle(q_rel_body) * fps
    return np.concatenate([omega[:1], omega], axis=0)
