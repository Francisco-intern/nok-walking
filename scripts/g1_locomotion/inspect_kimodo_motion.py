"""Inspect Kimodo-generated G1 motion files (.csv and .npz).

Prints format, shapes, dtypes, frame statistics, quaternion convention checks,
joint-limit compliance under candidate joint orderings, root velocity / yaw-rate
statistics under candidate frame rates, and discontinuity checks.

CSV and NPZ are inspected independently — they are NOT the same data:
- CSV: [T, 36] = root position (3) + root quaternion (4) + 29 joint angles, no header.
- NPZ: 34-node skeleton (positions + global/local rotation matrices + root positions +
  4-point foot contacts) — a retargeting-source representation, not G1 joint angles.

Run with plain python (numpy only):

    python scripts/g1_locomotion/inspect_kimodo_motion.py [--dir PATH | --file PATH]
"""

import argparse
import glob
import os

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DIR = os.path.join(
    PROJECT_ROOT,
    "source/G1Walking/G1Walking/tasks/manager_based/velocity_motion_prior/assets/motion_data",
)

# Candidate frame rates: Kimodo does not store fps in these files.
CANDIDATE_FPS = [30.0, 50.0]

# ---------------------------------------------------------------------
# Candidate 29-joint orderings for the CSV columns 7:36.
# "urdf": G1 29-DoF URDF chain order (left leg, right leg, waist, left arm, right arm).
# "sim_bfs": PhysX breadth-first simulation order (interleaved left/right + waist).
# Joint limits (rad) from the USD audit (docs/g1_asset_audit.md).

URDF_ORDER = [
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

SIM_BFS_ORDER = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]

DEG = np.pi / 180.0
JOINT_LIMITS = {  # rad, from the USD audit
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


def quat_to_yaw(q_wxyz: np.ndarray) -> np.ndarray:
    """Yaw (rad) from [T,4] w-first quaternions."""
    w, x, y, z = q_wxyz.T
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def unwrap(a: np.ndarray) -> np.ndarray:
    return np.unwrap(a)


def check_limits(joints: np.ndarray, order: list[str]) -> tuple[int, list[str]]:
    """Count frames*joints outside limits; list offending joints."""
    violations = 0
    offenders = []
    for j, name in enumerate(order):
        lo, hi = JOINT_LIMITS[name]
        bad = int(np.sum((joints[:, j] < lo - 1e-6) | (joints[:, j] > hi + 1e-6)))
        if bad:
            violations += bad
            offenders.append(f"{name} ({bad} frames, range [{joints[:, j].min():+.3f},{joints[:, j].max():+.3f}])")
    return violations, offenders


def inspect_csv(path: str):
    print(f"\n{'=' * 88}\nCSV: {path}")
    data = np.loadtxt(path, delimiter=",")
    T, C = data.shape
    print(f"format: headerless CSV, shape ({T}, {C}), dtype float64 (parsed)")
    if C != 36:
        print(f"  !! expected 36 columns (3 root pos + 4 quat + 29 joints), got {C} — layout unknown")
        return
    root_pos, quat, joints = data[:, 0:3], data[:, 3:7], data[:, 7:36]
    print(f"frames: {T} | duration: " + " | ".join(f"{T / f:.2f}s @ {f:g}fps" for f in CANDIDATE_FPS))
    print(f"finite values: {'OK' if np.isfinite(data).all() else 'FAIL — NaN/inf present'}")

    # quaternion convention
    norms = np.linalg.norm(quat, axis=1)
    first_is_w = np.abs(quat[:, 0]).mean() > np.abs(quat[:, 3]).mean()
    print(f"root fields: pos cols 0:3 (z mean {root_pos[:, 2].mean():.3f} m), quat cols 3:7")
    print(f"quat norm: mean {norms.mean():.6f} (min {norms.min():.6f}) -> {'unit' if abs(norms.mean() - 1) < 1e-3 else 'NOT unit'}")
    print(f"quat ordering: |q0|mean={np.abs(quat[:, 0]).mean():.3f} |q3|mean={np.abs(quat[:, 3]).mean():.3f} -> likely {'wxyz (w first)' if first_is_w else 'xyzw (w last)'}")

    # joint ordering candidates vs limits
    print("joint-limit check for candidate orderings (columns 7:36 assumed radians):")
    for label, order in [("urdf-chain", URDF_ORDER), ("sim-bfs", SIM_BFS_ORDER)]:
        v, off = check_limits(joints, order)
        print(f"  {label:<12} violations: {v}")
        for o in off[:6]:
            print(f"      {o}")

    # root velocity statistics per fps candidate
    q = quat if first_is_w else np.roll(quat, 1, axis=1)
    yaw = unwrap(quat_to_yaw(q))
    for fps in CANDIDATE_FPS:
        vel = np.diff(root_pos, axis=0) * fps
        yaw_rate = np.diff(yaw) * fps
        speed = np.linalg.norm(vel[:, :2], axis=1)
        # heading-frame forward velocity: project world velocity onto the yaw direction
        c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
        vx_body = c * vel[:, 0] + s * vel[:, 1]
        vy_body = -s * vel[:, 0] + c * vel[:, 1]
        print(
            f"assuming {fps:g} fps: planar speed mean {speed.mean():.3f} m/s | "
            f"body vx mean {vx_body.mean():+.3f} vy mean {vy_body.mean():+.3f} m/s | "
            f"yaw-rate mean {yaw_rate.mean():+.3f} (max |{np.abs(yaw_rate).max():.3f}|) rad/s"
        )

    # discontinuities and looping
    dj = np.abs(np.diff(joints, axis=0)).max()
    dp = np.linalg.norm(np.diff(root_pos, axis=0), axis=1).max()
    loop_gap = np.abs(joints[-1] - joints[0]).max()
    print(f"discontinuities: max per-frame joint delta {dj:.4f} rad, max root step {dp:.4f} m")
    print(f"loop continuity: max |last-first| joint gap {loop_gap:.4f} rad (root offset {np.linalg.norm(root_pos[-1] - root_pos[0]):.3f} m)")
    print("contact data: none in CSV")


def inspect_npz(path: str):
    print(f"\n{'=' * 88}\nNPZ: {path}")
    d = np.load(path, allow_pickle=True)
    print(f"format: numpy npz | keys: {d.files}")
    for k in d.files:
        arr = d[k]
        print(f"  {k:<16} shape {str(arr.shape):<18} dtype {arr.dtype}")
        if not np.issubdtype(arr.dtype, np.bool_) and not np.isfinite(arr).all():
            print(f"    !! non-finite values in {k}")
    if "posed_joints" in d.files:
        T, N, _ = d["posed_joints"].shape
        print(f"frames: {T}, skeleton nodes: {N} (34-node retarget skeleton — NOT G1 joint angles)")
        print("frame rate: not stored | joint ordering/names: not stored")
    if "foot_contacts" in d.files:
        fc = d["foot_contacts"]
        print(f"contact data: foot_contacts {fc.shape} bool, per-frame contact ratio {fc.mean(axis=0)}")
        both_air = (~fc.any(axis=1)).mean()
        print(f"  frames with no contact at all: {both_air * 100:.1f}% (plausibility: should be small for walking)")
    if "root_positions" in d.files and "posed_joints" in d.files:
        rp = d["root_positions"]
        print(f"root_positions z mean {rp[:, 2].mean():.3f} m, planar path length {np.linalg.norm(np.diff(rp[:, :2], axis=0), axis=1).sum():.2f} m")
    if "global_rot_mats" in d.files:
        R = d["global_rot_mats"][:, 0]
        det = np.linalg.det(R)
        print(f"root rotation matrices: det mean {det.mean():.4f} ({'valid rotations' if np.allclose(det, 1, atol=1e-3) else 'INVALID'})")
    print("note: NPZ is a skeleton representation; use CSV for G1 joint angles.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=DEFAULT_DIR, help="directory containing motion files")
    parser.add_argument("--file", default=None, help="inspect a single file instead")
    args = parser.parse_args()

    files = [args.file] if args.file else sorted(glob.glob(os.path.join(args.dir, "*.csv")) + glob.glob(os.path.join(args.dir, "*.npz")))
    if not files:
        raise SystemExit(f"no .csv/.npz files found in {args.dir}")
    for f in files:
        if f.endswith(".csv"):
            inspect_csv(f)
        elif f.endswith(".npz"):
            inspect_npz(f)


if __name__ == "__main__":
    main()
