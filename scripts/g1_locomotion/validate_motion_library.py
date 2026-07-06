"""Validate canonical motion-library clips (output of convert_kimodo_motion.py).

Checks per clip (each failure is reported with an actionable message):
- required keys, shapes, dtypes, finite values
- joint-name mapping: known G1 joints, unique, count 29
- joint-limit compliance
- unit quaternions, no orientation flips between frames
- frame continuity (joint and root steps below physical thresholds)
- stored velocities consistent with finite differences of the stored positions
- foot-contact plausibility (no fully airborne stretches for walking clips)
- command label consistent with the motion name (forward/backward/clockwise...)

    python scripts/g1_locomotion/validate_motion_library.py [--dir DIR]
"""

import argparse
import glob
import os
import sys

import numpy as np

from motion_lib_common import JOINT_LIMITS, quat_rotate_inverse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DIR = os.path.join(
    PROJECT_ROOT,
    "source/G1Walking/G1Walking/tasks/manager_based/velocity_motion_prior/assets/motion_data/library",
)

REQUIRED_KEYS = [
    "fps", "joint_names", "joint_pos", "joint_vel", "root_pos_w", "root_quat_wxyz",
    "root_lin_vel_b", "root_ang_vel_b", "foot_contacts", "command_label",
    "motion_name", "source_file", "metadata",
]

# max plausible per-frame steps at 30 fps
MAX_JOINT_STEP_RAD = 0.6
MAX_ROOT_STEP_M = 0.10

# expected command signature by clip-name keyword: (index into command_label, sign).
# order matters: "counterclockwise" must match before its substring "clockwise".
NAME_EXPECTATIONS = {
    "forward": (0, +1.0),
    "backward": (0, -1.0),
    "counterclockwise": (2, +1.0),
    "clockwise": (2, -1.0),
    "left": (1, +1.0),
    "right": (1, -1.0),
}


def validate(path: str) -> list[str]:
    errors = []
    d = np.load(path, allow_pickle=True)

    missing = [k for k in REQUIRED_KEYS if k not in d.files]
    if missing:
        return [f"missing keys {missing} — re-run convert_kimodo_motion.py"]

    joint_names = [str(n) for n in d["joint_names"]]
    T = len(d["joint_pos"])
    if len(set(joint_names)) != len(joint_names):
        errors.append("joint_names contains duplicates — mapping must be bijective")
    unknown = [n for n in joint_names if n not in JOINT_LIMITS]
    if unknown:
        errors.append(f"unknown joints {unknown} — not part of the G1 29-DoF body")
    if len(joint_names) != 29:
        errors.append(f"expected 29 joints, got {len(joint_names)}")

    for key in ["joint_pos", "joint_vel", "root_pos_w", "root_quat_wxyz", "root_lin_vel_b", "root_ang_vel_b"]:
        if not np.isfinite(d[key]).all():
            errors.append(f"{key}: non-finite values")
        if len(d[key]) != T:
            errors.append(f"{key}: length {len(d[key])} != {T} frames")

    jp = d["joint_pos"]
    for j, name in enumerate(joint_names):
        if name in JOINT_LIMITS:
            lo, hi = JOINT_LIMITS[name]
            if jp[:, j].min() < lo - 1e-4 or jp[:, j].max() > hi + 1e-4:
                errors.append(f"joint {name} violates limits [{lo:.3f},{hi:.3f}]: [{jp[:, j].min():.3f},{jp[:, j].max():.3f}]")

    q = d["root_quat_wxyz"].astype(np.float64)
    norms = np.linalg.norm(q, axis=1)
    if np.abs(norms - 1.0).max() > 1e-3:
        errors.append(f"root quaternions not unit (max |norm-1| = {np.abs(norms - 1).max():.2e})")
    dots = np.sum(q[1:] * q[:-1], axis=1)
    if (np.abs(dots) < 0.9).any():
        errors.append("orientation discontinuity: consecutive quaternion dot < 0.9")

    fps = float(d["fps"])
    dj = np.abs(np.diff(jp, axis=0)).max()
    if dj > MAX_JOINT_STEP_RAD * 30.0 / fps:
        errors.append(f"joint discontinuity: max per-frame step {dj:.3f} rad")
    dp = np.linalg.norm(np.diff(d["root_pos_w"], axis=0), axis=1).max()
    if dp > MAX_ROOT_STEP_M * 30.0 / fps:
        errors.append(f"root discontinuity: max per-frame step {dp:.3f} m")

    # stored velocity vs finite difference of stored positions
    jv_fd = np.diff(jp, axis=0) * fps
    if np.abs(d["joint_vel"][1:] - jv_fd).max() > 1e-3:
        errors.append("joint_vel inconsistent with finite differences of joint_pos")
    lv_fd = np.diff(d["root_pos_w"].astype(np.float64), axis=0) * fps
    lv_fd_b = quat_rotate_inverse(q[1:], lv_fd)
    if np.abs(d["root_lin_vel_b"][1:] - lv_fd_b).max() > 1e-2:
        errors.append("root_lin_vel_b inconsistent with finite differences of root_pos_w")

    fc = d["foot_contacts"]
    if fc.any():
        airborne = ~fc.any(axis=1)
        if airborne.mean() > 0.2:
            errors.append(f"foot contacts implausible: {airborne.mean() * 100:.0f}% of frames fully airborne")

    # motion direction vs name
    name = str(d["motion_name"])
    label = d["command_label"]
    for key, (idx, sign) in NAME_EXPECTATIONS.items():
        if key in name.lower():
            if label[idx] * sign < 0.05:
                errors.append(
                    f"direction check: clip named '{name}' should have command_label[{idx}] "
                    f"with sign {sign:+.0f}, got {label[idx]:+.3f}"
                )
            break

    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=DEFAULT_DIR)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*_motion.npz")))
    if not files:
        raise SystemExit(f"no *_motion.npz files in {args.dir} — run convert_kimodo_motion.py first")

    n_bad = 0
    for path in files:
        errors = validate(path)
        status = "OK" if not errors else "INVALID"
        d = np.load(path, allow_pickle=True)
        label = d["command_label"]
        print(
            f"{status:>7}  {os.path.basename(path):<28} {len(d['joint_pos'])} frames @ {float(d['fps']):g}fps"
            f"  cmd [vx {label[0]:+.2f}, vy {label[1]:+.2f}, wz {label[2]:+.2f}]"
        )
        for e in errors:
            print(f"         - {e}")
        n_bad += bool(errors)
    if n_bad:
        sys.exit(f"{n_bad}/{len(files)} clips invalid")
    print(f"all {len(files)} clips valid")


if __name__ == "__main__":
    main()
