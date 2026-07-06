"""Convert Kimodo G1 motion clips into the canonical motion-library format.

Input:  <name>.csv  (root pose + 29 joint angles, URDF chain order, verified by
        inspect_kimodo_motion.py) and optionally <name>.npz (retarget skeleton whose
        4-column foot_contacts are reduced to per-foot booleans).
Output: <out_dir>/<name>_motion.npz in the canonical format documented in
        docs/motion_library_format.md.

Joint angles are stored as-is (they ARE G1 joint angles in the G1 joint convention —
verified by 0 joint-limit violations). No action labels are fabricated: the library
holds reference *states* only, for AMP-style priors and evaluation metrics.

    python scripts/g1_locomotion/convert_kimodo_motion.py [--fps 30] [--out DIR]
"""

import argparse
import glob
import json
import os

import numpy as np

from motion_lib_common import (
    JOINT_LIMITS,
    KIMODO_CSV_JOINT_NAMES,
    body_angular_velocity,
    quat_rotate_inverse,
    quat_to_yaw,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOTION_DIR = os.path.join(
    PROJECT_ROOT,
    "source/G1Walking/G1Walking/tasks/manager_based/velocity_motion_prior/assets/motion_data",
)
DEFAULT_OUT = os.path.join(MOTION_DIR, "library")


def pair_foot_contacts(fc4: np.ndarray) -> tuple[np.ndarray, str]:
    """Reduce 4 contact markers to [T, 2] (left, right) per-foot contacts.

    The marker-to-foot assignment is not documented by Kimodo. Markers of the same foot
    are strongly correlated (heel/toe of one foot touch down together most of the time),
    so we pick the pairing (01|23 vs 02|13) with the higher within-pair agreement.
    """
    agree = lambda a, b: float((fc4[:, a] == fc4[:, b]).mean())
    pairing_01_23 = agree(0, 1) + agree(2, 3)
    pairing_02_13 = agree(0, 2) + agree(1, 3)
    if pairing_01_23 >= pairing_02_13:
        pairs, label = ((0, 1), (2, 3)), "pairs(0,1)(2,3)"
    else:
        pairs, label = ((0, 2), (1, 3)), "pairs(0,2)(1,3)"
    feet = np.stack([fc4[:, p[0]] | fc4[:, p[1]] for p in pairs], axis=1)
    return feet, label


def convert_clip(csv_path: str, fps: float, out_dir: str) -> str:
    name = os.path.splitext(os.path.basename(csv_path))[0]
    data = np.loadtxt(csv_path, delimiter=",")
    if data.ndim != 2 or data.shape[1] != 36:
        raise ValueError(f"{csv_path}: expected [T,36] CSV, got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError(f"{csv_path}: non-finite values")

    root_pos_w = data[:, 0:3].astype(np.float32)
    root_quat_wxyz = data[:, 3:7].astype(np.float64)
    root_quat_wxyz /= np.linalg.norm(root_quat_wxyz, axis=1, keepdims=True)
    joint_pos = data[:, 7:36].astype(np.float32)

    # joint-limit compliance (hard requirement — wrong ordering/units would fail here)
    for j, jname in enumerate(KIMODO_CSV_JOINT_NAMES):
        lo, hi = JOINT_LIMITS[jname]
        if joint_pos[:, j].min() < lo - 1e-4 or joint_pos[:, j].max() > hi + 1e-4:
            raise ValueError(
                f"{csv_path}: joint {jname} outside limits "
                f"[{joint_pos[:, j].min():.3f}, {joint_pos[:, j].max():.3f}] vs [{lo:.3f}, {hi:.3f}]"
            )

    # velocities (backward differences, first frame repeated)
    joint_vel = np.diff(joint_pos, axis=0) * fps
    joint_vel = np.concatenate([joint_vel[:1], joint_vel], axis=0).astype(np.float32)
    lin_vel_w = np.diff(root_pos_w.astype(np.float64), axis=0) * fps
    lin_vel_w = np.concatenate([lin_vel_w[:1], lin_vel_w], axis=0)
    root_lin_vel_b = quat_rotate_inverse(root_quat_wxyz, lin_vel_w).astype(np.float32)
    root_ang_vel_b = body_angular_velocity(root_quat_wxyz, fps).astype(np.float32)

    # foot contacts from the companion NPZ, if present
    npz_path = csv_path.replace(".csv", ".npz")
    contact_note = "unavailable"
    foot_contacts = np.zeros((len(data), 2), dtype=bool)
    if os.path.exists(npz_path):
        skel = np.load(npz_path, allow_pickle=True)
        if "foot_contacts" in skel.files and len(skel["foot_contacts"]) == len(data):
            foot_contacts, contact_note = pair_foot_contacts(skel["foot_contacts"])

    # command label: mean body-frame planar velocity and yaw rate over the clip
    command_label = np.array(
        [root_lin_vel_b[:, 0].mean(), root_lin_vel_b[:, 1].mean(), root_ang_vel_b[:, 2].mean()],
        dtype=np.float32,
    )

    yaw = np.unwrap(quat_to_yaw(root_quat_wxyz))
    metadata = {
        "source_format": "kimodo_csv_v1",
        "csv_layout": "root_pos(3) + root_quat_wxyz(4) + joint_pos(29, urdf_chain_order)",
        "fps_assumed": fps,
        "foot_contact_pairing": contact_note,
        "yaw_span_rad": float(yaw[-1] - yaw[0]),
        "planar_displacement_m": float(np.linalg.norm(root_pos_w[-1, :2] - root_pos_w[0, :2])),
        "mean_base_height_m": float(root_pos_w[:, 2].mean()),
    }

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}_motion.npz")
    np.savez(
        out_path,
        fps=np.float32(fps),
        joint_names=np.array(KIMODO_CSV_JOINT_NAMES),
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        root_pos_w=root_pos_w,
        root_quat_wxyz=root_quat_wxyz.astype(np.float32),
        root_lin_vel_b=root_lin_vel_b,
        root_ang_vel_b=root_ang_vel_b,
        foot_contacts=foot_contacts,
        command_label=command_label,
        motion_name=np.array(name),
        source_file=np.array(os.path.basename(csv_path)),
        metadata=np.array(json.dumps(metadata)),
    )
    print(
        f"converted {name}: {len(data)} frames @ {fps:g}fps | command_label "
        f"[vx {command_label[0]:+.3f}, vy {command_label[1]:+.3f}, wz {command_label[2]:+.3f}] | "
        f"contacts: {contact_note} -> {out_path}"
    )
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=MOTION_DIR, help="directory with Kimodo .csv clips")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory for the motion library")
    parser.add_argument("--fps", type=float, default=30.0, help="frame rate of the source clips")
    args = parser.parse_args()

    csvs = sorted(glob.glob(os.path.join(args.dir, "*.csv")))
    if not csvs:
        raise SystemExit(f"no .csv clips in {args.dir}")
    failures = 0
    for csv_path in csvs:
        try:
            convert_clip(csv_path, args.fps, args.out)
        except ValueError as exc:
            failures += 1
            print(f"REJECTED {csv_path}: {exc}")
    if failures:
        raise SystemExit(f"{failures} clip(s) rejected")


if __name__ == "__main__":
    main()
