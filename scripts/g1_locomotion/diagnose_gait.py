"""Gait forensics for a trained (or zero-action) policy.

Reports what the robot actually does — stepping events, air times, strides, support
phases, joint posture vs default, base stability, action statistics — instead of
inferring behavior from reward curves.

    # diagnose the latest checkpoint
    python scripts/g1_locomotion/diagnose_gait.py --num_envs 32 --headless

    # diagnose a specific checkpoint
    python scripts/g1_locomotion/diagnose_gait.py --headless \
        --checkpoint logs/rsl_rl/g1_velocity_motion_prior_flat/<run>/model_<n>.pt

    # zero-action plant baseline (no policy: does the robot even stand?)
    python scripts/g1_locomotion/diagnose_gait.py --zero --headless

Environments are NOT reset between command phases, so each phase transition also
exercises command switching. Falls mid-phase reset that env (counted + timed).
Outputs: console report, <out>/gait_diagnosis.npz, optional --plots PNGs.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(SCRIPT_DIR, "..", "rsl_rl"))
import cli_args  # isort: skip  # noqa: E402

parser = argparse.ArgumentParser(description="Gait diagnosis for the G1 velocity policy.")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--task", type=str, default="G1-Velocity-MotionPrior-Flat-Play-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--zero", action="store_true", help="zero-action plant baseline instead of a policy")
parser.add_argument("--seconds", type=float, default=8.0, help="seconds per command phase")
parser.add_argument("--command", type=float, nargs=3, default=None, metavar=("VX", "VY", "WZ"),
                    help="diagnose a single command instead of the default set")
parser.add_argument("--out", type=str, default=None, help="output dir (default: checkpoint dir or scratch)")
parser.add_argument("--plots", action="store_true", help="save PNG plots (contact raster, traces)")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import importlib.metadata as metadata  # noqa: E402
import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.assets import retrieve_file_path  # noqa: E402

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
    handle_deprecated_rsl_rl_checkpoint,
)

RSL_RL_VERSION = metadata.version("rsl-rl-lib")

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import G1Walking.tasks  # noqa: F401, E402

FEET_REGEX = ".*_ankle_roll_link"
NOMINAL_BASE_HEIGHT = 0.74

DEFAULT_PHASES = [
    ("stand", (0.0, 0.0, 0.0)),
    ("fwd_0.4", (0.4, 0.0, 0.0)),
    ("fwd_0.8", (0.8, 0.0, 0.0)),
    ("yaw_1.0", (0.0, 0.0, 1.0)),
]

# joint groups reported with signed left/right deviation from default
LR_GROUPS = ["hip_roll", "hip_pitch", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]


def yaw_frame_xy(vec_xy_w: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame planar vectors into the base yaw frame."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    x = c * vec_xy_w[..., 0] + s * vec_xy_w[..., 1]
    y = -s * vec_xy_w[..., 0] + c * vec_xy_w[..., 1]
    return torch.stack([x, y], dim=-1)


class PhaseStats:
    """Accumulates per-step signals for one command phase and reduces to a report row."""

    def __init__(self, name, cmd, num_envs, dt, device):
        self.name, self.cmd, self.dt = name, torch.tensor(cmd, device=device), dt
        self.n = num_envs
        self.steps = 0
        # touchdown-event collections (python lists of floats)
        self.air_times, self.strides, self.step_widths, self.swing_apexes = [], [], [], []
        self.touchdowns = np.zeros(2)  # per foot L/R
        # per-step accumulators
        self.acc = {k: 0.0 for k in [
            "err_vx", "err_vy", "err_wz", "height", "height_sq", "tilt", "tilt_max",
            "grav_x", "grav_y",
            "double", "single", "flight", "slip", "act_abs", "act_sat", "act_rate",
        ]}
        self.joint_dev_sum = None  # [J] signed sum over steps+envs
        self.falls = 0
        self.fall_times = []
        self.term_causes = {}
        # trace buffers (env 0) for plots/npz
        self.tr = {k: [] for k in ["contact_L", "contact_R", "foot_z_L", "foot_z_R",
                                   "hip_roll_L", "hip_roll_R", "base_h", "vx_b"]}

    def mean(self, key):
        return self.acc[key] / max(self.steps, 1)


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.commands.base_velocity.debug_vis = False  # headless; commands are forced anyway
    agent_cfg = load_cfg_from_registry(args_cli.task, args_cli.agent)
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, RSL_RL_VERSION)
    env_cfg.seed = agent_cfg.seed

    # resolve policy
    resume_path = None
    if not args_cli.zero:
        if args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
            resume_path = get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO] diagnosing checkpoint: {resume_path}")
    else:
        print("[INFO] diagnosing ZERO-ACTION plant baseline (no policy)")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    if resume_path is not None:
        from rsl_rl.runners import OnPolicyRunner

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        resume_path = handle_deprecated_rsl_rl_checkpoint(resume_path, RSL_RL_VERSION)
        runner.load(resume_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
    else:
        policy = None

    raw = env.unwrapped
    device = raw.device
    robot = raw.scene["robot"]
    sensor = raw.scene.sensors["contact_forces"]
    feet_sensor_ids, feet_sensor_names = sensor.find_bodies(FEET_REGEX)
    feet_body_ids, feet_body_names = robot.find_bodies(FEET_REGEX)
    assert feet_sensor_names == feet_body_names, (feet_sensor_names, feet_body_names)
    # order [left, right]
    lr = [i for n in ("left", "right") for i, name in enumerate(feet_body_names) if name.startswith(n)]
    feet_sensor_ids = [feet_sensor_ids[i] for i in lr]
    feet_body_ids = [feet_body_ids[i] for i in lr]

    dt = raw.step_dt
    n = raw.num_envs
    steps_per_phase = int(args_cli.seconds / dt)
    cmd_term = raw.command_manager.get_term("base_velocity")
    action_dim = raw.action_manager.total_action_dim
    term_names = list(raw.termination_manager.active_terms)

    # joint bookkeeping
    joint_names = robot.joint_names
    default_jpos = robot.data.default_joint_pos[0]
    lr_group_ids = {
        g: (joint_names.index(f"left_{g}_joint"), joint_names.index(f"right_{g}_joint")) for g in LR_GROUPS
    }
    waist_ids = [joint_names.index(f"waist_{a}_joint") for a in ("yaw", "roll", "pitch")]

    # spawn sanity: feet height above ground right after reset
    obs = env.get_observations()
    ground_z = raw.scene.env_origins[:, 2]
    feet_z0 = (robot.data.body_pos_w[:, feet_body_ids, 2] - ground_z.unsqueeze(1)).mean().item()
    print(f"[INFO] feet height above ground at spawn: {feet_z0:.4f} m (sole offset included)")
    # static balance at spawn: whole-body CoM offset from the ankle midpoint, in the
    # base yaw frame (x forward). Positive x = CoM in front of the ankles.
    masses = robot.root_physx_view.get_masses().to(device)
    com_pos = getattr(robot.data, "body_com_pos_w", robot.data.body_pos_w)
    com_w = (com_pos * masses.unsqueeze(-1)).sum(dim=1) / masses.sum(dim=1, keepdim=True)
    ankle_mid_w = robot.data.body_pos_w[:, feet_body_ids, :2].mean(dim=1)
    yaw0 = torch.atan2(
        2.0 * (robot.data.root_quat_w[:, 0] * robot.data.root_quat_w[:, 3]
               + robot.data.root_quat_w[:, 1] * robot.data.root_quat_w[:, 2]),
        1.0 - 2.0 * (robot.data.root_quat_w[:, 2] ** 2 + robot.data.root_quat_w[:, 3] ** 2),
    )
    com_off = yaw_frame_xy(com_w[:, :2] - ankle_mid_w, yaw0).mean(dim=0)
    print(f"[INFO] spawn CoM offset from ankle midpoint (base frame): "
          f"x {com_off[0].item():+.4f} m, y {com_off[1].item():+.4f} m | total mass {masses.sum(dim=1).mean().item():.2f} kg")

    phases = [("cmd", tuple(args_cli.command))] if args_cli.command else DEFAULT_PHASES
    zero_actions = torch.zeros(n, action_dim, device=device)
    prev_action = torch.zeros_like(zero_actions)
    have_prev_action = False

    # per-env event state
    prev_td_pos = torch.zeros(n, 2, 2, device=device)  # last touchdown xy per foot
    prev_td_valid = torch.zeros(n, 2, dtype=torch.bool, device=device)
    swing_apex = torch.zeros(n, 2, device=device)
    steps_alive = torch.zeros(n, device=device)

    results: list[PhaseStats] = []
    with torch.inference_mode():
        for phase_name, cmd in phases:
            st = PhaseStats(phase_name, cmd, n, dt, device)
            cmd_t = st.cmd
            is_standing = float(cmd_t.abs().max()) < 1e-6
            joint_dev_sum = torch.zeros(robot.num_joints, device=device)

            for _ in range(steps_per_phase):
                cmd_term.vel_command_b[:] = cmd_t
                cmd_term.is_standing_env[:] = is_standing
                actions = policy(obs) if policy is not None else zero_actions
                obs, _, dones, _ = env.step(actions)
                if policy is not None:
                    policy.reset(dones)
                cmd_term.vel_command_b[:] = cmd_t

                st.steps += 1
                steps_alive += 1

                # contacts and touchdown events
                in_contact = sensor.data.current_contact_time[:, feet_sensor_ids] > 0.0
                first_contact = sensor.compute_first_contact(dt)[:, feet_sensor_ids]
                last_air = sensor.data.last_air_time[:, feet_sensor_ids]
                foot_pos_w = robot.data.body_pos_w[:, feet_body_ids]
                foot_z = foot_pos_w[:, :, 2] - ground_z.unsqueeze(1)
                yaw = torch.atan2(
                    2.0 * (robot.data.root_quat_w[:, 0] * robot.data.root_quat_w[:, 3]
                           + robot.data.root_quat_w[:, 1] * robot.data.root_quat_w[:, 2]),
                    1.0 - 2.0 * (robot.data.root_quat_w[:, 2] ** 2 + robot.data.root_quat_w[:, 3] ** 2),
                )

                # swing apex tracking (max height while airborne)
                swing_apex = torch.where(in_contact, torch.zeros_like(swing_apex),
                                         torch.maximum(swing_apex, foot_z))

                td = first_contact & prev_td_valid  # touchdowns with a previous reference
                if first_contact.any():
                    fc = first_contact
                    st.touchdowns += fc.sum(dim=0).cpu().numpy()
                    st.air_times.extend(last_air[fc].cpu().tolist())
                    st.swing_apexes.extend(swing_apex[fc].clamp(min=0).cpu().tolist())
                    if td.any():
                        disp_w = foot_pos_w[:, :, :2] - prev_td_pos
                        disp_b = yaw_frame_xy(disp_w, yaw.unsqueeze(1))
                        st.strides.extend(disp_b[td].norm(dim=-1).cpu().tolist())
                    # step width at any touchdown: lateral separation of the feet in yaw frame
                    sep_w = foot_pos_w[:, 0, :2] - foot_pos_w[:, 1, :2]
                    sep_b = yaw_frame_xy(sep_w, yaw)
                    st.step_widths.extend(sep_b[fc.any(dim=1), 1].abs().cpu().tolist())
                    prev_td_pos[fc] = foot_pos_w[:, :, :2][fc]
                    prev_td_valid |= fc

                # support phases
                n_contact = in_contact.sum(dim=1)
                st.acc["double"] += (n_contact == 2).float().mean().item()
                st.acc["single"] += (n_contact == 1).float().mean().item()
                st.acc["flight"] += (n_contact == 0).float().mean().item()

                # slip: planar foot speed while in contact
                foot_speed = robot.data.body_lin_vel_w[:, feet_body_ids, :2].norm(dim=-1)
                st.acc["slip"] += (foot_speed * in_contact.float()).sum(dim=1).mean().item() * dt

                # base + tracking
                v_b = robot.data.root_lin_vel_b
                st.acc["err_vx"] += (cmd_t[0] - v_b[:, 0]).abs().mean().item()
                st.acc["err_vy"] += (cmd_t[1] - v_b[:, 1]).abs().mean().item()
                st.acc["err_wz"] += (cmd_t[2] - robot.data.root_ang_vel_b[:, 2]).abs().mean().item()
                h = robot.data.root_pos_w[:, 2] - ground_z
                st.acc["height"] += h.mean().item()
                st.acc["height_sq"] += (h**2).mean().item()
                tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
                st.acc["tilt"] += tilt.mean().item()
                st.acc["tilt_max"] = max(st.acc["tilt_max"], tilt.max().item())
                # signed lean direction: gravity components in the base frame
                st.acc["grav_x"] += robot.data.projected_gravity_b[:, 0].mean().item()
                st.acc["grav_y"] += robot.data.projected_gravity_b[:, 1].mean().item()

                # actions
                st.acc["act_abs"] += actions.abs().mean().item()
                st.acc["act_sat"] += (actions.abs() > 1.0).float().mean().item()
                if have_prev_action:
                    st.acc["act_rate"] += (actions - prev_action).abs().mean().item()
                prev_action = actions.clone()
                have_prev_action = True

                # posture deviation
                joint_dev_sum += (robot.data.joint_pos - default_jpos.unsqueeze(0)).mean(dim=0)

                # falls + causes (non-timeout terminations)
                terminated = raw.termination_manager.terminated
                if terminated.any():
                    st.falls += int(terminated.sum().item())
                    st.fall_times.extend((steps_alive[terminated] * dt).cpu().tolist())
                    for tn in term_names:
                        if tn == "time_out":
                            continue
                        cnt = int((raw.termination_manager.get_term(tn) & terminated).sum().item())
                        if cnt:
                            st.term_causes[tn] = st.term_causes.get(tn, 0) + cnt
                if dones.any():
                    d = dones.flatten().bool()
                    steps_alive[d] = 0.0
                    prev_td_valid[d] = False
                    swing_apex[d] = 0.0

                # env-0 traces
                st.tr["contact_L"].append(float(in_contact[0, 0]))
                st.tr["contact_R"].append(float(in_contact[0, 1]))
                st.tr["foot_z_L"].append(float(foot_z[0, 0]))
                st.tr["foot_z_R"].append(float(foot_z[0, 1]))
                st.tr["hip_roll_L"].append(float(robot.data.joint_pos[0, lr_group_ids["hip_roll"][0]]))
                st.tr["hip_roll_R"].append(float(robot.data.joint_pos[0, lr_group_ids["hip_roll"][1]]))
                st.tr["base_h"].append(float(h[0]))
                st.tr["vx_b"].append(float(v_b[0, 0]))

            st.joint_dev_sum = (joint_dev_sum / st.steps).cpu().numpy()
            results.append(st)

    # ------------------------------------------------------------------ report
    src = "ZERO-ACTION" if policy is None else os.path.basename(resume_path)
    print(f"\n{'=' * 78}\nGAIT DIAGNOSIS — {src} | {n} envs | {args_cli.seconds:g}s per phase\n{'=' * 78}")
    for st in results:
        dur = st.steps * dt
        cad = st.touchdowns.sum() / (n * dur)
        p = lambda v: f"{v:.3f}"
        q = lambda arr, f=np.mean: (f"{f(arr):.3f}" if len(arr) else "  -  ")
        print(f"\n--- {st.name}  cmd=({st.cmd[0]:+.2f}, {st.cmd[1]:+.2f}, {st.cmd[2]:+.2f}) ---")
        print(f"tracking err  vx {p(st.mean('err_vx'))}  vy {p(st.mean('err_vy'))}  wz {p(st.mean('err_wz'))}")
        print(f"stepping      touchdowns L/R {st.touchdowns[0] / n:.1f}/{st.touchdowns[1] / n:.1f} per env"
              f" | cadence {cad:.2f} steps/s"
              f" | air time mean/p50/max {q(st.air_times)}/{q(st.air_times, np.median)}/{q(st.air_times, np.max)} s")
        print(f"stride        length {q(st.strides)} m | step width {q(st.step_widths)} m"
              f" | swing apex {q(st.swing_apexes)} m")
        print(f"support       double {st.mean('double') * 100:.0f}% | single {st.mean('single') * 100:.0f}%"
              f" | flight {st.mean('flight') * 100:.0f}% | slip {st.acc['slip']:.3f} m")
        hm = st.mean("height")
        hstd = math.sqrt(max(st.mean("height_sq") - hm**2, 0.0))
        lean = "fwd" if st.mean("grav_x") > 0 else "back"  # forward lean -> +g_x in base frame
        print(f"base          height {hm:.3f}±{hstd:.3f} m (nominal {NOMINAL_BASE_HEIGHT})"
              f" | tilt mean {math.degrees(st.mean('tilt')):.1f}° max {math.degrees(st.acc['tilt_max']):.1f}°"
              f" | lean grav_xy ({st.mean('grav_x'):+.3f}, {st.mean('grav_y'):+.3f}) ~{lean}")
        print(f"actions       |a| {p(st.mean('act_abs'))} | sat(|a|>1) {st.mean('act_sat') * 100:.1f}%"
              f" | rate {p(st.acc['act_rate'] / max(st.steps - 1, 1))}")
        devs = "  ".join(
            f"{g} L{st.joint_dev_sum[lr_group_ids[g][0]]:+.2f}/R{st.joint_dev_sum[lr_group_ids[g][1]]:+.2f}"
            for g in LR_GROUPS
        )
        waist = "/".join(f"{st.joint_dev_sum[i]:+.2f}" for i in waist_ids)
        print(f"posture dev   {devs}  waist(y/r/p) {waist}")
        ft = f", mean time-to-fall {np.mean(st.fall_times):.2f}s" if st.fall_times else ""
        print(f"stability     falls {st.falls} ({st.falls / max(n * dur, 1e-6) * 60:.1f}/env-min){ft}"
              f" | causes {st.term_causes if st.term_causes else '{}'}")

    # ------------------------------------------------------------------ save
    out_dir = args_cli.out or (os.path.dirname(resume_path) if resume_path else os.path.join("logs", "gait_diagnosis"))
    os.makedirs(out_dir, exist_ok=True)
    payload = {"source": src, "feet_z_spawn": feet_z0, "dt": dt}
    for st in results:
        pre = f"{st.name}/"
        payload[pre + "cmd"] = st.cmd.cpu().numpy()
        payload[pre + "touchdowns_lr"] = st.touchdowns
        for k in ["air_times", "strides", "step_widths", "swing_apexes", "fall_times"]:
            payload[pre + k] = np.array(getattr(st, k), dtype=np.float32)
        payload[pre + "joint_dev"] = st.joint_dev_sum
        payload[pre + "means"] = np.array([st.mean(k) for k in st.acc], dtype=np.float32)
        payload[pre + "mean_keys"] = np.array(list(st.acc.keys()))
        for k, v in st.tr.items():
            payload[pre + "trace_" + k] = np.array(v, dtype=np.float32)
    npz_path = os.path.join(out_dir, "gait_diagnosis.npz")
    np.savez(npz_path, **payload, joint_names=np.array(joint_names))
    print(f"\n[INFO] wrote {npz_path}")

    if args_cli.plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for st in results:
            t = np.arange(st.steps) * dt
            fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
            axes[0].step(t, st.tr["contact_L"], label="L", where="post")
            axes[0].step(t, np.array(st.tr["contact_R"]) * 0.9, label="R", where="post")
            axes[0].set_ylabel("contact")
            axes[0].legend(loc="upper right")
            axes[1].plot(t, st.tr["foot_z_L"], label="L")
            axes[1].plot(t, st.tr["foot_z_R"], label="R")
            axes[1].set_ylabel("foot z [m]")
            axes[2].plot(t, st.tr["hip_roll_L"], label="L")
            axes[2].plot(t, st.tr["hip_roll_R"], label="R")
            axes[2].set_ylabel("hip roll [rad]")
            axes[3].plot(t, st.tr["base_h"], label="height")
            axes[3].plot(t, st.tr["vx_b"], label="vx_b")
            axes[3].set_ylabel("base")
            axes[3].set_xlabel("t [s]")
            axes[3].legend(loc="upper right")
            fig.suptitle(f"{src} — {st.name} (env 0)")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"gait_{st.name}.png"), dpi=120)
            plt.close(fig)
        print(f"[INFO] wrote plots to {out_dir}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
