"""Evaluate a trained policy over a fixed grid of velocity commands.

For each command the environments run WITHOUT resetting between commands, so the
transition into each new command measures command-switch settling behaviour. Reported
per command: tracking errors, standing drift, fall rate, foot slip, posture, action
statistics (magnitude / rate / jerk / saturation), and settling time.

Run (same launcher conventions as scripts/rsl_rl/play.py):

    python scripts/g1_locomotion/evaluate_command_grid.py \
        --task G1-Velocity-MotionPrior-Flat-Play-v0 --num_envs 64 --headless \
        [--checkpoint /path/to/model.pt] [--seconds_per_command 6.0]
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(SCRIPT_DIR, "..", "rsl_rl"))
import cli_args  # isort: skip  # noqa: E402

parser = argparse.ArgumentParser(description="Evaluate a policy over a command grid.")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--task", type=str, default="G1-Velocity-MotionPrior-Flat-Play-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seconds_per_command", type=float, default=6.0)
parser.add_argument("--settle_threshold", type=float, default=0.2, help="tracking error (m/s, rad/s) counted as settled")
parser.add_argument("--output", type=str, default=None, help="CSV output path (default: <checkpoint dir>/command_grid_eval.csv)")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import csv  # noqa: E402
import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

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

COMMAND_GRID = [
    [0.0, 0.0, 0.0],
    [0.2, 0.0, 0.0],
    [0.5, 0.0, 0.0],
    [0.8, 0.0, 0.0],
    [-0.2, 0.0, 0.0],
    [-0.5, 0.0, 0.0],
    [0.0, 0.2, 0.0],
    [0.0, -0.2, 0.0],
    [0.0, 0.0, 0.5],
    [0.0, 0.0, -0.5],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
    [0.5, 0.0, 0.5],
    [0.5, 0.0, -0.5],
    [0.3, 0.2, 0.3],
    [-0.3, -0.2, -0.3],
]

NOMINAL_BASE_HEIGHT = 0.74
FEET_REGEX = ".*_ankle_roll_link"


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.commands.base_velocity.debug_vis = False  # headless; commands are forced anyway
    agent_cfg = load_cfg_from_registry(args_cli.task, args_cli.agent)
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, RSL_RL_VERSION)
    env_cfg.seed = agent_cfg.seed

    # resolve checkpoint
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO] evaluating checkpoint: {resume_path}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    resume_path = handle_deprecated_rsl_rl_checkpoint(resume_path, RSL_RL_VERSION)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    raw_env = env.unwrapped
    device = raw_env.device
    robot = raw_env.scene["robot"]
    contact_sensor = raw_env.scene.sensors["contact_forces"]
    feet_ids, _ = contact_sensor.find_bodies(FEET_REGEX)
    feet_body_ids, _ = robot.find_bodies(FEET_REGEX)
    cmd_term = raw_env.command_manager.get_term("base_velocity")
    dt = raw_env.step_dt
    steps_per_cmd = int(args_cli.seconds_per_command / dt)
    settle_window = max(1, int(0.5 / dt))

    obs = env.get_observations()
    rows = []
    with torch.inference_mode():
        for cmd in COMMAND_GRID:
            cmd_t = torch.tensor(cmd, device=device, dtype=torch.float32)
            is_standing = float(cmd_t.abs().max()) < 1e-6
            start_pos = robot.data.root_pos_w[:, :2].clone()
            prev_action = None
            prev_rate = None
            m = {k: 0.0 for k in [
                "lin_err", "yaw_err", "tilt", "height_dev", "slip", "act_mag", "act_rate", "act_jerk", "act_sat"
            ]}
            falls = 0
            settled_steps = torch.zeros(raw_env.num_envs, device=device)
            settle_time = torch.full((raw_env.num_envs,), float("nan"), device=device)

            for step in range(steps_per_cmd):
                # force the command every step (overrides any internal resampling)
                cmd_term.vel_command_b[:] = cmd_t
                cmd_term.is_standing_env[:] = is_standing
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                policy.reset(dones)
                cmd_term.vel_command_b[:] = cmd_t  # keep command fixed through resets

                lin_err = torch.norm(cmd_t[:2] - robot.data.root_lin_vel_b[:, :2], dim=1)
                yaw_err = (cmd_t[2] - robot.data.root_ang_vel_b[:, 2]).abs()
                m["lin_err"] += lin_err.mean().item()
                m["yaw_err"] += yaw_err.mean().item()
                # tilt from projected gravity: 0 when perfectly upright
                m["tilt"] += torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)).mean().item()
                m["height_dev"] += (robot.data.root_pos_w[:, 2] - NOMINAL_BASE_HEIGHT).abs().mean().item()
                # foot slip: planar foot speed while in contact, integrated to distance
                contacts = contact_sensor.data.net_forces_w_history[:, :, feet_ids].norm(dim=-1).max(dim=1)[0] > 1.0
                foot_speed = robot.data.body_lin_vel_w[:, feet_body_ids, :2].norm(dim=-1)
                m["slip"] += (foot_speed * contacts.float()).sum(dim=1).mean().item() * dt
                # action statistics
                m["act_mag"] += actions.abs().mean().item()
                m["act_sat"] += (actions.abs() > 1.0).float().mean().item()
                if prev_action is not None:
                    rate = actions - prev_action
                    m["act_rate"] += rate.abs().mean().item()
                    if prev_rate is not None:
                        m["act_jerk"] += (rate - prev_rate).abs().mean().item()
                    prev_rate = rate.clone()
                prev_action = actions.clone()
                # falls: any non-timeout termination
                falls += int(raw_env.termination_manager.terminated.sum().item())
                # settling: sustained low tracking error
                ok = (lin_err < args_cli.settle_threshold) & (yaw_err < args_cli.settle_threshold)
                settled_steps = torch.where(ok, settled_steps + 1, torch.zeros_like(settled_steps))
                newly = (settled_steps == settle_window) & torch.isnan(settle_time)
                settle_time[newly] = (step + 1) * dt

            n = float(steps_per_cmd)
            drift = torch.norm(robot.data.root_pos_w[:, :2] - start_pos, dim=1).mean().item()
            settled_frac = torch.isfinite(settle_time).float().mean().item()
            rows.append({
                "vx": cmd[0], "vy": cmd[1], "wz": cmd[2],
                "lin_err": m["lin_err"] / n,
                "yaw_err": m["yaw_err"] / n,
                "drift_m": drift,
                "falls": falls,
                "fall_rate": falls / (raw_env.num_envs * args_cli.seconds_per_command),
                "tilt_rad": m["tilt"] / n,
                "height_dev_m": m["height_dev"] / n,
                "slip_m": m["slip"],
                "act_mag": m["act_mag"] / n,
                "act_rate": m["act_rate"] / max(n - 1, 1),
                "act_jerk": m["act_jerk"] / max(n - 2, 1),
                "act_sat": m["act_sat"] / n,
                "settle_s": float(torch.nanmean(settle_time).item()) if settled_frac > 0 else float("nan"),
                "settled_frac": settled_frac,
            })

    # report
    cols = list(rows[0].keys())
    widths = {c: max(len(c), 9) for c in cols}
    print("\ncommand-grid evaluation (" + os.path.basename(resume_path) + ")")
    print("  ".join(f"{c:>{widths[c]}}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]:>{widths[c]}.3f}" if isinstance(r[c], float) else f"{r[c]:>{widths[c]}}" for c in cols))

    out_path = args_cli.output or os.path.join(os.path.dirname(resume_path), "command_grid_eval.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[INFO] wrote {out_path}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
