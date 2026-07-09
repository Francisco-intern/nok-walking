# G1 command-conditioned locomotion

One policy tracks continuous body-frame commands `[vx, vy, yaw_rate]` on the 43-DoF
Unitree G1 (29 body DoF actuated, 14 three-finger-hand DoF excluded and held at
neutral): forward/backward/lateral walking, turning both ways, translation-while-turning,
smooth command transitions, and stable standing at `[0, 0, 0]`.

The policy has no notion of target heading — a deployment-layer proportional controller
(`velocity_motion_prior/mdp/heading_controller.py`) converts desired heading into
yaw-rate commands and sends `yaw_rate_cmd = 0` inside its deadband.

## Layout

```
source/G1Walking/G1Walking/tasks/manager_based/
  velocity_motion_prior/assets/G1/G1.py            G1_CFG (legacy manipulation) + G1_LOCOMOTION_CFG
  velocity_motion_prior/assets/motion_data/        Kimodo clips (.csv/.npz) + library/ (canonical)
  velocity_motion_prior/
    velocity_motion_prior_env_cfg.py   G1-Velocity-MotionPrior-Flat-v0 / -Play-v0
    mdp/{commands,rewards,curriculum,events,heading_controller}.py
    agents/rsl_rl_ppo_cfg.py           feedforward + recurrent (LSTM) runners
    agents/skrl_amp_cfg.yaml           Stage 4 AMP config (single copy)
scripts/g1_locomotion/
  inspect_g1_asset.py                  USD articulation audit (pxr, no sim launch)
  inspect_kimodo_motion.py             motion file forensics (numpy)
  convert_kimodo_motion.py             CSV -> canonical library
  validate_motion_library.py           library gatekeeper
  evaluate_command_grid.py             16-command evaluation of a checkpoint
tests/                                 pure-python tests (pytest, no sim needed)
docs/                                  audits, motion format, stages, limitations
```

## Commands

All sim launches: activate the env first —
`conda activate env_isaaclab && source ~/isaacsim/setup_conda_env.sh`, from the repo
root `~/Documents/isaac_projects/Walking/G1Walking`.

```bash
# asset audit (no sim launch; plain kit python + pxr)
U=$(echo ~/isaacsim/extscache/omni.usd.libs-*); PYTHONPATH=$U LD_LIBRARY_PATH=$U/bin:$U/lib \
  ~/isaacsim/kit/python/bin/python3 scripts/g1_locomotion/inspect_g1_asset.py

# task smoke test (zero actions = hold default pose)
python scripts/zero_agent.py --task G1-Velocity-MotionPrior-Flat-v0 --num_envs 16 --headless

# PPO training (feedforward baseline)
python scripts/rsl_rl/train.py --task G1-Velocity-MotionPrior-Flat-v0 --headless

# recurrent PPO (Stage 2; do not let it block the baseline)
python scripts/rsl_rl/train.py --task G1-Velocity-MotionPrior-Flat-v0 --headless \
  --agent rsl_rl_recurrent_cfg_entry_point

# play / export policy (JIT+ONNX are written next to the checkpoint automatically)
python scripts/rsl_rl/play.py --task G1-Velocity-MotionPrior-Flat-Play-v0 --num_envs 32
# watch a specific command live (e.g. pure turn-in-place); omit --command for random
python scripts/rsl_rl/play.py --task G1-Velocity-MotionPrior-Flat-Play-v0 --num_envs 4 --command 0 0 1.0

# Kimodo motion inspection / conversion / validation (plain python, no sim)
python scripts/g1_locomotion/inspect_kimodo_motion.py
python scripts/g1_locomotion/convert_kimodo_motion.py     # writes assets/motion_data/library/
python scripts/g1_locomotion/validate_motion_library.py

# AMP training (Stage 4 — only after the PPO baseline passes acceptance)
python scripts/skrl/train.py --task G1-Velocity-MotionPrior-Flat-v0 --headless \
  --algorithm AMP --agent skrl_amp_cfg_entry_point

# gait forensics: air times, strides, support phases, posture deviations, CoM, falls
python scripts/g1_locomotion/diagnose_gait.py --num_envs 32 --headless --plots \
  [--checkpoint logs/rsl_rl/.../model_<n>.pt]     # latest checkpoint if omitted
python scripts/g1_locomotion/diagnose_gait.py --zero --headless   # no-policy plant baseline

# command-grid evaluation of a checkpoint
python scripts/g1_locomotion/evaluate_command_grid.py --num_envs 64 --headless \
  [--checkpoint logs/rsl_rl/g1_velocity_motion_prior_flat/<run>/model_<n>.pt]

# unit tests (no sim required)
python -m pytest tests/ -q
```

## Design summary

- **29/14 split**: verified from the USD (`docs/g1_asset_audit.md`); enforced at runtime
  by a startup joint-audit event that prints the full table and raises if the split is
  not exactly 29 action + 14 hand joints. Arms stay in the action space (valid
  actuators, aid balance) with deviation regularization; wrists are held tighter.
- **Actor obs** (deployable): 5 stacked frames of base ang vel, projected gravity,
  command, 29 joint pos/vel offsets, previous action (no root lin vel — the history
  stack is what lets the actor infer velocity). **Critic extras** (privileged): root
  lin vel, base height.
- **Structured commands**: 20% standing / 25% fwd-bwd / 20% yaw / 15% lateral / 20%
  mixed, persisting 1.5–4 s. **Curriculum** stages A–E grow the ranges
  (`docs/training_stages.md`).
- **Standing vs walking rewards** never conflict: gait rewards are masked on
  `lin_active | yaw_active`, standing shaping on its complement.
- **Symmetry augmentation is on for the feedforward runner** (sagittal mirror, 2× batch)
  to enforce left/right equivariance; off for the recurrent runner (rsl_rl symmetry
  corrupts padded LSTM batches). Mirror maps validated by `tests/test_symmetry.py`. See
  `docs/training_stages.md`.
- **Motion prior**: Kimodo clips are reference *states* only (no fabricated action
  labels). Coverage gaps and the data request manifest:
  `docs/motion_interpolation_limitations.md`.

## Acceptance criteria for the Stage 1 baseline

Met on 2026-07-08 by `model_9898.pt` (run `2026-07-08_16-30-32`); evidence:
`command_grid_eval.csv` + `gait_diagnosis.npz` in that run dir, details in
`docs/training_stages.md` PM #7.

- [x] task launches; joint audit prints 29 action / 14 hand joints (enforced)
- [x] stable standing over a full 20 s episode; low drift at zero command, no stepping
      (98% double-support at zero cmd, drift 0.06 m / 6 s, 100% episode timeouts)
- [x] sustained forward and backward walking; stable turns both directions
      (err_vx ≤ 0.10 over ±0.2…0.8 m/s; wz err 0.10/0.11 at ±1.0 rad/s; 0 falls)
- [x] measurable lateral tracking without immediate falls (lin err ≤ 0.083 at ±0.2 m/s)
- [x] command transitions do not consistently destabilize the robot
      (0 falls across all 16 grid cells incl. transitions; settled-frac ≥ 0.95)
- [x] per-term rewards logged (automatic); saturation/jerk logged by the eval script
- [x] baseline checkpoints saved before any AMP experiment (`model_9898.pt`)

Verify with `evaluate_command_grid.py` (tracking error, drift, fall rate, slip,
posture, action stats, settling time per command).
