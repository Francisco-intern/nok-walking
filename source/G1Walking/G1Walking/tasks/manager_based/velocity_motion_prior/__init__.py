"""G1 command-conditioned velocity-tracking task with optional motion prior."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="G1-Velocity-MotionPrior-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.velocity_motion_prior_env_cfg:G1VelocityMotionPriorFlatEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1VelocityFlatPPORunnerCfg",
        "rsl_rl_recurrent_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:G1VelocityFlatRecurrentPPORunnerCfg"
        ),
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
    },
)

gym.register(
    id="G1-Velocity-MotionPrior-Flat-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.velocity_motion_prior_env_cfg:G1VelocityMotionPriorFlatEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1VelocityFlatPPORunnerCfg",
        "rsl_rl_recurrent_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:G1VelocityFlatRecurrentPPORunnerCfg"
        ),
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
    },
)
