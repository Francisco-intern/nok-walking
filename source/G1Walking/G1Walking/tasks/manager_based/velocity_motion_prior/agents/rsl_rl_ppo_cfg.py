"""RSL-RL PPO runner configurations for the G1 velocity task.

Two variants are maintained:

- ``G1VelocityFlatPPORunnerCfg`` — feedforward baseline (train and validate this first)
- ``G1VelocityFlatRecurrentPPORunnerCfg`` — LSTM actor/critic experiment (Stage 2)

Hyperparameters follow the upstream ``G1RoughPPORunnerCfg`` (proven on G1 velocity
tracking) rather than the cartpole template values.
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoActorCriticRecurrentCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

from ..mdp.symmetry import compute_symmetric_states


@configclass
class G1VelocityFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "g1_velocity_motion_prior_flat"
    # asymmetric actor-critic: the critic additionally sees the privileged "critic" group
    obs_groups = {"policy": ["policy"], "critic": ["policy", "critic"]}
    
    logger = "wandb"
    wandb_project = "G1Walking"
    
    policy = RslRlPpoActorCriticCfg(
        # init_noise_std only applies to fresh runs — on --resume the std parameter is
        # loaded from the checkpoint (it reached 1.43 by iter 6900 under entropy 0.005).
        init_noise_std=0.8,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # 0.002 (was 0.005): the checkpoint being fine-tuned carries std 1.43, and
        # entropy_coef is the only knob that acts on a resumed std — lower pressure
        # lets adaptive-KL PPO shrink it (jitter drives stand-marching and sway).
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # Bilateral (sagittal) symmetry data augmentation — fixes the left/right limp by
        # forcing left/right equivariance. Feedforward only; validated by
        # tests/test_symmetry.py. Complementary to the later AMP style prior.
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            data_augmentation_func=compute_symmetric_states,
        ),
    )


@configclass
class G1VelocityFlatRecurrentPPORunnerCfg(G1VelocityFlatPPORunnerCfg):
    """Recurrent PPO experiment: LSTM(256) -> MLP 256 -> 128 for actor and critic.

    Note: RSL-RL symmetry augmentation is NOT enabled here — the stock implementation
    flattens padded trajectory batches and would corrupt recurrent training (see
    docs/training_stages.md). Enable it only for the feedforward runner once validated.
    """

    experiment_name = "g1_velocity_motion_prior_flat_lstm"
    policy = RslRlPpoActorCriticRecurrentCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
        rnn_type="lstm",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )

    def __post_init__(self):
        # disable the symmetry augmentation inherited from the feedforward parent:
        # rsl_rl's symmetry paths assume flat 2D batches and corrupt padded LSTM
        # trajectories (keep symmetry.py maintained for a future rsl_rl patch).
        self.algorithm.symmetry_cfg = None
