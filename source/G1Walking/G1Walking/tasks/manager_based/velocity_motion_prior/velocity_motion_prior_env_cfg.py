"""G1 command-conditioned velocity-tracking task (flat baseline).

Built on the upstream ``LocomotionVelocityRoughEnvCfg`` structure (the proven Isaac Lab
G1 velocity task), but with the project-local 43-DoF G1 asset:

- actions: the 29 body joints only (hands excluded by name, held at neutral by PD)
- actor observations: hardware-deployable only (no root linear velocity, no height scan)
- critic observations: actor terms + privileged extras (asymmetric actor-critic)
- commands: structured category sampling (standing / fwd-back / yaw / lateral / mixed)
- rewards: velocity tracking + masked standing shaping + regularization
- curriculum: disabled for the feedforward full-send baseline
"""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

from .assets.G1.G1 import G1_LOCOMOTION_CFG, LOCOMOTION_JOINT_NAMES

from . import mdp

# thresholds distinguishing "standing" from "moving" commands (m/s, rad/s)
LIN_CMD_THRESHOLD = 0.1
YAW_CMD_THRESHOLD = 0.1

FEET_REGEX = ".*_ankle_roll_link"


##
# MDP settings
##


@configclass
class G1CommandsCfg:
    """Structured base-velocity command."""

    base_velocity = mdp.StructuredVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.5, 4.0),
        debug_vis=True,
        category_probs=(0.15, 0.30, 0.20, 0.15, 0.20),
        # full-send baseline: all command categories and ranges are active from step 0.
        ranges=mdp.StructuredVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.9, 1.2), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0)
        ),
    )


@configclass
class G1ActionsCfg:
    """29-DoF joint-position actions; the 14 hand joints are excluded by name.

    Scale 0.25 per unitree_rl_gym's deployed G1 config (upstream Isaac Lab's 0.5 is
    tuned for the lighter 23-DoF asset): at 0.5 the early policy commanded ±0.3-0.4 rad
    offsets on kp-200 hips and flung itself past the tilt limit within ~0.4 s.
    """

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(LOCOMOTION_JOINT_NAMES),
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class G1ObservationsCfg:
    """Deployable actor observations + privileged critic extras."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Actor observations — every term is measurable on the real robot.

        Deliberately excluded: root linear velocity (no reliable hardware estimate),
        global position/yaw, terrain truth, randomization parameters.
        """

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(LOCOMOTION_JOINT_NAMES))},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(LOCOMOTION_JOINT_NAMES))},
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            # Stacked frames stand in for the (deliberately excluded) root linear
            # velocity: a memoryless actor cannot infer its own velocity from one
            # frame of joints + IMU. Still deployable — just buffer 5 obs on the robot.
            self.history_length = 5
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged critic-only extras (never fed to the actor).

        The RSL-RL runner maps the critic to ["policy", "critic"], so this group only
        holds the *additional* privileged terms. More (friction, mass offsets, motor
        scales) are added together with domain randomization in Stage 5.
        """

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_height = ObsTerm(func=mdp.base_pos_z)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class G1MotionPriorRewards(RewardsCfg):
    """Velocity tracking + masked standing shaping + regularization.

    Per-term documentation (formula, weight, activation, expected behavior, failure
    mode) is maintained in ``docs/training_stages.md``.
    """

    # -- survival: makes staying alive net-positive per step (with penalties active the
    #    per-step return was net negative, so ending the episode early was profitable —
    #    a driver of the action-std blow-up in the 2026-07-03 run). The stalling
    #    termination prevents the stand-forever exploit this would otherwise create.
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    # -- task: velocity tracking (yaw-frame linear, world yaw rate — upstream G1 pattern)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-100.0)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    #    yaw weight 2.0 > lin 1.5: on a yaw-only command, standing still banks the full
    #    lin-tracking reward, so turning must out-pay ignoring wz. std was widened to
    #    0.75 for one fine-tune to give the exp kernel gradient at err ~1.0 (a policy
    #    that ignores yaw entirely) so turning was discoverable at all, then tightened
    #    back to 0.5 once turning existed: at the resulting ~25% undershoot the wide
    #    kernel already paid ~90% of max, leaving no gradient to close the gap.
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )

    # -- gait shaping (masked: active for any motion command, incl. yaw-only).
    #    Anti-pronk trio: symmetry augmentation collapsed the gait to an in-phase hop
    #    (single-support ~1%, flight 15-26%); these three specify alternating walking.
    #
    #    (a) single-support reward: pays for one-foot-stance mode time. A hop (both feet
    #        in phase) is almost never in single support so it earns ~0; walking earns
    #        the cap. Replaces the touchdown-event air-time term, whose 0.3 s threshold
    #        was above a normal 0.12 s swing and so penalized every real step.
    feet_single_support = RewTerm(
        func=mdp.feet_air_time_positive_biped_cmd,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_REGEX),
            "threshold": 0.3,
            "lin_threshold": LIN_CMD_THRESHOLD,
            "yaw_threshold": YAW_CMD_THRESHOLD,
        },
    )
    #    (b) flight penalty: directly punishes both-feet-airborne — walking never flies.
    feet_flight = RewTerm(
        func=mdp.feet_flight_penalty,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_REGEX),
            "lin_threshold": LIN_CMD_THRESHOLD,
            "yaw_threshold": YAW_CMD_THRESHOLD,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_REGEX),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET_REGEX),
        },
    )
    #    (c) swing clearance: rewards lifting the swing foot to ~12 cm; only pays during
    #        single-support swing, so it starts earning once (a)+(b) break the hop.
    feet_clearance = RewTerm(
        func=mdp.feet_clearance_exp,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_REGEX),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET_REGEX),
            "target_height": 0.12,
            "std": 0.05,
            "lin_threshold": LIN_CMD_THRESHOLD,
            "yaw_threshold": YAW_CMD_THRESHOLD,
        },
    )

    # -- standing shaping (masked: active only for zero commands). Waist is included so
    #    the standing hunch is penalized (the 3000-iter run pinned waist_pitch at +0.51,
    #    its limit — "standing depressed"); arms too: with self-collisions off, nothing
    #    but the weak global arm term stops the standing pose from drifting to
    #    arms-behind-the-back. Legs + waist + arms held near the nominal pose.
    stand_still_joint_deviation = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_hip_.*", ".*_knee_joint", ".*_ankle_.*", "waist_.*_joint",
                    ".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*_joint",
                ],
            ),
            "lin_threshold": LIN_CMD_THRESHOLD,
            "yaw_threshold": YAW_CMD_THRESHOLD,
        },
    )
    stand_still_base_motion = RewTerm(
        func=mdp.stand_still_base_motion_l2,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "lin_threshold": LIN_CMD_THRESHOLD,
            "yaw_threshold": YAW_CMD_THRESHOLD,
        },
    )
    #    the one term that directly opposes marching-in-place (base_motion can't see it:
    #    the base stays put while the feet chatter), so it carries the anti-march load
    stand_still_feet_contact = RewTerm(
        func=mdp.stand_still_both_feet_contact,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_REGEX),
            "lin_threshold": LIN_CMD_THRESHOLD,
            "yaw_threshold": YAW_CMD_THRESHOLD,
        },
    )

    # -- joint-limit / posture regularization
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
    )
    # -0.3: the side-to-side torso sway pivots at the waist, which the pelvis-based
    # flat_orientation/ang_vel_xy terms cannot see (same bypass as the waist_pitch
    # hunch) — this term is the one that sees it. -0.15 was too weak to stop the sway.
    joint_deviation_waist = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist_yaw_joint", "waist_roll_joint"])},
    )
    # waist_pitch gets its own stronger penalty: it was the posture offender (pinned at
    # +0.51 standing, arched to -0.42 walking). Keeps the torso aligned with the pelvis.
    joint_deviation_waist_pitch = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist_pitch_joint"])},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_joint"],
            )
        },
    )
    joint_deviation_wrists = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_wrist_.*_joint"])},
    )


@configclass
class G1TerminationsCfg:
    """Termination terms — the trio proven in the previous locomotion project.

    Height and tilt are lenient enough to allow stumble recovery and walking lean,
    but stop episodes before seconds of on-the-ground flailing pollute the rollout
    (which is what pure contact-based termination allowed). The stalling term ends
    the freeze-under-command exploit at the mechanism level.
    """

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["torso_link", "pelvis"]),
            "threshold": 1.0,
        },
    )
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.25})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.05})
    stalling = DoneTerm(
        func=mdp.stalling,
        params={
            "command_name": "base_velocity",
            "cmd_threshold": 0.2,
            "lin_speed_threshold": 0.1,
            "yaw_speed_threshold": 0.1,
            "grace_period": 4.0,
        },
    )


@configclass
class G1CurriculumCfg:
    """Curriculum: performance-gated command-range growth (stages A-E).

    Stages advance only when tracking-error and survival EMAs meet thresholds after a
    minimum dwell — never on a step schedule (the step-scheduled version reached the
    full command space while the policy still could not walk).
    """

    command_stages = CurrTerm(
        func=mdp.command_velocity_stages,
        params={
            "command_name": "base_velocity",
            "lin_error_threshold": 0.25,
            # 0.35: the 3000-iter gate stalled at 0.307 (just over the old 0.30), so
            # lateral/mixed never trained. 0.35 unblocks stage D/E while yaw keeps
            # improving; forward heading-hold is already tight (~0.02).
            "yaw_error_threshold": 0.35,
            "survival_threshold": 0.5,
            "min_dwell_steps": 150 * 24,
        },
    )


##
# Environment configuration
##


@configclass
class G1VelocityMotionPriorFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Flat-ground command-conditioned velocity tracking for the 43-DoF G1."""

    observations: G1ObservationsCfg = G1ObservationsCfg()
    actions: G1ActionsCfg = G1ActionsCfg()
    commands: G1CommandsCfg = G1CommandsCfg()
    rewards: G1MotionPriorRewards = G1MotionPriorRewards()
    terminations: G1TerminationsCfg = G1TerminationsCfg()
    curriculum: G1CurriculumCfg = G1CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        # -- scene: project-local 43-DoF G1, flat plane, no height scanner
        self.scene.robot = G1_LOCOMOTION_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None

        # -- events: fix body names for this asset; keep randomization minimal for the
        #    baseline (push/mass/COM randomization arrives with Stage 5 DR)
        self.events.push_robot = None
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ["torso_link"]
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }
        # one-time joint audit printout (verifies the 29/14 split at spawn)
        self.events.joint_audit = EventTerm(
            func=mdp.print_joint_audit,
            mode="startup",
            params={"action_joint_names": list(LOCOMOTION_JOINT_NAMES)},
        )

        # -- rewards: flat-ground weights for the inherited base penalty terms.
        #    lin_vel_z / ang_vel_xy are the two gentle quality levers over the proven
        #    walking config: lin_vel_z (-0.4) catches the whole-body vertical drop of the
        #    "stomp" without touching the feet terms that drive stepping; ang_vel_xy
        #    (-0.15) damps the side-to-side base roll (paired with joint_deviation_waist
        #    -0.3 for the waist-pivot component the base terms can't see). Kept below the
        #    -0.2 that (with -0.75 lin_vel_z, on a FRESH policy) helped collapse stepping
        #    into a skate — safe here only because we warm-start a proven walker.
        self.rewards.lin_vel_z_l2.weight = -0.4
        self.rewards.ang_vel_xy_l2.weight = -0.15
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.action_rate_l2.weight = -0.005
        self.rewards.dof_acc_l2.weight = -1.25e-7
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_.*", ".*_knee_joint"]
        )
        self.rewards.dof_torques_l2.weight = -1.5e-7
        self.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"]
        )
        # base quadruped terms that do not apply to this biped setup (ANYmal body-name
        # conventions: undesired_contacts uses .*THIGH, feet_air_time uses .*FOOT). Our
        # gait shaping replaces feet_air_time with feet_single_support/feet_flight.
        self.rewards.undesired_contacts = None
        self.rewards.feet_air_time = None
        # Full-send baseline: keep the performance-gated curriculum available in the file,
        # but do not wire it into training.
        self.curriculum.command_stages = None


@configclass
class G1VelocityMotionPriorFlatEnvCfg_PLAY(G1VelocityMotionPriorFlatEnvCfg):
    """Small-scene evaluation/play variant: full command space, no noise, no curriculum."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096
        self.scene.env_spacing = 0.5
        self.episode_length_s = 40.0
        self.viewer.eye = (7.2, 2.3, 2.3)
        self.viewer.lookat = (0.55, 0.15, 0.55)
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        # expose the full command space immediately
        self.curriculum.command_stages = None
