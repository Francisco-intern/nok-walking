# Copyright (c) 2022-2024, The Berkeley Humanoid Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# ---------------------------------------------------------------------
# USD asset

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
USD_PATH = os.path.join(CURRENT_DIR, "G1.usd")

# ---------------------------------------------------------------------
# Semantic frame/body groups

EE_FRAMES = {
    "left_hand": "left_hand_palm_link",
    "right_hand": "right_hand_palm_link",
    "right_foot": "right_ankle_roll_link",
    "left_foot": "left_ankle_roll_link",
}

FEET_BODIES = ["left_ankle_roll_link", "right_ankle_roll_link"]

# ---------------------------------------------------------------------
# Joint groups

LEG_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
]

WAIST_JOINT_NAMES = [
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
]

LEFT_ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

RIGHT_ARM_JOINT_NAMES = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]

LEFT_HAND_JOINT_NAMES = [
    "left_hand_index_0_joint",
    "left_hand_middle_0_joint",
    "left_hand_thumb_0_joint",
    "left_hand_index_1_joint",
    "left_hand_middle_1_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint"
]

RIGHT_HAND_JOINT_NAMES = [
    "right_hand_index_0_joint",
    "right_hand_middle_0_joint",
    "right_hand_thumb_0_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_1_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint"
]

HAND_JOINT_NAMES = [
    "left_hand_index_0_joint",
    "left_hand_middle_0_joint",
    "left_hand_thumb_0_joint",
    "right_hand_index_0_joint",
    "right_hand_middle_0_joint",
    "right_hand_thumb_0_joint",
    "left_hand_index_1_joint",
    "left_hand_middle_1_joint",
    "left_hand_thumb_1_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_1_joint",
    "right_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "right_hand_thumb_2_joint",
]

# Full articulation: 29 G1 body DoF + 14 tri-hand DoF.
ACTIVE_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "left_hand_index_0_joint",
    "left_hand_middle_0_joint",
    "left_hand_thumb_0_joint",
    "right_hand_index_0_joint",
    "right_hand_middle_0_joint",
    "right_hand_thumb_0_joint",
    "left_hand_index_1_joint",
    "left_hand_middle_1_joint",
    "left_hand_thumb_1_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_1_joint",
    "right_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "right_hand_thumb_2_joint",
]

MANIPULATION_JOINT_NAMES = WAIST_JOINT_NAMES + ARM_JOINT_NAMES + HAND_JOINT_NAMES

# 29 locomotion/body DoF: the policy action space for velocity tracking. The 14 hand DoF are
# deliberately excluded -- their implicit PD actuators hold them at the neutral open pose (0.0).
LOCOMOTION_JOINT_NAMES = LEG_JOINT_NAMES + WAIST_JOINT_NAMES + ARM_JOINT_NAMES

# v23 ARMS-ONLY: the real robot is cradled by the collar bone, so the torso is the fixed base and the
# waist + legs dangle -- a waist command moves the dangling lower body, NOT the arm. The waist therefore
# has no manipulation authority on hardware, so it is dropped from the continuous action (kept locked at
# its init pose by the waist actuator). The policy reaches via the 7 left-arm joints only.
ACTION_JOINT_NAMES = LEFT_ARM_JOINT_NAMES + LEFT_HAND_JOINT_NAMES
ARM_ACTION_JOINT_NAMES = LEFT_ARM_JOINT_NAMES

# Binary left-hand open/closed target poses (rad), keyed by joint name.
# OPEN matches the articulation init (all 0.0). CLOSED drives the mixed-sign flexion limits verified by
# phase0_grasp_feasibility.py. Thumb_0/thumb_1 signs are the least certain -- re-confirm in phase0 if grip
# slips or visibly opens around the cube.
HAND_OPEN_POSE = {name: 0.0 for name in LEFT_HAND_JOINT_NAMES}
HAND_CLOSE_POSE = {
    "left_hand_index_0_joint": -1.45,
    "left_hand_middle_0_joint": -1.45,
    "left_hand_thumb_0_joint": -0.95,
    "left_hand_index_1_joint": -1.65,
    "left_hand_middle_1_joint": -1.65,
    "left_hand_thumb_1_joint": 0.95,
    "left_hand_thumb_2_joint": 1.60,
}

BODY_NAMES = [
    "pelvis",
    "left_hip_pitch_link",
    "right_hip_pitch_link",
    "waist_yaw_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "waist_roll_link",
    "left_hip_yaw_link",
    "right_hip_yaw_link",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_shoulder_yaw_link",
    "right_shoulder_yaw_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_roll_link",
    "right_wrist_roll_link",
    "left_wrist_pitch_link",
    "right_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_hand_palm_link",
    "right_hand_palm_link",
    "left_hand_index_0_link",
    "left_hand_middle_0_link",
    "left_hand_thumb_0_link",
    "right_hand_index_0_link",
    "right_hand_middle_0_link",
    "right_hand_thumb_0_link",
    "left_hand_index_1_link",
    "left_hand_middle_1_link",
    "left_hand_thumb_1_link",
    "right_hand_index_1_link",
    "right_hand_middle_1_link",
    "right_hand_thumb_1_link",
    "left_hand_thumb_2_link",
    "right_hand_thumb_2_link",
]

# Actuator parameters

HIP_EFFORT_LIMITS = {
    ".*_hip_yaw_joint": 88.0,
    ".*_hip_roll_joint": 139.0,
    ".*_hip_pitch_joint": 88.0,
}
HIP_VEL_LIMITS = {
    ".*_hip_yaw_joint": 32.0,
    ".*_hip_roll_joint": 20.0,
    ".*_hip_pitch_joint": 32.0,
}
HIP_STIFFNESS = {
    ".*_hip_yaw_joint": 150.0,
    ".*_hip_roll_joint": 150.0,
    ".*_hip_pitch_joint": 200.0,
}
HIP_DAMPING = 5.0

KNEE_EFFORT_LIMITS = {".*_knee_joint": 139.0}
KNEE_VEL_LIMITS = {".*_knee_joint": 20.0}
KNEE_STIFFNESS = 200.0
KNEE_DAMPING = 5.0

ANKLE_EFFORT_LIMITS = {
    ".*_ankle_pitch_joint": 35.0,
    ".*_ankle_roll_joint": 35.0,
}
ANKLE_VEL_LIMITS = {
    ".*_ankle_pitch_joint": 30.0,
    ".*_ankle_roll_joint": 30.0,
}
# 40/2 per unitree_rl_gym's deployed G1-29DoF gains. The upstream Isaac Lab value of 20
# (tuned for the lighter 23-DoF G1) cannot hold this asset statically: the zero-action
# diagnosis showed ankles yielding 0.17-0.33 rad under gravity and the robot tipping
# over within ~1.5 s with no policy input (scripts/g1_locomotion/diagnose_gait.py --zero).
ANKLE_STIFFNESS = 40.0
ANKLE_DAMPING = 2.0

WAIST_EFFORT_LIMITS = {
    "waist_yaw_joint": 88.0,
    "waist_roll_joint": 35.0,
    "waist_pitch_joint": 35.0,
}
WAIST_VEL_LIMITS = {
    "waist_yaw_joint": 32.0,
    "waist_roll_joint": 30.0,
    "waist_pitch_joint": 30.0,
}
WAIST_STIFFNESS = 200.0
WAIST_DAMPING = 5.0

SHOULDER_PITCH_ROLL_EFFORT_LIMITS = {
    ".*_shoulder_pitch_joint": 25.0,
    ".*_shoulder_roll_joint": 25.0,
}
SHOULDER_PITCH_ROLL_VEL_LIMITS = {
    ".*_shoulder_pitch_joint": 37.0,
    ".*_shoulder_roll_joint": 37.0,
}
SHOULDER_PITCH_ROLL_STIFFNESS = 100.0
SHOULDER_PITCH_ROLL_DAMPING = 2.0

ARM_EFFORT_LIMITS = {
    ".*_shoulder_yaw_joint": 25.0,
    ".*_elbow_joint": 25.0,
}
ARM_VEL_LIMITS = {
    ".*_shoulder_yaw_joint": 37.0,
    ".*_elbow_joint": 37.0,
}
ARM_STIFFNESS = 50.0
ARM_DAMPING = 2.0

WRIST_EFFORT_LIMITS = {
    ".*_wrist_yaw_joint": 5.0,
    ".*_wrist_roll_joint": 25.0,
    ".*_wrist_pitch_joint": 5.0,
}
WRIST_VEL_LIMITS = {
    ".*_wrist_yaw_joint": 22.0,
    ".*_wrist_roll_joint": 37.0,
    ".*_wrist_pitch_joint": 22.0,
}
WRIST_STIFFNESS = 40.0
WRIST_DAMPING = 2.0

# 0.12 kg cube instead of pinning it against the table. Validate it doesn't eject/crush the cube.
HAND_EFFORT_LIMIT = 6.0
HAND_VEL_LIMIT = 100.0
HAND_STIFFNESS = 250.0
HAND_DAMPING = 10.0
HAND_ARMATURE = 0.1

# ---------------------------------------------------------------------
# Articulation configuration

G1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=True,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            fix_root_link=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos={
            ".*_hip_pitch_joint": -0.20,
            ".*_knee_joint": 0.42,
            ".*_ankle_pitch_joint": -0.23,
            ".*_hip_roll_joint": 0.0,
            ".*_hip_yaw_joint": 0.0,
            ".*_ankle_roll_joint": 0.0,


            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,

            # --- Left arm: deployed cradle start, not a pre-shaped table hover. This must be finalized
            # before trusting any reverse-curriculum seed because use_default_offset=True makes actions
            # relative to this pose.
            # Orientation restored to the proven v13 "Pick working!" palm-down geometry: with the cube
            # spawned axis-aligned, the fingers must close FLAT onto its faces. yaw=-1.2 / wrist_roll=1.0
            # tilted the palm ~20-40deg off-axis, so the fingers met the cube on an edge -> unstable grip
            # (glitch + index pushed open). yaw=0 + wrist_roll=1.39626 (true palm-down) + elbow=0.471 = flat
            # face contact. Reposition the hand OVER the cube at (0.3,-0.05) via shoulder_roll/pitch (which
            # translate the hand) using zero_agent.py -- NOT yaw (which twists it). Finalize before trusting
            # any seed: use_default_offset=True makes actions relative to this pose.
            "left_shoulder_pitch_joint": -0.488692,
            "left_shoulder_roll_joint": 0.123,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.471239,
            "left_wrist_roll_joint": 1.39626,  # palm faces down over the cube
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,

            # --- Right arm: unchanged G1 rest pose (not part of the action space).
            "right_shoulder_pitch_joint": 0.35,
            "right_shoulder_roll_joint": -0.18,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 1.186,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,

            ".*_hand_thumb_.*_joint": 0.0,
            ".*_hand_index_.*_joint": 0.0,
            ".*_hand_middle_.*_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hips": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_pitch_joint",
                ".*_hip_roll_joint",
                ".*_hip_yaw_joint",
            ],
            effort_limit_sim=HIP_EFFORT_LIMITS,
            velocity_limit_sim=HIP_VEL_LIMITS,
            stiffness=HIP_STIFFNESS,
            damping=HIP_DAMPING,
            armature=0.01,
        ),
        "knees": ImplicitActuatorCfg(
            joint_names_expr=[".*_knee_joint"],
            effort_limit_sim=KNEE_EFFORT_LIMITS,
            velocity_limit_sim=KNEE_VEL_LIMITS,
            stiffness=KNEE_STIFFNESS,
            damping=KNEE_DAMPING,
            armature=0.01,
        ),
        "ankles": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=ANKLE_EFFORT_LIMITS,
            velocity_limit_sim=ANKLE_VEL_LIMITS,
            stiffness=ANKLE_STIFFNESS,
            damping=ANKLE_DAMPING,
            armature=0.01,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_.*_joint"],
            effort_limit_sim=WAIST_EFFORT_LIMITS,
            velocity_limit_sim=WAIST_VEL_LIMITS,
            stiffness=WAIST_STIFFNESS,
            damping=WAIST_DAMPING,
            armature=0.001,
        ),
        "shoulders": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
            ],
            effort_limit_sim=SHOULDER_PITCH_ROLL_EFFORT_LIMITS,
            velocity_limit_sim=SHOULDER_PITCH_ROLL_VEL_LIMITS,
            stiffness=SHOULDER_PITCH_ROLL_STIFFNESS,
            damping=SHOULDER_PITCH_ROLL_DAMPING,
            armature=0.01,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
            ],
            effort_limit_sim=ARM_EFFORT_LIMITS,
            velocity_limit_sim=ARM_VEL_LIMITS,
            stiffness=ARM_STIFFNESS,
            damping=ARM_DAMPING,
            armature=0.01,
        ),
        "wrists": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_wrist_.*_joint",
            ],
            effort_limit_sim=WRIST_EFFORT_LIMITS,
            velocity_limit_sim=WRIST_VEL_LIMITS,
            stiffness=WRIST_STIFFNESS,
            damping=WRIST_DAMPING,
            armature=0.01,
        ),
        "hands": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hand_thumb_.*_joint",
                ".*_hand_index_.*_joint",
                ".*_hand_middle_.*_joint",
            ],
            effort_limit_sim=HAND_EFFORT_LIMIT,
            velocity_limit_sim=HAND_VEL_LIMIT,
            stiffness=HAND_STIFFNESS,
            damping=HAND_DAMPING,
            armature=HAND_ARMATURE,
        ),
    },
)


# ---------------------------------------------------------------------
# Locomotion articulation configuration
#
# G1_CFG above was tuned for a fixed-base manipulation project (root bolted in the air,
# one-armed grasp init pose). Locomotion needs a free root, a symmetric walking pose, and
# self-collisions off (upstream G1 locomotion convention; also avoids hand/thigh contact
# churn from the swinging arms). Actuator groups are shared with G1_CFG -- the leg/waist
# gains there already match the standard Unitree G1 Isaac Lab locomotion setup.

G1_LOCOMOTION_CFG = G1_CFG.replace(
    spawn=G1_CFG.spawn.replace(
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            fix_root_link=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # pelvis height for the crouched default leg pose (same crouch as upstream G1 flat task)
        pos=(0.0, 0.0, 0.74),
        joint_pos={
            # legs: slight crouch so the policy can push off in any direction
            ".*_hip_pitch_joint": -0.20,
            ".*_hip_roll_joint": 0.0,
            ".*_hip_yaw_joint": 0.0,
            ".*_knee_joint": 0.42,
            ".*_ankle_pitch_joint": -0.23,
            ".*_ankle_roll_joint": 0.0,
            # waist upright
            "waist_.*_joint": 0.0,
            # arms: relaxed symmetric pose at the side, elbows bent
            ".*_shoulder_pitch_joint": 0.35,
            "left_shoulder_roll_joint": 0.18,
            "right_shoulder_roll_joint": -0.18,
            ".*_shoulder_yaw_joint": 0.0,
            ".*_elbow_joint": 0.87,
            ".*_wrist_.*_joint": 0.0,
            # hands: neutral open (held here by the hand actuators, no learned actions)
            ".*_hand_.*_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
)
