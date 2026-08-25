"""Configuration for the Mooncake ballbot robot."""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
# Flattened, self-contained USD (no nested references to configuration/*.usd). The
# original mooncake.usd is a multi-file reference chain that PhysX can't replicate
# (replicate_physics=True only cloned env_0). Flattening lets replicate_physics=True
# clone all envs → true per-env isolation → scales to many envs. Regenerate with:
#   Usd.Stage.Open("mooncake.usd").Flatten().Export("mooncake_flat.usd")
MOONCAKE_USD_PATH = os.path.abspath(os.path.join(_ASSETS_DIR, "mooncake_flat.usd"))

MOONCAKE_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=MOONCAKE_USD_PATH,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=100.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.12 + 0.1962),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    actuators={
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=["wheel_[0-2]_joint"],
            effort_limit_sim=100.0,
            velocity_limit_sim=200.0,
            stiffness=0.0,
            damping=2.0,  # velocity-tracking gain: effort = damping * (v_target - v_current)
        ),
        "rollers": ImplicitActuatorCfg(
            joint_names_expr=["roller_.*"],
            effort_limit_sim=0.0,
            velocity_limit_sim=200.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)
