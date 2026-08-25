"""Mooncake ballbot balancing task — Isaac Lab DirectRLEnv port.

Ported from teerameth/omni.isaac.fiborobotlab/mooncake (OmniIsaacGymEnvs).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

from .mooncake_cfg import MOONCAKE_CFG


BALL_RADIUS = 0.12
ROBOT_OFFSET = 0.1962  # distance from ball center to robot base
JUMP_OFFSET = 0.01
TERMINATION_FALL_ANGLE = 50.0 * math.pi / 180.0  # 50°
TERMINATION_Z = 0.25


@configclass
class MooncakeEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 2  # 60 Hz control with dt=1/120
    episode_length_s = 30.0  # longer horizon -> robot has time to settle
    action_scale = 1.0  # raw [-1,1] body velocity; kinematic matrix already scales to wheel rad/s
    action_space = 3
    observation_space = 22
    state_space = 0

    # simulation: 1/120 s; dt of original was 1/100, but 1/120 plays nicer with rendering
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=decimation)

    # robot
    robot_cfg: ArticulationCfg = MOONCAKE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # ball (separate rigid body)
    ball_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Ball",
        spawn=sim_utils.SphereCfg(
            radius=BALL_RADIUS,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=4.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.05, 0.05), metallic=0.0, roughness=0.6),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, BALL_RADIUS)),
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=32, env_spacing=1.5, replicate_physics=True, clone_in_fabric=True
    )
    # Snap spawn XY to visible grid-cell centers; set <= 0 to use raw env origins.
    # Disabled: with env_spacing=1.5 a 1.0 snap distorts spacing into alternating
    # 1.0/2.0 gaps (some envs end up TIGHTER than 1.0). Use raw 1.5 origins to match
    # the spacing the policy was trained at.
    spawn_grid_cell_size = -1.0

    # visual lighting
    dramatic_lighting = True
    ambient_light_intensity = 20.0
    ambient_light_color = (0.02, 0.03, 0.04)
    key_light_intensity = 16000.0
    key_light_radius = 5.0
    key_light_position = (0.0, 0.0, 8.0)
    key_light_color = (0.65, 0.95, 1.0)

    # reset
    initial_fall_angle_range = (0.0, 0.1)
    # Spawn each robot facing a random heading (yaw). Off by default (yaw=0 for all,
    # matching training); turning it on breaks the coherent "all drift sideways
    # together" look in demo playback.
    spawn_random_yaw = False
    terminate_on_fall = True
    terminate_on_robot_ball_separation = True
    terminate_on_timeout = True
    # Reset an env this many seconds after the robot falls (tip-over or low height),
    # instead of resetting immediately. Set < 0 to disable the delayed-reset behavior.
    # Used by the failure-demo video to let robots scatter before snapping back.
    fall_reset_delay_s = -1.0
    # Set > 0 to reset an env when the robot or ball leaves its grid cell.
    cell_exit_radius = -1.0
    # DEBUG: spawn perfectly upright with zero ball velocity (no randomization).
    # If every env stays up with this on, the residual falls are an initial-condition
    # / policy-robustness problem, not a sim bug. Leave False for normal runs.
    debug_zero_init = False
    # DEBUG: when True, periodically print how many envs die from each cause
    # (fell_height / fell_angle / flew_off) so we can tell real tip-overs (fell_angle)
    # from spurious flew_off resets (threshold is only ROBOT_OFFSET+JUMP_OFFSET ≈ 1cm).
    debug_done_log = False

    # reward weights
    rew_scale_alive = 2.0
    rew_scale_upright = 2.0
    rew_scale_center = -60.0
    rew_scale_stillness = -0.3
    rew_scale_spin = -0.05
    rew_scale_action = -0.01
    rew_scale_action_rate = -0.003
    rew_scale_death = -1.0


class MooncakeEnv(DirectRLEnv):
    cfg: MooncakeEnvCfg

    def __init__(self, cfg: MooncakeEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._wheel_dof_idx, _ = self.robot.find_joints("wheel_[0-2]_joint")
        if len(self._wheel_dof_idx) != 3:
            raise RuntimeError(
                f"Expected 3 wheel joints (wheel_0_joint..wheel_2_joint), found {len(self._wheel_dof_idx)}"
            )

        self.action_scale = self.cfg.action_scale
        self._initial_root_rot = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1)
        # for action-rate penalty
        self._raw_actions = torch.zeros((self.num_envs, self.cfg.action_space), device=self.device)
        self._prev_raw_actions = torch.zeros_like(self._raw_actions)
        # consecutive steps each env has spent fallen (drives cfg.fall_reset_delay_s)
        self._fall_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # debug: step counter for throttled done-cause logging
        self._dbg_step = 0

    def _setup_scene(self):
        # Standard replicate_physics=True flow (now works because MOONCAKE_USD_PATH points
        # to the FLATTENED self-contained USD; the old nested-reference asset only cloned
        # env_0). Both robot and ball live in the env_0 template and get PhysX-replicated
        # into every env -> each env is an isolated physics copy that scales to many envs.
        self.robot = Articulation(self.cfg.robot_cfg)
        self.ball = RigidObject(self.cfg.ball_cfg)

        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(color=(0.45, 0.75, 0.95), size=(200.0, 200.0)),
        )
        self.scene.clone_environments(copy_from_source=False)
        # With replicate_physics=True on GPU, inter-env collisions are filtered via env-ids
        # during replication, so we only need the manual filter on CPU (matches Isaac Lab's
        # standard DirectRLEnv pattern).
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["ball"] = self.ball

        self._spawn_lights()

    def _spawn_lights(self):
        if self.cfg.dramatic_lighting:
            ambient_light_cfg = sim_utils.DomeLightCfg(
                intensity=self.cfg.ambient_light_intensity,
                color=self.cfg.ambient_light_color,
                visible_in_primary_ray=False,
            )
            ambient_light_cfg.func("/World/Light", ambient_light_cfg)

            key_light_cfg = sim_utils.SphereLightCfg(
                intensity=self.cfg.key_light_intensity,
                color=self.cfg.key_light_color,
                radius=self.cfg.key_light_radius,
            )
            key_light_cfg.func("/World/KeyLight", key_light_cfg, translation=self.cfg.key_light_position)
        else:
            light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
            light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # actions interpreted as 3 body-frame velocities: [v_x, v_y, omega_z], range [-1, 1].
        # Map to 3 wheel velocity targets via ballbot inverse kinematics (from mooncake_task_2.py).
        actions = torch.nan_to_num(actions, nan=0.0).clamp(-1.0, 1.0)
        self._prev_raw_actions = self._raw_actions
        self._raw_actions = actions.to(self.device)
        a = self._raw_actions * self.action_scale  # scaled body velocities
        wheel_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=a.dtype)
        wheel_vel[:, 0] = -12.8558 * a[:, 1] - 11.0172 * a[:, 2]
        wheel_vel[:, 1] = 11.1334 * a[:, 0] + 6.4279 * a[:, 1] + 8.2664 * a[:, 2]
        wheel_vel[:, 2] = 6.4279 * a[:, 1] - 11.1334 * a[:, 0] + 8.2664 * a[:, 2]
        self.actions = wheel_vel

    def _apply_action(self) -> None:
        self.robot.set_joint_velocity_target(self.actions, joint_ids=self._wheel_dof_idx)

    def _get_observations(self) -> dict:
        dof_vel = self.robot.data.joint_vel
        wheel_vel = dof_vel[:, self._wheel_dof_idx]  # (N, 3)

        # robot world velocities / orientation
        robot_lin_vel = self.robot.data.root_lin_vel_w  # (N, 3)
        robot_ang_vel = self.robot.data.root_ang_vel_w  # (N, 3)
        robot_quat_wxyz = self.robot.data.root_quat_w  # (N, 4)

        # ball linear velocity (used as proxy for the "imu accel + ball vel" channels in the original)
        ball_lin_vel = self.ball.data.root_lin_vel_w  # (N, 3)

        # Compute proper body-frame velocities for IMU signal approximation
        # (body-frame -> already invariant to the robot's heading).
        imu_accel = _rotate_vector_by_quat_inverse(robot_quat_wxyz, robot_lin_vel)  # body-frame lin vel
        imu_gyro = _rotate_vector_by_quat_inverse(robot_quat_wxyz, robot_ang_vel)   # body-frame ang vel

        if self.cfg.spawn_random_yaw:
            # The checkpoint was trained only at heading yaw=0. When a robot spawns at a
            # random heading, the raw world-frame channels below are out of distribution
            # and the policy topples it. Re-express them in the robot's own heading frame
            # (and strip heading from the quaternion) so the policy sees the exact same
            # view regardless of physical heading. This is provably heading-invariant, and
            # the body-frame action it outputs still moves the robot correctly.
            yq = yaw_quat(robot_quat_wxyz)
            robot_lin_vel = quat_apply_inverse(yq, robot_lin_vel)
            ball_lin_vel = quat_apply_inverse(yq, ball_lin_vel)
            robot_ang_vel = quat_apply_inverse(yq, robot_ang_vel)
            robot_quat_wxyz = quat_mul(quat_conjugate(yq), robot_quat_wxyz)

        obs = torch.cat(
            [
                wheel_vel,  # 0..2
                imu_accel,  # 3..5
                imu_gyro,  # 6..8
                robot_lin_vel,  # 9..11
                ball_lin_vel,  # 12..14
                robot_ang_vel,  # 15..17
                robot_quat_wxyz,  # 18..21
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        robot_pos = self.robot.data.root_pos_w
        ball_pos = self.ball.data.root_pos_w
        robot_quat = self.robot.data.root_quat_w  # wxyz
        robot_lin_vel = self.robot.data.root_lin_vel_w
        ball_lin_vel = self.ball.data.root_lin_vel_w
        robot_ang_vel = self.robot.data.root_ang_vel_w

        # Upright reward (exponential, like original)
        fall_angle = _quat_fall_angle(robot_quat)
        upright_reward = torch.exp(-8.0 * fall_angle * fall_angle)

        # Center penalty (horizontal distance between robot base and ball)
        center_penalty = torch.sum((robot_pos[:, :2] - ball_pos[:, :2]) ** 2, dim=-1)

        # Stillness penalty (linear velocity of robot and ball in horizontal plane)
        stillness_penalty = (
            torch.sum(robot_lin_vel[:, :2] ** 2, dim=-1)
            + torch.sum(ball_lin_vel[:, :2] ** 2, dim=-1)
        )

        # Spin penalty (angular velocity of robot)
        spin_penalty = torch.sum(robot_ang_vel ** 2, dim=-1)

        # Action penalties
        action_cost = torch.sum(self._raw_actions ** 2, dim=-1)
        action_rate_cost = torch.sum((self._raw_actions - self._prev_raw_actions) ** 2, dim=-1)

        # Calculate reward
        reward = (
            self.cfg.rew_scale_alive
            + self.cfg.rew_scale_upright * upright_reward
            + self.cfg.rew_scale_center * center_penalty
            + self.cfg.rew_scale_stillness * stillness_penalty
            + self.cfg.rew_scale_spin * spin_penalty
            + self.cfg.rew_scale_action * action_cost
            + self.cfg.rew_scale_action_rate * action_rate_cost
        )

        # death penalties
        fell_height = robot_pos[:, 2] < TERMINATION_Z
        fell_angle = fall_angle > TERMINATION_FALL_ANGLE
        flew_off = torch.sum((robot_pos - ball_pos) ** 2, dim=-1) > (ROBOT_OFFSET + JUMP_OFFSET) ** 2
        dead = fell_height | fell_angle | flew_off
        reward = torch.where(dead, torch.full_like(reward, self.cfg.rew_scale_death), reward)
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        robot_pos = self.robot.data.root_pos_w
        ball_pos = self.ball.data.root_pos_w
        robot_quat = self.robot.data.root_quat_w
        fall_angle = _quat_fall_angle(robot_quat)

        if self.cfg.terminate_on_timeout:
            time_out = self.episode_length_buf >= self.max_episode_length - 1
        else:
            time_out = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        fell_height = robot_pos[:, 2] < TERMINATION_Z
        fell_angle = fall_angle > TERMINATION_FALL_ANGLE
        flew_off = torch.sum((robot_pos - ball_pos) ** 2, dim=-1) > (ROBOT_OFFSET + JUMP_OFFSET) ** 2
        left_cell = torch.zeros_like(fell_height)
        if self.cfg.cell_exit_radius > 0.0:
            env_xy = self.scene.env_origins[:, :2]
            robot_cell_dist = torch.linalg.norm(robot_pos[:, :2] - env_xy, dim=-1)
            ball_cell_dist = torch.linalg.norm(ball_pos[:, :2] - env_xy, dim=-1)
            left_cell = (robot_cell_dist > self.cfg.cell_exit_radius) | (
                ball_cell_dist > self.cfg.cell_exit_radius
            )

        died = torch.zeros_like(fell_height)
        if self.cfg.terminate_on_fall:
            died |= fell_height | fell_angle
        if self.cfg.terminate_on_robot_ball_separation:
            died |= flew_off
        if self.cfg.cell_exit_radius > 0.0:
            died |= left_cell

        if self.cfg.fall_reset_delay_s >= 0.0:
            fallen = fell_height | fell_angle
            self._fall_steps = torch.where(fallen, self._fall_steps + 1, torch.zeros_like(self._fall_steps))
            delay_steps = max(1, int(round(self.cfg.fall_reset_delay_s / self.step_dt)))
            died |= self._fall_steps >= delay_steps

        if self.cfg.debug_done_log:
            self._dbg_step += 1
            # print every 30 steps so the render loop isn't flooded
            if self._dbg_step % 30 == 0 and died.any():
                print(
                    f"[done@step{self._dbg_step}] died={int(died.sum())}/{self.num_envs} "
                    f"| fell_angle(tip)={int(fell_angle.sum())} "
                    f"fell_height={int(fell_height.sum())} "
                    f"flew_off(1cm)={int(flew_off.sum())} "
                    f"left_cell={int(left_cell.sum())} "
                    f"| max_tilt={float(fall_angle.max())*57.3:.1f}deg",
                    flush=True,
                )
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        n = len(env_ids)

        # zero out action history for reset envs so the action-rate penalty starts clean
        self._raw_actions[env_ids] = 0.0
        self._prev_raw_actions[env_ids] = 0.0
        # clear the fall timer so a freshly reset (upright) env doesn't re-trigger
        self._fall_steps[env_ids] = 0

        # reset robot joints to zero (default)
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        env_origins = self.scene.env_origins[env_ids].clone()
        if self.cfg.spawn_grid_cell_size > 0.0:
            cell_size = self.cfg.spawn_grid_cell_size
            env_origins[:, :2] = (
                torch.floor(env_origins[:, :2] / cell_size) * cell_size + 0.5 * cell_size
            )

        # ball: at env origin XY, on the ground (z = radius). Stronger disturbance to break plateau.
        ball_pose = torch.zeros((n, 7), device=self.device)
        ball_pose[:, :3] = env_origins + torch.tensor([0.0, 0.0, BALL_RADIUS], device=self.device)
        ball_pose[:, 3] = 1.0  # quat w
        if self.cfg.debug_zero_init:
            ball_vel = torch.zeros((n, 6), device=self.device)
        else:
            ball_vel = sample_uniform(-0.02, 0.02, (n, 6), self.device)
        self.ball.write_root_pose_to_sim(ball_pose, env_ids)
        self.ball.write_root_velocity_to_sim(ball_vel, env_ids)

        # robot: directly above the ball, with random initial tilt orientation to force recovery learning
        if self.cfg.debug_zero_init:
            fall_direction = torch.zeros((n,), device=self.device)
            fall_angle = torch.zeros((n,), device=self.device)
        else:
            fall_direction = sample_uniform(0.0, 2.0 * math.pi, (n,), self.device)
            fall_angle = sample_uniform(
                self.cfg.initial_fall_angle_range[0],
                self.cfg.initial_fall_angle_range[1],
                (n,),
                self.device
            )
        cos_phi_2 = torch.cos(fall_angle / 2.0)
        sin_phi_2 = torch.sin(fall_angle / 2.0)

        # Tilt-only quaternion (w_t, x_t, y_t, 0): random tilt direction, yaw = 0.
        w_t = cos_phi_2
        x_t = -torch.sin(fall_direction) * sin_phi_2
        y_t = torch.cos(fall_direction) * sin_phi_2

        # Optionally compose a random heading (yaw about world-z) on top of the tilt so
        # the policy's residual drift points a different way per env instead of the whole
        # grid sliding together. yaw=0 reduces this back to the plain tilt quaternion.
        if self.cfg.spawn_random_yaw:
            psi = sample_uniform(0.0, 2.0 * math.pi, (n,), self.device)
        else:
            psi = torch.zeros((n,), device=self.device)
        cos_psi_2 = torch.cos(psi / 2.0)
        sin_psi_2 = torch.sin(psi / 2.0)

        robot_quat = torch.zeros((n, 4), device=self.device)
        robot_quat[:, 0] = cos_psi_2 * w_t
        robot_quat[:, 1] = cos_psi_2 * x_t - sin_psi_2 * y_t
        robot_quat[:, 2] = cos_psi_2 * y_t + sin_psi_2 * x_t
        robot_quat[:, 3] = sin_psi_2 * w_t

        # Rotate the position offset (body z-axis) into world so the wheels touch the ball
        # properly. Full third-column-of-R form -> stays correct once yaw makes z != 0.
        w, x, y, z = robot_quat[:, 0], robot_quat[:, 1], robot_quat[:, 2], robot_quat[:, 3]
        dx = 2.0 * (x * z + w * y) * ROBOT_OFFSET
        dy = 2.0 * (y * z - w * x) * ROBOT_OFFSET
        dz = (1.0 - 2.0 * (x ** 2 + y ** 2)) * ROBOT_OFFSET

        robot_pose = torch.zeros((n, 7), device=self.device)
        robot_pose[:, 0] = env_origins[:, 0] + dx
        robot_pose[:, 1] = env_origins[:, 1] + dy
        robot_pose[:, 2] = env_origins[:, 2] + BALL_RADIUS + dz
        robot_pose[:, 3:7] = robot_quat

        robot_root_vel = torch.zeros((n, 6), device=self.device)
        self.robot.write_root_pose_to_sim(robot_pose, env_ids)
        self.robot.write_root_velocity_to_sim(robot_root_vel, env_ids)


def _quat_fall_angle(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Angle between the robot's body z-axis and world z-axis.

    Input: quaternion in (w, x, y, z) convention, shape (N, 4).
    Returns angle in radians, shape (N,).
    """
    w, x, y, z = q_wxyz[:, 0], q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3]
    # body z-axis in world frame
    bz_z = 1.0 - 2.0 * (x * x + y * y)
    bz_z = torch.clamp(bz_z, -1.0, 1.0)
    return torch.acos(bz_z)


def _rotate_vector_by_quat_inverse(q_wxyz: torch.Tensor, v_w: torch.Tensor) -> torch.Tensor:
    """Rotates a vector from world frame to body frame using the conjugate of the quaternion.

    q_wxyz: shape (N, 4), quaternion in (w, x, y, z)
    v_w: shape (N, 3), vector in world frame
    """
    w, x, y, z = q_wxyz[:, 0], q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3]
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z

    v_b = torch.zeros_like(v_w)
    v_b[:, 0] = (1.0 - 2.0 * (yy + zz)) * v_w[:, 0] + (2.0 * (xy + wz)) * v_w[:, 1] + (2.0 * (xz - wy)) * v_w[:, 2]
    v_b[:, 1] = (2.0 * (xy - wz)) * v_w[:, 0] + (1.0 - 2.0 * (xx + zz)) * v_w[:, 1] + (2.0 * (yz + wx)) * v_w[:, 2]
    v_b[:, 2] = (2.0 * (xz + wy)) * v_w[:, 0] + (2.0 * (yz - wx)) * v_w[:, 1] + (1.0 - 2.0 * (xx + yy)) * v_w[:, 2]
    return v_b
