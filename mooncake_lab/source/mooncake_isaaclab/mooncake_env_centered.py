"""Mooncake expert-demo environment: actively keeps each robot centered in its cell.

Separate, self-contained variant for the final expert demo video. It subclasses
``MooncakeIsolatedEnv`` so it reuses the exact same (working) replicated-physics
scene, the same observation/action/reward contract and the same checkpoint -- the
ONLY addition is a gentle common-mode pull that removes each env's horizontal drift
so robots stay at their grid-cell center while still bowing/tilting and resetting
normally.

Nothing in ``mooncake_env.py`` / ``mooncake_env_isolated.py`` is modified.
"""

from __future__ import annotations

import torch

from isaaclab.utils import configclass

from .mooncake_env_isolated import MooncakeIsolatedEnv, MooncakeIsolatedEnvCfg


@configclass
class MooncakeCenteredEnvCfg(MooncakeIsolatedEnvCfg):
    """Isolated env + an active recentering pull (default off)."""

    # Proportional gain [1/s] pulling robot+ball back toward their cell origin.
    # <= 0 disables the pull, so the env behaves exactly like MooncakeIsolatedEnv.
    recenter_gain = 0.0
    # Clamp on the recentering speed [m/s].
    recenter_max_speed = 0.4
    # Free-movement radius [m]: robots roam/bow freely inside this; the pull only
    # kicks in once a robot/ball drifts past it.
    recenter_deadzone = 0.0
    # Easing factor in (0, 1]: how much of the gap to the homing velocity is closed
    # each control step. 1.0 = snap straight to it (feels like an external shove);
    # small (e.g. 0.05) eases the velocity in gradually so it looks like the robot
    # naturally drifting back to center.
    recenter_smooth = 1.0


class MooncakeCenteredEnv(MooncakeIsolatedEnv):
    """MooncakeIsolatedEnv that gently holds each robot at its grid-cell center."""

    cfg: MooncakeCenteredEnvCfg

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # Keep the unchanged wheel-IK from the base env.
        super()._pre_physics_step(actions)

        if self.cfg.recenter_gain <= 0.0:
            return

        # Displacement of each env from its cell origin.
        origin_xy = self.scene.env_origins[:, :2]
        disp = self.ball.data.root_pos_w[:, :2] - origin_xy
        dist = torch.linalg.norm(disp, dim=-1)

        # Free-movement deadzone: robots roam/bow freely inside recenter_deadzone; only
        # pull back the envs that have drifted past it.
        env_ids = (dist > self.cfg.recenter_deadzone).nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel() == 0:
            return

        # Common-mode recentering: null the shared horizontal drift of robot+ball and
        # bias it toward the cell origin, applying the SAME correction to both bodies so
        # their relative pose (and the wheel<->ball contact) is preserved. That keeps the
        # balancing motion and the tilt/bow untouched -- only the common drift is removed.
        v_target = (-self.cfg.recenter_gain * disp[env_ids]).clamp(
            -self.cfg.recenter_max_speed, self.cfg.recenter_max_speed
        )

        ball_lin = self.ball.data.root_lin_vel_w[env_ids].clone()
        ball_ang = self.ball.data.root_ang_vel_w[env_ids]
        robot_lin = self.robot.data.root_lin_vel_w[env_ids].clone()
        robot_ang = self.robot.data.root_ang_vel_w[env_ids]

        common = 0.5 * (ball_lin[:, :2] + robot_lin[:, :2])
        # Ease the common-mode velocity toward the homing target instead of snapping to
        # it: each step closes only `recenter_smooth` of the gap, so the robot gradually
        # accelerates home and eases off near center -- looks like self-correction, not a
        # shove. recenter_smooth=1.0 reproduces the old hard SET.
        delta = self.cfg.recenter_smooth * (v_target - common)
        ball_lin[:, :2] += delta
        robot_lin[:, :2] += delta

        self.ball.write_root_velocity_to_sim(torch.cat([ball_lin, ball_ang], dim=-1), env_ids)
        self.robot.write_root_velocity_to_sim(torch.cat([robot_lin, robot_ang], dim=-1), env_ids)
