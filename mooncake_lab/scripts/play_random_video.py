#!/usr/bin/env python3
"""Record the Mooncake random-disturbance demo video.

Unlike the failure version (which ramps noise ever higher so every robot
scatters), this scenario keeps a moderate, non-ramping disturbance: random
noise bursts and occasional velocity kicks hit the robot at unpredictable
times, so it mostly balances but every so often loses it and falls naturally.
On top of that, every 5 seconds a random 20% of the envs get slammed hard
enough to be guaranteed to topple. Each fall plays out, then the env resets a
couple seconds later.
"""

from __future__ import annotations

from _mooncake_video_common import VideoPreset, run_video_player


RANDOM_PRESET = VideoPreset(
    name="RANDOM",
    description="Record Mooncake random-disturbance video: random noise plus a guaranteed forced topple of random envs every 5s.",
    video_folder="videos/mooncake_random",
    video_seconds=60.0,
    action_noise_std=0.05,
    action_noise_end_std=0.05,
    action_noise_ramp_seconds=1.0,
    burst_action_noise_std=0.4,
    burst_interval_min=45,
    burst_interval_max=130,
    burst_duration_min=12,
    burst_duration_max=35,
    initial_fall_angle_max=0.05,
    terminate_on_fall=False,
    terminate_on_robot_ball_separation=False,
    terminate_on_timeout=False,
    cell_exit_radius=-1.0,
    fall_reset_delay_s=2.0,
    kick_interval_min=55,
    kick_interval_max=150,
    kick_fraction=0.12,
    kick_linear_velocity_min=0.5,
    kick_linear_velocity_max=1.2,
    kick_angular_velocity=3.5,
    forced_fall_interval_s=5.0,
    forced_fall_fraction=0.2,
    cam_origin="world",
    cam_eye=(7.181, -15.255, 2.822),
    cam_lookat=(6.232, -13.674, 2.047),
)


if __name__ == "__main__":
    run_video_player(RANDOM_PRESET)
