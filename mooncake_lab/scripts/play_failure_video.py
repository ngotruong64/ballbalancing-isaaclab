#!/usr/bin/env python3
"""Record the Mooncake failure-style demo video.

The failure version disables fall/off-grid resets and ramps disturbance so the
robots increasingly scatter away from the grid.
"""

from __future__ import annotations

from _mooncake_video_common import VideoPreset, run_video_player


FAILURE_PRESET = VideoPreset(
    name="FAILURE",
    description="Record Mooncake failure-style video: frequent falls and increasing scatter.",
    video_folder="videos/mooncake_failure",
    video_seconds=60.0,
    action_noise_std=0.04,
    action_noise_end_std=0.75,
    action_noise_ramp_seconds=45.0,
    burst_action_noise_std=0.45,
    burst_interval_min=70,
    burst_interval_max=150,
    burst_duration_min=20,
    burst_duration_max=60,
    initial_fall_angle_max=0.16,
    terminate_on_fall=False,
    terminate_on_robot_ball_separation=False,
    terminate_on_timeout=False,
    cell_exit_radius=-1.0,
    fall_reset_delay_s=2.0,
    kick_interval_min=45,
    kick_interval_max=90,
    kick_fraction=0.08,
    kick_linear_velocity_min=0.8,
    kick_linear_velocity_max=1.8,
    kick_angular_velocity=5.0,
    cam_origin="world",
    cam_eye=(7.181, -15.255, 2.822),
    cam_lookat=(6.232, -13.674, 2.047),
)


if __name__ == "__main__":
    run_video_player(FAILURE_PRESET)
