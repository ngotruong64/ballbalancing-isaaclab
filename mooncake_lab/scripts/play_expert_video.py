#!/usr/bin/env python3
"""Record the Mooncake expert-style demo video.

Runs on a dedicated env (Isaac-Mooncake-Centered-v0) that leaves the working
training/play envs untouched and only adds a gentle common-mode pull keeping each
robot at its grid-cell center. All robots face the same heading (aligned grid),
and a light real-world actuator noise keeps them visibly working to balance. The
result: a tidy grid where each robot stays put and only bows/tilts in place, then
resets when it tips past 50 degrees. Tune the centering via --recenter_gain /
--recenter_max_speed; crank --action_noise_std / --kick_* for a stability test.
"""

from __future__ import annotations

from _mooncake_video_common import VideoPreset, run_video_player


EXPERT_PRESET = VideoPreset(
    name="EXPERT",
    description="Record Mooncake expert-style video: aligned grid; robots bow/move freely within a 0.2 m deadzone, then gently/naturally ease back toward their cell center.",
    video_folder="videos/mooncake_expert",
    task="Isaac-Mooncake-Centered-v0",
    video_seconds=60.0,
    action_noise_std=0.03,
    action_noise_end_std=0.03,
    action_noise_ramp_seconds=1.0,
    burst_action_noise_std=0.0,
    burst_interval_min=60,
    burst_interval_max=140,
    burst_duration_min=18,
    burst_duration_max=45,
    initial_fall_angle_max=0.1,
    terminate_on_fall=True,
    terminate_on_robot_ball_separation=False,
    terminate_on_timeout=True,
    cell_exit_radius=0.6,
    debug_zero_init=False,
    spawn_random_yaw=False,
    recenter_gain=0.8,
    recenter_max_speed=0.3,
    recenter_deadzone=0.2,
    recenter_smooth=0.06,
    cam_origin="world",
    cam_eye=(7.181, -15.255, 2.822),
    cam_lookat=(6.232, -13.674, 2.047),
)


if __name__ == "__main__":
    run_video_player(EXPERT_PRESET)
