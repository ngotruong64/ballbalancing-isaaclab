"""Shared RL-Games video player utilities for Mooncake demo captures."""

from __future__ import annotations

import argparse
import glob
import math
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "source"))

import mooncake_isaaclab  # noqa: F401  -- registers the gym tasks
from isaaclab.app import AppLauncher


DEFAULT_TASK = "Isaac-Mooncake-Isolated-v0"
DEFAULT_CHECKPOINT = (
    "/home/truongnq/Desktop/mooncakeball/logs/rl_games/mooncake_direct/"
    "2026-05-28_23-45-25/nn/mooncake_direct.pth"
)


@dataclass(frozen=True)
class VideoPreset:
    name: str
    description: str
    video_folder: str
    video_seconds: float
    action_noise_std: float
    action_noise_end_std: float
    action_noise_ramp_seconds: float
    burst_action_noise_std: float
    burst_interval_min: int
    burst_interval_max: int
    burst_duration_min: int
    burst_duration_max: int
    initial_fall_angle_max: float
    terminate_on_fall: bool
    terminate_on_robot_ball_separation: bool
    terminate_on_timeout: bool
    cell_exit_radius: float
    debug_zero_init: bool = False
    fall_reset_delay_s: float = -1.0
    spawn_random_yaw: bool = False
    task: str = DEFAULT_TASK
    recenter_gain: float = 0.0
    recenter_max_speed: float = 0.4
    recenter_deadzone: float = 0.0
    recenter_smooth: float = 1.0
    cam_origin: str = "world"
    cam_eye: tuple[float, float, float] = (18.0, -26.0, 14.0)
    cam_lookat: tuple[float, float, float] = (0.0, 0.0, 0.2)
    kick_interval_min: int = 0
    kick_interval_max: int = 0
    kick_fraction: float = 0.0
    kick_linear_velocity_min: float = 0.0
    kick_linear_velocity_max: float = 0.0
    kick_angular_velocity: float = 0.0
    # Every forced_fall_interval_s seconds, slam a random forced_fall_fraction of the
    # envs hard enough to guarantee a tip-over. Set interval <= 0 to disable.
    forced_fall_interval_s: float = 0.0
    forced_fall_fraction: float = 0.0


def natural_video_fps(env_cfg) -> int:
    return max(1, int(round(1.0 / (env_cfg.sim.dt * env_cfg.decimation))))


def ffmpeg_executable() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe is not None:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def convert_latest_video_fps(video_folder: str, target_fps: int, capture_fps: int):
    if target_fps <= 0 or target_fps == capture_fps:
        return
    ffmpeg = ffmpeg_executable()
    if ffmpeg is None:
        print(f"[WARN] ffmpeg not found. Kept video at {capture_fps} fps.", flush=True)
        return
    candidates = [
        path for path in glob.glob(os.path.join(video_folder, "*.mp4"))
        if ".tmp-" not in os.path.basename(path)
    ]
    if not candidates:
        print(f"[WARN] No mp4 found in {os.path.abspath(video_folder)}.", flush=True)
        return
    src = max(candidates, key=os.path.getmtime)
    tmp = f"{src[:-4]}.tmp-{target_fps}fps.mp4"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        src,
        "-vf",
        f"fps={target_fps}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        tmp,
    ]
    print(f"[INFO] Converting {os.path.basename(src)} to {target_fps} fps.", flush=True)
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        print(f"[WARN] Could not convert video to {target_fps} fps.\n{result.stderr[-1200:]}", flush=True)
        return
    os.replace(tmp, src)
    print(f"[INFO] Final video: {src} ({target_fps} fps).", flush=True)


class FfmpegVideoRecorder:
    """Small RGB-frame MP4 recorder that avoids Gymnasium's MoviePy dependency."""

    def __init__(self, video_folder: str, width: int, height: int, fps: int, name: str):
        ffmpeg = ffmpeg_executable()
        if ffmpeg is None:
            raise RuntimeError("ffmpeg not found. Install ffmpeg or disable video with --no-video.")
        os.makedirs(video_folder, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(video_folder, f"mooncake_{name.lower()}_{timestamp}.mp4")
        self.width = width
        self.height = height
        self.process = subprocess.Popen(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-nostats",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-s",
                f"{width}x{height}",
                "-pix_fmt",
                "rgb24",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                self.path,
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write(self, frame):
        if self.process.stdin is None:
            return
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            raise RuntimeError(
                f"Rendered frame shape {frame.shape[:2]} does not match video size "
                f"{self.height}x{self.width}."
            )
        self.process.stdin.write(frame[:, :, :3].tobytes())

    def close(self):
        if self.process.stdin is not None:
            self.process.stdin.close()
        return_code = self.process.wait()
        if return_code != 0:
            stderr = ""
            if self.process.stderr is not None:
                stderr = self.process.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg failed with exit code {return_code}: {self.path}\n{stderr[-1200:]}")
        print(f"[INFO] Final video: {self.path}", flush=True)


def _build_parser(preset: VideoPreset) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=preset.description)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--task", type=str, default=preset.task)
    parser.add_argument("--agent", type=str, default="rl_games_cfg_entry_point")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rl_device", type=str, default=None, help="Override RL-Games device, e.g. cpu.")
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    parser.add_argument("--real-time", action="store_true", default=False)

    parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video_length", type=int, default=3600)
    parser.add_argument("--video_seconds", type=float, default=preset.video_seconds)
    parser.add_argument("--video_folder", type=str, default=preset.video_folder)
    parser.add_argument("--video_fps", type=int, default=30)
    parser.add_argument("--video_width", type=int, default=1998)
    parser.add_argument("--video_height", type=int, default=1080)
    parser.add_argument("--cam_eye", type=float, nargs=3, default=list(preset.cam_eye), metavar=("X", "Y", "Z"))
    parser.add_argument("--cam_lookat", type=float, nargs=3, default=list(preset.cam_lookat), metavar=("X", "Y", "Z"))
    parser.add_argument("--cam_origin", type=str, default=preset.cam_origin, choices=["world", "env"])

    parser.add_argument("--action_noise_std", type=float, default=preset.action_noise_std)
    parser.add_argument("--action_noise_end_std", type=float, default=preset.action_noise_end_std)
    parser.add_argument("--action_noise_ramp_seconds", type=float, default=preset.action_noise_ramp_seconds)
    parser.add_argument("--burst_action_noise_std", type=float, default=preset.burst_action_noise_std)
    parser.add_argument("--burst_interval_min", type=int, default=preset.burst_interval_min)
    parser.add_argument("--burst_interval_max", type=int, default=preset.burst_interval_max)
    parser.add_argument("--burst_duration_min", type=int, default=preset.burst_duration_min)
    parser.add_argument("--burst_duration_max", type=int, default=preset.burst_duration_max)
    parser.add_argument("--initial_fall_angle_max", type=float, default=preset.initial_fall_angle_max)
    parser.add_argument("--cell_exit_radius", type=float, default=preset.cell_exit_radius)
    parser.add_argument("--fall_reset_delay_s", type=float, default=preset.fall_reset_delay_s)
    parser.add_argument("--zero_init", action=argparse.BooleanOptionalAction, default=preset.debug_zero_init)
    parser.add_argument("--spawn_random_yaw", action=argparse.BooleanOptionalAction, default=preset.spawn_random_yaw)
    parser.add_argument("--recenter_gain", type=float, default=preset.recenter_gain)
    parser.add_argument("--recenter_max_speed", type=float, default=preset.recenter_max_speed)
    parser.add_argument("--recenter_deadzone", type=float, default=preset.recenter_deadzone)
    parser.add_argument("--recenter_smooth", type=float, default=preset.recenter_smooth)

    parser.add_argument("--kick_interval_min", type=int, default=preset.kick_interval_min)
    parser.add_argument("--kick_interval_max", type=int, default=preset.kick_interval_max)
    parser.add_argument("--kick_fraction", type=float, default=preset.kick_fraction)
    parser.add_argument("--kick_linear_velocity_min", type=float, default=preset.kick_linear_velocity_min)
    parser.add_argument("--kick_linear_velocity_max", type=float, default=preset.kick_linear_velocity_max)
    parser.add_argument("--kick_angular_velocity", type=float, default=preset.kick_angular_velocity)

    parser.add_argument("--forced_fall_interval_s", type=float, default=preset.forced_fall_interval_s)
    parser.add_argument("--forced_fall_fraction", type=float, default=preset.forced_fall_fraction)

    AppLauncher.add_app_launcher_args(parser)
    return parser


def _current_action_noise_std(args_cli, step_count: int, dt: float) -> float:
    noise_std = args_cli.action_noise_std
    if args_cli.action_noise_end_std != args_cli.action_noise_std:
        ramp_steps = max(1, int(round(args_cli.action_noise_ramp_seconds / dt)))
        alpha = min(1.0, step_count / ramp_steps)
        noise_std = (1.0 - alpha) * args_cli.action_noise_std + alpha * args_cli.action_noise_end_std
    return noise_std


def _apply_velocity_kicks(base_env, args_cli, step_count: int):
    if args_cli.kick_interval_min <= 0 or args_cli.kick_fraction <= 0.0:
        return
    import torch

    num_envs = base_env.num_envs
    count = max(1, min(num_envs, int(round(num_envs * args_cli.kick_fraction))))
    device = base_env.device
    env_ids = torch.randperm(num_envs, device=device)[:count]

    dirs = torch.randn((count, 2), device=device)
    dirs = dirs / torch.clamp(torch.linalg.norm(dirs, dim=-1, keepdim=True), min=1.0e-6)
    speeds = torch.empty((count,), device=device).uniform_(
        args_cli.kick_linear_velocity_min,
        args_cli.kick_linear_velocity_max,
    )

    ball_vel = torch.zeros((count, 6), device=device)
    ball_vel[:, :2] = dirs * speeds.unsqueeze(-1)
    ball_vel[:, 5] = torch.empty((count,), device=device).uniform_(-args_cli.kick_angular_velocity, args_cli.kick_angular_velocity)

    robot_vel = torch.zeros((count, 6), device=device)
    robot_vel[:, :2] = dirs * (0.4 * speeds).unsqueeze(-1)
    robot_vel[:, 3:6] = torch.randn((count, 3), device=device) * args_cli.kick_angular_velocity

    base_env.ball.write_root_velocity_to_sim(ball_vel, env_ids)
    base_env.robot.write_root_velocity_to_sim(robot_vel, env_ids)
    print(f"[INFO] Velocity kick at step {step_count}: {count}/{num_envs} envs", flush=True)


def _apply_forced_falls(base_env, fraction: float, step_count: int):
    """Slam a random subset of envs hard enough that they are guaranteed to topple.

    Each picked env gets a large angular velocity about a random horizontal axis
    (so the body pitches past the ~50° fall threshold within a fraction of a
    second, faster than the policy can recover) plus a matching horizontal shove,
    while the ball is nudged the opposite way to kick the support out.
    """
    if fraction <= 0.0:
        return
    import torch

    num_envs = base_env.num_envs
    count = max(1, min(num_envs, int(round(num_envs * fraction))))
    device = base_env.device
    env_ids = torch.randperm(num_envs, device=device)[:count]

    theta = torch.empty((count,), device=device).uniform_(0.0, 2.0 * math.pi)
    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    ang_speed = 12.0  # rad/s about the horizontal axis -> unrecoverable tip-over
    shove = 1.5       # m/s horizontal shove in the fall direction

    robot_vel = torch.zeros((count, 6), device=device)
    robot_vel[:, 0] = cos_t * shove          # vx toward the fall direction
    robot_vel[:, 1] = sin_t * shove          # vy
    robot_vel[:, 3] = -sin_t * ang_speed     # wx ) horizontal axis that tips the
    robot_vel[:, 4] = cos_t * ang_speed      # wy ) body top toward the fall dir
    base_env.robot.write_root_velocity_to_sim(robot_vel, env_ids)

    ball_vel = torch.zeros((count, 6), device=device)
    ball_vel[:, 0] = -cos_t * shove          # roll the ball out from under it
    ball_vel[:, 1] = -sin_t * shove
    base_env.ball.write_root_velocity_to_sim(ball_vel, env_ids)
    print(f"[INFO] Forced fall at step {step_count}: {count}/{num_envs} envs", flush=True)


def run_video_player(preset: VideoPreset):
    parser = _build_parser(preset)
    args_cli, hydra_args = parser.parse_known_args()
    if args_cli.video:
        args_cli.enable_cameras = True

    sys.argv = [sys.argv[0]] + hydra_args
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import torch
    from rl_games.common import env_configurations, vecenv
    from rl_games.common.player import BasePlayer
    from rl_games.torch_runner import Runner

    from isaaclab.envs import (
        DirectMARLEnv,
        DirectMARLEnvCfg,
        DirectRLEnvCfg,
        ManagerBasedRLEnvCfg,
        multi_agent_to_single_agent,
    )
    from isaaclab.utils.assets import retrieve_file_path
    from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.hydra import hydra_task_config

    @hydra_task_config(args_cli.task, args_cli.agent)
    def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
        env_cfg.episode_length_s = max(env_cfg.episode_length_s, args_cli.video_seconds + 5.0)
        env_cfg.initial_fall_angle_range = (0.0, args_cli.initial_fall_angle_max)
        env_cfg.debug_zero_init = args_cli.zero_init
        env_cfg.spawn_random_yaw = args_cli.spawn_random_yaw
        env_cfg.terminate_on_fall = preset.terminate_on_fall
        env_cfg.terminate_on_robot_ball_separation = preset.terminate_on_robot_ball_separation
        env_cfg.terminate_on_timeout = preset.terminate_on_timeout
        env_cfg.cell_exit_radius = args_cli.cell_exit_radius
        env_cfg.fall_reset_delay_s = args_cli.fall_reset_delay_s
        # Only the centered demo env (Isaac-Mooncake-Centered-v0) carries these.
        if hasattr(env_cfg, "recenter_gain"):
            env_cfg.recenter_gain = args_cli.recenter_gain
            env_cfg.recenter_max_speed = args_cli.recenter_max_speed
            env_cfg.recenter_deadzone = args_cli.recenter_deadzone
            env_cfg.recenter_smooth = args_cli.recenter_smooth

        if args_cli.video:
            env_cfg.viewer.resolution = (args_cli.video_width, args_cli.video_height)
        env_cfg.viewer.origin_type = args_cli.cam_origin
        env_cfg.viewer.eye = tuple(args_cli.cam_eye)
        env_cfg.viewer.lookat = tuple(args_cli.cam_lookat)
        video_capture_fps = natural_video_fps(env_cfg)
        if args_cli.video_seconds > 0:
            args_cli.video_length = int(round(args_cli.video_seconds * video_capture_fps))

        if args_cli.seed == -1:
            args_cli.seed = random.randint(0, 10000)
        agent_cfg["params"]["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["params"]["seed"]
        env_cfg.seed = agent_cfg["params"]["seed"]
        if args_cli.rl_device is not None:
            agent_cfg["params"]["config"]["device"] = args_cli.rl_device
            agent_cfg["params"]["config"]["device_name"] = args_cli.rl_device

        log_root_path = os.path.abspath(os.path.join("logs", "rl_games", agent_cfg["params"]["config"]["name"]))
        resume_path = retrieve_file_path(args_cli.checkpoint)
        log_dir = os.path.dirname(os.path.dirname(resume_path))
        env_cfg.log_dir = log_dir

        print(
            f"[INFO] Mooncake {preset.name} | task={args_cli.task} | num_envs={args_cli.num_envs} "
            f"| video={args_cli.video}",
            flush=True,
        )
        print(f"[INFO] Loading checkpoint: {resume_path}", flush=True)

        rl_device = agent_cfg["params"]["config"]["device"]
        clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
        clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)
        obs_groups = agent_cfg["params"]["env"].get("obs_groups")
        concate_obs_groups = agent_cfg["params"]["env"].get("concate_obs_groups", True)

        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

        if isinstance(env.unwrapped, DirectMARLEnv):
            env = multi_agent_to_single_agent(env)
        base_env = env.unwrapped
        video_recorder = None
        if args_cli.video:
            video_recorder = FfmpegVideoRecorder(
                args_cli.video_folder,
                args_cli.video_width,
                args_cli.video_height,
                video_capture_fps,
                preset.name,
            )
            print(f"[INFO] Recording video to: {os.path.abspath(args_cli.video_folder)}", flush=True)

        env = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions, obs_groups, concate_obs_groups)
        vecenv.register(
            "IsaacRlgWrapper",
            lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs),
        )
        env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

        agent_cfg["params"]["load_checkpoint"] = True
        agent_cfg["params"]["load_path"] = resume_path
        agent_cfg["params"]["config"]["num_actors"] = base_env.num_envs
        runner = Runner()
        runner.load(agent_cfg)
        agent: BasePlayer = runner.create_player()
        agent.restore(resume_path)
        agent.reset()

        dt = env.unwrapped.step_dt
        obs = env.reset()
        if isinstance(obs, dict):
            obs = obs["obs"]
        _ = agent.get_batch_size(obs, 1)
        if agent.is_rnn:
            agent.init_rnn()

        burst_interval_min = max(1, args_cli.burst_interval_min)
        burst_interval_max = max(burst_interval_min, args_cli.burst_interval_max)
        burst_duration_min = max(1, args_cli.burst_duration_min)
        burst_duration_max = max(burst_duration_min, args_cli.burst_duration_max)
        kick_interval_min = max(1, args_cli.kick_interval_min)
        kick_interval_max = max(kick_interval_min, args_cli.kick_interval_max)
        rng = random.Random(args_cli.seed)
        step_count = 0
        burst_end_step = -1
        next_burst_step = rng.randint(burst_interval_min, burst_interval_max)
        next_kick_step = rng.randint(kick_interval_min, kick_interval_max) if args_cli.kick_interval_min > 0 else -1
        forced_fall_interval_steps = (
            max(1, int(round(args_cli.forced_fall_interval_s / dt)))
            if args_cli.forced_fall_interval_s > 0.0 and args_cli.forced_fall_fraction > 0.0
            else -1
        )
        next_forced_fall_step = forced_fall_interval_steps

        while simulation_app.is_running():
            start_time = time.time()
            with torch.inference_mode():
                obs = agent.obs_to_torch(obs)
                actions = agent.get_action(obs, is_deterministic=agent.is_deterministic)

                noise_std = _current_action_noise_std(args_cli, step_count, dt)
                if args_cli.burst_action_noise_std > 0.0:
                    if step_count >= next_burst_step and step_count >= burst_end_step:
                        burst_duration = rng.randint(burst_duration_min, burst_duration_max)
                        burst_end_step = step_count + burst_duration
                        next_burst_step = burst_end_step + rng.randint(burst_interval_min, burst_interval_max)
                        print(
                            "[INFO] Noise burst "
                            f"steps {step_count}-{burst_end_step} std={args_cli.burst_action_noise_std}",
                            flush=True,
                        )
                    if step_count < burst_end_step:
                        noise_std = max(noise_std, args_cli.burst_action_noise_std)

                if noise_std > 0.0:
                    actions = actions + torch.randn_like(actions) * noise_std
                    if math.isfinite(clip_actions):
                        actions = actions.clamp(-clip_actions, clip_actions)

                obs, _, dones, _ = env.step(actions)

                if next_kick_step >= 0 and step_count >= next_kick_step:
                    _apply_velocity_kicks(base_env, args_cli, step_count)
                    next_kick_step = step_count + rng.randint(kick_interval_min, kick_interval_max)

                if forced_fall_interval_steps > 0 and step_count >= next_forced_fall_step:
                    _apply_forced_falls(base_env, args_cli.forced_fall_fraction, step_count)
                    next_forced_fall_step = step_count + forced_fall_interval_steps

                if video_recorder is not None:
                    video_recorder.write(base_env.render())

                if len(dones) > 0 and agent.is_rnn and agent.states is not None:
                    for state in agent.states:
                        state[:, dones, :] = 0.0

            step_count += 1
            if step_count == 1 or step_count % 300 == 0:
                print(
                    f"[{step_count:5d}] {preset.name} | noise={noise_std:.3f} "
                    f"| resets={int(dones.sum()) if hasattr(dones, 'sum') else 0}",
                    flush=True,
                )
            if args_cli.video and step_count >= args_cli.video_length:
                print(f"[{step_count:5d}] Video length reached.", flush=True)
                break

            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)

        env.close()
        if video_recorder is not None:
            video_recorder.close()
            convert_latest_video_fps(args_cli.video_folder, args_cli.video_fps, video_capture_fps)

    try:
        main()
    finally:
        simulation_app.close()
