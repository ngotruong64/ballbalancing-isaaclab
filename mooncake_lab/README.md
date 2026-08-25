# Mooncake Ballbot — Isaac Lab port

Ballbot balancing task ported from
[teerameth/omni.isaac.fiborobotlab](https://github.com/teerameth/omni.isaac.fiborobotlab)
(OmniIsaacGymEnvs, Isaac Sim 2022/2023) to **Isaac Lab 2.3.2 + Isaac Sim 5.1.0**.

## Layout

    mooncake_lab/
    ├── scripts/
    │   ├── train.py      # PPO training with rl_games
    │   └── play.py       # play a trained checkpoint with rendering
    └── source/
        └── mooncake_isaaclab/
            ├── __init__.py        # registers gym task Isaac-Mooncake-Direct-v0
            ├── mooncake_cfg.py    # ArticulationCfg (USD path, actuators)
            ├── mooncake_env.py    # DirectRLEnv + DirectRLEnvCfg
            ├── agents/
            │   └── rl_games_ppo_cfg.yaml
            └── assets/
                ├── mooncake.usd          # converted from URDF
                ├── mooncake.urdf
                └── meshes/

## Quick start

The Isaac Lab conda env is `env_isaaclab`. EULA acceptance must be set in the environment.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
PY=/home/truongnq/miniconda3/envs/env_isaaclab/bin/python

# Headless training (faster, no GUI)
$PY mooncake_lab/scripts/train.py --num_envs 1024 --max_iterations 500 --headless

# Training with viewport
$PY mooncake_lab/scripts/train.py --num_envs 256 --max_iterations 500

# Play a checkpoint with rendering
$PY mooncake_lab/scripts/play.py --num_envs 8 --checkpoint logs/rl_games/mooncake_direct/<run-dir>/nn/<file>.pth
```

`--num_envs` must satisfy `num_envs * horizon_length % minibatch_size == 0`
(default `horizon_length=64`, `minibatch_size=1024`). 32 envs minimum.

## Differences vs. the original

- **Framework**: `omniisaacgymenvs.RLTask` → `isaaclab.envs.DirectRLEnv`.
- **Ball**: was a USD sphere added in `set_up_scene`; now a `RigidObject` with `SphereCfg`.
- **IMU sensor**: original task read a real `_isaac_sensor` IMU. The IMU prim attached to
  the URDF is not currently wired into Isaac Lab's sensor pipeline, so observations 3..8
  use the robot's root linear/angular velocities as a proxy. If you need the true IMU
  signal, attach an `IMUCfg` (from `isaaclab.sensors`) to `base_plate`.
- **Drive control**: original poked the USD `DriveAPI` per-env per-step. Isaac Lab uses
  `ImplicitActuatorCfg` and `set_joint_effort_target` on the wheel joints.
- **Reward**: kept the two dominant terms — alive bonus + quaternion-distance to upright —
  plus the original termination penalties.

## Known harmless warnings

The URDF importer leaves a few unresolved-reference warnings for tiny passive omni-wheel
rollers (e.g. `roller_2_1_6/visuals`). The collision/inertial properties are intact, so
physics is correct; only those small visual meshes are missing.
