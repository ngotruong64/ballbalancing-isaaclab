"""Mooncake ballbot balancing task — Isaac Lab port."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Mooncake-Direct-v0",
    entry_point=f"{__name__}.mooncake_env:MooncakeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mooncake_env:MooncakeEnvCfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Mooncake-Isolated-v0",
    entry_point=f"{__name__}.mooncake_env_isolated:MooncakeIsolatedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mooncake_env_isolated:MooncakeIsolatedEnvCfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Mooncake-Centered-v0",
    entry_point=f"{__name__}.mooncake_env_centered:MooncakeCenteredEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mooncake_env_centered:MooncakeCenteredEnvCfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
    },
)
