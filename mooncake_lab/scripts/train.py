"""Thin wrapper that registers the mooncake task and delegates to Isaac Lab's rl_games trainer."""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "source"))

# Make sure the task is registered before Isaac Lab's train script parses --task.
import mooncake_isaaclab  # noqa: F401

ISAAC_LAB_TRAIN = "/home/truongnq/IsaacLab/scripts/reinforcement_learning/rl_games/train.py"

# Default task if user doesn't pass --task
if "--task" not in sys.argv:
    sys.argv.extend(["--task", "Isaac-Mooncake-Direct-v0"])

with open(ISAAC_LAB_TRAIN) as f:
    code = compile(f.read(), ISAAC_LAB_TRAIN, "exec")

# Run Isaac Lab train.py as if invoked directly, but with our task already registered.
exec(code, {"__name__": "__main__", "__file__": ISAAC_LAB_TRAIN})
