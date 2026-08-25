"""Play / evaluate a trained mooncake policy with rendering."""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "source"))

import mooncake_isaaclab  # noqa: F401  -- registers the gym task

ISAAC_LAB_PLAY = "/home/truongnq/IsaacLab/scripts/reinforcement_learning/rl_games/play.py"

if "--task" not in sys.argv:
    sys.argv.extend(["--task", "Isaac-Mooncake-Direct-v0"])

with open(ISAAC_LAB_PLAY) as f:
    code = compile(f.read(), ISAAC_LAB_PLAY, "exec")

exec(code, {"__name__": "__main__", "__file__": ISAAC_LAB_PLAY})
