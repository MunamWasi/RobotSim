from __future__ import annotations
import numpy as np

class Agent:
    def reset(self, obs, info):
        self.rng = np.random.default_rng(info.get("seed", 0))

    def act(self, obs):
        # Random joint targets in a safe-ish range.
        # Real agents should respect joint limits (the env will clip too).
        targets = self.rng.uniform(low=-1.5, high=1.5, size=(len(obs["joint_positions"]),)).astype(np.float32)
        return {"joint_positions": targets, "gripper": 1.0}
