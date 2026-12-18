from __future__ import annotations
import json

class Agent:
    def reset(self, obs, info):
        pass

    def act(self, obs):
        # This is a STUB showing what you'd do:
        # 1) Convert obs -> a compact, text description (or attach images)
        # 2) Ask an LLM for a high-level command (e.g. "move above cube")
        # 3) Convert that to joint targets via primitives (IK / motion planning)
        #
        # IMPORTANT: Don't let the LLM output raw torques/angles in production.
        # Constrain it to a small set of safe primitives.
        prompt = {
            "task": "Reach the cube with the end effector.",
            "state": {
                "ee_position": obs["ee_position"].tolist(),
                "cube_position": obs["cube_position"].tolist(),
            },
            "allowed_actions": ["MOVE_ABOVE_CUBE", "MOVE_TO_CUBE", "HOME"],
        }
        _ = json.dumps(prompt)

        # For now: do nothing (hold position)
        return {"joint_positions": obs["joint_positions"], "gripper": 1.0}
