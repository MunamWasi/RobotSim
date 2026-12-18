"""Reach the cube: the smallest useful agent.

    python -m robotsim.runner --agent-path examples/agents/ik_agent.py \\
        --scenario reach_cube_v0

It hovers the open gripper above the cube, turned so the fingers line up with
two of the cube's sides, then lowers it until the cube sits between the
fingers. Everything it needs comes from the observation and the `ik` tool:

  * `obs["cube_position"]`, `obs["cube_orientation"]` : where the cube is and how it is turned
  * `obs["ee_position"]`     : the tool centre point (middle of the grasp)
  * `info["tools"]["ik"]`    : (position, quaternion) -> joint targets
"""
from __future__ import annotations

import numpy as np

from robotsim.controllers import flat_yaw, nearest_grasp_yaw, tool_yaw, top_down_quat


# The runner expects a class named `Agent`
class Agent:
    def reset(self, obs, info):
        self.ik = info["tools"]["ik"]
        self.phase = 0
        # A cube can be straddled at any quarter turn; take the one nearest to
        # how the gripper is turned now.
        self.yaw = nearest_grasp_yaw(flat_yaw(obs["cube_orientation"]), tool_yaw(obs["ee_orientation"]))

    def act(self, obs):
        cube = np.array(obs["cube_position"], dtype=np.float32)
        ee = np.array(obs["ee_position"], dtype=np.float32)

        # Phase 0: hover above the cube. Phase 1: lower the fingers around it.
        above = cube + np.array([0.0, 0.0, 0.12], dtype=np.float32)
        if self.phase == 0 and float(np.linalg.norm(ee - above)) < 0.005:
            self.phase = 1
        target = above if self.phase == 0 else cube

        # The joint motors are speed limited, so asking for the final pose
        # outright gives a smooth move (see robotsim.controllers.PoseServo for
        # straight-line motion).
        joints = self.ik(target, top_down_quat(self.yaw))
        return {"joint_positions": joints, "gripper": 1.0}
