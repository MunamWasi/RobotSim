"""A scripted pick-and-place agent for `pick_place_v0` and `stack_v0`.

Run it:

    python -m robotsim.runner --agent-path examples/agents/pick_place_agent.py \
        --scenario pick_place_v0 --steps 6000

Score it over many seeds:

    python -m robotsim.bench --agent-path examples/agents/pick_place_agent.py \
        --scenario stack_v0 --episodes 20

It wraps `robotsim.controllers.PickPlaceController`, the same state machine
Studio's autopilot uses. That controller only needs the public agent API, so
read it as a worked example of driving a grasp from your own code:

  * `obs["objects"]["cube"]`, `obs["object_orientations"]["cube"]` : the cube's pose
  * `obs["gripper_opening"]` : measured gap between the finger pads, in metres
  * `obs["grasped"]`         : True only while both fingers are squeezing an object
  * `obs["target_position"]` : where the cube's center must end up
  * `info["tools"]["ik"]`    : (pos, quat, elbow=, wrist=) -> joint targets
  * return `{"joint_positions": [...], "gripper": g}` with g from 1.0 (open) to 0.0 (closed)

Nothing sticks to the gripper. The cube comes along only because the two
finger pads squeeze it, so the fingers have to be lined up with its sides and
centred on it before they close.
"""
from __future__ import annotations

from robotsim.controllers import PickPlaceController


class Agent:
    def reset(self, obs, info):
        self.ik = info["tools"]["ik"]
        self.controller = PickPlaceController()

    def act(self, obs):
        joints, gripper = self.controller.step(obs, self.ik)
        return {"joint_positions": joints, "gripper": gripper}
