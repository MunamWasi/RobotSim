"""Bolts into the bin with a magnet: a hand-written agent for a library scenario.

    python -m robotsim.runner --scenario sort_bolts --agent-path examples/agents/magnet_sort_agent.py
    python -m robotsim.bench  --scenario sort_bolts --agent-path examples/agents/magnet_sort_agent.py --episodes 10

It shows what an agent is given in a scenario that was written as data:

  * `info["objects"]` : what is in the world, by name:
                        {"bolt1": {"type": "bolt", "material": "steel", "mass": 0.054, "size": [..], "static": False}, ...}
  * `info["goals"]`   : the goals in words, such as "bolt1 is in the bin"
  * `info["robot"]`   : the robot: `table_top`, `tool_floor` (how close the head may come to a surface), `head`
  * `obs["objects"]`  : where each thing is now
  * `obs["tool"]`     : the head: {"type": "magnet", "on": True, "holding": "bolt2", ...}
  * `obs["goals"]`    : which goals are true now: [{"text": "bolt1 is in the bin", "met": False, "detail": ...}, ...]

and what it sends back: `{"joint_positions": [...], "tool": 1.0}`. `tool` 1
switches the head on and 0 switches it off, whatever the head is (a gripper
closes, a cup draws a vacuum, a magnet is powered, a torch strikes its arc).

The magnet is not glue. It pulls on steel that is within 3 cm of its face, and
`obs["tool"]["holding"]` names what is actually on it.
"""
from __future__ import annotations

import numpy as np

from robotsim.controllers import PoseServo, top_down_quat

TRAVEL = 0.22        # carry height above the table (m)
SLOW = 0.05          # speed of the last few centimetres down to a bolt (m/s)


class Agent:
    def reset(self, obs, info):
        self.ik = info["tools"]["ik"]
        self.table = info["robot"]["table_top"]
        things = info["objects"]
        self.bolts = sorted(name for name, thing in things.items() if thing["type"] == "bolt")
        self.bin = next(name for name, thing in things.items() if thing["type"] == "bin")
        self.height = {name: things[name]["size"][2] for name in self.bolts}
        self.servo = PoseServo(speed=0.30)
        self.servo.reset(obs["ee_position"], obs["ee_orientation"])
        self.quat = top_down_quat(0.0)
        self.dt = info["robot"]["control_dt"]
        self.bolt = None
        self.stage = "choose"
        self.tool = 0.0
        self.wait = 0

    def _goal_met(self, obs, bolt):
        return any(goal["met"] for goal in obs["goals"] if goal["text"].startswith(bolt + " "))

    def _go(self, position, speed=None):
        """Move the setpoint a step toward ``position``. True once the tool is there."""
        pos, quat = self.servo.step(np.asarray(position, dtype=np.float64), self.quat, self.dt, speed)
        self.joints = self.ik(pos, quat)
        return float(np.linalg.norm(pos - np.asarray(position, dtype=np.float64))) < 1e-3

    def act(self, obs):
        self.joints = obs["joint_positions"]
        tool_z = float(obs["ee_position"][2])

        if self.stage == "choose":
            left = [b for b in self.bolts if not self._goal_met(obs, b)]
            if not left:
                self._go([0.45, 0.0, self.table + TRAVEL])           # all done: wait over the table
                return {"joint_positions": self.joints, "tool": 0.0}
            self.bolt = left[0]
            self.stage = "above"

        bolt = np.asarray(obs["objects"][self.bolt], dtype=np.float64)
        bin_ = np.asarray(obs["objects"][self.bin], dtype=np.float64)

        if self.stage == "above":
            if self._go([bolt[0], bolt[1], self.table + TRAVEL]):
                self.stage = "down"
        elif self.stage == "down":
            # Power the magnet and come down on the bolt's head, slowly at the end.
            self.tool = 1.0
            top = self.table + self.height[self.bolt]
            near = tool_z - top < 0.04
            self._go([bolt[0], bolt[1], top + 0.001], SLOW if near else None)
            if obs["tool"]["holding"] == self.bolt:
                self.stage = "lift"
        elif self.stage == "lift":
            here = self.servo.pos
            if self._go([here[0], here[1], self.table + TRAVEL]):
                self.stage = "carry"
        elif self.stage == "carry":
            if obs["tool"]["holding"] != self.bolt:                  # it fell off on the way: start over
                self.tool, self.stage = 0.0, "choose"
            elif self._go([bin_[0], bin_[1], self.table + TRAVEL]):
                self.stage = "lower"
        elif self.stage == "lower":
            # Let go just above the rim, so the bolt drops into the bin and not across it.
            if self._go([bin_[0], bin_[1], self.table + 0.14]):
                self.tool, self.wait, self.stage = 0.0, 0, "release"
        elif self.stage == "release":
            self.wait += 1
            self._go([bin_[0], bin_[1], self.table + 0.14])
            if self.wait > 120:                                       # half a second for it to land
                self.stage = "rise"
        elif self.stage == "rise":
            if self._go([bin_[0], bin_[1], self.table + TRAVEL]):
                self.stage = "choose"

        return {"joint_positions": self.joints, "tool": self.tool}
