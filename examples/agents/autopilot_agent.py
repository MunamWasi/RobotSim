"""Hand the controls to the scenario's own autopilot.

    python -m robotsim.runner --scenario sort_bolts --agent-path examples/agents/autopilot_agent.py
    python -m robotsim.bench  --scenario palletize  --agent-path examples/agents/autopilot_agent.py --episodes 10

Every scenario in the library, and most scenarios written as data, can be
solved by the general autopilot (`robotsim.autopilot.TaskController`): it
reads the goals and works through them with whatever head is mounted. An
agent gets a fresh one from `info["tools"]["autopilot"]()`, which returns
None when the autopilot has no plan for the scenario.

This is also what `runner` and `bench` do when no `--agent-path` is given. Use
it as the baseline to beat, and read `magnet_sort_agent.py` next to it for an
agent that is written by hand.
"""
from __future__ import annotations


class Agent:
    def reset(self, obs, info):
        self.ik = info["tools"]["ik"]
        self.controller = info["tools"]["autopilot"]()
        if self.controller is None:
            raise RuntimeError(f"{info['scenario']} has no autopilot for this robot")

    def act(self, obs):
        joints, gripper = self.controller.step(obs, self.ik)
        return {"joint_positions": joints, "gripper": gripper}
