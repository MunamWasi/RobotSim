"""An LLM-driven agent: Claude plans, motion primitives execute.

    pip install anthropic          # Python 3.10+
    ant auth login                 # or: export ANTHROPIC_API_KEY=...

    python -m robotsim.runner --agent-path examples/agents/llm_agent.py \
        --scenario stack_v0 --steps 6000
    python -m robotsim.bench --agent-path examples/agents/llm_agent.py \
        --scenario stack_v0 --episodes 5

The model only chooses among safe primitives (pick, place_on, place_at,
move_to, open_gripper); it never outputs joint angles. See `robotsim/llm.py`
for the prompt, tool definitions and loop, and `robotsim/primitives.py` for
what each primitive does. Each episode makes a handful of API calls.
"""
from __future__ import annotations

from robotsim.llm import LLMPlanner


class Agent:
    def reset(self, obs, info):
        task = info.get("task") or "Touch the object named 'cube' with the tool."
        self.planner = LLMPlanner(info["tools"]["ik"], task)

    def act(self, obs):
        return self.planner.act(obs)
