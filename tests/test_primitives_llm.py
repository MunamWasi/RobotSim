"""Headless tests for motion primitives and the LLM planner loop.

The planner is exercised with a scripted stand-in for the API client, so no
network access or credentials are needed.

    .venv/bin/python tests/test_primitives_llm.py
"""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robotsim.env import RobotEnv, EnvConfig  # noqa: E402
from robotsim.llm import LLMPlanner, TOOLS  # noqa: E402
from robotsim.primitives import SKILLS, SkillExecutor  # noqa: E402
from robotsim.scenarios import Scenario, list_scenarios, make_scenario, register_scenario  # noqa: E402


def _run_skill(env, ex, obs, name, args):
    prim = ex.start(name, args, obs)
    info = {}
    success = False
    while ex.busy:
        obs, _r, _d, info = env.step(ex.step(obs))
        success = success or bool(info.get("success"))
    return obs, prim.result, success


def test_pick_and_place_on_stack_the_cube():
    env = RobotEnv(EnvConfig(gui=False, scenario="stack_v0"))
    obs = env.reset(seed=1)
    ex = SkillExecutor(env.ik)
    obs, res, _ = _run_skill(env, ex, obs, "pick", {"object": "cube"})
    assert res["ok"] and obs["grasped_object"] == "cube", res
    obs, res, success = _run_skill(env, ex, obs, "place_on", {"object": "base"})
    assert res["ok"], res
    # Hold for a moment so the scenario sees the cube at rest.
    for _ in range(60):
        obs, _r, _d, info = env.step(ex.step(obs))
        success = success or bool(info.get("success"))
    assert success, "stack_v0 should report success after pick + place_on"
    env.close()


def test_primitives_reject_impossible_requests():
    env = RobotEnv(EnvConfig(gui=False, scenario="stack_v0"))
    obs = env.reset(seed=0)
    ex = SkillExecutor(env.ik)
    for name, args, needle in [
        ("place_on", {"object": "base"}, "not holding"),
        ("pick", {"object": "banana"}, "unknown object"),
        ("move_to", {"x": 3.0, "y": 0.0, "z": 0.6}, "outside"),
    ]:
        prim = ex.start(name, args, obs)
        assert prim.done and not prim.result["ok"], (name, prim.result)
        assert needle in prim.result["message"], prim.result
    try:
        ex.start("teleport", {}, obs)
        raise AssertionError("unknown skill should raise")
    except KeyError:
        pass
    env.close()


class _FakeClient:
    """Plays back scripted assistant turns and records what it was sent."""

    def __init__(self, turns):
        self._turns = list(turns)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        calls = self._turns.pop(0)
        content = [SimpleNamespace(type="tool_use", id=f"toolu_{len(self.requests)}_{i}", name=n, input=a)
                   for i, (n, a) in enumerate(calls)]
        if not calls:
            content = [SimpleNamespace(type="text", text="The cube is stacked.")]
        return SimpleNamespace(content=content, stop_reason="tool_use" if calls else "end_turn")


def test_llm_planner_loop_with_scripted_model():
    env = RobotEnv(EnvConfig(gui=False, scenario="stack_v0"))
    obs = env.reset(seed=2)
    client = _FakeClient([
        [("place_on", {"object": "base"})],                       # mistake: nothing held yet
        [("pick", {"object": "cube"}), ("place_on", {"object": "base"})],
        [],
    ])
    planner = LLMPlanner(env.ik, make_scenario("stack_v0").instruction, client=client, verbose=False)

    success = False
    for _ in range(4000):
        obs, _r, done, info = env.step(planner.act(obs))
        success = success or bool(info.get("success"))
        if planner.finished:
            break
    assert success, planner.log
    assert planner.finished and planner.final_text == "The cube is stacked."
    assert [e["ok"] for e in planner.log] == [False, True, True], planner.log

    first = client.requests[0]
    assert "Stack" in first["messages"][0]["content"] and first["tools"] is TOOLS
    # The failed call comes back flagged, and both results of the parallel turn
    # are returned together in a single user message.
    err = client.requests[1]["messages"][-1]["content"]
    assert err[0]["is_error"] is True and "not holding" in json.loads(err[0]["content"])["message"]
    both = client.requests[2]["messages"][-1]["content"]
    assert [r["type"] for r in both] == ["tool_result", "tool_result"]
    env.close()


def test_tool_definitions_match_skills():
    assert {t["name"] for t in TOOLS} == set(SKILLS)
    for t in TOOLS:
        assert t["strict"] is True and t["input_schema"]["additionalProperties"] is False


def test_register_scenario():
    class Hold(Scenario):
        key = "test_hold_v0"
        display_name = "Hold"
        max_steps = 5

        def reward_done(self, env, obs, t):
            return 0.0, t >= self.max_steps, {"success": True}

    register_scenario(Hold(), replace=True)
    assert "test_hold_v0" in [s["key"] for s in list_scenarios()]
    env = RobotEnv(EnvConfig(gui=False, scenario="test_hold_v0"))
    obs = env.reset(seed=0)
    done = False
    for _ in range(5):
        obs, _r, done, info = env.step({"joint_positions": obs["joint_positions"]})
    assert done and info["success"]
    env.close()


if __name__ == "__main__":
    tests = [
        test_pick_and_place_on_stack_the_cube,
        test_primitives_reject_impossible_requests,
        test_llm_planner_loop_with_scripted_model,
        test_tool_definitions_match_skills,
        test_register_scenario,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
