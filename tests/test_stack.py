"""Headless test: the scripted controller stacks the cube in stack_v0.

    .venv/bin/python tests/test_stack.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robotsim.env import RobotEnv, EnvConfig  # noqa: E402
from robotsim.controllers import PickPlaceController  # noqa: E402


def _run(seed: int, robot_key: str):
    env = RobotEnv(EnvConfig(gui=False, scenario="stack_v0", robot_key=robot_key))
    obs = env.reset(seed=seed)
    assert set(obs["objects"]) == {"cube", "base"}, obs["objects"]
    ctrl = env.scenario.make_controller()
    assert isinstance(ctrl, PickPlaceController)
    info = {}
    grabbed = set()
    for _ in range(5000):
        joints, gripper = ctrl.compute(env)
        obs, _r, done, info = env.step({"joint_positions": joints, "gripper": gripper})
        if obs["grasped_object"]:
            grabbed.add(obs["grasped_object"])
        if done:
            break
    env.close()
    return info, grabbed


def test_stack_completes_multiple_seeds():
    for robot_key in ("six_axis_arm", "ur5_like"):
        for seed in range(6):
            info, grabbed = _run(seed, robot_key)
            print(f"{robot_key} seed={seed}: stacked={info.get('stacked')} "
                  f"xy={info.get('dist_cube_target', 9.9):.3f} dz={info.get('height_error', 9.9):.3f}")
            assert info.get("success"), f"{robot_key} seed {seed}: not stacked: {info}"
            assert grabbed == {"cube"}, f"{robot_key} seed {seed}: grabbed {grabbed}, expected only the cube"


if __name__ == "__main__":
    try:
        test_stack_completes_multiple_seeds()
        print("\nPASS  test_stack_completes_multiple_seeds")
        sys.exit(0)
    except Exception as e:  # noqa: BLE001
        print(f"\nFAIL  {e}")
        sys.exit(1)
