"""Headless test: the scripted PickPlaceController completes pick_place_v0.

Runs the controller against a DIRECT (headless) PyBullet env across several
seeds on both robots and checks two things: the cube ends up on the pad with
the gripper open, and the grip that carried it there was a proper one, with the
fingers square on two opposite faces and the cube centred between them.

    .venv/bin/python tests/test_pick_place.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robotsim.controllers import PickPlaceController, flat_yaw, tool_yaw, wrap_quarter  # noqa: E402
from robotsim.env import RobotEnv, EnvConfig  # noqa: E402

CUBE = 0.08


def run_episode(seed: int, robot_key: str = "six_axis_arm", max_steps: int = 5000):
    env = RobotEnv(EnvConfig(gui=False, scenario="pick_place_v0", robot_key=robot_key))
    obs = env.reset(seed=seed)
    ctrl = PickPlaceController()

    done = False
    info = {}
    grip = None          # measurements taken while the cube is in the air
    steps = 0
    for steps in range(1, max_steps + 1):
        joints, gripper = ctrl.compute(env)
        obs, _r, done, info = env.step({"joint_positions": joints, "gripper": gripper})
        if grip is None and obs["grasped"] and ctrl.phase == "transfer":
            offset = np.asarray(obs["cube_position"], dtype=np.float64) - obs["ee_position"]
            grip = {
                "centre_error": float(np.linalg.norm(offset)),
                "yaw_error": abs(wrap_quarter(tool_yaw(obs["ee_orientation"])
                                              - flat_yaw(obs["cube_orientation"]))),
                "opening": float(obs["gripper_opening"]),
                "force": float(obs["grip_force"]),
            }
        if done:
            break

    result = {
        "done": bool(done),
        "steps": steps,
        "phase": ctrl.phase,
        "failed": ctrl.failed,
        "grip": grip,
        "placed": bool(info.get("placed", False)),
        "dist_cube_target": float(info.get("dist_cube_target", 9.9)),
        "final_grasped": bool(obs["grasped"]),
        "cube_yaw": abs(wrap_quarter(flat_yaw(obs["cube_orientation"]))),
    }
    env.close()
    return result


def test_pick_place_completes_multiple_seeds():
    for robot_key in ("six_axis_arm", "ur5_like"):
        for seed in range(8):
            r = run_episode(seed, robot_key)
            grip = r["grip"]
            print(f"{robot_key} seed={seed}: steps={r['steps']} placed={r['placed']} "
                  f"off pad centre {r['dist_cube_target'] * 1000:.1f} mm, grip {grip}")
            where = f"{robot_key} seed {seed}"
            assert r["placed"] and not r["failed"], f"{where}: did not place the cube: {r}"
            assert not r["final_grasped"], f"{where}: still holding the cube at the end"
            assert r["dist_cube_target"] < 0.005, f"{where}: {r['dist_cube_target']:.3f} m off the pad centre"
            assert r["cube_yaw"] < math.radians(3), f"{where}: cube not squared up with the pad"

            assert grip is not None, f"{where}: the cube was never carried"
            assert grip["centre_error"] < 0.003, f"{where}: cube off-centre in the hand: {grip}"
            assert grip["yaw_error"] < math.radians(2), f"{where}: fingers not square on the cube: {grip}"
            assert abs(grip["opening"] - CUBE) < 0.002, f"{where}: fingers not closed on the cube: {grip}"
            assert grip["force"] > 5.0, f"{where}: weak grip: {grip}"


if __name__ == "__main__":
    try:
        test_pick_place_completes_multiple_seeds()
        print("\nPASS  test_pick_place_completes_multiple_seeds")
        sys.exit(0)
    except Exception as e:  # noqa: BLE001
        print(f"\nFAIL  {e}")
        sys.exit(1)
