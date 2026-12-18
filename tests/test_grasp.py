"""Headless tests for the gripper: grasping is physics, not bookkeeping.

Nothing is ever attached to the hand. These tests check that a cube comes
along only when the two finger pads really squeeze it, and that a close which
misses the cube picks nothing up.

    .venv/bin/python tests/test_grasp.py

or with pytest:

    .venv/bin/python -m pytest tests/
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pybullet as p

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robotsim.controllers import PoseServo, flat_yaw, top_down_quat  # noqa: E402
from robotsim.env import RobotEnv, EnvConfig  # noqa: E402

CUBE = 0.08


def _make_env(scenario: str = "pick_place_v0", robot_key: str = "six_axis_arm") -> RobotEnv:
    return RobotEnv(EnvConfig(gui=False, scenario=scenario, robot_key=robot_key))


class Hand:
    """Drives the gripper top-down in straight lines, like the controllers do."""

    def __init__(self, env: RobotEnv):
        self.env = env
        self.servo = PoseServo()
        obs = env._get_obs()
        self.servo.reset(obs["ee_position"], obs["ee_orientation"])
        self.obs = obs

    def move(self, pos, yaw, gripper, seconds=1.5, speed=0.3):
        quat = top_down_quat(yaw)
        for _ in range(int(seconds * 240)):
            sp, sq = self.servo.step(pos, quat, 1.0 / 240.0, speed)
            self.obs, _r, _d, _info = self.env.step(
                {"joint_positions": self.env.ik(sp, sq), "gripper": gripper})
        return self.obs

    def hold(self, gripper, seconds=0.6):
        return self.move(self.servo.pos, 0.0 if self.servo.quat is None else self._yaw(), gripper, seconds)

    def _yaw(self):
        from robotsim.controllers import tool_yaw
        return tool_yaw(self.servo.quat)


def _cube_pose(obs):
    return np.array(obs["cube_position"], dtype=np.float64), flat_yaw(obs["cube_orientation"])


def _close_on(env, offset_along=0.0, offset_across=0.0, offset_up=0.0, yaw_error=0.0):
    """Lower the open gripper at an offset from the cube, close it, then lift 15 cm."""
    obs = env._get_obs()
    cube, yaw = _cube_pose(obs)
    c, s = math.cos(yaw), math.sin(yaw)
    spot = cube + np.array([c * offset_along - s * offset_across,
                            s * offset_along + c * offset_across, offset_up])
    hand = Hand(env)
    hand.move(spot + [0, 0, 0.10], yaw + yaw_error, 1.0)
    hand.move(spot, yaw + yaw_error, 1.0, seconds=1.2, speed=0.15)
    closed = hand.move(spot, yaw + yaw_error, 0.0, seconds=0.9)
    lifted = hand.move(spot + [0, 0, 0.15], yaw + yaw_error, 0.0)
    return hand, closed, lifted


def test_open_gripper_never_grasps():
    """A gripper that stays open holds nothing, even with the cube between its fingers."""
    env = _make_env()
    obs = env.reset(seed=0)
    cube, yaw = _cube_pose(obs)
    hand = Hand(env)
    hand.move(cube + [0, 0, 0.10], yaw, 1.0)
    obs = hand.move(cube, yaw, 1.0, seconds=1.2, speed=0.15)
    assert np.linalg.norm(obs["ee_position"] - cube) < 0.003, "tool should sit at the cube centre"
    assert obs["grasped"] is False and obs["grasped_object"] is None
    assert obs["gripper"] == 1.0
    assert abs(obs["gripper_opening"] - env.gripper_max_opening) < 1e-3
    obs = hand.move(cube + [0, 0, 0.15], yaw, 1.0)
    assert obs["cube_position"][2] < 0.47, "an open gripper must not carry the cube up"
    env.close()


def test_grasp_lift_release():
    for robot_key in ("six_axis_arm", "ur5_like"):
        env = _make_env(robot_key=robot_key)
        obs = env.reset(seed=2)
        start_z = float(obs["cube_position"][2])
        hand, closed, lifted = _close_on(env)

        assert closed["grasped"] is True and closed["grasped_object"] == "cube"
        # The fingers stopped on the cube: the gap between the pads is its width.
        assert abs(closed["gripper_opening"] - CUBE) < 0.002, closed["gripper_opening"]
        left, right = (s[0] for s in p.getJointStates(env.robot_id, env.finger_indices,
                                                      physicsClientId=env.cid))
        assert abs(left - right) < 0.001, "the two fingers must close symmetrically"
        assert closed["grip_force"] > 5.0, "both pads should be pressing on the cube"

        assert lifted["grasped"] is True
        assert lifted["cube_position"][2] > start_z + 0.14, "a held cube must rise with the hand"
        in_hand = np.linalg.norm(lifted["cube_position"] - lifted["ee_position"])
        assert in_hand < 0.003, f"the cube should sit centred between the pads ({in_hand * 1000:.1f} mm off)"

        obs = hand.hold(1.0, seconds=1.0)
        assert obs["grasped"] is False, "opening the gripper must let go"
        assert obs["cube_position"][2] < start_z + 0.01, "a released cube falls back to the table"
        env.close()


def test_held_cube_survives_fast_moves():
    env = _make_env()
    obs = env.reset(seed=5)
    hand, _closed, lifted = _close_on(env)
    assert lifted["grasped"]
    centre = hand.servo.pos.copy()
    for k in range(6):                       # sling it side to side while twisting
        side = 0.12 * (-1) ** k
        obs = hand.move(centre + [0.0, side, 0.0], 0.5 * (-1) ** k, 0.0, seconds=0.6, speed=0.8)
    assert obs["grasped"] is True, "the grip should hold through fast moves"
    slip = np.linalg.norm(obs["cube_position"] - obs["ee_position"])
    assert slip < 0.003, f"cube slipped {slip * 1000:.1f} mm in the hand"
    env.close()


def test_closing_beside_the_cube_picks_nothing_up():
    env = _make_env()
    env.reset(seed=1)
    _hand, closed, lifted = _close_on(env, offset_across=0.10)
    assert closed["grasped"] is False, "fingers that close on air hold nothing"
    assert closed["gripper_opening"] < 0.005, "with nothing between them the fingers close fully"
    assert lifted["cube_position"][2] < 0.47, "the cube must stay on the table"
    env.close()


def test_closing_above_the_cube_picks_nothing_up():
    env = _make_env()
    env.reset(seed=1)
    _hand, closed, lifted = _close_on(env, offset_up=0.075)
    assert closed["grasped"] is False
    assert lifted["grasped"] is False and lifted["cube_position"][2] < 0.47
    env.close()


def test_finger_landing_on_top_of_the_cube_picks_nothing_up():
    """3 cm off along the finger axis puts one finger over the cube instead of beside it."""
    env = _make_env()
    env.reset(seed=3)
    _hand, closed, lifted = _close_on(env, offset_along=0.03)
    assert closed["grasped"] is False
    assert lifted["grasped"] is False and lifted["cube_position"][2] < 0.47
    env.close()


def test_gripper_command_is_an_opening():
    env = _make_env()
    obs = env.reset(seed=0)
    for command in (0.5, 0.0, 1.0):
        for _ in range(240):
            obs, _r, _d, _info = env.step({"joint_positions": obs["joint_positions"], "gripper": command})
        assert abs(obs["gripper_opening"] - command * env.gripper_max_opening) < 1e-3, (
            command, obs["gripper_opening"])
        assert obs["gripper"] == command
    env.close()


def _fingers(obs) -> str:
    """What fingers that hold nothing are measured to be doing: the words Studio's state line is made from."""
    tool = obs["tool"]
    if obs["grasped"]:
        return "holding"
    if tool["moving"]:
        return tool["moving"]
    if tool["opening"] >= tool["max_opening"] - 0.0015:
        return "open"
    if tool["opening"] < 0.002:
        return "closed on nothing"
    return "kept apart" if tool["opening"] > tool["asked_opening"] + 0.002 else "partly open"


def _watch_fingers(env, hand: Hand, command: float, seconds: float):
    """Hold the hand where it is with a gripper command; what the fingers did, in order, and the last observation."""
    seen = []
    obs = hand.obs
    quat = hand.servo.quat
    for _ in range(int(seconds * 240)):
        obs, _r, _d, _info = env.step({"joint_positions": env.ik(hand.servo.pos, quat), "gripper": command})
        word = _fingers(obs)
        if not seen or seen[-1] != word:
            seen.append(word)
    hand.obs = obs
    return seen, obs


def test_fingers_on_their_way_shut_are_not_called_closed():
    """Taking hold reads open, closing, holding. At no step do fingers that are still travelling,
    or that have only just met the cube, count as closed on nothing."""
    env = _make_env()
    env.reset(seed=0)
    cube, yaw = _cube_pose(env._get_obs())
    hand = Hand(env)
    hand.move(cube + [0, 0, 0.10], yaw, 1.0)
    hand.move(cube, yaw, 1.0, seconds=1.2, speed=0.15)
    assert _fingers(hand.obs) == "open" and hand.obs["tool"]["moving"] == ""

    seen, obs = _watch_fingers(env, hand, 0.0, 0.9)
    assert seen in (["closing", "holding"], ["open", "closing", "holding"]), seen
    assert obs["tool"]["asked_opening"] == 0.0 and abs(obs["tool"]["opening"] - CUBE) < 0.004

    # Let go part of the way, as the autopilot does where there is little room: opening, then
    # partly open, with the gap that was asked for. Then all the way.
    seen, obs = _watch_fingers(env, hand, 0.85, 0.8)
    assert seen in (["opening", "partly open"], ["holding", "opening", "partly open"]), seen
    assert abs(obs["tool"]["asked_opening"] - 0.85 * env.gripper_max_opening) < 1e-9
    assert abs(obs["tool"]["opening"] - obs["tool"]["asked_opening"]) < 1e-3
    seen, obs = _watch_fingers(env, hand, 1.0, 0.8)
    assert seen == ["opening", "open"], seen
    env.close()


def test_fingers_shut_on_air_say_so_only_once_they_have_met():
    env = _make_env()
    env.reset(seed=0)
    hand = Hand(env)
    gaps = []
    seen = []
    obs = hand.obs
    for _ in range(240):
        obs, _r, _d, _info = env.step({"joint_positions": obs["joint_positions"], "gripper": 0.0})
        word = _fingers(obs)
        if word == "closed on nothing":
            gaps.append(obs["gripper_opening"])
        if not seen or seen[-1] != word:
            seen.append(word)
    assert seen in (["closing", "closed on nothing"], ["open", "closing", "closed on nothing"]), seen
    assert gaps and max(gaps) < 0.002, "the fingers were called closed while still apart"
    assert obs["tool"]["on"] is True and obs["tool"]["moving"] == "" and obs["grasped"] is False

    # A reset puts the fingers back open. That is not a move of theirs.
    obs = env.reset(seed=0)
    assert _fingers(obs) == "open"
    obs, _r, _d, _info = env.step({"joint_positions": obs["joint_positions"], "gripper": 1.0})
    assert _fingers(obs) == "open"
    env.close()


def test_reset_clears_grasp():
    env = _make_env()
    env.reset(seed=1)
    _hand, closed, _lifted = _close_on(env)
    assert closed["grasped"] is True

    obs = env.reset(seed=1)
    assert obs["grasped"] is False and obs["grasped_object"] is None
    assert obs["gripper"] == 1.0
    assert abs(obs["gripper_opening"] - env.gripper_max_opening) < 1e-4
    env.close()


def test_reach_scenario_reward():
    """reach_cube_v0: reward is minus the distance from the tool centre point to the cube."""
    env = _make_env("reach_cube_v0")
    obs = env.reset(seed=0)
    assert obs["target_position"] is None
    _o, r, d, info = env.step({"joint_positions": obs["joint_positions"]})
    assert "dist_to_cube" in info and not d
    assert abs(r + info["dist_to_cube"]) < 1e-5, "reward must equal -dist_to_cube"
    env.close()


if __name__ == "__main__":
    tests = [
        test_open_gripper_never_grasps,
        test_grasp_lift_release,
        test_held_cube_survives_fast_moves,
        test_closing_beside_the_cube_picks_nothing_up,
        test_closing_above_the_cube_picks_nothing_up,
        test_finger_landing_on_top_of_the_cube_picks_nothing_up,
        test_gripper_command_is_an_opening,
        test_reset_clears_grasp,
        test_reach_scenario_reward,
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
