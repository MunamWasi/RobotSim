"""Headless tests for forward and inverse kinematics.

The solver in ``robotsim/kinematics.py`` is independent of the physics engine,
so the first thing to prove is that the two agree about where the gripper is.

    .venv/bin/python tests/test_kinematics.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from robotsim.controllers import top_down_quat  # noqa: E402
from robotsim.env import RobotEnv, EnvConfig, TABLE_TOP  # noqa: E402
from robotsim.kinematics import KinematicChain, quat_to_matrix, rotation_error  # noqa: E402
from robotsim.robots import get_robot_spec, list_robot_specs  # noqa: E402
from robotsim.scenarios import Scenario  # noqa: E402

ROBOTS = [r["key"] for r in list_robot_specs()]


def _chain(robot_key: str) -> KinematicChain:
    spec = get_robot_spec(robot_key)
    return KinematicChain.from_urdf(os.path.join(ROOT, "assets", spec.urdf_relpath), spec.ee_link_name)


def test_forward_kinematics_matches_the_physics_engine():
    for robot_key in ROBOTS:
        env = RobotEnv(EnvConfig(gui=False, robot_key=robot_key))
        env.reset(seed=0)
        rng = np.random.default_rng(1)
        worst_pos = worst_rot = 0.0
        for _ in range(100):
            q = rng.uniform(env.joint_lower, env.joint_upper)
            for idx, v in zip(env.joint_indices, q):
                p.resetJointState(env.robot_id, idx, float(v), physicsClientId=env.cid)
            state = p.getLinkState(env.robot_id, env.ee_link_index, computeForwardKinematics=True,
                                   physicsClientId=env.cid)
            pos, quat = env.fk(q)
            worst_pos = max(worst_pos, float(np.linalg.norm(pos - np.array(state[4]))))
            worst_rot = max(worst_rot, float(np.linalg.norm(
                rotation_error(quat_to_matrix(state[5]), quat_to_matrix(quat)))))
        env.close()
        print(f"{robot_key}: fk differs from PyBullet by at most {worst_pos * 1e6:.2f} um, "
              f"{worst_rot * 1e6:.2f} urad")
        assert worst_pos < 1e-6 and worst_rot < 1e-5, (robot_key, worst_pos, worst_rot)


def test_inverse_kinematics_round_trip():
    for robot_key in ROBOTS:
        chain = _chain(robot_key)
        rng = np.random.default_rng(2)
        iterations = []
        for _ in range(200):
            q = rng.uniform(np.maximum(chain.lower, -2.5), np.minimum(chain.upper, 2.5))
            pos, rot = chain.fk(q)
            start = np.clip(q + rng.normal(0.0, 0.2, chain.dof), chain.lower, chain.upper)
            result = chain.ik(pos, rot, start)
            if not result.reachable:
                continue        # a start on the wrong side of a singularity; counted below
            got_pos, got_rot = chain.fk(result.joints)
            assert np.linalg.norm(got_pos - pos) < 2e-4
            assert np.linalg.norm(rotation_error(rot, got_rot)) < 1e-3
            assert np.all(result.joints >= chain.lower - 1e-9) and np.all(result.joints <= chain.upper + 1e-9)
            iterations.append(result.iterations)
        print(f"{robot_key}: {len(iterations)}/200 solved, mean {np.mean(iterations):.1f} iterations")
        assert len(iterations) >= 195, f"{robot_key}: only {len(iterations)}/200 round trips solved"


def test_every_robot_reaches_the_whole_task_workspace():
    """Layouts are sampled from Scenario.WORKSPACE for any robot, so all of it
    must be reachable top-down: at the table, at a two-cube stack, and at
    carrying height, for any cube heading."""
    x_lo, x_hi, y_lo, y_hi = Scenario.WORKSPACE
    heights = [TABLE_TOP + 0.04, TABLE_TOP + 0.12, TABLE_TOP + 0.26]
    for robot_key in ROBOTS:
        env = RobotEnv(EnvConfig(gui=False, robot_key=robot_key))
        env.reset(seed=0)
        home = env.home_joints
        checked = 0
        for z in heights:
            for yaw in (-math.pi / 4, 0.0, math.pi / 4):
                for x in np.linspace(x_lo, x_hi, 6):
                    for y in np.linspace(y_lo, y_hi, 7):
                        result = env.solve_ik([x, y, z], top_down_quat(yaw), start=home)
                        assert result.reachable, (
                            f"{robot_key} cannot reach ({x:.2f}, {y:.2f}, {z:.2f}) yaw {yaw:.2f}: "
                            f"off by {result.position_error * 1000:.1f} mm")
                        checked += 1
        env.close()
        print(f"{robot_key}: {checked} workspace poses reachable")


def test_unreachable_target_gives_closest_pose_and_says_so():
    env = RobotEnv(EnvConfig(gui=False))
    env.reset(seed=0)
    far = np.array([2.5, 0.0, 0.8])
    result = env.solve_ik(far, top_down_quat(0.0))
    assert result.reachable is False and result.position_error > 1.0
    pos, _ = env.fk(result.joints)
    assert np.linalg.norm(pos - far) < np.linalg.norm(env.fk(env.home_joints)[0] - far), \
        "the fallback pose should be closer to the target than home"
    # The agent-facing shortcut still returns usable joint targets.
    joints = env.ik(far, top_down_quat(0.0))
    assert joints.shape == (6,) and np.all(np.isfinite(joints))
    env.close()


def test_home_pose_points_the_gripper_straight_down():
    for robot_key in ROBOTS:
        env = RobotEnv(EnvConfig(gui=False, robot_key=robot_key))
        obs = env.reset(seed=0)
        rot = quat_to_matrix(obs["ee_orientation"])
        assert rot[2, 2] < -0.9999, f"{robot_key}: tool +Z should point down at home"
        assert abs(float(obs["ee_position"][2]) - (TABLE_TOP + 0.30)) < 2e-3
        assert abs(obs["gripper_opening"] - env.gripper_max_opening) < 1e-4
        env.close()


def test_elbow_and_wrist_preferences_are_honoured():
    # Postures each arm can take over the table. The six-axis arm's elbow cannot
    # go below its shoulder line there, so it only has the two wrist variants.
    available = {
        "six_axis_arm": [("up", "normal"), ("up", "flip")],
        "ur5_like": [("up", "normal"), ("up", "flip"), ("down", "normal"), ("down", "flip")],
    }
    target, quat = np.array([0.45, 0.05, TABLE_TOP + 0.45]), top_down_quat(0.3)
    for robot_key, postures in available.items():
        env = RobotEnv(EnvConfig(gui=False, robot_key=robot_key))
        env.reset(seed=0)
        for elbow, wrist in postures:
            result = env.solve_ik(target, quat, elbow=elbow, wrist=wrist)
            assert result.reachable, (robot_key, elbow, wrist)
            assert env._branch_filter(elbow, wrist)(result.joints), (robot_key, elbow, wrist)
            pos, _ = env.fk(result.joints)
            assert np.linalg.norm(pos - target) < 2e-4
        env.close()

    # Asking for a posture the arm cannot take still returns a pose that works.
    env = RobotEnv(EnvConfig(gui=False, robot_key="six_axis_arm"))
    env.reset(seed=0)
    result = env.solve_ik(target, quat, elbow="down")
    assert result.reachable
    env.close()


def _count_descents(env):
    """Make the solver count how often it starts a search from somewhere."""
    calls = []
    descend = env.chain._descend

    def counted(*args):
        calls.append(1)
        return descend(*args)

    env.chain._descend = counted
    return calls


def test_an_unreachable_target_never_swings_the_arm_into_another_posture():
    """Leaning toward a place it cannot get to is all the arm does: the answer is the one
    the solver gives from where the arm is, whatever another posture would come to."""
    targets = ([0.75, 0.31, 0.80], [0.73, 0.54, 0.80], [1.0, 0.3, 0.9], [0.5, 1.4, 0.8], [0.03, 0.02, 0.5])
    for robot_key in ROBOTS:
        env = RobotEnv(EnvConfig(gui=False, robot_key=robot_key))
        env.reset(seed=0)
        quat = top_down_quat(0.0)
        for target in targets:
            free = env.solve_ik(target, quat)
            held = env.solve_ik(target, quat, retry=False)
            assert not free.reachable, (robot_key, target)
            assert np.allclose(free.joints, held.joints, atol=1e-9), (robot_key, target)
            assert np.max(np.abs(free.joints - env.home_joints)) < 2.0, "it turned most of the way round"
        env.close()


def test_a_search_that_found_nothing_is_not_made_again_for_a_target_that_has_barely_moved():
    """An autopilot asks for the same pose at every control step while it waits for the arm."""
    env = RobotEnv(EnvConfig(gui=False))
    env.reset(seed=0)
    calls = _count_descents(env)
    quat = top_down_quat(0.0)
    seeds = len(env.chain._seeds)
    far = np.array([0.95, 0.30, 0.80])
    assert not env.solve_ik(far, quat).reachable and len(calls) == 1 + seeds
    for nudge in (0.0, 0.004, 0.015):
        del calls[:]
        assert not env.solve_ik(far + [0.0, nudge, 0.0], quat).reachable
        assert len(calls) == 1, "it searched from every seed again"
    del calls[:]
    assert not env.solve_ik(far + [0.0, 0.10, 0.0], quat).reachable and len(calls) == 1 + seeds
    # Being told that nothing reaches a place does not hide a place next to it that the arm gets to.
    del calls[:]
    near = env.solve_ik([0.60, 0.20, 0.60], quat)
    assert near.reachable and len(calls) == 1
    env.close()


def test_a_posture_found_from_a_seed_is_followed_as_the_target_moves():
    """Asked for the other wrist posture, the arm is sent to one solution and stays with it."""
    env = RobotEnv(EnvConfig(gui=False))
    env.reset(seed=0)
    calls = _count_descents(env)
    target, quat = np.array([0.45, 0.05, TABLE_TOP + 0.45]), top_down_quat(0.3)
    first = env.solve_ik(target, quat, wrist="flip")
    assert first.reachable and len(calls) == 1 + len(env.chain._seeds)
    flipped = env._branch_filter("auto", "flip")
    for step in range(1, 6):
        del calls[:]
        result = env.solve_ik(target + [0.003 * step, 0.0, 0.0], quat, wrist="flip")
        assert result.reachable and flipped(result.joints)
        assert len(calls) == 2, "it searched from every seed again"
        assert np.max(np.abs(result.joints - first.joints)) < 0.05
    env.close()


if __name__ == "__main__":
    tests = [
        test_forward_kinematics_matches_the_physics_engine,
        test_inverse_kinematics_round_trip,
        test_every_robot_reaches_the_whole_task_workspace,
        test_unreachable_target_gives_closest_pose_and_says_so,
        test_home_pose_points_the_gripper_straight_down,
        test_elbow_and_wrist_preferences_are_honoured,
        test_an_unreachable_target_never_swings_the_arm_into_another_posture,
        test_a_search_that_found_nothing_is_not_made_again_for_a_target_that_has_barely_moved,
        test_a_posture_found_from_a_seed_is_followed_as_the_target_moves,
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
