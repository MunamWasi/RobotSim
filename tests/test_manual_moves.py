"""Getting about by hand: "above", carrying a tool, and putting it down.

A person at the keyboard has one key for "go above the thing I picked". These
are the things that key has to get right for a whole task to be done with it:
the tool goes over what stands on the table, not through it; a tool is taken
where its weight sits, so it hangs level in the fingers; with something in
the hand, "above the tray" is a free place in the tray for it; and letting go
next to a wall does not shove the wall.

The grip itself is physics, not a rule: a hammer taken by the middle of its
handle swings head down, and the tests hold the simulator to that as well.
"""
import math

import numpy as np
import pybullet as p
import pytest

from robotsim import sdk
from robotsim.autopilot import approach, hang_below, off_balance, weight_point
from robotsim.build import from_data
from robotsim.controllers import tool_yaw, top_down_quat
from robotsim.daemon import MANUAL_HOVER
from robotsim.geometry import quat_to_matrix

from test_manual_tools import DOWN, ROBOTS, goals, hold_key, make_session, obs, tcp, tool, wait

TRAY_TOP = 0.4505               # the rim of the tray in "Tidy the bench" (m)


def fly(s, name: str, ticks: int = 2400):
    """Press "Above": ask for the move and let it run to its end."""
    reply = s.go_above(name)
    for i in range(ticks):
        s._step_once()
        if (not s._manual_path and s.manual_goal is not None and i > 20
                and s.servo.distance_to(s.manual_goal[0]) < 0.002):
            break
    return reply


def lean(s, name: str) -> float:
    """How far the long axis of a thing has tipped out of level (degrees)."""
    R = quat_to_matrix(s.env.object_pose(name)[1])
    return math.degrees(math.asin(max(-1.0, min(1.0, float(R[2, 0])))))


def heading(s, name: str) -> float:
    R = quat_to_matrix(s.env.object_pose(name)[1])
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


def lowest(s, name: str) -> float:
    env = s.env
    body = env.objects[name]
    return min(float(p.getAABB(body, link, physicsClientId=env.cid)[0][2])
               for link in range(-1, p.getNumJoints(body, physicsClientId=env.cid)))


def take(s, name: str, at=None) -> np.ndarray:
    """Go above a thing (or above ``at`` on it), come down as far as the hand goes, and close. Returns the tool quat."""
    reply = fly(s, name)
    quat = top_down_quat(reply["yaw"]).astype(float)
    if at is not None:
        s.set_manual_pose([at[0], at[1], reply["position"][2]], quat)
        wait(s, 240)
    hold_key(s, quat, [0, 0, -1], 3.0)
    tool(s, True)
    wait(s, 300)
    assert obs(s)["grasped_object"] == name, f"the gripper should be holding the {name}"
    return quat


# ------------------------------------------------------- where a tool is taken --
@pytest.mark.parametrize("robot", ROBOTS)
def test_above_the_hammer_is_above_its_handle_next_to_the_head(robot):
    s = make_session("tidy_the_bench", robot)
    try:
        env = s.env
        spot = approach(env, "hammer")
        assert spot["grip"] == "handle, by the head"
        pos, quat = env.object_pose("hammer")
        weight = weight_point(env.things["hammer"].plan, pos, quat_to_matrix(quat))
        option = (np.array(spot["position"]), spot["yaw"], 0.022)
        assert off_balance(option, weight) < 0.025, "the fingers go next to where the weight is"
        # The fingers come down beside the head, not on it.
        local = quat_to_matrix(quat).T @ (np.array(spot["position"]) - np.array(pos))
        head = next(e for e in env.things["hammer"].plan.elements if e.role == "head")
        assert local[0] + 0.013 < head.position[0] - head.size[0] / 2 - 0.003
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_hammer_taken_next_to_its_head_is_carried_level(robot):
    s = make_session("tidy_the_bench", robot)
    try:
        quat = take(s, "hammer")
        hold_key(s, quat, [0, 0, 1], 1.0)
        wait(s, 480)
        assert obs(s)["grasped_object"] == "hammer"
        assert abs(lean(s, "hammer")) < 4.0, f"it hangs {lean(s, 'hammer'):.1f} degrees out of level"
        assert s.stop_count == 0
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_taken_by_the_middle_of_its_handle_a_hammer_swings_head_down(robot):
    """Two pads hold a round handle on a line; twenty newtons of squeeze cannot stop half a kilo turning about it."""
    s = make_session("tidy_the_bench", robot)
    try:
        pos, orn = s.env.object_pose("hammer")
        middle = np.array(pos) + quat_to_matrix(orn) @ np.array([-0.012, 0.0, 0.0])     # the middle of the handle
        quat = take(s, "hammer", at=middle)
        hold_key(s, quat, [0, 0, 1], 1.2)
        wait(s, 480)
        assert obs(s)["grasped_object"] == "hammer", "it turns in the fingers, it does not fall out of them"
        assert lean(s, "hammer") < -45.0, f"the head should hang down; it leans {lean(s, 'hammer'):.1f} degrees"
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_autopilot_carries_both_tools_level(robot):
    env, ob = sdk.open_env("tidy_the_bench", arm=robot, seed=0)
    try:
        controller = env.scenario.make_controller()
        seated, since, before = {}, 0, None
        worst = {}
        info = {}
        for _ in range(int(env.scenario.spec.time_limit / env.control_dt)):
            joints, gripper = controller.step(ob, env.ik)
            ob, _reward, done, info = env.step({"joint_positions": joints, "gripper": gripper})
            held = env.grasped_object if env.grasped else None
            if held:
                rel = quat_to_matrix(env._get_ee_pose()[1]).T @ quat_to_matrix(env.object_pose(held)[1])
                since = since + 1 if held == before else 1
                if since <= 30:                         # a quarter of a second to seat in the pads
                    seated[held] = rel
                turn = seated[held].T @ rel
                angle = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(turn)) - 1.0) / 2.0))))
                worst[held] = max(worst.get(held, 0.0), angle)
            before = held
            if done:
                break
        assert info.get("success"), [g for g in ob["goals"] if not g["met"]]
        assert set(worst) == {"hammer", "screwdriver"}
        assert max(worst.values()) < 5.0, f"turned in the grip: {worst}"
    finally:
        env.close()


# ------------------------------------------------------------ over, not through --
BOTTLE_IN_THE_WAY = {
    "robotsim": "0.4", "name": "A bottle in the way",
    "objects": [{"type": "box", "name": "block", "size": 0.04, "at": [0.5, -0.22]},
                {"type": "bottle", "name": "bottle", "at": [0.5, 0.0]},
                {"type": "mat", "name": "coaster", "at": [0.5, 0.22], "size": [0.12, 0.12]}],
    "goals": [{"type": "on", "object": "block", "support": "coaster"}],
}


@pytest.mark.parametrize("robot", ROBOTS)
def test_above_goes_up_and_over_what_stands_in_the_way(robot):
    s = make_session(from_data(BOTTLE_IN_THE_WAY, key="bottle_in_the_way"), robot)
    try:
        env = s.env
        take(s, "block")
        bottle_top = float(p.getAABB(env.objects["bottle"], physicsClientId=env.cid)[1][2])
        assert tcp(s)[2] < bottle_top, "the hand starts lower than the bottle is tall"
        stood = np.array(env.object_pose("bottle")[0])
        reply = s.go_above("coaster")
        assert reply["legs"] == 3, "up, across and down"
        nearest = 9.0
        for i in range(2400):
            s._step_once()
            here = tcp(s)
            if abs(here[1]) < 0.06:                     # passing the bottle
                nearest = min(nearest, lowest(s, "block") - bottle_top)
            if not s._manual_path and i > 20 and s.servo.distance_to(s.manual_goal[0]) < 0.002:
                break
        assert nearest > 0.02, f"the block passed {nearest * 100:.1f} cm over the bottle"
        assert np.linalg.norm(np.array(env.object_pose("bottle")[0]) - stood) < 0.001, "the bottle was not touched"
        assert s.stop_count == 0 and obs(s)["grasped_object"] == "block"
        assert np.linalg.norm(np.array(env.object_pose("block")[0])[:2] - [0.5, 0.22]) < 0.01
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_in_a_straight_line_the_same_move_knocks_the_bottle(robot):
    """What "above" is for: a drag to the same place goes where it is told."""
    s = make_session(from_data(BOTTLE_IN_THE_WAY, key="bottle_in_the_way"), robot)
    try:
        env = s.env
        quat = take(s, "block")
        stood = np.array(env.object_pose("bottle")[0])
        here = tcp(s)
        s.set_manual_pose([0.5, 0.22, here[2] + 0.05], quat)
        wait(s, 900)
        moved = float(np.linalg.norm(np.array(env.object_pose("bottle")[0]) - stood))
        assert moved > 0.005 or s.stop_count > 0, "the straight line runs into the bottle"
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_new_request_replaces_the_move(robot):
    s = make_session("tidy_the_bench", robot)
    try:
        s.go_above("tray")
        wait(s, 30)
        assert s._manual_path, "the move is under way"
        here = tcp(s)
        s.set_manual_pose(here, DOWN)                   # a key, a drag, anything else
        assert not s._manual_path and s._manual_dest is None
        wait(s, 240)
        assert np.linalg.norm(tcp(s) - here) < 0.02, "the tool stays where the new request put it"
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_move_is_planned_again_when_the_load_swings(robot):
    """Taken off balance the hammer hangs ten centimetres lower once it is off the table. The move allows for it."""
    s = make_session("tidy_the_bench", robot)
    try:
        env = s.env
        pos, orn = env.object_pose("hammer")
        middle = np.array(pos) + quat_to_matrix(orn) @ np.array([-0.012, 0.0, 0.0])
        take(s, "hammer", at=middle)
        planned = s.go_above("tray")
        level = hang_below(env)
        over_the_tray = 9.0
        for i in range(2400):
            s._step_once()
            xy = np.array(env.object_pose("hammer")[0])[:2]
            if 0.36 < xy[0] < 0.68 and 0.13 < xy[1] < 0.31:
                over_the_tray = min(over_the_tray, lowest(s, "hammer") - TRAY_TOP)
            if not s._manual_path and i > 20 and s.servo.distance_to(s.manual_goal[0]) < 0.002:
                break
        assert hang_below(env) > level + 0.05, "it swung down in the fingers"
        assert tcp(s)[2] > planned["position"][2] + 0.05, "so the tool ends higher than first planned"
        assert over_the_tray > MANUAL_HOVER - 0.02, f"it passed {over_the_tray * 100:.1f} cm over the tray"
        assert s.stop_count == 0 and obs(s)["grasped_object"] == "hammer"
    finally:
        s.close()


# ------------------------------------------------------------- putting down --
@pytest.mark.parametrize("robot", ROBOTS)
def test_both_tools_go_into_the_tray_with_above_and_the_lift_key(robot):
    s = make_session("tidy_the_bench", robot)
    try:
        env = s.env
        hardest = 0.0
        for name in ("hammer", "screwdriver"):
            take(s, name)
            reply = fly(s, "tray")
            assert reply["spot"]["placing"] == name
            quat = top_down_quat(reply["yaw"]).astype(float)
            hold_key(s, quat, [0, 0, -1], 4.0, until=lambda s: s.resting_state()[0] is not None)
            wait(s, 60)
            assert s.resting_state() == (name, "tray"), f"the {name} should be on the floor of the tray"
            tool(s, False)
            for _ in range(200):
                s._step_once()
                hardest = max(hardest, env.contact_load()[0])
            hardest = max(hardest, hold_key(s, quat, [0, 0, 1], 0.8))
        wait(s, 240)
        assert all(goals(s).values()), goals(s)
        assert s.stop_count == 0
        assert hardest < 10.0, f"letting go and lifting away pushed on something with {hardest:.0f} N"
        for name in ("hammer", "screwdriver"):
            assert abs(lean(s, name)) < 3.0, f"the {name} lies flat"
            along = (heading(s, name) + 90.0) % 180.0 - 90.0
            assert abs(along) < 6.0, f"the {name} lies along the tray, not across it ({along:.0f} degrees)"
        apart = abs(env.object_pose("hammer")[0][1] - env.object_pose("screwdriver")[0][1])
        assert apart > 0.04, "side by side, not one on the other"
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_with_an_empty_hand_above_the_tray_is_above_its_middle(robot):
    s = make_session("tidy_the_bench", robot)
    try:
        reply = fly(s, "tray")
        assert "placing" not in reply["spot"]
        assert np.linalg.norm(tcp(s)[:2] - [0.52, 0.22]) < 0.005
    finally:
        s.close()


# ------------------------------------------------------------------ letting go --
@pytest.mark.parametrize("robot", ROBOTS)
def test_opening_fingers_stop_at_the_wall_of_the_tray(robot):
    s = make_session("tidy_the_bench", robot)
    try:
        env = s.env
        take(s, "screwdriver")
        reply = fly(s, "tray")
        quat = top_down_quat(reply["yaw"]).astype(float)
        hold_key(s, quat, [0, 0, -1], 4.0, until=lambda s: s.resting_state()[0] is not None)
        wait(s, 60)
        tool(s, False)
        hardest = 0.0
        for _ in range(240):
            s._step_once()
            hardest = max(hardest, env.contact_load()[0])
        assert not env.grasped, "the screwdriver is let go"
        assert hardest < 5.0, f"a finger pressed on the tray with {hardest:.0f} N"
        assert env.gripper_opening() < env.gripper_max_opening - 0.01, "there is no room to open all the way"
        hold_key(s, quat, [0, 0, 1], 1.0)
        wait(s, 120)
        assert env.gripper_opening() > env.gripper_max_opening - 0.004, "clear of the tray, the hand opens fully"
        assert s.stop_count == 0
    finally:
        s.close()
