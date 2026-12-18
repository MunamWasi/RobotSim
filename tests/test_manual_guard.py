"""Driving the arm by hand: the protective stop and the set-down.

A hand-driven goal can point straight through an object or the table. The
daemon must stop the arm calmly when that happens, leave it resting clear of
the obstacle however long the request is repeated, let it leave again, and
never interfere with a normal pick. Lowering a carried object must end with
the object resting on what is under it, placed there and never pressed.

The requests here arrive the way Studio sends them: a new goal sixty times a
second for as long as a key is held.
"""
import math

import numpy as np
import pytest

from robotsim.controllers import flat_yaw, top_down_quat
from robotsim.daemon import (
    MANUAL_FLOOR,
    MANUAL_PUSH_LIMIT,
    MANUAL_TOUCH_GAP,
    Session,
    _blocked_directions,
)

ROBOTS = ("six_axis_arm", "ur5_like")
CUBE_TOP = 0.50
CUBE_WEIGHT = 0.1 * 9.81        # newtons
TIP_BELOW_TCP = 0.025
FRAME = 4                       # sim ticks per browser frame
KEY_SPEED = 0.16                # m/s, Studio's "down" key
DRAG_SPEED = 0.45               # m/s, the fastest a dragged handle is followed


def make_session(robot: str, seed: int = 3, scenario: str = "pick_place_v0") -> Session:
    s = Session(gui=False)
    s.env.config.robot_key = robot
    s.env.config.scenario = scenario
    s.env.reset(seed=seed)
    s.mode = "manual"
    s.hold_here()
    return s


def drive(s: Session, pos, quat, steps: int):
    reply = s.set_manual_pose(pos, quat)
    for _ in range(steps):
        s._step_once()
    return reply


def wait(s: Session, steps: int) -> None:
    for _ in range(steps):
        s._step_once()


def hold_down(s: Session, start, quat, seconds: float, speed: float = KEY_SPEED):
    """Hold the "down" key. Returns what happened once the arm had settled."""
    goal = np.array(start, dtype=float)
    replies, loads, heights = [], [], []
    peak = 0.0
    frames = int(seconds * 240 / FRAME)
    for frame in range(frames):
        goal[2] = max(MANUAL_FLOOR, goal[2] - speed * FRAME / 240.0)
        reply = s.set_manual_pose(goal, quat, jog=True)
        if reply["clamped"] or reply["adjusted"] or not reply["reachable"]:
            goal = np.array(reply["position"], dtype=float)     # Studio keeps its goal honest too
        for _ in range(FRAME):
            s._step_once()
            peak = max(peak, s.env.contact_load()[0])
        if frame >= frames - 60:                                # the last second
            replies.append(reply)
            loads.append(s.env.contact_load()[0])
            heights.append(float(s.env._get_obs()["ee_position"][2]))
    return {"replies": replies, "load": max(loads), "peak": peak, "wobble": max(heights) - min(heights)}


def pick_up(s: Session, height=None, lift: float = 0.15):
    """Grasp the cube squarely and lift it. Returns (cube position, grasp attitude).

    ``height`` is where the tool centre is when the fingers close: the middle
    of the cube unless given.
    """
    obs = s.env._get_obs()
    cube = np.array(obs["cube_position"], dtype=float)
    grasp = top_down_quat(flat_yaw(obs["cube_orientation"])).astype(float)
    at = cube.copy()
    if height is not None:
        at[2] = height
    drive(s, cube + [0, 0, 0.12], grasp, 400)
    drive(s, at, grasp, 400)
    s.gripper_cmd = 0.0
    wait(s, 240)
    assert s.env._get_obs()["grasped"]
    # Closing on a cube that sits on the table is holding it, not setting it down.
    assert s.manual_resting is None
    if lift > 0.0:
        drive(s, at + [0, 0, lift], grasp, 400)
    return cube, grasp


def landing_spot(s: Session, support: str):
    """Where the cube is to be put: (position of its centre once down, attitude to hold it at)."""
    if support == "base":
        spot = np.array(s.env.get_object_position("base"), dtype=float)
        quat = top_down_quat(flat_yaw(s.env.get_object_orientation("base"))).astype(float)
        return spot + [0, 0, 0.08], quat
    return np.array(s.env._get_obs()["target_position"], dtype=float), top_down_quat(0.0).astype(float)


# Off centre, so that a finger comes down on the cube: flat on its top, across
# an edge at an angle, and at full drag speed.
# (offset along the fingers, offset across them, angle to the cube, speed)
LANDINGS = {
    "finger on top": (0.035, 0.0, 0.0, KEY_SPEED),
    "across an edge": (0.04, 0.03, 33.0, KEY_SPEED),
    "fast": (0.05, 0.0, 20.0, DRAG_SPEED),
}


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("landing", sorted(LANDINGS))
def test_pressing_down_on_the_cube_stops_once_and_stays_put(robot, landing):
    along, across, angle, speed = LANDINGS[landing]
    s = make_session(robot, seed=1 if robot == "ur5_like" else 3)
    try:
        obs = s.env._get_obs()
        cube = np.array(obs["cube_position"], dtype=float)
        heading = flat_yaw(obs["cube_orientation"]) + math.radians(angle)
        quat = top_down_quat(heading).astype(float)
        c, sn = math.cos(heading), math.sin(heading)
        above = cube + [along * c - across * sn, along * sn + across * c, 0.12]
        drive(s, above, quat, 420)
        assert s.manual_blocked is None

        seen = hold_down(s, above, quat, seconds=2.5, speed=speed)
        assert s.stop_count == 1, "one contact is one stop, however long the key is held"
        assert s.manual_blocked == "cube" and s.manual_resting is None
        assert seen["load"] < 0.1 * MANUAL_PUSH_LIMIT, "still pressing after the stop"
        assert seen["wobble"] < 0.0005, "the arm should be at rest"
        obs = s.env._get_obs()
        assert float(obs["ee_position"][2]) - TIP_BELOW_TCP > CUBE_TOP, "the fingers should have backed off the cube"
        moved = float(np.linalg.norm(np.array(obs["cube_position"]) - cube))
        assert moved < (0.010 if speed > 0.3 else 0.003), f"the cube was shoved {moved * 1000:.1f} mm"
        assert not obs["grasped"]
        # Asking again changes nothing: the goal comes back where the arm rests.
        rest = s._block_point
        for reply in seen["replies"]:
            assert reply["clamped"] and reply["limit"] == "blocked"
            assert np.allclose(reply["position"], [above[0], above[1], rest[2]], atol=1e-6)

        # Sliding along is allowed, leaving clears the stop.
        drive(s, [rest[0], rest[1], rest[2] + 0.06], quat, 300)
        assert s.manual_blocked is None
        assert float(s.env._get_obs()["ee_position"][2]) == pytest.approx(rest[2] + 0.06, abs=0.003)
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_open_fingers_fit_around_the_cube_at_any_angle(robot):
    """The gripper opens wider than the cube's diagonal, so it can never be forced over a cube."""
    s = make_session(robot)
    try:
        obs = s.env._get_obs()
        cube = np.array(obs["cube_position"], dtype=float)
        assert s.env.gripper_max_opening > 0.08 * math.sqrt(2) + 0.006
        for angle in (0.0, 30.0, 45.0, 60.0):
            quat = top_down_quat(flat_yaw(obs["cube_orientation"]) + math.radians(angle)).astype(float)
            drive(s, cube + [0, 0, 0.12], quat, 300)
            drive(s, [cube[0], cube[1], MANUAL_FLOOR], quat, 240)       # straight down at full speed
            now = s.env._get_obs()
            assert s.stop_count == 0 and s.manual_blocked is None, f"stopped at {angle:.0f} degrees"
            assert float(now["ee_position"][2]) < MANUAL_FLOOR + 0.002
            moved = float(np.linalg.norm(np.array(now["cube_position"]) - cube))
            assert moved < 0.001, f"the cube was pushed {moved * 1000:.1f} mm at {angle:.0f} degrees"
            assert not now["grasped"]
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_joint_goals_into_the_table_stop_once(robot):
    s = make_session(robot)
    try:
        # Aim the tool well below the table top, as a careless joint slider would.
        below = np.asarray(s.env.solve_ik([0.50, 0.25, 0.36], top_down_quat(0.0).astype(float)).joints)
        s.set_manual_joints(below)
        wait(s, 900)
        assert s.manual_blocked == "table" and s.stop_count == 1
        tips = float(s.env._get_obs()["ee_position"][2]) - TIP_BELOW_TCP
        assert tips > 0.42, "the fingers should have backed off the table"
        assert s.env.contact_load()[0] < 0.1 * MANUAL_PUSH_LIMIT

        # Dragging the slider further: the joints that were heading into the
        # table are kept from turning on, so the tool comes no lower.
        height = float(s.env._get_obs()["ee_position"][2])
        heading = s._block_joint_sign != 0
        rest = np.array(s.env._get_joint_positions(), dtype=float)
        assert heading.any()
        for _ in range(60):
            reply = s.set_manual_joints(below)
            assert reply["clamped"]
            assert np.allclose(np.asarray(reply["joint_positions"])[heading], s._block_joints[heading])
            wait(s, FRAME)
        assert s.stop_count == 1 and s.manual_blocked == "table"
        assert np.allclose(np.asarray(s.env._get_joint_positions())[heading], rest[heading], atol=1e-3)
        assert float(s.env._get_obs()["ee_position"][2]) == pytest.approx(height, abs=0.001)
        assert s.env.contact_load()[0] < 0.1 * MANUAL_PUSH_LIMIT

        # Back the way it came is always allowed, and clears the stop.
        home = np.asarray(s.env.spec.home_joint_positions, dtype=float)
        reply = s.set_manual_joints(home)
        assert not reply["clamped"]
        wait(s, 600)
        assert s.manual_blocked is None
        assert np.allclose(s.env._get_joint_positions(), home, atol=0.01)
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_normal_pick_by_hand_never_trips_the_stop(robot):
    s = make_session(robot)
    try:
        obs = s.env._get_obs()
        cube = np.array(obs["cube_position"], dtype=float)
        goal = np.array(obs["target_position"], dtype=float)
        grasp = top_down_quat(flat_yaw(obs["cube_orientation"])).astype(float)
        square = top_down_quat(0.0).astype(float)
        tripped = []

        def go(pos, quat, steps):
            s.set_manual_pose(pos, quat)
            for _ in range(steps):
                s._step_once()
                if s.manual_blocked:
                    tripped.append(s.manual_blocked)

        go(cube + [0, 0, 0.12], grasp, 400)
        go(cube, grasp, 400)
        s.gripper_cmd = 0.0
        go(cube, grasp, 240)
        assert s.env._get_obs()["grasped"]
        # Carrying the cube, the arm feels its weight and nothing more.
        go(cube + [0, 0, 0.15], grasp, 400)
        assert s.env.contact_load()[0] < 3.0
        go(goal + [0, 0, 0.15], square, 600)
        go(goal + [0, 0, 0.001], square, 500)
        s.gripper_cmd = 1.0
        go(goal + [0, 0, 0.001], square, 240)
        go(goal + [0, 0, 0.15], square, 400)

        assert not tripped
        assert s.result is not None and s.result["success"]
    finally:
        s.close()


# Where the fingers took hold: as low as the tool goes (what "hold the key
# until it stops" gives), the middle of the cube, and near its top.
GRIPS = {"lowest": MANUAL_FLOOR, "middle": 0.46, "high": 0.475}


@pytest.mark.parametrize("robot,scenario,support,speed,grip", [
    ("six_axis_arm", "pick_place_v0", "table", KEY_SPEED, "lowest"),
    ("six_axis_arm", "pick_place_v0", "table", DRAG_SPEED, "middle"),
    ("ur5_like", "pick_place_v0", "table", KEY_SPEED, "high"),
    ("ur5_like", "pick_place_v0", "table", DRAG_SPEED, "lowest"),
    ("six_axis_arm", "stack_v0", "base", DRAG_SPEED, "lowest"),
    ("six_axis_arm", "stack_v0", "base", KEY_SPEED, "high"),
    ("ur5_like", "stack_v0", "base", KEY_SPEED, "middle"),
    ("ur5_like", "stack_v0", "base", DRAG_SPEED, "high"),
])
def test_lowering_a_carried_cube_sets_it_down(robot, scenario, support, speed, grip):
    s = make_session(robot, seed=2, scenario=scenario)
    try:
        pick_up(s, height=GRIPS[grip])
        spot, quat = landing_spot(s, support)
        over = np.array([spot[0], spot[1], GRIPS[grip] + (spot[2] - 0.46) + 0.10])
        drive(s, over, quat, 700)
        assert s.manual_resting is None

        seen = hold_down(s, over, quat, seconds=2.0, speed=speed)
        obs = s.env._get_obs()
        under, gap = s.env.support_below("cube")
        assert s.manual_resting == "cube" and s.manual_resting_on == support == under
        assert abs(gap) < MANUAL_TOUCH_GAP, f"the cube is {gap * 1000:.2f} mm from the {support}"
        # Placed, not pressed: the arm never felt more than the cube's own weight.
        assert s.stop_count == 0 and s.manual_blocked is None
        assert seen["peak"] < 2.0 * CUBE_WEIGHT, f"pressed with {seen['peak']:.1f} N on the way down"
        assert obs["grasped"], "it should still be holding the cube"
        assert seen["wobble"] < 0.0005, "the arm should be at rest"
        assert float(obs["cube_position"][2]) == pytest.approx(spot[2], abs=0.0005)
        # Holding the key longer changes nothing: the goal comes back where the tool rests.
        height = float(obs["ee_position"][2])
        # It is held back by the cube resting there, which is no limit of the arm's reach.
        for reply in seen["replies"]:
            assert reply["clamped"] and reply["reachable"] and reply["limit"] == "resting"
            assert reply["position"][2] == pytest.approx(height, abs=0.0005)

        # Let go: the cube stays exactly where it was put, and the task is done.
        s.gripper_cmd = 1.0
        wait(s, 240)
        assert s.manual_resting is None and s.manual_resting_on is None
        assert float(s.env._get_obs()["cube_position"][2]) == pytest.approx(spot[2], abs=0.0005)
        assert s.result is not None and s.result["success"]
        # With nothing in the fingers the tool may go all the way down again.
        drive(s, over, quat, 300)
        aside = over + [0.0, 0.15 if over[1] < 0 else -0.15, 0.0]
        drive(s, aside, quat, 400)
        reply = drive(s, [aside[0], aside[1], MANUAL_FLOOR], quat, 500)
        assert not reply["clamped"] and s.stop_count == 0
        assert float(s.env._get_obs()["ee_position"][2]) == pytest.approx(MANUAL_FLOOR, abs=0.001)
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_goal_that_is_held_back_says_what_held_it(robot):
    """Studio says "Out of reach" only for what is: the reply names the reason a goal was changed."""
    s = make_session(robot, seed=2)
    try:
        quat = top_down_quat(0.0).astype(float)
        free = s.set_manual_pose([0.45, 0.10, 0.70], quat)
        assert not free["clamped"] and free["limit"] is None and free["reachable"]
        low = s.set_manual_pose([0.45, 0.10, MANUAL_FLOOR - 0.05], quat)
        assert low["clamped"] and low["limit"] == "floor"
        assert low["position"][2] == pytest.approx(MANUAL_FLOOR)
        high = s.set_manual_pose([0.45, 0.10, 2.0], quat)
        assert high["clamped"] and high["limit"] == "ceiling"
        near = s.set_manual_pose([0.05, 0.02, 0.70], quat)
        assert near["clamped"] and near["limit"] == "column"
        # A held key asks for a little more each frame: the goal is brought back to within a
        # moment's travel, which is an adjustment and not a limit.
        wait(s, 30)
        here = np.array(s.env._get_obs()["ee_position"], dtype=float)
        ahead = s.set_manual_pose(here + [0.0, 0.2, 0.0], quat, jog=True)
        assert ahead["adjusted"] and not ahead["clamped"] and ahead["limit"] is None
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_cube_that_was_set_down_can_be_lifted_and_set_down_again(robot):
    s = make_session(robot, seed=4)
    try:
        cube, quat = pick_up(s, height=MANUAL_FLOOR, lift=0.05)
        over = cube + [0.0, 0.0, MANUAL_FLOOR - cube[2] + 0.05]
        hold_down(s, over, quat, seconds=1.0)
        assert s.manual_resting == "cube" and s.manual_resting_on == "table"

        # A little way up it is being carried again.
        drive(s, over - [0, 0, 0.04], quat, 240)
        assert s.manual_resting is None and s.env._get_obs()["grasped"]
        _, gap = s.env.support_below("cube")
        assert gap == pytest.approx(0.01, abs=0.001)

        hold_down(s, over - [0, 0, 0.04], quat, seconds=1.0)
        assert s.manual_resting == "cube" and s.stop_count == 0
        assert abs(s.env.support_below("cube")[1]) < MANUAL_TOUCH_GAP
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_resting_cube_can_be_slid_along_the_table(robot):
    s = make_session(robot, seed=2)
    try:
        cube, quat = pick_up(s, height=MANUAL_FLOOR, lift=0.05)
        over = np.array([cube[0], cube[1], MANUAL_FLOOR + 0.05])
        hold_down(s, over, quat, seconds=1.0)
        assert s.manual_resting == "cube"
        height = float(s.env._get_obs()["ee_position"][2])

        # Sideways with the "down" key still held: across the table, no lower.
        goal = np.array([cube[0], cube[1], MANUAL_FLOOR])
        heights, peak = [], 0.0
        for _ in range(30):                                   # 5 cm at 10 cm/s
            goal[1] += 0.10 * FRAME / 240.0
            s.set_manual_pose(goal, quat, jog=True)
            for _ in range(FRAME):
                s._step_once()
                peak = max(peak, s.env.contact_load()[0])
            heights.append(float(s.env._get_obs()["ee_position"][2]))
        wait(s, 120)
        obs = s.env._get_obs()
        assert obs["grasped"] and s.manual_resting == "cube" and s.stop_count == 0
        assert float(obs["cube_position"][1]) == pytest.approx(cube[1] + 0.05, abs=0.003)
        assert max(abs(h - height) for h in heights) < 0.0005, "the tool should stay at the height it rests at"
        assert peak < 3.0 * CUBE_WEIGHT, f"pressed with {peak:.1f} N while sliding"
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_pressing_a_held_cube_into_the_table_stops_the_arm(robot):
    """A cube that was never lifted cannot be "set down": pushing it into the table is a stop."""
    s = make_session(robot, seed=2)
    try:
        cube, quat = pick_up(s, height=0.475, lift=0.0)
        start = np.array([cube[0], cube[1], 0.475])
        seen = hold_down(s, start, quat, seconds=2.0)
        obs = s.env._get_obs()
        assert s.stop_count == 1, "one push is one stop, however long the key is held"
        assert s.manual_blocked == "table", "the obstacle is what the cube is pressed against"
        assert obs["grasped"]
        assert seen["load"] < 0.1 * MANUAL_PUSH_LIMIT and seen["wobble"] < 0.0005
        slipped = abs((float(obs["ee_position"][2]) - float(obs["cube_position"][2])) - (0.475 - cube[2]))
        assert slipped < 0.003, f"the cube slid {slipped * 1000:.1f} mm between the fingers"
    finally:
        s.close()


def set_cube_down(s: Session, support: str):
    """Pick the cube up, carry it over and lower it until it rests. Returns (where it rests, attitude)."""
    pick_up(s)
    spot, quat = landing_spot(s, support)
    drive(s, spot + [0, 0, 0.10], quat, 700)
    drive(s, spot - [0, 0, 0.03], quat, 500)
    assert s.resting_state() == ("cube", support)
    return spot, quat


@pytest.mark.parametrize("robot,scenario,support", [
    ("six_axis_arm", "pick_place_v0", "table"),
    ("ur5_like", "stack_v0", "base"),
])
def test_joint_goals_do_not_press_a_cube_that_was_set_down(robot, scenario, support):
    s = make_session(robot, seed=2, scenario=scenario)
    try:
        spot, quat = set_cube_down(s, support)
        here = np.array(s.env._get_joint_positions(), dtype=float)
        lower = np.asarray(s.env.solve_ik(spot - [0, 0, 0.04], quat, start=here, retry=False).joints)
        peak = 0.0
        for _ in range(120):                                  # a slider held down for two seconds
            reply = s.set_manual_joints(lower)
            assert reply["clamped"]
            for _ in range(FRAME):
                s._step_once()
                peak = max(peak, s.env.contact_load()[0])
        assert s.stop_count == 0 and s.manual_blocked is None, "refused, so there is nothing to stop"
        assert peak < 2.0 * CUBE_WEIGHT, f"pressed with {peak:.1f} N"
        assert s.resting_state() == ("cube", support) and s.env._get_obs()["grasped"]
        assert abs(s.env.support_below("cube")[1]) < MANUAL_TOUCH_GAP
        assert np.allclose(s.env._get_joint_positions(), here, atol=2e-3), "the arm should not have moved"

        # Up is still free.
        reply = s.set_manual_joints(np.asarray(s.env.solve_ik(spot + [0, 0, 0.05], quat, start=here, retry=False).joints))
        assert not reply["clamped"]
        wait(s, 240)
        assert s.resting_state() == (None, None) and s.env._get_obs()["grasped"]
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("turn", (-0.35, 0.35))
def test_tilting_a_resting_cube_with_a_wrist_joint_stops_once(robot, turn):
    """Tilting the wrist would lever an edge of the cube into the table: one calm stop, cube still down."""
    s = make_session(robot, seed=2)
    try:
        spot, _ = set_cube_down(s, "table")
        goal = np.array(s.env._get_joint_positions(), dtype=float)
        goal[4] += turn
        for _ in range(120):
            s.set_manual_joints(goal)
            wait(s, FRAME)
        obs = s.env._get_obs()
        assert s.stop_count == 1 and s.manual_blocked == "table"
        assert obs["grasped"] and s.resting_state() == ("cube", "table")
        assert s.env.contact_load()[0] < 0.2 * MANUAL_PUSH_LIMIT, "still pressing after the stop"
        moved = float(np.linalg.norm(np.array(obs["cube_position"]) - spot))
        assert moved < 0.002, f"the cube was moved {moved * 1000:.1f} mm"
    finally:
        s.close()


def test_blocked_directions_follow_the_travel_not_a_tilted_contact():
    down, up = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
    # Straight down onto an edge: the contact is tilted, the answer is still "not further down".
    dirs = _blocked_directions(0.02 * down, np.array([-0.46, -0.03, 0.89]))
    assert len(dirs) == 1 and np.allclose(dirs[0], down)
    # Down and sideways onto the table: sliding along it stays possible.
    dirs = _blocked_directions(np.array([0.02, 0.0, -0.02]), up)
    assert len(dirs) == 1 and np.allclose(dirs[0], down)
    # Sideways into a wall while coming down: only the wall blocks.
    dirs = _blocked_directions(np.array([0.02, 0.0, -0.02]), np.array([-1.0, 0.0, 0.0]))
    assert len(dirs) == 1 and np.allclose(dirs[0], [1.0, 0.0, 0.0])
    # Pushed from an odd side: fall back on everything the tool was doing.
    dirs = _blocked_directions(np.array([0.02, 0.0, -0.02]), np.array([0.0, 1.0, 0.0]))
    assert len(dirs) == 2
    # No travel on record: go by the push alone.
    dirs = _blocked_directions(np.zeros(3), up)
    assert len(dirs) == 1 and np.allclose(dirs[0], down)
