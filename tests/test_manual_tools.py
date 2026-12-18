"""Every tool head, driven by hand.

Studio sends a new goal sixty times a second for as long as a key or a stick
is held, or one distant goal over and over while a handle is dragged with the
mouse. However the requests arrive, a drawer has to slide and a door to swing
without the grip being torn off its handle, a button has to go down without
being hammered, and a suction cup or a magnet has to land on what it picks
up, not press through it. None of that may trip the protective stop, which
is for collisions.
"""
import math

import numpy as np
import pytest

from robotsim.autopilot import approach
from robotsim.build import from_data
from robotsim.controllers import PoseServo, tool_yaw, top_down_quat
from robotsim.daemon import MANUAL_PUSH_LIMIT, MANUAL_TRACK_SPEED, Session
from robotsim.env import EnvConfig, RobotEnv
from robotsim.geometry import quat_to_matrix
from robotsim.weld import GOOD_TRAVEL_SPEED

ROBOTS = ("six_axis_arm", "ur5_like")
FRAME = 4                       # sim ticks per browser frame
KEY = 0.16                      # m/s, Studio's lift key
DOWN = top_down_quat(0.0).astype(float)

# The bundled drawer and cupboard stand side on, so that a person watching sees
# the handle. Turned to face the robot, the arm pulls towards its own base.
LAYOUTS = ("as bundled", "facing the robot")
FACING_THE_ROBOT = {
    "put_it_away": {
        "robotsim": "0.4", "name": "Drawer facing the robot",
        "objects": [{"type": "drawer", "name": "cabinet", "at": [0.62, 0.12]},
                    {"type": "box", "name": "block", "size": 0.04, "at": [0.42, -0.15], "yaw": 20}],
        "goals": [{"type": "inside", "object": "block", "container": "cabinet"},
                  {"type": "joint", "object": "cabinet", "state": "closed"}],
    },
    "open_the_cupboard": {
        "robotsim": "0.4", "name": "Cupboard facing the robot",
        "objects": [{"type": "door", "name": "cupboard", "at": [0.62, 0.0]}],
        "goals": [{"type": "joint", "object": "cupboard", "state": "open"}],
    },
}


def fixture_session(scenario: str, robot: str, layout: str) -> Session:
    if layout == "as bundled":
        return make_session(scenario, robot)
    return make_session(from_data(FACING_THE_ROBOT[scenario], key=scenario + "_facing"), robot)


def make_session(scenario, robot: str, seed: int = 0, head=None) -> Session:
    s = Session(gui=False)
    if head is None:
        s.reset(seed=seed, robot_key=robot, scenario=scenario)
    else:
        s.reset(seed=seed, robot_key=robot, scenario=scenario, head=head)
    s.mode = "manual"
    s.hold_here()
    return s


def obs(s):
    return s.env._get_obs()


def tcp(s) -> np.ndarray:
    return np.array(obs(s)["ee_position"], dtype=float)


def wait(s, ticks: int) -> None:
    for _ in range(ticks):
        s._step_once()


def go(s, pos, quat, ticks: int = 400):
    """One request, as from a click or the end of a drag."""
    reply = s.set_manual_pose(np.array(pos, dtype=float), quat)
    wait(s, ticks)
    return reply


def hold_key(s, quat, direction, seconds: float, speed: float = KEY, until=None) -> float:
    """Hold a key: the goal creeps along, a request every frame. Returns the hardest push on the arm (N)."""
    goal = tcp(s)
    step = np.array(direction, dtype=float) * speed * FRAME / 240.0
    peak = 0.0
    for _ in range(int(seconds * 240 / FRAME)):
        goal = goal + step
        reply = s.set_manual_pose(goal, quat, jog=True)
        if reply["clamped"] or reply["adjusted"] or not reply["reachable"]:
            goal = np.array(reply["position"], dtype=float)     # Studio keeps its goal where the arm can go
        for _ in range(FRAME):
            s._step_once()
            peak = max(peak, s.env.contact_load()[0])
        if until is not None and until(s):
            break
    return peak


def drag_to(s, quat, far, seconds: float, until=None):
    """Drag the handle far away and keep it there. Returns (hardest push, fastest the tool moved)."""
    far = np.array(far, dtype=float)
    peak, fastest, last = 0.0, 0.0, tcp(s)
    for _ in range(int(seconds * 240 / FRAME)):
        s.set_manual_pose(far, quat)
        for _ in range(FRAME):
            s._step_once()
            peak = max(peak, s.env.contact_load()[0])
        now = tcp(s)
        fastest = max(fastest, float(np.linalg.norm(now - last)) * 240 / FRAME)
        last = now
        if until is not None and until(s):
            break
    return peak, fastest


def tool(s, on: bool) -> None:
    s.gripper_cmd = 0.0 if on else 1.0
    s.manual_engaged = True


def part_point(s, name: str, part: str, local) -> np.ndarray:
    pos, orn = s.env.part_pose(name, part)
    return np.asarray(pos, dtype=float) + quat_to_matrix(orn) @ np.asarray(local, dtype=float)


def handle_of(s, name: str) -> np.ndarray:
    plan = s.env.things[name].plan
    grasp = next(g for g in plan.grasps if g.part)
    return part_point(s, name, grasp.part, grasp.position)


def facing(s, name: str) -> float:
    """How far a fixture is turned on the table (rad). At 0 its front faces the robot."""
    m = quat_to_matrix(s.env.get_object_orientation(name))
    return math.atan2(m[1, 0], m[0, 0])


def out_of(s, name: str, direction) -> np.ndarray:
    """A direction in the fixture's own frame (-x comes out of its front, +y runs along it), in the world's."""
    yaw = facing(s, name)
    x, y, z = (float(v) for v in direction)
    return np.array([math.cos(yaw) * x - math.sin(yaw) * y, math.sin(yaw) * x + math.cos(yaw) * y, z])


def across(s, name: str) -> np.ndarray:
    """Tool straight down, a finger on either side of the fixture's handle.

    Half a turn of two fingers is the same grip, so of the two ways round this
    is the one nearer to how the tool starts out. (Turning the open gripper
    the long way round beside a cupboard sweeps a finger across its top.)
    """
    yaw = math.pi / 2 + facing(s, name)
    yaw = math.pi / 2 - ((math.pi / 2 - yaw) % math.pi)
    return top_down_quat(yaw).astype(float)


def beside(s, name: str, offset, height: float) -> np.ndarray:
    """A point given from the fixture's middle in its own frame, at a height above the floor."""
    spot = np.array(s.env.get_object_position(name), dtype=float) + out_of(s, name, [offset[0], offset[1], 0.0])
    spot[2] = height
    return spot


def take_handle(s, name: str) -> None:
    handle = handle_of(s, name)
    quat = across(s, name)
    go(s, handle + [0, 0, 0.10], quat)
    go(s, handle, quat)
    tool(s, True)
    wait(s, 240)
    assert obs(s)["grasped_object"] == name, "the gripper should have the handle"


def joint(s, name: str, which: str) -> float:
    return float(obs(s)["joints"][name][which])


def goals(s):
    return {g["text"]: bool(g["met"]) for g in obs(s)["goals"]}


# ---------------------------------------------------------------- handles --
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("robot", ROBOTS)
def test_a_drawer_is_pulled_and_pushed_by_its_handle(robot, layout):
    s = fixture_session("put_it_away", robot, layout)
    try:
        take_handle(s, "cabinet")
        ACROSS = across(s, "cabinet")
        # Pull with the key held. The hand strays a little sideways and up, as a hand does.
        peak = hold_key(s, ACROSS, out_of(s, "cabinet", [-1.0, 0.25, 0.2]), 2.5, speed=0.12)
        assert joint(s, "cabinet", "slide") == pytest.approx(0.14, abs=0.002), "the drawer should be fully open"
        assert obs(s)["grasped_object"] == "cabinet", "the grip must survive the pull"
        assert s.stop_count == 0 and s.manual_blocked is None
        assert peak < 0.5 * MANUAL_PUSH_LIMIT, f"pulled with {peak:.1f} N"
        guided = s.manual_guided
        assert guided["object"] == "cabinet" and guided["part"] == "drawer" and guided["kind"] == "slide"
        assert guided["value"] == pytest.approx(0.14, abs=0.002) and guided["upper"] == pytest.approx(0.14)
        # Held against the end of its travel: nothing strains.
        peak = hold_key(s, ACROSS, out_of(s, "cabinet", [-1.0, 0.0, 0.0]), 1.0, speed=0.12)
        assert peak < 0.5 * MANUAL_PUSH_LIMIT and s.stop_count == 0

        peak = hold_key(s, ACROSS, out_of(s, "cabinet", [1.0, 0.0, 0.0]), 2.5, speed=0.12)
        assert joint(s, "cabinet", "slide") == pytest.approx(0.0, abs=0.002)
        assert goals(s)["cabinet is closed"] is True
        assert s.stop_count == 0 and peak < 0.5 * MANUAL_PUSH_LIMIT

        # Let go: the hand is free again and goes where it is sent.
        tool(s, False)
        wait(s, 120)
        assert obs(s)["grasped_object"] is None
        up = tcp(s) + [0, 0, 0.10]
        reply = go(s, up, ACROSS, 300)
        assert reply["guided"] is False and s.manual_guided is None
        assert np.linalg.norm(tcp(s) - up) < 0.005
    finally:
        s.close()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("robot", ROBOTS)
def test_a_door_follows_its_arc_however_far_the_handle_is_dragged(robot, layout):
    s = fixture_session("open_the_cupboard", robot, layout)
    try:
        take_handle(s, "cupboard")
        ACROSS = across(s, "cupboard")
        yaw_closed = tool_yaw(obs(s)["ee_orientation"])
        # The mouse lets go of the handle far away, on the other side of the hinge.
        peak, fastest = drag_to(s, ACROSS, beside(s, "cupboard", [-0.32, -0.45], 0.50), 8.0,
                                until=lambda s: joint(s, "cupboard", "hinge") > math.radians(99.5))
        hinge = joint(s, "cupboard", "hinge")
        assert math.degrees(hinge) == pytest.approx(100.0, abs=1.0), "the door should be wide open"
        assert obs(s)["grasped_object"] == "cupboard", "the hand must still be on the handle"
        assert s.stop_count == 0 and s.manual_blocked is None
        assert peak < MANUAL_PUSH_LIMIT, f"the handle was pulled with {peak:.1f} N"
        assert fastest <= MANUAL_TRACK_SPEED * 1.15, f"the hand ran at {fastest:.2f} m/s"
        assert goals(s)["cupboard is open"] is True
        # The hand turned with the door.
        turned = (tool_yaw(obs(s)["ee_orientation"]) - yaw_closed + math.pi) % (2 * math.pi) - math.pi
        assert abs(abs(turned) - hinge) < 0.05

        # And back, with keys, pulling the wrong way some of the time.
        hold_key(s, ACROSS, out_of(s, "cupboard", [0.3, 1.0, 0.0]), 4.0, speed=0.12)
        hold_key(s, ACROSS, out_of(s, "cupboard", [1.0, 0.2, -0.3]), 3.0, speed=0.12)
        assert math.degrees(joint(s, "cupboard", "hinge")) < 2.0, "the door should be shut again"
        assert obs(s)["grasped_object"] == "cupboard" and s.stop_count == 0
    finally:
        s.close()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("robot", ROBOTS)
def test_letting_go_of_a_handle_half_way_leaves_the_hand_where_it_is(robot, layout):
    s = fixture_session("open_the_cupboard", robot, layout)
    try:
        take_handle(s, "cupboard")
        ACROSS = across(s, "cupboard")
        far = beside(s, "cupboard", [-0.32, -0.45], 0.50)
        drag_to(s, ACROSS, far, 8.0, until=lambda s: joint(s, "cupboard", "hinge") > math.radians(40))
        tool(s, False)
        # Requests keep coming while the fingers open, as they would from a held key.
        here = tcp(s)
        moved = 0.0
        for _ in range(30):
            s.set_manual_pose(here, ACROSS, jog=True)
            for _ in range(FRAME):
                s._step_once()
            moved = max(moved, float(np.linalg.norm(tcp(s) - here)))
        assert obs(s)["grasped_object"] is None and s.manual_guided is None
        assert moved < 0.01, f"the hand jumped {moved * 1000:.0f} mm when it let go"
        assert s.stop_count == 0
    finally:
        s.close()


@pytest.mark.parametrize("scenario,name", (("put_it_away", "cabinet"), ("open_the_cupboard", "cupboard")))
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("robot", ROBOTS)
def test_the_open_hand_comes_down_to_the_handle_and_no_further(robot, layout, scenario, name):
    """The way a person does it: "above", then the lower key held until the hand stops, then close."""
    s = fixture_session(scenario, robot, layout)
    try:
        spot = approach(s.env, name, tool_yaw(obs(s)["ee_orientation"]))
        assert spot["grip"] == "handle"
        assert np.allclose(spot["position"], handle_of(s, name), atol=0.002)
        quat = top_down_quat(spot["yaw"]).astype(float)
        go(s, [spot["position"][0], spot["position"][1], spot["top"] + 0.095], quat, 500)
        peak = hold_key(s, quat, [0, 0, -1], 4.0)
        assert tcp(s)[2] == pytest.approx(spot["position"][2], abs=0.002), "it should stop where the fingers grip"
        assert peak < 1.0 and s.stop_count == 0 and s.manual_blocked is None, "nothing was touched on the way"
        tool(s, True)
        wait(s, 240)
        assert obs(s)["grasped_object"] == name
    finally:
        s.close()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("robot", ROBOTS)
def test_joint_sliders_are_not_guided(robot, layout):
    """Joint by joint the arm goes where it is told, handle or no handle; the protective stop looks after the rest."""
    s = fixture_session("put_it_away", robot, layout)
    try:
        take_handle(s, "cabinet")
        hold_key(s, across(s, "cabinet"), out_of(s, "cabinet", [-1.0, 0.0, 0.0]), 0.5, speed=0.12)
        assert s.manual_guided is not None
        joints = np.array(obs(s)["joint_positions"], dtype=float)
        s.set_manual_joints(joints)
        assert s.manual_guided is None
        wait(s, 60)
        assert np.max(np.abs(np.array(obs(s)["joint_positions"]) - joints)) < 0.02
    finally:
        s.close()


# ----------------------------------------------------- buttons and levers --
@pytest.mark.parametrize("robot", ROBOTS)
def test_a_button_is_pressed_home_and_no_harder(robot):
    s = make_session("control_panel", robot)
    try:
        button = np.array(s.env.get_object_position("button"), dtype=float)
        go(s, [button[0], button[1], 0.56], DOWN)
        peak = hold_key(s, DOWN, [0, 0, -1], 5.0, until=lambda s: s.manual_blocked is not None)
        assert s.manual_blocked == "button" and s.manual_at_end is True
        assert joint(s, "button", "press") > 0.007, "the button should be all the way down"
        assert goals(s)["button has been pressed"] is True
        assert s.stop_count == 0, "pressing a button is not a collision"
        assert peak < 10.0, f"the button was hit with {peak:.1f} N"
        # The key stays down: it presses no harder and goes no lower.
        low = tcp(s)[2]
        peak = hold_key(s, DOWN, [0, 0, -1], 1.5)
        assert peak < 10.0 and s.stop_count == 0 and tcp(s)[2] > low - 0.001

        # Lifting off is always allowed, and clears it.
        hold_key(s, DOWN, [0, 0, 1], 0.6)
        assert s.manual_blocked is None and s.manual_at_end is False
        assert joint(s, "button", "press") < 0.001, "the button springs back"
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_lever_is_thrown_with_the_rod(robot):
    s = make_session("control_panel", robot)
    try:
        lever = np.array(s.env.get_object_position("lever"), dtype=float)
        start = [lever[0] - 0.10, lever[1], lever[2] + 0.03]
        go(s, [start[0], start[1], 0.60], DOWN)
        go(s, start, DOWN)
        peak = hold_key(s, DOWN, [1, 0, 0], 1.6, speed=0.10)
        assert goals(s)["lever is on"] is True
        assert peak < MANUAL_PUSH_LIMIT and s.stop_count == 0
    finally:
        s.close()


# ------------------------------------------------- heads that hold by touch --
@pytest.mark.parametrize("robot", ROBOTS)
def test_the_magnet_lands_on_a_bolt_and_carries_it_to_the_bin(robot):
    s = make_session("sort_bolts", robot)
    try:
        bolt = np.array(s.env.get_object_position("bolt1"), dtype=float)
        go(s, [bolt[0], bolt[1], 0.56], DOWN)
        tool(s, True)
        peak = hold_key(s, DOWN, [0, 0, -1], 3.0, until=lambda s: obs(s)["grasped_object"] == "bolt1")
        assert obs(s)["tool"]["holding"] == "bolt1"
        assert peak < 10.0 and s.stop_count == 0, f"came down on the bolt with {peak:.1f} N"
        # Still holding the key down: the bolt, which jumped to the magnet, is set
        # back on the table and no more. It is not pushed through it.
        peak = hold_key(s, DOWN, [0, 0, -1], 1.0)
        assert peak < 10.0 and s.stop_count == 0
        assert s.env.get_object_position("bolt1")[2] > bolt[2] - 0.0005
        assert obs(s)["grasped_object"] == "bolt1"
        # Asking for lower still is answered with the reason: the bolt rests there. The arm could
        # reach further down, so Studio must not call it out of reach.
        lower = s.set_manual_pose(tcp(s) - [0, 0, 0.03], DOWN, jog=True)
        assert lower["reachable"] and (lower["adjusted"] or lower["limit"] == "resting"), lower

        go(s, tcp(s) + [0, 0, 0.12], DOWN)
        assert obs(s)["grasped_object"] == "bolt1"
        bin_ = np.array(s.env.get_object_position("bin"), dtype=float)
        go(s, [bin_[0], bin_[1], tcp(s)[2]], DOWN, 600)
        tool(s, False)
        wait(s, 240)
        assert goals(s)["bolt1 is in the bin"] is True and s.stop_count == 0
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_suction_cup_picks_a_carton_and_sets_it_on_the_pallet(robot):
    s = make_session("palletize", robot)
    try:
        carton = np.array(s.env.get_object_position("carton1"), dtype=float)
        go(s, [carton[0], carton[1], carton[2] + 0.08], DOWN)
        tool(s, True)
        peak = hold_key(s, DOWN, [0, 0, -1], 3.0, until=lambda s: obs(s)["tool"]["sealed"])
        assert obs(s)["tool"]["holding"] == "carton1" and s.manual_held_on == "table"
        assert peak < 10.0 and s.stop_count == 0
        peak = hold_key(s, DOWN, [0, 0, -1], 1.0)               # the key stays down on the sealed carton
        assert peak < 10.0 and s.stop_count == 0

        go(s, tcp(s) + [0, 0, 0.12], DOWN)
        assert obs(s)["grasped_object"] == "carton1" and s.manual_held_on is None
        pallet = np.array(s.env.get_object_position("pallet"), dtype=float)
        go(s, [pallet[0], pallet[1], tcp(s)[2]], DOWN, 600)
        peak = hold_key(s, DOWN, [0, 0, -1], 3.0, until=lambda s: s.resting_state()[0] is not None)
        wait(s, 60)
        assert s.resting_state() == ("carton1", "pallet")
        assert peak < 5.0 and s.stop_count == 0
        tool(s, False)
        wait(s, 120)
        assert goals(s)["carton1 is on the pallet"] is True
    finally:
        s.close()


# ------------------------------------------------------------ the gripper --
@pytest.mark.parametrize("robot", ROBOTS)
def test_three_kilos_are_carried_without_a_false_stop(robot):
    """A heavy thing in the gripper weighs on the arm. That is a load, not a collision."""
    s = make_session("heavy_lift", robot)
    try:
        weight = np.array(s.env.get_object_position("weight"), dtype=float)
        grasp = next(g for g in s.env.things["weight"].plan.grasps)
        knob = weight + np.asarray(grasp.position, dtype=float)
        go(s, knob + [0, 0, 0.12], DOWN)
        go(s, knob, DOWN)
        tool(s, True)
        wait(s, 300)
        assert obs(s)["grasped_object"] == "weight"
        go(s, knob + [0, 0, 0.15], DOWN, 500)
        peak = hold_key(s, DOWN, [0, 1, 0], 1.0)
        assert obs(s)["grasped_object"] == "weight" and s.stop_count == 0
        assert peak < 5.0, f"carrying counted as a push of {peak:.1f} N"
        assert s.env.get_object_position("weight")[2] > weight[2] + 0.12
        hold_key(s, DOWN, [0, 0, -1], 3.0, until=lambda s: s.resting_state()[0] is not None)
        wait(s, 120)
        assert s.resting_state() == ("weight", "table") and s.stop_count == 0
    finally:
        s.close()


# ------------------------------------------------------------- the welder --
@pytest.mark.parametrize("robot", ROBOTS)
def test_a_seam_is_welded_by_hand(robot):
    s = make_session("butt_weld", robot)
    try:
        seam = obs(s)["tool"]["seams"][0]
        a, b = np.array(seam["path"][0][0]), np.array(seam["path"][0][1])
        length = float(np.linalg.norm(b - a))
        go(s, a + [0, 0, 0.004], DOWN, 600)
        tool(s, True)
        wait(s, 90)
        assert obs(s)["tool"]["arc"] is True, obs(s)["tool"]["note"]
        hold_key(s, DOWN, (b - a) / length, length / 0.02 + 0.5, speed=0.02)
        state = obs(s)["tool"]
        assert state["seams"][0]["coverage"] >= 0.95
        assert goals(s)[next(iter(goals(s)))] is True and s.stop_count == 0
        assert s.env.welds.describe(s.env, cells=True)["seams"][0]["fused"].count("0") <= 1
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_key_held_off_the_line_runs_the_torch_down_the_seam_at_welding_speed(robot):
    """Seen from an angle nobody steers a straight weld by eye: with the arc on a seam the torch keeps to it."""
    s = make_session("butt_weld", robot)
    try:
        spot = approach(s.env, "left_plate")
        assert spot["grip"] == "seam"
        go(s, [spot["position"][0], spot["position"][1], spot["top"] + 0.07], DOWN, 500)
        hold_key(s, DOWN, [0, 0, -1], 3.0)                       # as low as it goes: the wire stands off the plate
        assert s.stop_count == 0 and s.manual_blocked is None
        tool(s, True)
        wait(s, 120)
        assert obs(s)["tool"]["arc"] is True and obs(s)["tool"]["seam"], obs(s)["tool"]["note"]

        seam = obs(s)["tool"]["seams"][0]
        a, b = np.array(seam["path"][0][0]), np.array(seam["path"][0][1])
        along = (b - a) / np.linalg.norm(b - a)
        across = np.array([-along[1], along[0], 0.0])
        key = math.cos(math.radians(35)) * along + math.sin(math.radians(35)) * across
        fastest, strayed, last = 0.0, 0.0, tcp(s)

        def watch(s) -> bool:
            nonlocal fastest, strayed, last
            now = tcp(s)
            fastest = max(fastest, float(np.linalg.norm(now - last)) * 240 / FRAME)
            strayed = max(strayed, abs(float(np.dot(now - a, across))))
            last = now
            return obs(s)["tool"]["seams"][0]["coverage"] >= 0.999

        # The key is held at full speed, eleven times faster than a weld is laid.
        hold_key(s, DOWN, key, 9.0, speed=0.22, until=watch)
        assert obs(s)["tool"]["seams"][0]["coverage"] >= 0.999, "the whole seam should be fused"
        assert fastest <= GOOD_TRAVEL_SPEED * 1.1, f"the torch ran at {fastest * 100:.1f} cm/s"
        assert strayed < 0.001, f"the torch strayed {strayed * 1000:.1f} mm from the seam"
        assert goals(s)[next(iter(goals(s)))] is True and s.stop_count == 0

        # Arc off: the torch goes wherever it is sent again, and at the speed of the key.
        tool(s, False)
        wait(s, 30)
        here = tcp(s)
        hold_key(s, DOWN, across, 0.5, speed=0.22)
        assert abs(float(np.dot(tcp(s) - here, across))) > 0.05
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_too_fast_a_pass_lays_a_bead_but_fuses_nothing(robot):
    """The physics behind the welding speed: an agent that rushes the pass gets a bead and no joint."""
    env = RobotEnv(EnvConfig(gui=False, scenario="butt_weld", robot_key=robot))
    try:
        state = env.reset(seed=0)
        seam = state["tool"]["seams"][0]
        a, b = np.array(seam["path"][0][0]), np.array(seam["path"][0][1])
        servo = PoseServo()
        servo.reset(state["ee_position"], state["ee_orientation"])

        def run(goal, speed: float, arc: float, seconds: float):
            nonlocal state
            for _ in range(int(seconds * 240)):
                pos, quat = servo.step(goal, DOWN, 1.0 / 240.0, speed)
                state, _reward, _done, _info = env.step({"joint_positions": env.ik(pos, quat), "tool": arc})

        run(a + [0, 0, 0.004], 0.3, 0.0, 2.5)
        run(a + [0, 0, 0.004], 0.3, 1.0, 0.2)
        assert state["tool"]["arc"] is True, state["tool"]["note"]
        run(b + [0, 0, 0.004], 0.12, 1.0, float(np.linalg.norm(b - a)) / 0.12 + 0.3)
        assert len(env.welds.beads) > 5, "the arc was on: a bead was laid"
        assert state["tool"]["seams"][0]["coverage"] < 0.5, "at six times welding speed the seam must not fuse"
        assert state["goals"][0]["met"] is False
    finally:
        env.close()


# --------------------------------------------------------------- landing --
@pytest.mark.parametrize("robot", ROBOTS)
def test_the_tool_slows_before_it_meets_something(robot):
    """At full key speed onto a fixed stand: it is met gently, and pressing on is stopped as a collision."""
    s = make_session("cube_to_platform", robot, head="pusher")
    try:
        stand = np.array(s.env.get_object_position("platform"), dtype=float)
        top = stand[2] + s.env.things["platform"].plan.top
        go(s, [stand[0], stand[1], top + 0.10], DOWN)
        speeds = []
        last = tcp(s)[2]
        goal = tcp(s)
        peak = 0.0
        for _ in range(int(3.0 * 240 / FRAME)):
            goal = goal + np.array([0, 0, -1.0]) * KEY * FRAME / 240.0
            reply = s.set_manual_pose(goal, DOWN, jog=True)
            if reply["clamped"] or reply["adjusted"]:
                goal = np.array(reply["position"], dtype=float)
            for _ in range(FRAME):
                s._step_once()
                peak = max(peak, s.env.contact_load()[0])
            z = tcp(s)[2]
            speeds.append(((z - top), (last - z) * 240 / FRAME))
            last = z
            if s.manual_blocked is not None:
                break
        cruising = max(v for gap, v in speeds if gap > 0.03)
        arriving = max(v for gap, v in speeds if gap < 0.0005)
        assert cruising > 0.12, "far from anything it moves at key speed"
        assert arriving < 0.02, f"it arrived at {arriving * 1000:.0f} mm/s"
        # Pressing on into something that cannot give way is a collision, and is stopped as one.
        assert s.manual_blocked == "platform" and s.manual_at_end is False and s.stop_count == 1
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_key_let_go_stops_the_tool_soon(robot):
    """The goal of a held key never runs far ahead, so the tool stops within a moment of the key coming up."""
    s = make_session("pick_place_v0", robot, seed=3)
    try:
        go(s, [0.5, 0.0, 0.60], DOWN)
        hold_key(s, DOWN, [0, 1, 0], 0.8, speed=0.22)
        at_release = tcp(s)
        wait(s, 240)
        coasted = float(np.linalg.norm(tcp(s) - at_release))
        assert coasted < 0.06, f"the tool ran on {coasted * 100:.1f} cm after the key came up"
    finally:
        s.close()
