"""`check`, `solve` and `render`: what the simulator makes of a scenario.

The checker's worth is that it is right: a warning has to mean the thing goes
wrong, and silence has to mean it works. Each case here builds the scene for
real and compares what was said with what happened.
"""
import math
import struct

import numpy as np
import pytest

from robotsim import sdk
from robotsim import catalog as catalog_lib
from robotsim.spec import SpecError, TABLE_TOP

TYPES = [t["type"] for t in catalog_lib.catalog_types()]
ARMS = ["six_axis_arm", "ur5_like"]


def scene(*objects, goals=(), **top):
    return {"robotsim": "0.4", "name": "Test scene", "objects": [dict(o) for o in objects],
            "goals": [dict(g) for g in goals], **top}


def said(report, fragment, level=None):
    """The problem whose message has this text in it."""
    pool = report["errors"] + report["warnings"] if level is None else report[level]
    found = [q for q in pool if fragment in q["message"]]
    assert found, f"nobody said {fragment!r}: {[q['message'] for q in pool]}"
    return found[0]


def lifted(name="b", height=0.15):
    return {"type": "lifted", "object": name, "height": height}


def tower(at, height=0.30):
    return {"type": "platform", "name": "tower", "size": [0.16, 0.16, height], "at": list(at)}


# ------------------------------------------------------------- a clean run --
def test_the_example_checks_clean_and_the_autopilot_solves_it():
    report = sdk.check(sdk.example(), solve=True)
    assert report["ok"] and not report["errors"] and not report["warnings"]
    assert report["robot"]["arm"] == "six_axis_arm" and report["robot"]["head"] == "magnet"
    assert report["robot"]["payload_kg"] > 1.0 and report["robot"]["arm_kg"] > report["robot"]["arm_kg_least"] > 5.0
    assert [o["name"] for o in report["objects"]] == ["bin", "bolt1", "bolt2", "bolt3"]
    assert all("moved" not in o and "problem" not in o and "overlaps" not in o for o in report["objects"])
    assert report["autopilot"] == {"available": True}
    done = report["solve"]
    assert done["success"] and all(g["met"] for g in done["goals"]) and "message" not in done
    assert done["steps"] and 3.0 < done["time"] < 40.0
    inside = report["objects"][0]["position"]
    for bolt in ("bolt1", "bolt2", "bolt3"):
        assert np.linalg.norm(np.subtract(done["positions"][bolt][:2], inside[:2])) < 0.12


def test_solve_is_check_with_an_attempt_and_the_same_seed_gives_the_same_run():
    first, again = sdk.solve("cube_to_platform", seed=3), sdk.solve("cube_to_platform", seed=3)
    assert first["solve"]["success"] and first["solve"] == again["solve"]
    assert "solve" not in sdk.check("cube_to_platform", seed=3)


@pytest.mark.parametrize("arm", ARMS)
def test_either_arm_can_be_asked_for(arm):
    report = sdk.solve("cube_to_platform", arm=arm)
    assert report["robot"]["arm"] == arm and report["solve"]["success"]


# ------------------------------------------------------ what physics shows --
def test_two_things_put_in_the_same_place_are_named_as_each_others_cause():
    report = sdk.check(scene({"type": "box", "name": "a", "at": [0.5, 0.0]}, {"type": "box", "name": "b", "at": [0.54, 0.0]},
                             goals=[lifted("a")]))
    for name, other in (("a", "b"), ("b", "a")):
        moved = said(report, f"{name} slid", "warnings")
        assert "before the task began" in moved["message"]
        assert f"It was put where {other} is: they overlapped by 4.0 cm." in moved["hint"]
    assert report["objects"][0]["overlaps"] == {"with": "b", "by": 0.04}


def test_a_thing_put_where_the_tool_rests_is_told_so():
    report = sdk.check(scene(tower((0.5, 0.0), 0.36), {"type": "box", "name": "b", "on": "tower"}, goals=[lifted()]))
    fell = said(report, "b fell off the table", "errors")
    assert "where the robot's tool rests, at (0.45, 0.00, 0.72)" in fell["hint"] and "thrown apart" in fell["hint"]
    assert "tower is put where the robot's tool rests" in said(report, "tower is put", "warnings")["message"]
    assert not report["ok"] and report["objects"][1]["problem"] == "fell off the table"


def test_what_stands_and_lies_well_overlaps_nothing():
    """Things that touch, rest on each other or lie in a box are not in the same place."""
    report = sdk.check(scene({"type": "crate", "name": "crate", "at": [0.5, 0.15]},
                             {"type": "ball", "name": "ball", "in": "crate"},
                             {"type": "platform", "name": "stand", "at": [0.5, -0.2]},
                             {"type": "box", "name": "b", "on": "stand"},
                             {"type": "box", "name": "c", "at": [0.36, -0.2]},
                             goals=[lifted()]))
    assert not report["errors"] and not report["warnings"]
    assert all("overlaps" not in o for o in report["objects"])


def test_a_thing_that_cannot_stand_is_said_to_tip_over():
    report = sdk.check(scene({"type": "cylinder", "name": "pencil", "radius": 0.01, "height": 0.15, "at": [0.5, 0.0],
                              "rotation": [30, 0, 0]}, goals=[lifted("pencil")]))
    tipped = said(report, "pencil tipped over by 60 degrees", "warnings")
    assert "does not stand on its own" in tipped["hint"]


def test_gravity_that_sweeps_a_thing_off_the_table_is_an_error():
    report = sdk.check(scene({"type": "ball", "name": "ball", "at": [1.1, 0.0]}, goals=[lifted("ball")],
                             world={"gravity": [3, 0, -9.81]}), solve=True)
    assert "Keep it on the table" in said(report, "ball fell off the table", "errors")["hint"]
    assert report["solve"] == {"success": False, "message": "Not attempted: fix the errors first."}
    assert not any("cannot get above" in q["message"] for q in report["warnings"])      # one fault, one message


def test_goals_that_are_true_from_the_start_and_goals_that_are_missing():
    done = sdk.check(scene({"type": "bin", "name": "bin", "at": [0.5, 0.0]}, {"type": "bolt", "name": "bolt", "in": "bin"},
                           goals=[{"type": "inside", "object": "bolt", "container": "bin"}]))
    assert said(done, "Every goal is already true at the start", "warnings")["path"] == "goals"
    none = sdk.check(scene({"type": "box", "at": [0.5, 0.0]}))
    assert said(none, "There are no goals", "warnings")["path"] == "goals"


def test_a_rule_broken_before_the_task_begins_is_an_error():
    report = sdk.check(scene({"type": "bottle", "name": "bottle", "at": [0.5, 0.0], "rotation": [90, 0, 0]},
                             keep=[{"type": "upright", "object": "bottle"}]))
    broken = said(report, "This rule is broken before the task begins", "errors")
    assert "bottle is standing" in broken["message"] and broken["path"] == "keep"


def test_a_file_with_mistakes_is_not_built():
    report = sdk.check(scene({"type": "box", "name": "b", "at": [0.5, 0.0], "size": 8}, goals=[lifted()]))
    assert not report["ok"] and report["errors"] and "objects" not in report and "solve" not in report
    missing = sdk.check("no_such_scenario")
    assert not missing["ok"] and "There is no scenario called 'no_such_scenario'" in missing["errors"][0]["message"]


def test_the_three_tasks_written_as_code_say_that_they_have_no_file():
    assert "reach_cube_v0" in [s["key"] for s in sdk.scenarios()]
    with pytest.raises(FileNotFoundError, match="written as code"):
        sdk.load("reach_cube_v0")


# -------------------------------------------------------------------- reach --
@pytest.mark.parametrize("arm", ARMS)
def test_a_place_out_of_reach_is_warned_of_and_given_up_on_without_harm(arm):
    """The arm leans toward it, finds that it gets no closer, and stops: no second posture, no pushing."""
    report = sdk.check(scene(tower((0.74, 0.25)), {"type": "box", "name": "b", "on": "tower"}, goals=[lifted()]),
                       arm=arm, solve=True)
    warned = said(report, "The arm cannot get above b at (0.74, 0.25), 38 cm above the table", "warnings")
    assert "Higher up the reach is shorter" in warned["hint"]
    assert report["objects"][1]["reach"] is False
    done = report["solve"]
    assert not done["success"] and done["message"] == "could not get above b: it is out of reach"
    assert done["time"] < 8.0, "it kept trying"
    assert np.linalg.norm(np.subtract(done["positions"]["b"], report["objects"][1]["position"])) < 0.003, \
        "the attempt moved what it could not reach"


@pytest.mark.parametrize("arm", ARMS)
def test_a_thing_on_a_tall_stand_is_taken_from_above(arm):
    """Higher than the tool normally travels: it rises as far as the way there needs."""
    report = sdk.check(scene(tower((0.45, -0.2), 0.40), {"type": "box", "name": "b", "on": "tower"},
                             goals=[lifted(height=0.55)]), arm=arm, solve=True)
    assert not report["warnings"] and report["solve"]["success"]
    assert report["solve"]["positions"]["b"][2] > TABLE_TOP + 0.55
    assert np.linalg.norm(np.subtract(report["solve"]["positions"]["tower"], report["objects"][0]["position"])) < 0.002


@pytest.mark.parametrize("arm", ARMS)
def test_a_flat_wrench_is_taken_by_the_gripper_as_the_catalog_says(arm):
    """Six millimetres thick: the fingers take it across the shaft, down at the table."""
    assert "A gripper takes it across the shaft" in sdk.describe("wrench")["summary"]
    report = sdk.check(scene({"type": "wrench", "name": "wrench", "at": [0.5, -0.1], "yaw": 40},
                             goals=[lifted("wrench", 0.10)], robot={"head": "gripper"}), arm=arm, solve=True)
    assert not report["warnings"] and report["solve"]["success"]
    assert report["solve"]["positions"]["wrench"][2] > TABLE_TOP + 0.10


@pytest.mark.parametrize("arm", ARMS)
def test_a_thing_is_held_up_as_high_as_the_goal_says(arm):
    report = sdk.check(scene({"type": "box", "name": "b", "at": [0.5, 0.0]}, goals=[lifted(height=0.40)]),
                       arm=arm, solve=True)
    assert not report["warnings"] and report["solve"]["success"]
    assert report["solve"]["positions"]["b"][2] - 0.04 > TABLE_TOP + 0.40


@pytest.mark.parametrize("at, height", [((0.5, 0.0), 0.60), ((0.72, 0.2), 0.40)])
def test_a_height_the_tool_cannot_get_to_is_warned_of_and_the_thing_is_put_back(at, height):
    report = sdk.check(scene({"type": "box", "name": "b", "at": list(at)}, goals=[lifted(height=height)]), solve=True)
    warned = said(report, f"The arm cannot hold b {height * 100:.0f} cm up over", "warnings")
    assert warned["path"] == "goals[0].height" and "Higher up the reach is shorter" in warned["hint"]
    done = report["solve"]
    assert not done["success"] and done["message"] == "could not lift b that high: it is out of reach"
    assert done["positions"]["b"][2] == pytest.approx(TABLE_TOP + 0.04, abs=0.003), "it was not set back down"


def test_reach_is_tested_for_what_the_goals_name_and_only_that():
    far = {"type": "box", "name": "far", "at": [0.8, 0.3]}
    named = sdk.check(scene({"type": "box", "name": "b", "at": [0.5, 0.0]}, far, goals=[lifted("far")]))
    assert said(named, "The arm cannot get above far at (0.80, 0.30)", "warnings")["hint"].startswith("With the tool")
    unnamed = sdk.check(scene({"type": "box", "name": "b", "at": [0.5, 0.0]}, far, goals=[lifted("b")]))
    assert not any("cannot get above" in q["message"] for q in unnamed["warnings"])


# ------------------------------------------------- what the motors can lift --
def weak(strength, mass, at=(0.6, 0.2), to=None):
    made = scene({"type": "box", "name": "load", "size": [0.08, 0.08, 0.08], "mass": mass, "material": "rubber",
                  "at": list(at)}, goals=[lifted("load")],
                 robot={"strength": strength, "head": {"type": "gripper", "force": 250}})
    if to is not None:
        made["objects"].append({"type": "platform", "name": "stand", "at": list(to)})
        made["goals"] = [{"type": "on", "object": "load", "support": "stand"}]
    return made


def test_a_stock_arm_is_not_warned_about_a_load_it_lifts():
    report = sdk.check(weak(1.0, 2.0), solve=True)
    assert not report["warnings"] and report["solve"]["success"]


def test_a_load_near_what_the_motors_hold_is_warned_of_and_a_lighter_one_is_not():
    near = sdk.check(weak(0.25, 1.6))
    warned = said(near, "load weighs 1.60 kg, and the arm's motors hold about", "warnings")
    assert "the arm may stall on the way" in warned["message"] and near["objects"][0]["arm"]
    light = sdk.check(weak(0.25, 1.2), solve=True)
    assert not light["warnings"] and light["solve"]["success"]


def test_a_load_the_motors_cannot_lift_is_said_so_and_is_not_lifted():
    report = sdk.check(weak(0.25, 3.0), solve=True)
    said(report, "The arm cannot lift load where it lies: it weighs 3.00 kg", "warnings")
    done = report["solve"]
    assert not done["success"] and "the motors could not get the arm there" in done["message"]


def test_an_arm_too_weak_to_hold_itself_out_is_said_so():
    report = sdk.check(weak(0.18, 0.3, at=(0.70, 0.0)), solve=True)
    warned = said(report, "The arm's motors cannot hold the arm itself at (0.70, 0.00), where load lies", "warnings")
    assert warned["path"] == "robot" and "runs out of torque before anything is picked up" in warned["message"]
    assert not report["solve"]["success"]


def test_a_load_is_weighed_against_the_motors_where_it_is_taken_too():
    report = sdk.check(weak(0.25, 1.2, at=(0.45, 0.0), to=(0.70, 0.15)))
    assert "over stand" in said(report, "load weighs 1.20 kg", "warnings")["message"]


# ------------------------------------------------- robots and worlds as set --
def test_a_robot_designed_in_the_file_is_the_robot_in_the_simulator():
    made = scene({"type": "box", "name": "b", "at": [0.5, 0.0]}, goals=[lifted()],
                 robot={"strength": 0.5, "speed": 0.5, "head": {"type": "gripper", "opening": 0.2, "force": 60},
                        "joints": {"2": {"max_torque": 60, "max_speed": 90, "range": [-80, 10]}}})
    env, obs = sdk.open_env(made)
    try:
        joints = env.robot_info()["joints"]
        assert joints[0]["max_torque"] == pytest.approx(75.0) and joints[1]["max_torque"] == pytest.approx(60.0)
        assert joints[1]["max_speed"] == pytest.approx(math.radians(90))
        assert joints[1]["lower"] == pytest.approx(math.radians(-80)) and joints[1]["upper"] == pytest.approx(math.radians(10))
        assert env.gripper_opening() == pytest.approx(0.2, abs=1e-3)
        assert set(obs) >= {"ee_position", "joint_positions", "objects", "goals", "time"}
    finally:
        env.close()


def test_the_same_gripper_holds_six_times_as_much_on_the_moon():
    made = scene({"type": "box", "name": "b", "at": [0.5, 0.0]}, goals=[lifted()])
    earth = sdk.check(made)["robot"]["payload_kg"]
    moon = sdk.check({**made, "world": {"gravity": "moon"}})["robot"]["payload_kg"]
    assert moon / earth == pytest.approx(9.81 / 1.62, rel=0.01)


def test_open_env_refuses_a_file_with_mistakes():
    with pytest.raises(SpecError):
        sdk.open_env(scene({"type": "boxx", "at": [0.5, 0.0]}))
    with pytest.raises(FileNotFoundError):
        sdk.open_env("no_such_scenario")


# ------------------------------------------------------------------ pictures --
def png_size(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


@pytest.mark.parametrize("view", ["overview", "plan", "top", "side", "wrist"])
def test_a_picture_from_every_view(view):
    data = sdk.render(sdk.example(), view=view, width=160, height=120)
    assert png_size(data) == (160, 120) and len(data) > 500


def test_a_picture_is_written_to_a_file_and_can_show_the_end_of_the_attempt(tmp_path):
    out = tmp_path / "end.png"
    start = sdk.render("cube_to_platform", view="plan", width=200, height=150)
    end = sdk.render("cube_to_platform", str(out), view="plan", width=200, height=150, when="end")
    assert out.read_bytes() == end and png_size(end) == (200, 150)
    assert end != start, "the cube is on the platform by then"


def test_render_says_what_it_cannot_do():
    with pytest.raises(ValueError, match="start"):
        sdk.render(sdk.example(), when="later")
    with pytest.raises(ValueError, match="overview"):
        sdk.render(sdk.example(), view="behind")
    with pytest.raises(SpecError):
        sdk.render(scene({"type": "box", "size": 8}))
    with pytest.raises(FileNotFoundError):
        sdk.render("no_such_scenario")


# ----------------------------------------------------- every type, for real --
@pytest.mark.parametrize("kind", TYPES)
def test_every_type_stands_still_where_its_example_puts_it(kind):
    """Built from its own example, nothing slides, tips, falls or starts inside something else."""
    example = sdk.describe(kind)["example"]
    objects = example if isinstance(example, list) else [example]
    report = sdk.check(scene(*objects))
    assert not report["errors"], report["errors"]
    assert [q["message"] for q in report["warnings"]] == ["There are no goals: nothing to do."]
    assert all("moved" not in o and "problem" not in o and "overlaps" not in o for o in report["objects"])
