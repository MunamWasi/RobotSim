"""The scenario SDK: the catalog, the file format and its checker, and scenario files.

These are the promises an author relies on, whether a person or an AI agent:
what the catalog lists can be built, a mistake is reported with the place it
is in and what to write instead, and a scenario written in Python is the same
thing as one written as a file.
"""
import copy
import json
import math
import os
import re

import numpy as np
import pytest

from robotsim import build, sdk
from robotsim import catalog as catalog_lib
from robotsim import spec as spec_lib
from robotsim.controllers import top_down_quat
from robotsim.guide import GUIDE
from robotsim.materials import get_material, pair_friction
from robotsim.spec import SpecError

GROUPS = {"shape": 8, "container": 6, "surface": 8, "fixture": 4, "tool": 15, "fastener": 39,
          "part": 15, "zone": 1}
TYPES = [t["type"] for t in catalog_lib.catalog_types()]
HEADS = ["gripper", "suction", "magnet", "welder", "pusher"]
ARMS = ["six_axis_arm", "ur5_like"]


def scene(*objects, goals=(), **top):
    """A scenario with these objects and goals."""
    return {"robotsim": "0.4", "name": "Test scene", "objects": [dict(o) for o in objects],
            "goals": [dict(g) for g in goals], **top}


def problem(report, path, level="errors"):
    """The problem reported at one place in the file."""
    found = [q for q in report[level] if q["path"] == path]
    assert found, f"nothing reported at {path!r}: {report[level]}"
    return found[0]


# ---------------------------------------------------------------- the catalog --
def test_the_catalog_lists_everything_a_scenario_is_made_of():
    data = sdk.catalog()
    assert data["format"] == "0.4"
    assert {g["group"]: len(g["types"]) for g in data["objects"]} == GROUPS
    assert [h["type"] for h in data["heads"]] == HEADS
    assert [a["arm"] for a in data["arms"]] == ARMS
    assert len(data["materials"]) == 20 and len(data["goals"]) == 15
    assert data["table"]["top"] == spec_lib.TABLE_TOP
    assert json.loads(json.dumps(data))["units"].startswith("metres")      # plain data, ready to send


def test_one_group_of_the_catalog_can_be_asked_for():
    tools = sdk.catalog("tool")["objects"]
    assert [t["type"] for t in tools[0]["types"]][:5] == ["hammer", "mallet", "wrench", "screwdriver", "hex_key"]
    assert {"combination_wrench", "ratchet", "drive_socket", "pliers", "ruler"} <= {t["type"] for t in tools[0]["types"]}
    with pytest.raises(KeyError, match="no group called 'gadgets'"):
        sdk.catalog("gadgets")


@pytest.mark.parametrize("name", TYPES)
def test_every_object_type_documents_itself_with_an_example_that_loads(name):
    item = sdk.describe(name)
    assert item["kind"] == "object" and item["type"] == name
    assert item["title"] and item["summary"].endswith(".")
    assert get_material(item["material"]).key == item["material"]
    for setting in item["params"]:
        assert setting["name"] and setting["kind"] and setting["help"], setting
    assert item["example"]["type"] == name
    report = sdk.validate(scene(item["example"]))
    assert report["ok"] and not report["warnings"], report


def test_heads_goals_and_materials_are_described_too():
    magnet = sdk.describe("magnet")
    assert magnet["kind"] == "head" and magnet["holds"] and magnet["switch"]
    assert {q["name"] for q in magnet["params"]} == {"radius", "force", "reach"}
    assert sdk.describe("pusher")["holds"] is False and sdk.describe("pusher")["switch"] is False
    inside = sdk.describe("inside")
    assert inside["kind"] == "goal" and [f["name"] for f in inside["fields"] if f["required"]] == ["object", "container"]
    steel = sdk.describe("steel")
    assert steel["kind"] == "material" and steel["magnetic"] and steel["weldable"] and steel["density"] == 7850
    assert not sdk.describe("wood")["magnetic"]


def test_names_are_forgiving_and_a_near_miss_is_suggested():
    assert sdk.describe("Drawer")["type"] == "drawer"
    assert sdk.describe("cube")["type"] == "box"            # an everyday name for the same thing
    with pytest.raises(KeyError, match="Did you mean drawer"):
        sdk.describe("drawr")
    with pytest.raises(KeyError, match="Nothing in the catalog is called 'teleporter'"):
        sdk.describe("teleporter")


@pytest.mark.parametrize("goal", [g["type"] for g in sdk.catalog()["goals"]])
def test_every_goal_type_has_an_example_with_its_required_fields(goal):
    item = sdk.describe(goal)
    assert item["summary"] and item["example"]["type"] == goal
    for field in item["fields"]:
        if field["required"]:
            assert field["name"] in item["example"], field


# ------------------------------------------------------- weight and materials --
def test_weight_comes_from_the_material_and_the_volume():
    steel = catalog_lib.make_plan("box", {"size": 0.05}, material="steel")
    assert steel.total_mass() == pytest.approx(7850 * 0.05 ** 3, rel=1e-6)
    wood = catalog_lib.make_plan("box", {"size": 0.05}, material="wood")
    assert wood.total_mass() / steel.total_mass() == pytest.approx(get_material("wood").density / 7850, rel=1e-6)
    ball = catalog_lib.make_plan("ball", {"radius": 0.03}, material="rubber")
    assert ball.total_mass() == pytest.approx(get_material("rubber").density * 4 / 3 * math.pi * 0.03 ** 3, rel=1e-6)


def test_a_hollow_box_weighs_only_its_walls_and_mass_can_be_set_outright():
    solid = catalog_lib.make_plan("box", {"size": 0.08}, material="steel")
    hollow = catalog_lib.make_plan("box", {"size": 0.08, "hollow": True}, material="steel")
    walls = 0.08 ** 3 - (0.08 - 0.012) ** 2 * (0.08 - 0.006)            # five 6 mm walls: open at the top
    assert hollow.total_mass() == pytest.approx(7850 * walls, rel=1e-6)
    assert hollow.total_mass() < 0.4 * solid.total_mass()
    assert hollow.cavity is not None and solid.cavity is None
    assert catalog_lib.make_plan("box", {}, mass=0.25).total_mass() == pytest.approx(0.25)


def test_friction_between_two_things_is_the_product_of_their_materials():
    assert pair_friction("rubber", "steel") == pytest.approx(get_material("rubber").friction * get_material("steel").friction)
    assert pair_friction("ice", "ice") < 0.05 < pair_friction("steel", "steel") < pair_friction("rubber", "rubber")


def test_a_scenario_can_define_its_own_material():
    report = sdk.validate(scene(
        {"type": "box", "name": "slab", "size": 0.05, "material": "teflon", "at": [0.5, 0.0]},
        materials={"teflon": {"like": "plastic", "friction": 0.08, "density": 2200}}))
    assert report["ok"], report["errors"]
    env, _obs = sdk.open_env(scene(
        {"type": "box", "name": "slab", "size": 0.05, "material": "teflon", "at": [0.5, 0.0]},
        materials={"teflon": {"like": "plastic", "friction": 0.08, "density": 2200}}))
    try:
        assert env.things["slab"].mass == pytest.approx(2200 * 0.05 ** 3, rel=1e-4)
    finally:
        env.close()


def test_a_scenarios_own_material_stays_its_own():
    """It is not added to the catalog, and no other scenario can count on it."""
    slab = {"type": "box", "name": "slab", "material": "kryptonite", "at": [0.5, 0.0]}
    own = scene(slab, materials={"kryptonite": {"like": "glass", "density": 9000}})
    assert sdk.validate(own)["ok"]
    assert "kryptonite" not in [m["key"] for m in sdk.catalog()["materials"]]
    with pytest.raises(KeyError):
        sdk.describe("kryptonite")
    borrowed = sdk.validate(scene(slab))                     # the same object, without the definition
    assert not borrowed["ok"]
    assert "no material called 'kryptonite'" in problem(borrowed, "objects[0].material")["message"]
    redefined = sdk.validate(scene(slab, materials={"steel": {"like": "plastic"}}))
    assert "built-in material and cannot be redefined" in problem(redefined, "materials.steel")["message"]


def test_two_simulators_each_keep_their_own_definition_of_a_name():
    def with_density(density):
        return scene({"type": "box", "name": "slab", "size": 0.05, "material": "alloy", "at": [0.5, 0.0]},
                     goals=[{"type": "lifted", "object": "slab"}], robot={"head": "magnet"},
                     materials={"alloy": {"like": "steel", "density": density, "magnetic": density > 5000}})
    heavy, _obs = sdk.open_env(with_density(8000))
    light, _obs = sdk.open_env(with_density(2000))           # defined after, under the same name
    try:
        assert heavy.things["slab"].mass == pytest.approx(8000 * 0.05 ** 3, rel=1e-4)
        assert light.things["slab"].mass == pytest.approx(2000 * 0.05 ** 3, rel=1e-4)
        assert heavy.can_hold("slab") == (True, "")            # its own alloy is magnetic
        assert light.can_hold("slab")[0] is False and "does not attract" in light.can_hold("slab")[1]
        assert heavy.can_hold("slab") == (True, "")
    finally:
        heavy.close()
        light.close()


# ----------------------------------------------------------------- the format --
def test_the_example_is_a_complete_scenario_without_a_single_problem():
    report = sdk.validate(sdk.example())
    assert report["ok"] and not report["errors"] and not report["warnings"]
    assert report["objects"] == ["bin", "bolt1", "bolt2", "bolt3"]
    assert report["robot"] == {"head": "magnet"}
    assert "bin" in report["task"]


MISTAKES = [
    # what was written                               the scenario                                                    where            what is wrong                      what to write instead
    ("an object type that does not exist",          scene({"type": "boks"}),                                         "objects[0].type", "no object type called",            "robotsim catalog"),
    ("a misspelt material",                         scene({"type": "box", "material": "stell"}),                     "objects[0].material", "no material called 'stell'",   "Did you mean 'steel'"),
    ("a misspelt setting",                          scene({"type": "box", "sise": 0.05}),                            "objects[0].sise", "no setting called 'sise'",         "Did you mean 'size'"),
    ("centimetres where metres are meant",          scene({"type": "box", "size": [5, 5, 5]}),                       "objects[0].size[0]", "out of range",                  "Did you mean 0.05 (that is 5 cm)"),
    ("millimetres where metres are meant",          scene({"type": "ball", "radius": 25}),                           "objects[0].radius", "out of range",                   "Did you mean 0.25 (that is 25 cm) or 0.025 (that is 25 mm)"),
    ("a place off the table",                       scene({"type": "box", "at": [3.0, 0.1]}),                        "objects[0].at", "off the table",                      "x = -0.3 to 1.2"),
    ("two objects with one name",                   scene({"type": "box", "name": "a"}, {"type": "ball", "name": "a"}), "objects[1].name", "two objects called 'a'",        '"count"'),
    ("standing something on what is not there",     scene({"type": "box", "on": "shelf"}),                           "objects[0].on", 'no object called "shelf"',           "Objects:"),
    ("putting something into a solid block",        scene({"type": "box", "name": "a"}, {"type": "ball", "in": "a"}), "objects[1].in", "nothing can be put inside",         "bin, crate, tray, cup"),
    ("something too big for its container",         scene({"type": "bin"}, {"type": "box", "name": "b", "size": [0.5, 0.5, 0.1], "in": "bin"}),
                                                                                                                     "objects[1]", "does not fit inside bin",               "Make b smaller"),
    ("a goal type that does not exist",             scene(goals=[{"type": "insid", "object": "x", "container": "y"}]), "goals[0].type", "no goal type called",              "Did you mean 'inside'"),
    ("a goal about an object that is not there",    scene({"type": "bin"}, goals=[{"type": "inside", "object": "nothing", "container": "bin"}]),
                                                                                                                     "goals[0].object", 'no object called "nothing"',       "Objects: bin"),
    ("a goal with a field left out",                scene({"type": "bin"}, goals=[{"type": "inside", "container": "bin"}]),
                                                                                                                     "goals[0]", 'needs "object"',                          '"type": "inside"'),
    ("a goal that puts things into a solid block",  scene({"type": "box", "name": "b"}, {"type": "box", "name": "c"}, goals=[{"type": "inside", "object": "b", "container": "c"}]),
                                                                                                                     "goals[0].container", "nothing can be put inside",     '"hollow"'),
    ("a tool head that does not exist",             scene(robot={"head": "laser"}),                                  "robot.head", "no tool head called",                   "gripper, suction, magnet, welder, pusher"),
    ("an arm that does not exist",                  scene(robot={"arm": "kuka"}),                                    "robot.arm", "no arm called",                          "six_axis_arm, ur5_like"),
    ("a head setting out of range",                 scene(robot={"head": {"type": "gripper", "force": 5000}}),       "robot.head.force", "between 1 and 300",               "The default is 20"),
    ("a joint the arm does not have",               scene(robot={"joints": {"9": {"max_torque": 5}}}),               "robot.joints.9", "no joint '9'",                      "1 (the base) to 6"),
    ("a gravity that has no name",                  scene(world={"gravity": "venus"}),                               "world.gravity", "not a gravity",                      "earth, moon, mars"),
    ("a material made from one that does not exist", scene(materials={"goo": {"like": "jelly"}}),                    "materials.goo.like", 'no material called "jelly"',    "Materials:"),
    ("a setting the format does not have",          scene(colour="red"),                                             "colour", "no setting called 'colour'",                "It takes:"),
]


@pytest.mark.parametrize("what,scenario,where,wrong,instead", MISTAKES, ids=[m[0] for m in MISTAKES])
def test_a_mistake_is_reported_with_its_place_and_what_to_write_instead(what, scenario, where, wrong, instead):
    report = sdk.validate(scenario)
    assert not report["ok"] and "objects" not in report          # nothing is loaded from a file with errors
    found = problem(report, where)
    assert wrong in found["message"], found
    assert instead in found["hint"], found


def test_text_that_is_not_json_and_data_that_is_not_a_scenario_are_named_as_such():
    broken = sdk.validate('{"name": "x", "objects": [')
    assert not broken["ok"] and "not valid JSON" in broken["errors"][0]["message"]
    assert "line 1" in broken["errors"][0]["message"]
    for data in ([], 3, None):
        report = sdk.validate(data)
        assert not report["ok"] and "A scenario is an object" in report["errors"][0]["message"]
    missing = sdk.validate("no_such_scenario")
    assert not missing["ok"] and "no scenario called 'no_such_scenario'" in missing["errors"][0]["message"]


def test_several_mistakes_are_all_reported_at_once():
    report = sdk.validate(scene({"type": "boks"}, {"type": "box", "material": "stell"}, robot={"head": "laser"}))
    assert {q["path"] for q in report["errors"]} == {"objects[0].type", "objects[1].material", "robot.head"}


def test_one_mistake_is_one_message():
    """An object that did not load is reported where the mistake is, and nowhere else: a goal or
    another object that names it is not wrong on that account."""
    goals = [{"type": "inside", "object": "bolt*", "container": "bin"}]
    report = sdk.validate(scene({"type": "bolts", "at": [0.5, 0.1]}, {"type": "bin", "name": "bin", "at": [50, -22]},
                                goals=goals))
    assert [q["path"] for q in report["errors"]] == ["objects[0].type", "objects[1].at"]
    # Something standing on the object that did not load, and a goal about that thing.
    report = sdk.validate(scene({"type": "platform", "name": "stand", "size": "big", "at": [0.5, 0.0]},
                                {"type": "box", "name": "parcel", "on": "stand"},
                                goals=[{"type": "lifted", "object": "parcel"}, {"type": "on", "object": "parcel",
                                                                               "support": "stand"}]))
    assert [q["path"] for q in report["errors"]] == ["objects[0].size"]
    # A name that belongs to nothing in the file is still a mistake of its own.
    report = sdk.validate(scene({"type": "box", "name": "parcel", "at": [0.5, 0.0]},
                                {"type": "bin", "name": "bin", "at": [50, -22]},
                                goals=[{"type": "inside", "object": "parsel", "container": "bin"}]))
    assert [q["path"] for q in report["errors"]] == ["objects[1].at", "goals[0].object"]
    assert "Did you mean 'parcel'?" in problem(report, "goals[0].object")["hint"]


WARNINGS = [
    # what was asked for                    the head                    the object                                                       what the warning says              what to do about it
    ("a magnet to lift plastic",            "magnet",                   {"type": "box", "material": "plastic"},                         "which a magnet does not attract",  '"head": "gripper"'),
    ("a magnet to lift lead too heavy for the stock heads", "magnet",  {"type": "box", "size": 0.1, "material": "lead"},               "which a magnet does not attract",  'A stronger gripper head could: "head": {"type": "gripper", "force": 80}'),
    ("a suction cup to lift a ball",        "suction",                  {"type": "ball"},                                               "no flat top for the cup to seal on", '"head": "gripper"'),
    ("a gripper to lift something too wide", "gripper",                 {"type": "box", "size": [0.2, 0.2, 0.05]},                      "a gripper that opens 12.4 cm takes at most 11.6 cm", '"head": "suction"'),
    ("a gripper to lift something too heavy", "gripper",                {"type": "box", "size": 0.08, "mass": 4.0},                     "the pads can hold about 2.41 kg of plastic", "A stronger"),
    ("a welding torch to carry",            "welder",                   {"type": "box"},                                                "a welding torch cannot carry things", '"head": "gripper"'),
    ("a magnet to carry a hammer far from its balance point", "magnet", {"type": "hammer", "mass": 3.0},                                "from its balance point",           '"force": 140'),
    ("a magnet to carry a bottle by its cap", "magnet",                 {"type": "bottle", "material": "steel", "mass": 0.9},           "hangs from a small patch",         "lay it so that its steel lies flat"),
    ("a magnet to lift a wedge by its slope", "magnet",                 {"type": "wedge", "material": "steel"},                         "meets only part of the magnet's face", '"head": "gripper"'),
    ("a load at the very limit of the gripper", "gripper",              {"type": "box", "size": 0.08, "mass": 2.2},                     "likely to be dropped on the way",  "Keep loads under 85%"),
]


@pytest.mark.parametrize("what,head,thing,says,instead", WARNINGS, ids=[w[0] for w in WARNINGS])
def test_a_task_the_head_cannot_do_loads_with_a_warning(what, head, thing, says, instead):
    report = sdk.validate(scene({"name": "load", "at": [0.5, 0.1], **thing},
                                goals=[{"type": "lifted", "object": "load"}], robot={"head": head}))
    assert report["ok"] and not report["errors"]
    found = problem(report, "goals[0]", "warnings")
    assert says in found["message"], found
    assert instead in found["hint"], found


def test_a_stronger_head_suggested_by_a_warning_takes_the_warning_away():
    heavy = {"type": "box", "name": "load", "size": 0.1, "material": "lead", "at": [0.5, 0.1]}
    lift = [{"type": "lifted", "object": "load"}]
    assert sdk.validate(scene(heavy, goals=lift, robot={"head": "magnet"}))["warnings"]
    assert not sdk.validate(scene(heavy, goals=lift, robot={"head": {"type": "gripper", "force": 80}}))["warnings"]


def test_things_out_of_reach_and_other_doubts_are_warnings_too():
    far = sdk.validate(scene({"type": "box", "name": "b", "at": [0.9, 0.5]}, goals=[{"type": "lifted", "object": "b"}]))
    assert "probably cannot reach" in problem(far, "objects[0].at", "warnings")["message"]
    assert "x 0.25 to 0.75" in problem(far, "objects[0].at", "warnings")["hint"]
    newer = sdk.validate({"robotsim": "9.9", "name": "from the future"})
    assert newer["ok"] and "written for RobotSim 9.9" in problem(newer, "robotsim", "warnings")["message"]
    fixed = sdk.validate(scene({"type": "bin", "name": "tub"}, {"type": "shelf"},
                               goals=[{"type": "on", "object": "tub", "support": "shelf"}]))
    assert "fixed in place" in problem(fixed, "goals[0]", "warnings")["message"]


def test_objects_are_named_after_their_type_unless_told_otherwise():
    report = sdk.validate(scene({"type": "bin"}, {"type": "bolt", "count": 3}, {"type": "nut", "name": "m6", "count": 2},
                                {"type": "ball", "name": "marble"}))
    assert report["objects"] == ["bin", "bolt1", "bolt2", "bolt3", "m61", "m62", "marble"]


def test_a_star_in_a_goal_means_every_object_whose_name_starts_that_way():
    parsed, _problems = spec_lib.validate(scene({"type": "bin"}, {"type": "bolt", "count": 3},
                                                goals=[{"type": "inside", "object": "bolt*", "container": "bin"}]))
    assert [g["object"] for g in parsed.goals] == ["bolt1", "bolt2", "bolt3"]


def test_the_json_schema_describes_the_format():
    schema = sdk.schema()
    assert schema["type"] == "object" and schema["additionalProperties"] is False
    assert set(schema["properties"]) >= {"name", "robot", "world", "materials", "objects", "goals", "keep", "time_limit"}
    assert set(sdk.example()) <= set(schema["properties"])
    assert schema["properties"]["robot"]["properties"]["arm"]["enum"] == ARMS
    json.dumps(schema)


# ------------------------------------------------------------------ the guide --
def _guide_examples():
    return [json.loads(block) for block in re.findall(r"```json\n(.*?)```", GUIDE, flags=re.S)]


def test_every_example_in_the_guide_loads():
    blocks = _guide_examples()
    assert len(blocks) >= 7
    top_keys = set(sdk.schema()["properties"])
    for block in blocks:
        if "type" in block:                                     # one object
            scenario = scene(block)
        elif set(block) <= top_keys and "objects" not in block:   # a part of a scenario
            scenario = scene({"type": "bottle"}, {"type": "box", "name": "alu", "material": "aluminium"},
                             {"type": "bin", "name": "steel_bin"}, **block)
        else:
            scenario = block
        report = sdk.validate(scenario)
        assert report["ok"], (block, report["errors"])


def test_every_goal_in_the_guides_table_is_a_real_goal_with_real_fields():
    rows = re.findall(r"^\| `(\w+)` \|.*\| `(\{.*\})` \|$", GUIDE, flags=re.M)
    assert [name for name, _example in rows] == [g["type"] for g in sdk.catalog()["goals"]] or \
        {name for name, _example in rows} == {g["type"] for g in sdk.catalog()["goals"]}
    for name, example in rows:
        if "..." in example:
            continue
        goal = json.loads(example)
        fields = {f["name"] for f in sdk.describe(name)["fields"]}
        assert goal["type"] == name and set(goal) - {"type"} <= fields, example


def test_the_guide_names_every_type_material_and_head_there_is():
    for name in TYPES + HEADS + [m["key"] for m in sdk.catalog()["materials"]] + sdk.catalog()["gravity"]:
        if name == "none":                                      # the same as "zero"
            continue
        assert f"`{name}`" in GUIDE, name


def test_the_docs_copy_of_the_guide_is_the_guide():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "SCENARIOS.md")
    with open(path, "r", encoding="utf-8") as fh:
        assert fh.read().strip() == GUIDE.strip(), "docs/SCENARIOS.md is out of date: python scripts/build_docs.py"


def test_the_docs_copy_of_the_catalog_is_the_catalog():
    from robotsim.guide import catalog_page
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "CATALOG.md")
    with open(path, "r", encoding="utf-8") as fh:
        assert fh.read().strip() == catalog_page().strip(), "docs/CATALOG.md is out of date: python scripts/build_docs.py"


@pytest.mark.parametrize("arm", ARMS)
def test_the_arm_reaches_where_the_guide_says_it_does(arm):
    """`REACH_NOTE`, the guide and the catalog all give this area. Measured here, tool pointing down."""
    assert "x 0.25 to 0.75 for |y| up to 0.25" in " ".join(GUIDE.split())
    assert "x 0.25 to 0.75 for |y| up to 0.25" in spec_lib.REACH_NOTE
    assert sdk.REACH["x"] == (0.25, 0.75)
    env, _obs = sdk.open_env(scene(), arm=arm)
    try:
        def reaches(x, y, z):
            return any(env.solve_ik([x, y, z], top_down_quat(yaw).astype(np.float64), start=env.home_joints).reachable
                       for yaw in (0.0, math.pi / 2))
        corners = [(0.25, 0.0), (0.75, 0.0), (0.25, 0.25), (0.75, 0.25), (0.20, 0.35), (0.70, 0.35),
                   (0.20, 0.45), (0.65, 0.45)]
        for x, y in corners:
            for side in (1, -1):
                for lift in (0.03, 0.10):                       # at the table, and a hand's width above it
                    assert reaches(x, side * y, spec_lib.TABLE_TOP + lift), (x, side * y, lift)
        assert not reaches(1.0, 0.0, spec_lib.TABLE_TOP + 0.05)
    finally:
        env.close()


# ------------------------------------------------------- written in Python --
def test_a_scenario_built_in_python_is_the_same_as_the_file():
    s = sdk.Scenario("Bolts into the bin", "Three steel bolts stand on the table. The magnet picks each one up and "
                                          "drops it in the bin.")
    s.robot(head="magnet").world(table="wood")
    s.add("bin", name="bin", at=(0.50, -0.22))
    s.add("bolt", count=3, at={"x": (0.40, 0.62), "y": (0.0, 0.22)}, yaw="random")
    s.goal("inside", object="bolt*", container="bin")
    s.set(time_limit=60)
    assert s.to_dict() == sdk.example()
    assert json.loads(s.to_json()) == sdk.example()
    assert s.validate()["ok"]
    assert repr(s) == "Scenario('Bolts into the bin', 2 objects, 1 goal)"


def test_the_builder_covers_the_robot_materials_contents_and_rules():
    s = sdk.Scenario("Careful")
    s.robot(arm="ur5_like", head="gripper", opening=0.2, force=60, strength=1.5, speed=0.5,
            joints={"2": {"range": [-90, 10], "max_torque": 60}})
    s.world(gravity="moon", table="steel").material("teflon", like="plastic", friction=0.08)
    s.add("crate", name="crate", at=np.array([0.5, 0.2]))
    s.add("box", name="slab", inside="crate", size=np.float64(0.03), material="teflon")
    s.add("bottle", name="bottle", at=(0.45, -0.2))
    s.goal("lifted", object="slab", height=0.2).keep("upright", object="bottle")
    data = s.to_dict()
    assert data["robot"] == {"arm": "ur5_like", "head": {"type": "gripper", "opening": 0.2, "force": 60},
                             "strength": 1.5, "speed": 0.5, "joints": {"2": {"range": [-90, 10], "max_torque": 60}}}
    assert data["world"] == {"gravity": "moon", "table": "steel"}
    assert data["objects"][0]["at"] == [0.5, 0.2] and data["objects"][1] == {
        "type": "box", "name": "slab", "in": "crate", "size": 0.03, "material": "teflon"}
    assert data["keep"] == [{"type": "upright", "object": "bottle"}]
    report = s.validate()
    assert report["ok"] and not report["warnings"], report


def test_scenario_json_is_written_one_object_to_a_line():
    text = sdk.to_json(sdk.example())
    assert json.loads(text) == sdk.example()
    lines = text.splitlines()
    assert lines[0] == "{" and lines[-1] == "}"
    assert '    {"type": "bin", "name": "bin", "at": [0.5, -0.22]},' in lines
    assert text.index('"name"') < text.index('"robot"') < text.index('"objects"') < text.index('"goals"')


# ---------------------------------------------------------- scenario files --
@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An empty scenarios folder of our own."""
    monkeypatch.setenv("ROBOTSIM_SCENARIOS", str(tmp_path))
    return tmp_path


def test_a_saved_scenario_is_found_listed_and_loaded_again(folder):
    saved = sdk.save(sdk.example(), "sort_bolts")
    assert saved["key"] == "my/sort_bolts" and saved["warnings"] == []
    assert saved["file"] == str(folder / "sort_bolts.json") and os.path.isfile(saved["file"])
    assert sdk.find("my/sort_bolts") == saved["file"]
    assert sdk.load("my/sort_bolts") == sdk.example()
    assert sdk.load(saved["file"]) == sdk.example()                 # by path as well
    assert sdk.validate("my/sort_bolts")["ok"]
    mine = [row for row in sdk.scenarios() if row["key"] == "my/sort_bolts"]
    assert len(mine) == 1 and mine[0]["group"] == "Your scenarios" and mine[0]["ok"]
    assert mine[0]["display_name"] == "Bolts into the bin"
    assert build.resolve("my/sort_bolts").spec.name == "Bolts into the bin"


def test_saving_refuses_bad_names_bad_scenarios_and_silent_overwrites(folder):
    with pytest.raises(ValueError, match="cannot be a scenario name"):
        sdk.save(sdk.example(), "../escape")
    with pytest.raises(ValueError, match="cannot be a scenario name"):
        sdk.save(sdk.example(), "Has Spaces")
    with pytest.raises(SpecError) as failure:
        sdk.save(scene({"type": "boks"}), "broken")
    assert "no object type called" in str(failure.value)
    assert not os.listdir(folder)                                   # nothing was written
    sdk.save(sdk.example(), "kept.json")                            # the ending is optional
    assert os.listdir(folder) == ["kept.json"]
    with pytest.raises(FileExistsError):
        sdk.save(sdk.example(), "kept", overwrite=False)
    changed = dict(sdk.example(), name="Changed")
    sdk.save(changed, "kept")
    assert sdk.load("my/kept")["name"] == "Changed"


def test_a_name_cannot_lead_out_of_the_scenarios_folder(folder, tmp_path_factory):
    outside = tmp_path_factory.mktemp("elsewhere") / "secret.json"
    outside.write_text(json.dumps(sdk.example()), encoding="utf-8")
    sneaky = "my/" + os.path.relpath(str(outside)[:-5], str(folder))
    assert ".." in sneaky
    assert sdk.find(sneaky) is None and build.resolve(sneaky) is None


def test_a_broken_file_in_the_folder_is_listed_with_what_is_wrong(folder):
    (folder / "good.json").write_text(sdk.to_json(sdk.example()), encoding="utf-8")
    (folder / "bad.json").write_text('{"name": "Bad", "objects": [{"type": "boks"}]}', encoding="utf-8")
    (folder / "notes.txt").write_text("not a scenario", encoding="utf-8")
    rows = {row["key"]: row for row in sdk.scenarios() if row["key"].startswith("my/")}
    assert set(rows) == {"my/bad", "my/good"}
    assert rows["my/good"]["ok"] and rows["my/good"]["autopilot"] is True and rows["my/good"]["head"] == "magnet"
    assert not rows["my/bad"]["ok"] and rows["my/bad"]["display_name"] == "bad"
    assert rows["my/bad"]["problems"][0]["path"] == "objects[0].type"


def test_the_folder_stamp_changes_when_a_file_does(folder):
    before = build.user_scenarios_stamp(max_age=0.0)
    (folder / "one.json").write_text(sdk.to_json(sdk.example()), encoding="utf-8")
    added = build.user_scenarios_stamp(max_age=0.0)
    assert added != before
    os.utime(folder / "one.json", ns=(1, 1))
    assert build.user_scenarios_stamp(max_age=0.0) != added
    (folder / "one.json").unlink()
    assert build.user_scenarios_stamp(max_age=0.0) == before


def test_the_bundled_library_is_listed_before_your_own(folder):
    sdk.save(sdk.example(), "mine")
    keys = [row["key"] for row in sdk.scenarios()]
    assert keys[-1] == "my/mine"
    assert set(build.library_keys()) <= set(keys)
    assert sdk.find("sort_bolts") == os.path.join(build.LIBRARY_DIR, "sort_bolts.json")
    assert sdk.find("nothing_like_this") is None


# ------------------------------------------------------- for a parts panel --
def test_every_part_comes_with_its_settings_for_a_parts_panel():
    parts = sdk.parts()
    assert len(parts) == len({p["type"] for p in parts}) >= 96
    for part in parts:
        assert part["title"] and part["summary"] and part["group"], part["type"]
        for param in part["params"]:
            assert param["name"] and param["kind"], (part["type"], param)
    # Changing what a caller got does not change the catalog.
    parts[0]["title"] = "Something else"
    assert sdk.parts()[0]["title"] != "Something else"


def test_the_sizes_a_part_comes_in_are_the_sizes_that_build():
    bolt = sdk.sizes_of("hex_bolt")["size"]
    assert {"M1.6", "M8", "#10", "1/4", "1-1/2"} <= set(bolt)
    assert not [s for s in bolt if s.endswith("mm")], "a bolt is not offered a shoulder or wrench size"
    assert bolt.index("M3") < bolt.index("M8") < bolt.index("M24"), "smallest first"
    assert bolt.index("#4") < bolt.index("#10") < bolt.index("1/4") < bolt.index("1/2") < bolt.index("1-1/2")
    assert set(sdk.sizes_of("wood_screw")["size"]) == {"#2", "#4", "#6", "#8", "#10", "#12", "#14"}
    assert sdk.sizes_of("box") == {} and sdk.sizes_of("hammer") == {}
    with pytest.raises(KeyError):
        sdk.sizes_of("boxx")
    # Whatever is offered builds, for every sized part.
    sized = [p for p in sdk.parts() if any(q["kind"] == "size" for q in p["params"])]
    assert len(sized) >= 40
    for part in sized:
        for name, sizes in sdk.sizes_of(part["type"]).items():
            assert sizes, f"{part['type']}.{name} is a size with nothing to choose from"
            for size in (sizes[0], sizes[len(sizes) // 2], sizes[-1]):
                found = sdk.validate({"robotsim": sdk.FORMAT, "name": "One", "objects": [
                    {"type": part["type"], "name": "it", name: size}]})
                assert found["ok"], (part["type"], name, size, found["errors"])
