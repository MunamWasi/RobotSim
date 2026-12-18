"""Fasteners and hand tools in real sizes (`robotsim/fasteners.py`, `robotsim/hardware.py`).

A bolt, a nut or a washer takes its size as text, the way it is sold, and
works its shape and weight out of the tables of the standards. These tests
hold the tables against dimensions anyone can look up, build every part in
every size it comes in, and hold what the catalog says the heads can do with
small hardware against the simulator: a gripper's fingertips stop 3 mm above
the table, a magnet takes steel down to an M1.6 nut, and a nut let go over
its bolt slides down to the head.
"""
import math

import numpy as np
import pybullet as p
import pytest

from robotsim import cli, fasteners as F, hardware, sdk
from robotsim import spec as spec_lib
from robotsim.catalog import BuildError, list_types, make_plan
from robotsim.geometry import quat_rotate
from robotsim.heads import finger_bite

TOP = spec_lib.TABLE_TOP
MM = 0.001
FASTENERS = [t.key for t in list_types() if t.group == "fastener"]
TOOLS = ["combination_wrench", "adjustable_wrench", "ratchet", "drive_socket", "nut_driver", "pliers", "ruler",
         "thread_gauge", "driver_bit", "drill_bit"]


def scene(*objects, head="gripper", goals=(), **top):
    return {"robotsim": "0.4", "name": "Hardware", "robot": {"head": head}, "objects": [dict(o) for o in objects],
            "goals": [dict(g) for g in goals], **top}


def warnings_for(head, kind, **settings):
    """What the check says about picking one part up with a head."""
    report = sdk.check(scene(dict(type=kind, name="part", at=[0.5, 0.0], **settings), head=head,
                             goals=[{"type": "lifted", "object": "part"}]))
    assert not report["errors"], report["errors"]
    return [w["message"] for w in report["warnings"]]


def lifted(head, kind, arm=None, **settings):
    report = sdk.check(scene(dict(type=kind, name="part", at=[0.5, 0.0], **settings), head=head,
                             goals=[{"type": "lifted", "object": "part"}]), arm=arm, solve=True)
    return bool(report["solve"]["success"]), [w["message"] for w in report["warnings"]]


# ------------------------------------------------------------------- sizes --
@pytest.mark.parametrize("text, name", [
    ("M8", "M8x1.25"), ("m8", "M8x1.25"), ("M8x1.25", "M8x1.25"), ("M8-1.25", "M8x1.25"), ("M8 x 1.25", "M8x1.25"),
    ("M8x1.0", "M8x1"), ("1/4-20", "1/4-20"), ('1/4"-20', "1/4-20"), ("1/4 in", "1/4-20"), ("¼-20", "1/4-20"),
    ("1/2", "1/2-13"), ("#10-32", "#10-32"), ("10-32", "#10-32"),
])
def test_a_thread_size_is_read_however_it_is_written(text, name):
    assert F.thread(text).name == name


@pytest.mark.parametrize("text, message, hint", [
    ("M9", "no metric thread size M9", "nearest are M8 and M10"),
    ("M8x3", "M8 is not made with a 3 mm pitch", "M8x1.25"),
    ("3/7", "is not a thread size", "3/8 and 7/16"),
    ("12", "could be millimetres or a number size", '"M12" or "#12"'),
    ("banana", "is not a thread size", '"M8"'),
])
def test_a_size_there_is_not_says_what_to_write_instead(text, message, hint):
    with pytest.raises(F.SizeError) as caught:
        F.thread(text)
    assert message in str(caught.value) and hint in caught.value.hint


def test_a_length_is_read_with_its_unit():
    assert F.length("40 mm") == pytest.approx(0.040)
    assert F.length("1-1/2 in") == pytest.approx(0.0381)
    assert F.length('2"') == pytest.approx(0.0508)
    assert F.length(0.04) == pytest.approx(0.040)
    with pytest.raises(F.SizeError, match="no unit"):
        F.length("4 furlongs")
    assert F.opening("13 mm") == (pytest.approx(0.013), "13 mm")


@pytest.mark.parametrize("size, wrench", [
    ("M3", "5.5 mm"), ("M5", "8 mm"), ("M6", "10 mm"), ("M8", "13 mm"), ("M10", "17 mm"), ("M12", "19 mm"),
    ("M16", "24 mm"), ("M20", "30 mm"), ("1/4-20", '7/16"'), ("5/16-18", '1/2"'), ("3/8-16", '9/16"'),
    ("1/2-13", '3/4"'), ("5/8-11", '15/16"'), ("3/4-10", '1-1/8"'),
])
def test_a_hex_head_takes_the_wrench_everyone_knows_it_takes(size, wrench):
    assert F.hex_head(F.thread(size)).wrench == wrench


@pytest.mark.parametrize("size, key", [
    ("M3", "2.5 mm"), ("M4", "3 mm"), ("M5", "4 mm"), ("M6", "5 mm"), ("M8", "6 mm"), ("M10", "8 mm"),
    ("M12", "10 mm"), ("#10-24", '5/32"'), ("1/4-20", '3/16"'), ("3/8-16", '5/16"'), ("1/2-13", '3/8"'),
])
def test_a_socket_head_cap_screw_takes_the_hex_key_everyone_knows_it_takes(size, key):
    assert F.socket_head(F.thread(size)).key_label == key


def test_other_dimensions_people_know_by_heart():
    m8 = F.thread("M8")
    assert (m8.diameter, m8.pitch) == (pytest.approx(0.008), pytest.approx(0.00125))
    quarter = F.thread("1/4-20")
    assert quarter.diameter == pytest.approx(0.00635) and quarter.tpi == 20
    washer = F.flat_washer(m8)
    assert (washer.inner, washer.outer, washer.thickness) == (pytest.approx(0.0084), pytest.approx(0.016),
                                                              pytest.approx(0.0016))
    assert F.hex_nut(m8).height == pytest.approx(0.0065)
    assert F.hex_nut(quarter).wrench == '7/16"'
    assert F.hex_nut(F.thread("#8-32")).wrench == '11/32"'
    assert F.bit(F.gauge("#8"), "phillips")[0] == "#2"
    assert F.bit(F.thread("M3"), "phillips")[0] == "#1"
    assert F.bit(F.thread("1/4-20"), "phillips")[0] == "#3"
    assert F.bit(F.thread("M6"), "star")[0] == "T30"


def test_every_size_in_the_tables_makes_sense_beside_its_neighbours():
    for system in ("metric", "us"):
        flats = 0.0
        for t in F.threads(system):
            if t.series != "coarse":
                continue
            try:
                head, nut = F.hex_head(t), F.hex_nut(t)
            except F.SizeError:
                continue
            assert head.flats > t.diameter and nut.flats >= head.flats * 0.99, t.name
            assert 0.4 * t.diameter < head.height < t.diameter and 0.5 * t.diameter < nut.height < 1.1 * t.diameter
            assert head.flats >= flats, t.name                   # a bigger thread never has a smaller head
            flats = head.flats
            washer = F.flat_washer(t)
            assert t.diameter < washer.inner < 1.35 * t.diameter + 0.0005 and washer.outer > 1.5 * washer.inner
            try:
                socket = F.socket_head(t)
            except F.SizeError:
                continue
            assert t.diameter < socket.diameter <= 1.9 * t.diameter and socket.key < t.diameter, t.name


def test_the_catalog_answers_a_size_as_well_as_a_type(capsys):
    card = sdk.describe("M8")
    assert card["kind"] == "size" and "nominal" in card["note"]
    assert sdk.describe("sizes")["kind"] == "sizes"
    with pytest.raises(KeyError) as caught:
        sdk.describe("M9")
    assert "M9" in caught.value.args[0] and "M8 and M10" in caught.value.args[0]
    assert cli.main(["catalog", "M8"]) == 0
    out = capsys.readouterr().out
    assert "wrench 13 mm" in out and "hex key 6 mm" in out and "inside 8.4, outside 16.0" in out
    assert cli.main(["catalog", "sizes"]) == 0
    assert "1/4-20" in capsys.readouterr().out
    assert cli.main(["catalog", "12"]) != 0
    assert '"12" could be millimetres' in capsys.readouterr().err        # the quote it begins with is kept


# ------------------------------------------------------------------ builds --
def _every_size():
    """Every part in every size its table has, and every style at the usual size."""
    S, threads = F.sizes_for, F.sizes_for("thread")
    return {
        "hex_bolt": [dict(size=s) for s in S("hex_bolt")] + [dict(size="M8", length=l) for l in ("10 mm", "300 mm")]
        + [dict(size="M8", pose=q) for q in ("standing", "lying")] + [dict(size="M10x1.25", full_thread=True)],
        "carriage_bolt": [dict(size=s) for s in S("carriage")],
        "lag_bolt": [dict(size=s) for s in S("lag")],
        "flange_bolt": [dict(size=s) for s in S("hex_bolt")],
        "socket_screw": [dict(size=s, head=h) for h in ("cap", "button", "flat") for s in S("socket_" + h)],
        "shoulder_bolt": [dict(size=s) for s in S("shoulder")],
        "eye_bolt": [dict(size=s) for s in threads[4:30]],
        "eye_lag": [dict(size=s) for s in S("lag")],
        "screw_eye": [dict(size=s) for s in S("screw_eye")],
        "u_bolt": [dict(size=s) for s in ("M6", "M8", "M12", "1/4", "3/8", "1/2", "3/4")],
        "j_bolt": [dict(size=s) for s in ("M6", "M8", "M12", "1/4", "3/8", "1/2")],
        "elevator_bolt": [dict(size=s) for s in ("1/4", "5/16", "3/8", "1/2", "M6", "M8", "M10", "M12")],
        "sex_bolt": [dict(size=s) for s in ("#6", "#8", "#10", "1/4", "M4", "M5", "M6", "3/8")],
        "mating_screw": [dict(size=s) for s in ("#6", "#8", "#10", "1/4", "M4", "M5", "M6")],
        "hanger_bolt": [dict(size=s) for s in ("#10", "1/4", "5/16", "3/8", "M6", "M8")],
        "threaded_rod": [dict(size=s) for s in threads],
        "machine_screw": [dict(size=s, head=h) for h in F.SCREW_HEADS for s in S("machine_screw")]
        + [dict(size="#8", drive=d) for d in F.DRIVES],
        "thread_cutting_screw": [dict(size=s) for s in S("machine_screw")],
        "sheet_metal_screw": [dict(size=s, head=h) for h in F.SCREW_HEADS for s in S("gauge")],
        "self_drilling_screw": [dict(size=s, head=h) for h in F.SCREW_HEADS for s in S("gauge")],
        "wood_screw": [dict(size=s, head=h, drive=d) for h in F.SCREW_HEADS for s in S("gauge")
                       for d in ("square", "star")],
        "set_screw": [dict(size=s, point=q) for s in S("set_screw") for q in ("cup", "flat", "cone", "dog")],
        "hex_nut": [dict(size=s, style=st) for s in S("hex_nut") for st in F.NUT_STYLES],
        "square_nut": [dict(size=s) for s in S("square_nut")],
        "wing_nut": [dict(size=s) for s in threads if F.thread(s).diameter <= 0.0195],
        "cap_nut": [dict(size=s, style=st) for s in S("hex_nut") for st in ("acorn", "cap")],
        "tee_nut": [dict(size=s) for s in threads if F.thread(s).diameter <= 0.0135],
        "coupling_nut": [dict(size=s) for s in S("hex_nut")],
        "flat_washer": [dict(size=s, standard=st) for s in S("washer") for st in F.WASHER_STANDARDS],
        "lock_washer": [dict(size=s, style=st) for s in threads
                        for st in ("split", "external_tooth", "internal_tooth")],
        "square_washer": [dict(size=s) for s in threads],
        "finishing_washer": [dict(size=s) for s in ("#4", "#6", "#8", "#10", "#12", "#14", "1/4", "5/16", "3/8")],
        "dock_washer": [dict(size=s) for s in ("3/8", "1/2", "5/8", "3/4", "1")],
        "ogee_washer": [dict(size=s) for s in ("3/8", "1/2", "5/8", "3/4", "1")],
        "sealing_washer": [dict(size=s) for s in ("#6", "#8", "#10", "#12", "#14", "1/4", "5/16", "3/8")],
        "spacer": [dict(size=s) for s in threads],
        "dowel_pin": [dict(diameter=d) for d in ("2 mm", "6 mm", "1/4 in", "20 mm")],
        "s_hook": [dict(style=st, length=F.length_text(l, False).replace('"', " in"))
                   for st in F.S_HOOK_STYLES for _w, l in F.s_hooks(st)],
        "hitch_pin_clip": [dict(wire=f"{w / F.INCH:.3f} in", shaft=f"{lo / F.INCH:.3f} in")
                           for w, lo, _hi, _l in F.hitch_pins()],
        "combination_wrench": [dict(size=f"{s} mm", style=st) for s in F.WRENCH_MM
                               for st in ("combination", "open_end", "box_end")]
        + [dict(size=f"{s} in") for s in F.WRENCH_INCH],
        "adjustable_wrench": [dict(length=l) for l in ("4 in", "6 in", "8 in", "10 in", "12 in", "15 in", "24 in")],
        "ratchet": [dict(drive=d) for d in ("1/4", "3/8", "1/2", "3/4")],
        "drive_socket": [dict(size=f"{s} mm", deep=deep) for s in F.WRENCH_MM for deep in (False, True)]
        + [dict(size=f"{s} in") for s in F.WRENCH_INCH],
        "nut_driver": [dict(size=f"{s} mm") for s in (4, 5, 5.5, 6, 7, 8, 10, 11, 13, 19)],
        "pliers": [dict(style=s) for s in ("slip_joint", "needle_nose", "linesman")],
        "ruler": [dict(length=l) for l in ("6 in", "12 in", "150 mm", "300 mm", "1 m")],
        "thread_gauge": [dict(system=s) for s in ("metric", "inch")],
        "driver_bit": [dict(drive=d) for d in ("phillips", "slotted", "square", "star", "hex")],
        "drill_bit": [dict(diameter=d) for d in ("1 mm", "3 mm", "6 mm", "1/4 in", "1/2 in", "25 mm")],
    }


def test_every_part_builds_in_every_size_it_comes_in():
    cases = _every_size()
    assert set(FASTENERS) | set(TOOLS) == set(cases)
    built = 0
    for kind, settings in cases.items():
        made = 0
        for args in settings:
            try:
                plan = make_plan(kind, dict(args))
            except BuildError as exc:           # a combination that is not made (a 2 inch nylon lock nut) says so
                assert exc.message and exc.hint, (kind, args)
                continue
            made += 1
            mass, size = plan.total_mass(), plan.size()
            assert 5e-6 < mass < 8.0, (kind, args, mass)
            assert all(0.0 < v < 2.1 for v in size), (kind, args, size)
            assert plan.lowest() <= 1e-9 and plan.title, (kind, args)
            assert any(e.collide for e in plan.elements) and len(plan.elements) <= 24, (kind, args)
        assert made >= max(1, len(settings) // 2), kind
        built += made
    assert built > 1900


@pytest.mark.parametrize("kind, settings, grams", [
    ("hex_bolt", {"size": "M8", "length": "40 mm"}, (17, 22)),            # about 19 g
    ("hex_bolt", {"size": "1/2-13", "length": "2 in"}, (58, 75)),         # about 66 g
    ("hex_nut", {"size": "M8"}, (4.3, 6.0)),                              # about 5 g
    ("hex_nut", {"size": "M12"}, (14, 19)),                               # about 16 g
    ("hex_nut", {"size": "1/4-20"}, (2.8, 4.0)),                          # about 3.3 g
    ("flat_washer", {"size": "M8"}, (1.5, 2.2)),                          # about 1.8 g
    ("socket_screw", {"size": "M6", "length": "20 mm"}, (5.5, 8.0)),      # about 6.7 g
    ("threaded_rod", {"size": "M10", "length": "1 m"}, (440, 540)),       # about 0.49 kg a metre
    ("adjustable_wrench", {"length": "8 in"}, (240, 340)),
    ("combination_wrench", {"size": "13 mm"}, (80, 140)),
])
def test_a_part_weighs_about_what_the_real_one_does(kind, settings, grams):
    assert grams[0] <= make_plan(kind, dict(settings)).total_mass() * 1000 <= grams[1]


def test_a_check_says_what_each_part_came_out_as():
    report = sdk.check(scene({"type": "hex_bolt", "size": "M8", "length": "40 mm", "at": [0.5, 0.1]},
                             {"type": "wood_screw", "size": "#8", "length": "1-1/2 in", "head": "flat",
                              "drive": "phillips", "at": [0.4, -0.1]},
                             {"type": "hex_nut", "size": "1/4-20", "material": "stainless_steel",
                              "at": [0.6, -0.1]}))
    bolt, screw, nut = report["objects"]
    assert bolt["what"] == "M8 x 1.25 x 40 mm hex bolt"
    assert bolt["details"] == {"thread": "M8x1.25", "length": "40 mm", "thread_length": "22 mm", "wrench": "13 mm"}
    assert screw["what"] == '#8 x 1-1/2" flat head wood screw' and screw["details"]["driver"] == "phillips #2"
    assert nut["what"] == 'Stainless steel 1/4"-20 hex nut' and nut["details"]["wrench"] == '7/16"'
    assert nut["material"] == "stainless_steel" and nut["mass"] == pytest.approx(0.0035, abs=0.0005)


@pytest.mark.parametrize("thing, at, message, hint", [
    ({"type": "hex_bolt", "size": "M9"}, "size", "no metric thread size M9", "M8 and M10"),
    ({"type": "hex_bolt", "size": 8}, "size", "could be millimetres, inches or a number size", '"M8"'),
    ({"type": "hex_bolt", "length": "4 furlongs"}, "length", "no unit", '"40 mm"'),
    ({"type": "hex_bolt", "length": "2 m"}, "length", "between 1 mm and 60 cm", "Leave it out"),
    ({"type": "hex_bolt", "length": 2}, "length", "out of range", "Lengths are in metres"),
    ({"type": "wood_screw", "size": "M8"}, "size", "not a screw gauge", "#8"),
    ({"type": "machine_screw", "size": "#8", "drive": "torx"}, "drive", "not one of the choices", "star"),
    ({"type": "flat_washer", "size": "M8", "standard": "uss"}, "standard", "USS washers are made for US sizes",
     "metric"),
    ({"type": "hex_key", "size": "M5"}, "size", "not a size a wrench comes in", '"13 mm"'),
    ({"type": "screwdriver", "drive": "phillips", "tip": "#9"}, "tip", "no phillips screwdriver", "#2"),
    ({"type": "dowel_pin", "diameter": "6"}, "diameter", "no unit", '"40 mm"'),
])
def test_a_wrong_size_is_reported_at_the_setting_with_what_to_write(thing, at, message, hint):
    report = sdk.validate(scene(thing))
    found = [e for e in report["errors"] if e["path"] == f"objects[0].{at}"]
    assert len(report["errors"]) == 1 and found, report["errors"]
    assert message in found[0]["message"] and hint in found[0]["hint"], found[0]


def test_the_hand_tools_there_were_take_a_size_too():
    plain = make_plan("hex_key")
    assert plain.title == "Hex key" and plain.size() == pytest.approx((0.090, 0.034, 0.005))
    key = make_plan("hex_key", {"size": "5 mm"})
    assert key.title == "5 mm hex key" and key.size()[2] == pytest.approx(0.005)
    small = make_plan("hex_key", {"size": "2.5 mm"})
    assert small.size()[2] == pytest.approx(0.0025) and small.size()[0] < key.size()[0]
    assert make_plan("screwdriver").title == "Screwdriver"
    driver = make_plan("screwdriver", {"drive": "phillips", "tip": "#2"})
    assert driver.title == "phillips #2 screwdriver" and driver.features["drive"] == "phillips #2"


def test_a_bolt_collides_as_one_shank_and_is_drawn_as_shank_and_thread():
    """Two cylinders end to end have a seam, and an M8 washer sliding down caught in it at 15 degrees."""
    plan = make_plan("hex_bolt", {"size": "M8", "length": "60 mm", "pose": "standing"})
    shanks = [e for e in plan.elements if e.kind == "cylinder" and e.collide]
    assert len(shanks) == 1 and shanks[0].size == pytest.approx((0.004, 0.060))
    drawn = sorted(e.role for e in plan.elements if not e.collide)
    assert drawn == ["head", "shank", "thread"]


def test_only_small_hardware_is_marked_as_a_small_part():
    assert make_plan("flat_washer", {"size": "M8"}).fine == pytest.approx(0.0016)
    assert make_plan("hex_nut", {"size": "M5"}).fine > 0.0
    for kind in ("ratchet", "adjustable_wrench", "hammer", "box", "bolt", "washer"):
        assert make_plan(kind).fine == 0.0, kind
    assert make_plan("hex_bolt", {"size": "M20"}).fine == 0.0


# ------------------------------------------------------------- on the table --
def _rest(kind, steps=360):
    """How far a part moves and turns, and how deep it sinks, in a second and a half after it has settled."""
    env, _obs = sdk.open_env(scene({"type": kind, "name": "part", "at": [0.5, 0.0]}))
    try:
        body, cid = env.things["part"].body, env.cid
        p0, q0 = p.getBasePositionAndOrientation(body, physicsClientId=cid)
        for _ in range(steps):
            env._advance()
        p1, q1 = p.getBasePositionAndOrientation(body, physicsClientId=cid)
        moved = float(np.linalg.norm(np.array(p1) - p0))
        turned = 2 * math.degrees(math.acos(min(1.0, abs(float(np.dot(q0, q1))))))
        deepest = min([c[8] for c in p.getContactPoints(bodyA=body, physicsClientId=cid)] or [1.0])
        return moved, turned, deepest
    finally:
        env.close()


@pytest.mark.parametrize("kind", ["hex_bolt", "threaded_rod", "flat_washer", "set_screw", "ruler", "s_hook"])
def test_a_part_put_on_the_table_stays_where_it_is(kind):
    moved, turned, deepest = _rest(kind)
    assert moved < 0.001 and turned < 1.0 and -0.0006 < deepest < 0.5, (moved, turned, deepest)


@pytest.mark.slow
def test_every_new_part_stays_where_it_is_put():
    for kind in FASTENERS + TOOLS:
        moved, turned, deepest = _rest(kind)
        assert moved < 0.001 and turned < 1.0 and -0.0006 < deepest < 0.5, (kind, moved, turned, deepest)


# ------------------------------------------------------- a nut on its bolt --
def _let_go_over(bolt, part, height=0.003, off=(0.0, 0.0), fixed=False, steps=600):
    """Let a part go above the tip of a standing bolt: (height of its middle above the table in mm, its tilt in
    degrees, how far the bolt moved in mm, whether the `on` goal holds)."""
    from robotsim import goals
    env, _obs = sdk.open_env(scene(dict(bolt, name="bolt", pose="standing", at=[0.5, 0.0], fixed=fixed),
                                   dict(part, name="part", at=[0.5, 0.2])))
    try:
        cid, b, n = env.cid, env.things["bolt"].body, env.things["part"].body
        bp, _ = p.getBasePositionAndOrientation(b, physicsClientId=cid)
        _, nq = p.getBasePositionAndOrientation(n, physicsClientId=cid)
        on_before = goals.check_on(env, {"object": "part", "support": "bolt"}, {})[0]
        tip = TOP + env.things["bolt"].plan.size()[2]
        half = env.things["part"].plan.size()[2] / 2
        p.resetBasePositionAndOrientation(n, [bp[0] + off[0], bp[1] + off[1], tip + half + height], nq,
                                          physicsClientId=cid)
        p.resetBaseVelocity(n, [0, 0, 0], [0, 0, 0], physicsClientId=cid)
        moved = 0.0
        for _ in range(steps):
            env._advance()
            b2, _ = p.getBasePositionAndOrientation(b, physicsClientId=cid)
            moved = max(moved, float(np.linalg.norm(np.array(b2) - bp)))
        pos, q = p.getBasePositionAndOrientation(n, physicsClientId=cid)
        tilt = math.degrees(math.acos(min(1.0, abs(float(quat_rotate(q, [0, 0, 1])[2])))))
        on = goals.check_on(env, {"object": "part", "support": "bolt"}, {})[0]
        assert not on_before
        assert p.getPhysicsEngineParameters(physicsClientId=cid)["fixedTimeStep"] == pytest.approx(1 / 240)
        return (pos[2] - TOP) * 1000, tilt, moved * 1000, on
    finally:
        env.close()


def _resting_height(bolt, part):
    """Where the middle of a nut or washer is when it rests on the head of a bolt that stands on it (mm)."""
    length = F.length(bolt["length"])
    head = make_plan(bolt["type"], dict(bolt, pose="standing")).size()[2] - length
    return (head + make_plan(part["type"], dict(part)).size()[2] / 2) * 1000


@pytest.mark.parametrize("size, length", [("M5", "40 mm"), ("M8", "60 mm"), ("M12", "100 mm"), ("1/4-20", "3 in"),
                                          ("1/2-13", "3 in")])
def test_a_nut_and_a_washer_let_go_over_their_bolt_slide_down_to_its_head(size, length):
    """The bolt only stands on its head. Before the finer steps (`env._advance`) the M8 nut reached the head of a
    60 mm bolt at 1.1 m/s, 4.6 mm in one step, and came to rest inside it."""
    bolt = {"type": "hex_bolt", "size": size, "length": length}
    for part in ({"type": "hex_nut", "size": size}, {"type": "flat_washer", "size": size.split("-")[0]}):
        for height, off in ((0.001, (0.0, 0.0)), (0.01, (0.0001, 0.0))):
            z, tilt, moved, on = _let_go_over(bolt, part, height, off)
            assert z == pytest.approx(_resting_height(bolt, part), abs=0.45), (part, height, z)
            assert tilt < 3.0 and moved < 1.0 and on, (part, height, tilt, moved, on)


def test_a_nut_let_go_beside_the_axis_of_its_bolt_stays_on_the_tip():
    """A real nut needs the same aim: the hole is a sixth of a millimetre wider than the thread all round."""
    bolt, nut = {"type": "hex_bolt", "size": "M8", "length": "60 mm"}, {"type": "hex_nut", "size": "M8"}
    z, tilt, moved, on = _let_go_over(bolt, nut, 0.003, (0.002, 0.001), fixed=True)
    assert z > 55.0 and tilt > 10.0 and moved < 0.01 and not on       # on its end is not on the bolt


def test_a_nut_of_another_size_does_not_go_on():
    bolt = {"type": "hex_bolt", "size": "M12", "length": "60 mm"}
    z, _tilt, _moved, on = _let_go_over(bolt, {"type": "hex_nut", "size": "M10"}, fixed=True)
    assert z > 60.0 and not on


# -------------------------------------------------------------- the gripper --
def test_the_gripper_says_no_to_what_lies_lower_than_its_fingertips_reach():
    for kind, settings, high in (("flat_washer", {"size": "M8"}, "1.6 mm"), ("lock_washer", {"size": "M2"}, "0.5 mm"),
                                 ("hex_nut", {"size": "M2"}, "1.6 mm"), ("ruler", {}, "1.0 mm")):
        said = warnings_for("gripper", kind, **settings)
        assert len(said) == 1 and "The gripper cannot pick up part" in said[0], (kind, said)
        assert f"it lies {high} high, and the fingertips stop 3 mm above what it lies on" in said[0], said


def test_the_gripper_warns_about_what_its_fingers_sometimes_miss_and_is_quiet_about_what_it_holds():
    assert warnings_for("gripper", "machine_screw", size="M3", length="12 mm") == []        # it stands on its head
    said = warnings_for("gripper", "machine_screw", size="M3", length="12 mm", pose="lying")
    assert len(said) == 1 and "small for the gripper" in said[0] and "4.3 mm high" in said[0], said
    for kind, settings in (("hex_bolt", {"size": "M12", "length": "60 mm"}), ("hex_nut", {"size": "M10"}),
                           ("socket_screw", {"size": "M8", "length": "30 mm"}), ("combination_wrench", {}),
                           ("drive_socket", {})):
        assert warnings_for("gripper", kind, **settings) == [], kind


def test_a_short_screw_lying_down_is_taken_beside_its_head_not_across_it():
    """A finger pad is 26 mm wide: closed over the middle of a 12 mm screw it met the head, not the shank."""
    plan = make_plan("socket_screw", {"size": "M5", "length": "12 mm", "pose": "lying"})
    grasp = plan.grasps[0]
    low, high = plan.bounds()
    head_end = low[0] + 0.005                                   # the head is 5 mm long and lies at the low end
    assert grasp.label == "shank" and grasp.position[0] - hardware.PAD_WIDTH / 2 >= head_end
    assert finger_bite(plan)["width"] == pytest.approx(0.005) and finger_bite(plan)["shape"] == "lying"


@pytest.mark.slow
@pytest.mark.parametrize("kind, settings", [
    ("hex_bolt", {"size": "M12", "length": "60 mm"}), ("hex_nut", {"size": "M10"}),
    ("socket_screw", {"size": "M8", "length": "30 mm"}), ("drive_socket", {}), ("combination_wrench", {}),
    ("ratchet", {"drive": "3/4"}), ("eye_bolt", {"size": "1/2"}), ("coupling_nut", {"size": "M8"}),
])
def test_what_the_check_passes_for_the_gripper_the_gripper_lifts(kind, settings):
    done, said = lifted("gripper", kind, **settings)
    assert done and said == [], (kind, said)


# --------------------------------------------------------------- the magnet --
def test_the_magnet_says_no_to_what_is_not_steel_and_warns_about_what_hangs_off_balance():
    said = warnings_for("magnet", "hex_nut", size="M8", material="stainless_steel")
    assert len(said) == 1 and "stainless steel, which a magnet does not attract" in said[0]
    assert "does not attract" in warnings_for("magnet", "hex_nut", size="M8", material="brass")[0]
    said = warnings_for("magnet", "j_bolt", size="1/2")
    assert len(said) == 1 and "from its balance point" in said[0], said
    assert warnings_for("magnet", "j_bolt", size="M12") == []
    assert "no flat top" in warnings_for("suction", "hex_nut", size="M8")[0]


@pytest.mark.slow
@pytest.mark.parametrize("kind, settings", [
    ("hex_nut", {"size": "M1.6"}), ("flat_washer", {"size": "M1.6"}), ("lock_washer", {"size": "M2"}),
    ("square_nut", {"size": "M5"}), ("machine_screw", {"size": "M2", "length": "6 mm"}),
    ("threaded_rod", {"size": "M3"}), ("hex_bolt", {"size": "M12", "length": "60 mm"}), ("j_bolt", {"size": "M12"}),
])
def test_the_magnet_lifts_steel_hardware_down_to_the_smallest(kind, settings):
    """An M1.6 washer weighs 0.02 g: it once got no force at all, under a cut-off of 0.01 N."""
    done, said = lifted("magnet", kind, **settings)
    assert done and said == [], (kind, said)


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["six_axis_arm", "ur5_like"])
def test_the_arm_puts_a_washer_and_a_nut_on_a_bolt(arm):
    report = sdk.check(scene(
        {"type": "hex_bolt", "name": "stud", "size": "M12", "length": "50 mm", "pose": "standing", "fixed": True,
         "at": [0.5, 0.0]},
        {"type": "flat_washer", "name": "washer", "size": "M12", "at": [0.42, 0.15]},
        {"type": "hex_nut", "name": "nut", "size": "M12", "at": [0.55, 0.18]},
        head="magnet", goals=[{"type": "on", "object": "washer", "support": "stud"},
                              {"type": "on", "object": "nut", "support": "stud"}]), arm=arm, solve=True)
    assert report["warnings"] == [] and report["solve"]["success"], report["solve"]


@pytest.mark.slow
def test_the_magnet_does_not_press_a_standing_bolt_into_the_table_with_the_nut_it_brings():
    """In this layout the nut's place in the tray is where the bolt already stands. A nut has a hole, so the bolt
    passed through it and met the magnet's face, which pressed it 2 cm into the table before the lowering ended
    at a push on the face (`autopilot.FACE_PRESS`). Now the nut is let go there and slides down the bolt."""
    place = {"x": [0.36, 0.64], "y": [-0.22, 0.06]}
    report = sdk.check(scene(
        {"type": "tray", "name": "tray", "size": [0.2, 0.14, 0.03], "at": [0.5, 0.24]},
        {"type": "hex_bolt", "name": "zinc_bolt", "size": "M8", "length": "40 mm", "at": place},
        {"type": "hex_nut", "name": "zinc_nut", "size": "M8", "at": place},
        {"type": "flat_washer", "name": "zinc_washer", "size": "M8", "at": place},
        {"type": "hex_bolt", "name": "stainless_bolt", "size": "M8", "length": "40 mm", "material": "stainless_steel",
         "at": place},
        {"type": "hex_nut", "name": "stainless_nut", "size": "M8", "material": "stainless_steel", "at": place},
        {"type": "flat_washer", "name": "stainless_washer", "size": "M8", "material": "stainless_steel", "at": place},
        head="magnet", goals=[{"type": "inside", "object": "zinc*", "container": "tray"}], time_limit=90),
        arm="ur5_like", seed=1, solve=True)
    assert report["solve"]["success"], report["solve"]
    assert make_plan("hex_bolt", {"size": "M8", "length": "40 mm"}).size()[2] > 0.04        # it stands on its head
