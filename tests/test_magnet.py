"""The magnet: what the checker says it carries is what it carries.

A magnet holds by how much steel its face meets and by whether the thing
hangs level under it, so the answer is worked out from the shape: a plate gets
the whole pull, a ball a fraction, a hammer only by the middle of its head.
These tests hold that sum against lifts in the simulator. The lifts take half
a minute together; `./run test quick` leaves them out.
"""
import math

import pytest

from robotsim import catalog, sdk
from robotsim.geometry import IDENTITY, quat_from_rpy
from robotsim.heads import CARRY_SHARE, MagnetHead, can_hold, hold_warning, magnet_landing, make_head

HEAD = make_head("magnet")
G = 9.81
# Things with steel in them as they are made, of every sort of shape a face can meet.
STEEL = ["plate", "bolt", "washer", "bar", "hammer", "wrench", "can", "nut", "weight"]
LIFTED = ["plate", "bolt", "bar", "hammer", "can", "ball"]


def steel(kind, **settings):
    """A catalog thing made of steel where it has none of its own."""
    plan = catalog.make_plan(kind)
    if magnet_landing(HEAD, plan) is None:
        plan = catalog.make_plan(kind, material="steel", **settings)
    return plan


def holds(plan, rotation=IDENTITY):
    """(kg it carries steadily, kg it holds at all) for a thing as it lies."""
    landing = magnet_landing(HEAD, plan, rotation)
    return landing["limit"] / MagnetHead.MARGIN / G, landing["pull"] / MagnetHead.MARGIN / G


# ------------------------------------------------------------------ the sum --
def test_a_thing_with_no_steel_in_it_is_not_held():
    for kind in ("box", "ball", "bottle", "mallet"):
        plan = catalog.make_plan(kind, material="wood") if kind != "mallet" else catalog.make_plan(kind)
        assert magnet_landing(HEAD, plan) is None, kind
        able, why = can_hold(HEAD, plan, G)
        assert not able and "does not attract" in why, why


@pytest.mark.parametrize("kind", STEEL + ["ball", "box", "cylinder"])
def test_the_pull_is_never_more_than_the_magnet_has_and_the_level_hold_never_more_than_the_pull(kind):
    for rotation in (IDENTITY, quat_from_rpy(math.pi / 2, 0.0, 0.0)):
        landing = magnet_landing(HEAD, steel(kind), rotation)
        assert landing is not None
        assert 0.0 < landing["pull"] <= float(HEAD.params["force"]) + 1e-9
        assert 0.0 <= landing["limit"] <= landing["pull"] + 1e-9
        assert landing["off"] >= 0.0 and landing["on"] == "steel"


def test_a_flat_plate_gets_the_whole_pull_and_a_ball_a_fraction_of_it():
    full = float(HEAD.params["force"])
    assert magnet_landing(HEAD, steel("plate"))["pull"] == pytest.approx(full, rel=0.02)
    assert magnet_landing(HEAD, steel("box"))["pull"] == pytest.approx(full, rel=0.02)
    ball = magnet_landing(HEAD, steel("ball"))["pull"]
    assert 0.05 * full < ball < 0.5 * full


def test_a_stronger_or_wider_magnet_holds_more():
    plan = steel("ball")
    usual = magnet_landing(HEAD, plan)["pull"]
    assert magnet_landing(make_head("magnet", force=120), plan)["pull"] == pytest.approx(2 * usual, rel=0.01)
    assert magnet_landing(make_head("magnet", radius=0.05), plan)["pull"] != pytest.approx(usual, rel=0.05)


def test_a_hammer_is_taken_by_its_head_and_hangs_level_only_if_light():
    plan = catalog.make_plan("hammer")
    landing = magnet_landing(HEAD, plan)
    head_at = next(e for e in plan.elements if e.role == "head").position
    assert abs(landing["point"][0] - head_at[0]) < 0.03, "it comes down on the steel head, not on the wooden handle"
    steady, at_all = holds(plan)
    assert steady < at_all, "what it holds level is less than what it could pull up"


def test_the_warning_begins_where_carrying_stops_being_sure():
    plan = catalog.make_plan("plate", material="steel")
    steady, _at_all = holds(plan)
    sure = catalog.make_plan("plate", material="steel", mass=0.8 * CARRY_SHARE * steady)
    close = catalog.make_plan("plate", material="steel", mass=0.95 * steady)
    over = catalog.make_plan("plate", material="steel", mass=1.3 * steady)
    assert hold_warning(HEAD, sure, G) is None and can_hold(HEAD, sure, G)[0]
    warned = hold_warning(HEAD, close, G)
    assert can_hold(HEAD, close, G)[0] and warned is not None and warned["why"] and warned["hint"]
    assert not can_hold(HEAD, over, G)[0]


def test_on_the_moon_the_same_magnet_carries_six_times_the_mass():
    plan = catalog.make_plan("plate", material="steel", mass=3.0 * holds(steel("plate"))[0])
    assert not can_hold(HEAD, plan, G)[0]
    assert can_hold(HEAD, plan, 1.62)[0] and hold_warning(HEAD, plan, 1.62) is None


# ------------------------------------------------------------- the real thing --
def lift(kind, mass, arm="six_axis_arm"):
    made = {"robotsim": "0.4", "name": "Lift", "robot": {"head": "magnet"},
            "objects": [{"type": kind, "name": "load", "mass": round(mass, 4), "at": [0.5, 0.0]}],
            "goals": [{"type": "lifted", "object": "load", "height": 0.08}], "time_limit": 30}
    if magnet_landing(HEAD, catalog.make_plan(kind)) is None:
        made["objects"][0]["material"] = "steel"
    return sdk.check(made, arm=arm, solve=True)


@pytest.mark.slow
@pytest.mark.parametrize("number, kind", list(enumerate(LIFTED)))
def test_what_the_checker_passes_is_lifted_and_what_is_far_too_heavy_is_not(number, kind):
    """Four fifths of what it is said to carry steadily: lifted, and no warning. A third over what
    it is said to hold at all: left lying, and the checker said so beforehand."""
    arm = ("six_axis_arm", "ur5_like")[number % 2]
    steady, at_all = holds(steel(kind))
    light = lift(kind, 0.8 * CARRY_SHARE * steady, arm)
    assert not light["warnings"], [q["message"] for q in light["warnings"]]
    assert light["solve"]["success"], light["solve"].get("message")
    heavy = lift(kind, 1.3 * at_all, arm)
    assert any("load" in q["message"] for q in heavy["warnings"]), "nothing was said about a load it cannot hold"
    assert not heavy["solve"]["success"]
