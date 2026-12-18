"""The bundled scenarios: each one loads without a complaint and its autopilot completes it.

These are what a new user opens first and what an agent reads to learn the
format, so a scenario that warns, or that its own autopilot cannot finish,
teaches the wrong thing. The runs take about a minute; `./run test quick`
leaves them out.
"""
import pytest

from robotsim import build, sdk

KEYS = build.library_keys()
ARMS = ["six_axis_arm", "ur5_like"]


def test_the_library_is_all_there():
    assert len(KEYS) == 25 and len(set(KEYS)) == 25
    listed = {row["key"]: row for row in sdk.scenarios()}
    for key in KEYS:
        assert listed[key]["file"].endswith(f"{key}.json") and listed[key]["autopilot"] is True
        assert listed[key]["group"] and listed[key]["description"] and listed[key]["goals"]


@pytest.mark.parametrize("key", KEYS)
def test_a_bundled_scenario_has_no_errors_and_no_warnings(key):
    report = sdk.validate(key)
    assert report["ok"] and not report["errors"] and not report["warnings"], report


@pytest.mark.slow
@pytest.mark.parametrize("number, key", list(enumerate(KEYS)))
def test_the_autopilot_completes_a_bundled_scenario(number, key):
    """In the simulator nothing moves before the task begins, and the autopilot makes every goal true.

    The arms take turns, so that both are tried across the library.
    """
    arm = ARMS[number % 2]
    design = sdk.load(key).get("robot") or {}
    report = sdk.solve(key, arm=design.get("arm") or arm)
    assert not report["errors"] and not report["warnings"], report["errors"] + report["warnings"]
    done = report["solve"]
    assert done["success"], done.get("message")
    assert all(goal["met"] for goal in done["goals"]) and "broken_rule" not in done
