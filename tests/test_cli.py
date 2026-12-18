"""The command line: `python -m robotsim ...`, which `./run` passes its commands to.

An agent works through these commands, so what they print with ``--json`` has
to be nothing but JSON, and the exit code has to say whether it went well.
"""
import json
import os
import struct
import subprocess
import sys

import pytest

from robotsim import cli, sdk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BROKEN = {"robotsim": "0.4", "name": "Broken", "objects": [{"type": "boxx", "at": [0.5, 0.0]}], "goals": []}


def run(capsys, *argv):
    """Exit code, what was printed, and what went to the error stream."""
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture
def own(tmp_path, monkeypatch):
    """An empty folder for scenarios of one's own."""
    folder = tmp_path / "scenarios"
    monkeypatch.setenv("ROBOTSIM_SCENARIOS", str(folder))
    return folder


@pytest.fixture
def broken(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(BROKEN), encoding="utf-8")
    return str(path)


# ------------------------------------------------------------- the catalog --
def test_the_catalog_as_text_and_as_json(capsys):
    code, out, _err = run(capsys, "catalog")
    assert code == 0 and "Basic shapes" in out and "magnet" in out and "steel" in out
    code, out, _err = run(capsys, "catalog", "--json")
    assert code == 0 and json.loads(out) == json.loads(json.dumps(sdk.catalog()))


def test_one_thing_from_the_catalog(capsys):
    code, out, _err = run(capsys, "catalog", "drawer")
    assert code == 0 and "travel" in out and "Example" in out
    code, out, _err = run(capsys, "catalog", "magnet", "--json")
    assert code == 0 and json.loads(out)["type"] == "magnet"
    code, out, _err = run(capsys, "catalog", "tool", "--json")
    assert code == 0 and [g["group"] for g in json.loads(out)["objects"]] == ["tool"]


def test_a_name_the_catalog_does_not_have(capsys):
    code, out, err = run(capsys, "catalog", "hamer")
    assert code == 2 and out == "" and "Did you mean hammer" in err


def test_the_guide_and_the_schema(capsys):
    code, out, _err = run(capsys, "guide")
    assert code == 0 and out.startswith("# ") and '"robotsim": "0.4"' in out
    code, out, _err = run(capsys, "guide", "--json")
    assert code == 0 and json.loads(out)["guide"].strip().startswith("# ")
    code, out, _err = run(capsys, "schema")
    assert code == 0 and json.loads(out) == json.loads(json.dumps(sdk.schema()))


# -------------------------------------------------------- scenario files --
def test_the_example_is_a_scenario_that_checks_clean(capsys, tmp_path):
    code, out, _err = run(capsys, "example")
    assert code == 0 and json.loads(out) == sdk.example()
    path = tmp_path / "mine.json"
    code, out, _err = run(capsys, "example", "-o", str(path))
    assert code == 0 and out.strip() == str(path) and json.loads(path.read_text(encoding="utf-8")) == sdk.example()
    code, out, _err = run(capsys, "validate", str(path))
    assert code == 0 and out.startswith("ok") and "4 objects" in out
    one = tmp_path / "one.json"
    one.write_text(json.dumps({"robotsim": "0.4", "name": "One", "objects": [{"type": "box", "at": [0.5, 0.0]}],
                               "goals": [{"type": "lifted", "object": "box"}]}), encoding="utf-8")
    code, out, _err = run(capsys, "validate", str(one))
    assert code == 0 and "One: 1 object\n" in out


def test_new_starts_a_scenario_of_ones_own_and_does_not_write_over_one(capsys, own):
    code, out, _err = run(capsys, "new", "sort_bolts")
    assert code == 0 and (own / "sort_bolts.json").is_file()
    assert out.splitlines()[0] == str(own / "sort_bolts.json") and "robotsim check my/sort_bolts --solve" in out
    # The example with a name of its own, so the list does not show two "Bolts into the bin".
    written = json.loads((own / "sort_bolts.json").read_text(encoding="utf-8"))
    assert written["name"] == "Sort bolts" and {**written, "name": sdk.example()["name"]} == sdk.example()
    code, out, err = run(capsys, "new", "sort_bolts")
    assert code == 1 and "already" in err
    code, out, err = run(capsys, "new", "Sort Bolts!")
    assert code == 1 and "cannot be a scenario name" in err
    code, out, _err = run(capsys, "scenarios")
    assert code == 0 and "my/sort_bolts" in out and "cube_to_platform" in out
    code, out, _err = run(capsys, "scenarios", "--json")
    assert code == 0 and "my/sort_bolts" in [row["key"] for row in json.loads(out)]


def test_hints_name_the_command_the_way_it_was_started(capsys, own, broken, monkeypatch):
    # Plain: the installed command.
    code, out, _err = run(capsys, "new", "first")
    assert code == 0 and "then: robotsim check my/first --solve" in out
    code, out, _err = run(capsys, "validate", broken)
    assert "`robotsim catalog` lists them all" in " ".join(out.split())
    # Through ./run, which says so: somebody who typed "./run new" is told "./run check".
    monkeypatch.setenv("ROBOTSIM_COMMAND", "./run")
    code, out, _err = run(capsys, "new", "second")
    assert code == 0 and "then: ./run check my/second --solve" in out and "robotsim check" not in out
    code, out, _err = run(capsys, "validate", broken)
    assert "`./run catalog` lists them all" in " ".join(out.split())
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = capsys.readouterr().out
    assert "usage: ./run" in text and "./run check FILE" in text and "    robotsim " not in text


def test_validate_says_what_is_wrong_and_fails(capsys, broken):
    code, out, _err = run(capsys, "validate", broken)
    assert code == 1 and "objects[0].type" in out and "Did you mean 'box'?" in out and "1 error. Nothing was loaded." in out
    code, out, _err = run(capsys, "validate", broken, "--json")
    report = json.loads(out)
    assert code == 1 and not report["ok"] and report["errors"][0]["path"] == "objects[0].type"
    code, out, _err = run(capsys, "validate", "no_such_scenario", "--json")
    assert code == 1 and "There is no scenario called" in json.loads(out)["errors"][0]["message"]


# ------------------------------------------------------- in the simulator --
def test_check_reports_and_solve_attempts(capsys, broken):
    code, out, _err = run(capsys, "check", "cube_to_platform")
    assert code == 0 and "Objects after the world is let go" in out and "Autopilot: has a plan" in out
    assert "Solved" not in out
    code, out, _err = run(capsys, "solve", "cube_to_platform", "--arm", "ur5_like", "--json")
    report = json.loads(out)
    assert code == 0 and report["robot"]["arm"] == "ur5_like" and report["solve"]["success"]
    code, out, _err = run(capsys, "check", "cube_to_platform", "--solve")
    assert code == 0 and "Solved in" in out
    code, out, _err = run(capsys, "check", broken)
    assert code == 1 and "Nothing was loaded" in out


def test_a_task_the_autopilot_fails_is_a_failed_command(capsys, tmp_path):
    path = tmp_path / "far.json"
    path.write_text(json.dumps({"robotsim": "0.4", "name": "Far", "objects": [
        {"type": "platform", "name": "tower", "size": [0.16, 0.16, 0.30], "at": [0.74, 0.25]},
        {"type": "box", "name": "b", "on": "tower"}], "goals": [{"type": "lifted", "object": "b"}]}), encoding="utf-8")
    code, out, _err = run(capsys, "check", str(path))
    assert code == 0 and "out of reach" in out                    # a warning, and nothing was attempted
    code, out, _err = run(capsys, "solve", str(path))
    assert code == 1 and "Not solved: could not get above b: it is out of reach" in out
    assert "still not true: b is held" in out


def test_render_writes_a_picture(capsys, tmp_path, broken):
    out_file = tmp_path / "shot.png"
    code, out, _err = run(capsys, "render", "cube_to_platform", "-o", str(out_file), "--view", "plan",
                          "--size", "320x240", "--end")
    data = out_file.read_bytes()
    assert code == 0 and out.strip() == str(out_file)
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", data[16:24]) == (320, 240)
    code, out, err = run(capsys, "render", "cube_to_platform", "--size", "big")
    assert code == 2 and "--size looks like 960x720" in err
    code, out, err = run(capsys, "render", broken, "-o", str(tmp_path / "no.png"))
    assert code == 1 and "boxx" in err and not (tmp_path / "no.png").exists()
    code, out, err = run(capsys, "render", "no_such_scenario", "-o", str(tmp_path / "no.png"))
    assert code == 1 and "There is no scenario called" in err


def test_no_command_prints_the_help(capsys):
    code, out, _err = run(capsys)
    assert code == 0 and "catalog" in out and "validate" in out and "mcp" in out


# ------------------------------------------------------ as a real process --
def test_json_output_of_a_real_process_is_nothing_but_json():
    """PyBullet prints a banner when it loads. It must not end up in front of the JSON."""
    done = subprocess.run([sys.executable, "-m", "robotsim", "check", "cube_to_platform", "--json"],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["ok"] and report["objects"] and "pybullet" not in done.stdout.lower()
