"""Headless tests for the benchmark harness, recording/replay, and the camera.

    .venv/bin/python tests/test_bench_replay.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from robotsim.bench import run_benchmark  # noqa: E402
from robotsim.controllers import PickPlaceController  # noqa: E402
from robotsim.env import RobotEnv, EnvConfig  # noqa: E402
from robotsim.recording import load_recording, recording_name  # noqa: E402
from robotsim.replay import matches, replay  # noqa: E402
from robotsim.utils import encode_png  # noqa: E402

AGENTS = os.path.join(ROOT, "examples", "agents")


def test_bench_reach_agent_succeeds():
    s = run_benchmark(os.path.join(AGENTS, "ik_agent.py"), "reach_cube_v0", episodes=4, verbose=False)
    assert s["episodes"] == 4
    assert s["success_rate"] == 1.0, s


def test_bench_random_agent_fails_pick_place():
    """A benchmark must be able to say 'no': the random agent should not score."""
    s = run_benchmark(os.path.join(AGENTS, "random_agent.py"), "pick_place_v0", episodes=2,
                      max_steps=300, verbose=False)
    assert s["successes"] == 0, s
    assert all(r["steps"] == 300 for r in s["results"]), s


def test_record_then_replay_is_deterministic():
    with tempfile.TemporaryDirectory() as d:
        s = run_benchmark(os.path.join(AGENTS, "pick_place_agent.py"), "pick_place_v0", episodes=1,
                          seed=3, record_dir=d, verbose=False)
        assert s["successes"] == 1, s
        path = s["results"][0]["recording"]
        header, steps, footer = load_recording(path)
        assert header["scenario"] == "pick_place_v0" and header["seed"] == 3
        assert footer is not None and footer["success"] is True
        assert len(steps) == s["results"][0]["steps"] == footer["steps"]

        r = replay(path, gui=False)
        assert r["success"] is True
        assert r["steps"] == len(steps)
        assert r["max_cube_deviation"] < 1e-4, r
        assert r["max_object_deviation"] < 1e-4 and matches(r), r


ONE_BLOCK = {
    "robotsim": "0.4", "name": "One block", "robot": {"head": "gripper"},
    "objects": [
        {"type": "platform", "name": "stand", "at": [0.55, 0.15]},
        {"type": "box", "name": "block", "size": 0.04, "at": [0.45, -0.1]},
    ],
    "goals": [{"type": "on", "object": "block", "support": "stand"}],
}


def test_agent_is_told_what_is_in_the_world():
    env = RobotEnv(EnvConfig(gui=False, scenario="sort_bolts"))
    try:
        env.reset(seed=0)
        info = env.agent_info(0)
        assert info["scenario"] == "sort_bolts" and info["seed"] == 0
        assert info["goals"] == ["bolt1 is in the bin", "bolt2 is in the bin", "bolt3 is in the bin"], info["goals"]
        bolt, bin_ = info["objects"]["bolt1"], info["objects"]["bin"]
        assert bolt["type"] == "bolt" and bolt["material"] == "steel" and bolt["static"] is False, bolt
        assert 0.03 < bolt["mass"] < 0.1 and len(bolt["size"]) == 3, bolt
        assert bin_["category"] == "container" and bin_["static"] is True, bin_
        assert info["robot"]["head"]["type"] == "magnet" and info["robot"]["arm"] == "six_axis_arm"
        controller = info["tools"]["autopilot"]()
        assert controller is not None and callable(controller.step)
    finally:
        env.close()


def test_autopilot_is_scored_when_no_agent_is_given():
    s = run_benchmark(None, "cube_to_platform", episodes=1, verbose=False)
    assert s["agent"] == "autopilot" and s["scenario"] == "cube_to_platform" and s["head"] == "gripper", s
    assert s["successes"] == 1 and s["results"][0]["goals_met"] == s["results"][0]["goals"] == 1, s
    # The stock tasks have autopilots written for the gripper: with a suction cup there is none to score.
    try:
        run_benchmark(None, "pick_place_v0", episodes=1, head="suction", verbose=False)
    except RuntimeError as exc:
        assert "no autopilot" in str(exc), exc
    else:
        raise AssertionError("an autopilot ran with a head it was not written for")


def test_hand_written_agent_works_the_magnet_and_replays():
    """The example agent answers with ``tool``; the recording keeps it as the gripper command."""
    with tempfile.TemporaryDirectory() as d:
        s = run_benchmark(os.path.join(AGENTS, "magnet_sort_agent.py"), "sort_bolts", episodes=1, seed=2,
                          record_dir=d, verbose=False)
        assert s["successes"] == 1 and s["head"] == "magnet", s
        path = s["results"][0]["recording"]
        header, steps, footer = load_recording(path)
        assert header["version"] == 3 and header["scenario"] == "sort_bolts"
        assert header["spec"]["robot"] == {"head": "magnet"}, header["spec"]
        commands = {row["action"]["gripper"] for row in steps}
        assert commands == {0.0, 1.0}, commands                    # tool on is gripper 0, tool off is gripper 1
        assert footer["goals"] == [True, True, True] and set(footer["objects"]) == {"bin", "bolt1", "bolt2", "bolt3"}
        sampled = [row for row in steps if "objects" in row]
        assert len(steps) // 24 <= len(sampled) <= len(steps) // 24 + 1, len(sampled)
        r = replay(path)
        assert r["success"] is True and r["goals"] == [True, True, True], r
        assert r["max_object_deviation"] < 1e-4 and matches(r), r


def test_every_head_replays_exactly():
    """A weld, a button press, a vacuum lift and a swapped head all come out the same the second time."""
    runs = (("butt_weld", None, None), ("control_panel", None, None), ("palletize", None, 1500),
            ("cube_to_platform", "suction", None))
    with tempfile.TemporaryDirectory() as d:
        for scenario, head, max_steps in runs:
            s = run_benchmark(None, scenario, episodes=1, seed=1, record_dir=d, verbose=False, head=head,
                              max_steps=max_steps)
            path = s["results"][0]["recording"]
            header, steps, footer = load_recording(path)
            assert header.get("head") == head, header.get("head")
            if max_steps is None:
                assert s["successes"] == 1, (scenario, head, s)
            r = replay(path)
            assert r["steps"] == len(steps), (scenario, r)
            assert r["max_object_deviation"] < 1e-4 and matches(r), (scenario, head, r)
            assert footer["goals"] == r["goals"]
        # A replay that went differently does not pass: another goal, or a thing a centimetre off.
        assert not matches(dict(r, goals=[not g for g in r["goals"]]))
        assert not matches(dict(r, max_object_deviation=0.01))


def test_a_recording_carries_its_scenario():
    """One made from a file still replays after the file is changed, and after it is gone."""
    before = os.environ.get("ROBOTSIM_SCENARIOS")
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as d:
        os.environ["ROBOTSIM_SCENARIOS"] = folder
        try:
            file = os.path.join(folder, "one_block.json")
            with open(file, "w", encoding="utf-8") as f:
                json.dump(ONE_BLOCK, f)
            s = run_benchmark(None, "my/one_block", episodes=1, record_dir=d, verbose=False)
            assert s["successes"] == 1 and s["scenario"] == "my/one_block", s
            path = s["results"][0]["recording"]
            assert os.path.basename(path) == "my_one_block_seed0000.jsonl", path
            header, _steps, _footer = load_recording(path)
            assert header["scenario"] == "my/one_block" and header["spec"]["name"] == "One block"

            moved = json.loads(json.dumps(ONE_BLOCK))
            moved["objects"][1]["at"] = [0.6, -0.3]
            with open(file, "w", encoding="utf-8") as f:
                json.dump(moved, f)
            assert matches(replay(path))
            os.remove(file)
            r = replay(path)
            assert r["success"] is True and matches(r), r

            # A scenario file can also be given by its path.
            with open(file, "w", encoding="utf-8") as f:
                json.dump(ONE_BLOCK, f)
            s = run_benchmark(None, file, episodes=1, record_dir=d, verbose=False)
            assert s["successes"] == 1, s
            assert os.path.basename(s["results"][0]["recording"]) == "one_block_seed0000.jsonl"
        finally:
            if before is None:
                os.environ.pop("ROBOTSIM_SCENARIOS", None)
            else:
                os.environ["ROBOTSIM_SCENARIOS"] = before


def test_recording_names_are_file_names():
    assert recording_name("pick_place_v0", 0) == "pick_place_v0_seed0000.jsonl"
    assert recording_name("my/sort bolts", 3) == "my_sort_bolts_seed0003.jsonl"
    assert recording_name(os.path.join("/tmp", "cells", "My Cell.json"), 12) == "My_Cell_seed0012.jsonl"
    assert recording_name("../..", 1) == "scenario_seed0001.jsonl"


def test_bench_and_replay_commands():
    env = dict(os.environ, PYTHONPATH=ROOT)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "result.json")
        run = subprocess.run([sys.executable, "-m", "robotsim.bench", "--scenario", "control_panel", "--episodes", "1",
                              "--json", out, "--record-dir", d, "--min-success", "1.0"],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "control_panel: 1/1 succeeded" in run.stdout, run.stdout
        with open(out, encoding="utf-8") as f:
            summary = json.load(f)
        assert summary["agent"] == "autopilot" and summary["head"] == "pusher", summary
        again = subprocess.run([sys.executable, "-m", "robotsim.replay", summary["results"][0]["recording"],
                                "--headless"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        assert again.returncode == 0 and "success=True" in again.stdout, again.stdout + again.stderr

        missing = subprocess.run([sys.executable, "-m", "robotsim.bench", "--scenario", "no_such_thing"],
                                 cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        assert missing.returncode == 2, missing.stdout + missing.stderr
        assert "Unknown scenario 'no_such_thing'" in missing.stderr and "Traceback" not in missing.stderr, missing.stderr


def test_camera_renders_all_views():
    env = RobotEnv(EnvConfig(gui=False, scenario="stack_v0"))
    env.reset(seed=0)
    # Bring the tool over the cube first: at the home pose the wrist camera
    # looks at empty sky.
    ctrl = PickPlaceController()
    for _ in range(200):
        joints, gripper = ctrl.compute(env)
        env.step({"joint_positions": joints, "gripper": gripper})
    for view in RobotEnv.CAMERA_VIEWS:
        rgb, depth = env.render_camera(view=view, width=96, height=72, depth=True)
        assert rgb.shape == (72, 96, 3) and rgb.dtype == np.uint8
        assert depth.shape == (72, 96)
        assert int(rgb.max()) > int(rgb.min()), f"{view}: image is blank"
        assert float(depth.min()) > 0.0
    png = encode_png(env.render_camera(width=64, height=48))
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    env.close()


if __name__ == "__main__":
    tests = [
        test_bench_reach_agent_succeeds,
        test_bench_random_agent_fails_pick_place,
        test_record_then_replay_is_deterministic,
        test_agent_is_told_what_is_in_the_world,
        test_autopilot_is_scored_when_no_agent_is_given,
        test_hand_written_agent_works_the_magnet_and_replays,
        test_every_head_replays_exactly,
        test_a_recording_carries_its_scenario,
        test_recording_names_are_file_names,
        test_bench_and_replay_commands,
        test_camera_renders_all_views,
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
