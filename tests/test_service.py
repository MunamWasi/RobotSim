"""The simulator service, protocol 0.5, over a real WebSocket.

What Studio and other clients rely on beyond driving the arm: the scenario
list with its groups and the user's own files, loading a file and noticing
when it changes, swapping the tool head, the tool switch, weld data, the
catalog, what the scenario builder needs (read, write and check a scenario
file, every part with its settings and sizes), and who is allowed to connect
at all.

    .venv/bin/python tests/test_service.py
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import websockets  # noqa: E402

from robotsim import build, sdk  # noqa: E402
from robotsim.daemon import handle_client, origin_allowed  # noqa: E402
from robotsim.protocol import PROTOCOL_VERSION  # noqa: E402

HOST = "127.0.0.1"
SPEED = 8.0
TICK = 0.02


class RpcError(Exception):
    def __init__(self, error):
        super().__init__(error.get("message", ""))
        self.code = error.get("code")
        self.data = error.get("data")


class Client:
    def __init__(self, ws):
        self.ws = ws
        self._id = 0

    async def call(self, method, params=None):
        self._id += 1
        await self.ws.send(json.dumps({"id": self._id, "method": method, "params": params or {}}))
        resp = json.loads(await self.ws.recv())
        if "error" in resp:
            raise RpcError(resp["error"])
        return resp["result"]

    async def wait(self, predicate, seconds=30.0, what="condition"):
        state = None
        for _ in range(int(seconds / TICK)):
            state = await self.call("sim.state.get")
            assert "error" not in state.get("info", {}), state["info"].get("error")
            if predicate(state):
                return state
            await asyncio.sleep(TICK)
        raise AssertionError(f"timed out waiting for {what}; control={state['control']} result={state['result']}")


def serve(check):
    """Run ``check(client)`` against a fresh service on a free port."""
    async def run():
        server = await websockets.serve(lambda ws: handle_client(ws, gui=False, speed=SPEED), HOST, 0)
        port = server.sockets[0].getsockname()[1]
        try:
            async with websockets.connect(f"ws://{HOST}:{port}", open_timeout=10) as ws:
                c = Client(ws)
                await check(c)
                await c.call("sim.close")
        finally:
            server.close()
            await server.wait_closed()
    asyncio.run(run())


SCENARIO = {
    "robotsim": "0.4",
    "name": "One block",
    "robot": {"head": "gripper"},
    "objects": [
        {"type": "platform", "name": "stand", "at": [0.55, 0.15]},
        {"type": "box", "name": "block", "size": 0.04, "at": [0.45, -0.1]},
    ],
    "goals": [{"type": "on", "object": "block", "support": "stand"}],
}


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    """An empty scenarios folder of our own, in place of the project's."""
    monkeypatch.setenv("ROBOTSIM_SCENARIOS", str(tmp_path))
    return tmp_path


def write(folder, name, data):
    path = folder / f"{name}.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


# ------------------------------------------------------------------ the list --
def test_hello_and_scenario_list(folder):
    write(folder, "one_block", SCENARIO)
    write(folder, "broken", {**SCENARIO, "objects": [{"type": "boxx", "name": "block"}]})

    async def check(c):
        hello = await c.call("sim.hello")
        assert hello["protocol_version"] == PROTOCOL_VERSION == "0.5"
        caps = hello["capabilities"]
        assert caps["tool"] and caps["welds"] and caps["catalog"] and caps["scenario_files"] and caps["builder"]
        assert set(caps["heads"]) == {"gripper", "suction", "magnet", "welder", "pusher"}
        assert "plan" in caps["camera_views"]
        assert {"pick_place_v0", "sort_bolts", "butt_weld"} <= set(caps["scenarios"])

        listed = await c.call("sim.scenarios.list")
        entries = listed["scenarios"]
        by_key = {e["key"]: e for e in entries}
        assert len(by_key) == len(entries), "every scenario is listed once"
        assert listed["groups"][0] == "Basics" and listed["groups"][-1] == listed["user_group"] == "Your scenarios"
        assert listed["groups"][1:-1] == list(build.LIBRARY_GROUPS)
        assert listed["user_dir"] == str(folder)
        library = [e for e in entries if e["source"] == "library"]
        assert len(library) >= 22
        for e in library:
            assert e["ok"] and e["description"] and e["group"] in build.LIBRARY_GROUPS
            assert e["autopilot"] is True, f"{e['key']} is in the library without an autopilot"
            assert e["goals"], f"{e['key']} lists no goals"
            assert e["head"] in caps["heads"]
        # Entries keep the order of their groups.
        order = [listed["groups"].index(e["group"]) for e in entries]
        assert order == sorted(order)

        mine = by_key["my/one_block"]
        assert mine["ok"] is True and mine["group"] == "Your scenarios" and mine["source"] == "file"
        assert mine["display_name"] == "One block" and mine["goals"] == ["block is on the stand"]
        bad = by_key["my/broken"]
        assert bad["ok"] is False and bad["display_name"] == "broken"
        assert bad["head"] is None, "a file that did not load is not listed with a head"
        problem = bad["problems"][0]
        assert problem["path"] == "objects[0].type" and "box" in problem["hint"]

    serve(check)


def test_a_file_is_loaded_and_followed(folder):
    path = write(folder, "one_block", SCENARIO)

    async def check(c):
        r = await c.call("sim.reset", {"seed": 2, "scenario": "my/one_block"})
        assert r["info"]["scenario"] == "my/one_block" and r["info"]["head"] == "gripper"
        assert set(r["obs"]["objects"]) == {"stand", "block"}
        assert [g["text"] for g in r["obs"]["goals"]] == ["block is on the stand"]
        st = await c.call("sim.state.get")
        assert st["scenario_changed"] is False
        before = st["scenarios_version"]

        # An agent edits the file: the service notices, and a reset loads it.
        edited = json.loads(json.dumps(SCENARIO))
        edited["objects"].append({"type": "ball", "name": "marble", "radius": 0.02, "at": [0.5, 0.2]})
        write(folder, "one_block", edited)
        st = await c.wait(lambda s: s["scenario_changed"], seconds=5, what="the edit to be noticed")
        assert st["scenarios_version"] != before
        r = await c.call("sim.reset", {"seed": 2})
        assert set(r["obs"]["objects"]) == {"stand", "block", "marble"}
        assert (await c.call("sim.state.get"))["scenario_changed"] is False

        # The file is broken: the reset says what is wrong, and the world stays as it was.
        scene_before = (await c.call("sim.scene.get"))["scene_version"]
        path.write_text(json.dumps({**edited, "goals": [{"type": "on", "object": "blok", "support": "stand"}]}))
        with pytest.raises(RpcError) as failed:
            await c.call("sim.reset", {"seed": 3})
        assert failed.value.code == -32010
        problem = failed.value.data["problems"][0]
        assert problem["path"] == "goals[0].object" and "block" in problem["hint"]
        st = await c.call("sim.state.get")
        assert set(st["obs"]["objects"]) == {"stand", "block", "marble"}
        assert (await c.call("sim.scene.get"))["scene_version"] == scene_before
        assert st["session"]["seed"] == 2 and st["session"]["scenario"] == "my/one_block"

        # Files are asked for by key. A path a client makes up is turned down.
        for bad in (str(path), "../one_block", "my/../one_block", "my/nothing_here", "no_such_scenario"):
            with pytest.raises(RpcError) as refused:
                await c.call("sim.reset", {"scenario": bad})
            assert refused.value.code == -32602, bad
        assert (await c.call("sim.state.get"))["session"]["scenario"] == "my/one_block"

    serve(check)


def test_inline_scenario_and_validation(folder):
    async def check(c):
        r = await c.call("sim.reset", {"seed": 1, "spec": SCENARIO})
        assert r["info"]["scenario"] == "inline" and set(r["obs"]["objects"]) == {"stand", "block"}
        info = await c.call("sim.robot.info")
        assert info["task"]["display_name"] == "One block" and info["has_autopilot"] is True

        with pytest.raises(RpcError) as failed:
            await c.call("sim.reset", {"spec": {**SCENARIO, "robot": {"head": "lazer"}}})
        assert failed.value.code == -32010 and failed.value.data["problems"][0]["path"] == "robot.head"

        ok = await c.call("sim.scenario.validate", {"scenario": SCENARIO})
        assert ok["ok"] is True and ok["errors"] == []
        bad = await c.call("sim.scenario.validate", {"scenario": {**SCENARIO, "objects": [
            {"type": "ball", "name": "block", "radius": 3}]}})
        assert bad["ok"] is False
        assert any(e["path"] == "objects[0].radius" and e["hint"] for e in bad["errors"])
        by_key = await c.call("sim.scenario.validate", {"key": "sort_bolts"})
        assert by_key["ok"] is True

        groups = await c.call("sim.catalog.get")
        assert {"objects", "heads", "materials", "goals"} <= set(groups)
        drawer = await c.call("sim.catalog.get", {"name": "drawer"})
        assert drawer["type"] == "drawer"
        with pytest.raises(RpcError):
            await c.call("sim.catalog.get", {"name": "drawr"})

    serve(check)


# ------------------------------------------------------------------ the tool --
def test_heads_and_the_tool_switch(folder):
    async def check(c):
        r = await c.call("sim.reset", {"seed": 0, "scenario": "palletize"})
        assert r["info"]["head"] == "suction" and r["info"]["head_override"] is None
        info = await c.call("sim.robot.info")
        head = info["head"]
        assert head["type"] == "suction" and head["switch"] is True and head["on_label"] == "Vacuum on"
        assert info["tool_floor"] == pytest.approx(info["table_top"] + head["floor"])
        assert {h["type"] for h in info["heads"]} == {"gripper", "suction", "magnet", "welder", "pusher"}
        assert info["payload"]["kg"] > 0 and info["payload"]["limited_by"] in ("arm", "head")
        assert info["has_autopilot"] is True and info["uses_gripper"] is True
        assert info["task"]["key"] == "palletize" and info["task"]["group"] == "Stacking and building"
        assert len(info["joints"]) == 6 and info["joints"][0]["max_torque"] > 0

        on = await c.call("sim.tool.set", {"on": True})
        assert on == {"ok": True, "on": True, "switch": True, "head": "suction"}
        st = await c.wait(lambda s: s["obs"]["tool"]["on"], seconds=3, what="the vacuum to come on")
        assert st["manual"]["tool_on"] is True and st["obs"]["tool"]["sealed"] is False
        # sim.gripper.set is the same switch the other way round.
        await c.call("sim.gripper.set", {"open": True})
        st = await c.wait(lambda s: not s["obs"]["tool"]["on"], seconds=3, what="the vacuum to go off")
        assert st["manual"]["tool_on"] is False
        with pytest.raises(RpcError):
            await c.call("sim.tool.set", {"on": "yes"})

        # Another head on the same task. It stays through a reset, and goes when asked.
        r = await c.call("sim.reset", {"seed": 0, "head": "magnet"})
        assert r["info"]["head"] == "magnet" and r["info"]["head_override"] == "magnet"
        r = await c.call("sim.reset", {"seed": 1})
        assert r["info"]["head"] == "magnet"
        info = await c.call("sim.robot.info")
        assert info["head"]["type"] == "magnet" and info["head_override"] == "magnet"
        r = await c.call("sim.reset", {"seed": 1, "head": None})
        assert r["info"]["head"] == "suction" and r["info"]["head_override"] is None
        with pytest.raises(RpcError):
            await c.call("sim.reset", {"head": "lazer"})
        assert (await c.call("sim.robot.info"))["head"]["type"] == "suction"

        # A swapped head goes when another task is chosen.
        await c.call("sim.reset", {"seed": 0, "head": "pusher"})
        r = await c.call("sim.reset", {"seed": 0, "scenario": "pick_place_v0"})
        assert r["info"]["head"] == "gripper" and r["info"]["head_override"] is None
        # The stock tasks' autopilots are written for the gripper, and say so with another head on.
        r = await c.call("sim.reset", {"seed": 0, "head": "pusher"})
        info = await c.call("sim.robot.info")
        assert info["has_autopilot"] is False and "gripper" in info["autopilot_note"]
        assert info["head"]["switch"] is False and info["uses_gripper"] is False
        off = await c.call("sim.tool.set", {"on": True})
        assert off["switch"] is False and off["on"] is False, "a rod has nothing to switch on"

    serve(check)


def test_above_a_thing_and_where_it_is_taken(folder):
    async def check(c):
        await c.call("sim.reset", {"seed": 0, "scenario": "tidy_the_bench"})
        scene = await c.call("sim.scene.get")
        hammer = next(b for b in scene["bodies"] if b["name"] == "hammer")
        assert hammer["material_title"] == "Wood and steel" and hammer["materials"] == ["wood", "steel"]
        assert hammer["hold"]["ok"] is True

        # Where the head takes hold: on the handle next to the head, fingers across it.
        spot = await c.call("sim.approach.get", {"name": "hammer"})
        assert spot["grip"] == "handle, by the head" and spot["hang"] == 0
        assert abs(spot["yaw"]) > 0.5 and spot["top"] > spot["position"][2] - 0.02
        middle = (await c.call("sim.state.get"))["obs"]["objects"]["hammer"]
        assert math.dist(spot["position"][:2], middle[:2]) > 0.05, "not the middle of the hammer"
        with pytest.raises(RpcError) as err:
            await c.call("sim.approach.get", {"name": "anvil"})
        assert err.value.code == -32602 and "anvil" in str(err.value)

        # Going there is a manual move.
        await c.call("sim.control.set", {"mode": "auto"})
        with pytest.raises(RpcError) as err:
            await c.call("sim.target.above", {"name": "hammer"})
        assert err.value.code == -32003 and "manual" in str(err.value)
        await c.call("sim.control.set", {"mode": "manual"})
        with pytest.raises(RpcError):
            await c.call("sim.target.above", {"name": "anvil"})

        r = await c.call("sim.target.above", {"name": "hammer"})
        assert r["reachable"] is True and r["legs"] >= 2 and r["spot"]["grip"] == "handle, by the head"
        end = r["position"]
        assert math.dist(end[:2], spot["position"][:2]) < 1e-4 and end[2] > spot["top"] + 0.06
        assert abs(r["yaw"] - spot["yaw"]) < 1e-4
        # On the way, the goal that is reported is where the move ends, not the leg being flown.
        st = await c.call("sim.state.get")
        assert math.dist(st["manual"]["goal_position"], end) < 1e-6 and st["manual"]["at_handle"] is None
        st = await c.wait(lambda s: math.dist(s["obs"]["ee_position"], end) < 0.004, seconds=20,
                          what="the tool to arrive above the hammer")
        assert st["manual"]["blocked"] is None and abs(st["manual"]["goal_yaw"] - spot["yaw"]) < 1e-4

    serve(check)


def test_the_autopilot_reports_goals_activity_and_welds(folder):
    async def check(c):
        r = await c.call("sim.reset", {"seed": 0, "scenario": "butt_weld"})
        goal = r["obs"]["goals"][0]
        assert goal["met"] is False and "welded" in goal["text"]
        st = await c.call("sim.state.get")
        assert st["welds_version"] is not None
        welds = await c.call("sim.welds.get")
        seam = welds["seams"][0]
        assert set(seam["between"]) == {"left_plate", "right_plate"} and seam["kind"] == "butt"
        assert len(seam["cells"]) == len(seam["fused"]) > 10 and set(seam["fused"]) == {"0"}
        assert welds["beads"] == []

        await c.call("sim.control.set", {"mode": "auto", "enabled": True})
        seen = set()

        def done(s):
            if s["control"]["activity"]:
                seen.add(s["control"]["activity"])
            return s["result"] is not None

        st = await c.wait(done, seconds=40, what="the weld to be finished")
        assert st["result"]["success"] is True, st["result"]
        assert st["control"]["phases"][-1] == "done" and "welded" in st["control"]["phases"][0]
        assert "Welding left_plate to right_plate" in seen, seen
        assert st["obs"]["goals"][0]["met"] is True
        assert st["welds_version"] > welds["version"]
        after = await c.call("sim.welds.get")
        fused = after["seams"][0]["fused"]
        assert fused.count("1") >= 0.9 * len(fused) and len(after["beads"]) > 20
        assert after["seams"][0]["coverage"] >= 0.9

        # A task with no seams has no weld data to fetch.
        await c.call("sim.control.set", {"mode": "manual"})
        await c.call("sim.reset", {"seed": 0, "scenario": "sort_bolts"})
        assert (await c.call("sim.state.get"))["welds_version"] is None

    serve(check)


# ---------------------------------------------------------------- agent files --
def _steps_as_the_benchmark_counts_them(agent_file, scenario, seed):
    """Run an agent file the way `runner` and `bench` do: one call for every simulator step."""
    from robotsim.env import EnvConfig, RobotEnv
    from robotsim.runner import load_agent
    env = RobotEnv(EnvConfig(gui=False, scenario=scenario))
    try:
        obs = env.reset(seed=seed)
        agent = load_agent(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "examples", "agents", agent_file))
        agent.reset(obs, env.agent_info(seed))
        for step in range(1, 20000):
            obs, _reward, done, info = env.step(agent.act(obs))
            if done:
                assert info["success"]
                return step
    finally:
        env.close()
    raise AssertionError(f"{agent_file} did not finish {scenario}")


def test_an_agent_file_runs_here_as_it_does_in_the_benchmark(folder):
    """What Studio shows of an agent has to be the run the benchmark scores.

    The agent switches the head on with ``"tool": 1``, which has to reach the
    head through the service too, and it is called on every simulator step,
    so that it takes as long here as there.
    """
    scored = _steps_as_the_benchmark_counts_them("magnet_sort_agent.py", "sort_bolts", 0)

    async def check(c):
        await c.call("sim.reset", {"seed": 0, "scenario": "sort_bolts"})
        await c.call("sim.control.set", {"enabled": True, "mode": "agent", "agent": "magnet_sort_agent.py"})
        held = set()

        def done(s):
            if s["obs"]["grasped"]:
                held.add(s["obs"]["grasped_object"])
            return s["result"] is not None

        st = await c.wait(done, seconds=60, what="magnet_sort_agent.py to sort the bolts")
        assert st["result"]["success"] is True, st["result"]
        assert held and held <= {"bolt1", "bolt2", "bolt3"}, held
        assert all(g["met"] for g in st["obs"]["goals"])
        assert abs(st["result"]["steps"] - scored) <= 0.02 * scored, (st["result"]["steps"], scored)

        # The agent that hands over to the autopilot speaks of the gripper instead: same result.
        await c.call("sim.control.set", {"mode": "manual"})
        await c.call("sim.reset", {"seed": 1, "scenario": "palletize"})
        await c.call("sim.control.set", {"enabled": True, "mode": "agent", "agent": "autopilot_agent.py"})
        st = await c.wait(lambda s: s["result"] is not None, seconds=60, what="autopilot_agent.py to load the pallet")
        assert st["result"]["success"] is True, st["result"]

    serve(check)


# ------------------------------------------------------------- who may connect --
def test_origin_rules():
    served = "127.0.0.1:8765"
    assert origin_allowed(None, served), "programs send no Origin"
    assert origin_allowed("http://localhost:5173", served)
    assert origin_allowed("http://127.0.0.1:4173", served)
    assert origin_allowed("http://[::1]:5173", "[::1]:8765")
    assert not origin_allowed("https://example.com", served)
    assert not origin_allowed("http://localhost.example.com", served)
    assert not origin_allowed("null", served)
    # A name that points at this computer is not proof of anything; the same number is.
    assert not origin_allowed("http://studio.example:8765", "studio.example:8765")
    assert origin_allowed("http://192.168.1.20:5173", "192.168.1.20:8765")
    assert not origin_allowed("http://192.168.1.21:5173", "192.168.1.20:8765")
    assert origin_allowed("https://studio.example", served, ("https://studio.example",))
    assert origin_allowed("https://anything.example", served, ("*",))


def test_a_page_from_elsewhere_is_turned_away():
    async def run():
        server = await websockets.serve(lambda ws: handle_client(ws, gui=False, speed=SPEED), HOST, 0)
        port = server.sockets[0].getsockname()[1]
        try:
            async with websockets.connect(f"ws://{HOST}:{port}", origin="https://example.com") as ws:
                await ws.send(json.dumps({"id": 1, "method": "sim.hello", "params": {}}))
                with pytest.raises(websockets.exceptions.ConnectionClosed) as closed:
                    await asyncio.wait_for(ws.recv(), timeout=5)
                assert closed.value.rcvd is not None and closed.value.rcvd.code == 1008
            async with websockets.connect(f"ws://{HOST}:{port}", origin="http://localhost:5173") as ws:
                c = Client(ws)
                assert (await c.call("sim.hello"))["protocol_version"] == PROTOCOL_VERSION
                await c.call("sim.close")
        finally:
            server.close()
            await server.wait_closed()
    asyncio.run(run())


def test_saved_scenarios_show_up(folder):
    """What the SDK saves is what the service lists: the loop an agent works in."""
    saved = sdk.save(SCENARIO, "from_agent")
    assert saved["key"] == "my/from_agent" and os.path.dirname(saved["file"]) == str(folder)

    async def check(c):
        entries = {e["key"]: e for e in (await c.call("sim.scenarios.list"))["scenarios"]}
        assert entries["my/from_agent"]["ok"] is True
        r = await c.call("sim.reset", {"seed": 0, "scenario": "my/from_agent"})
        assert set(r["obs"]["objects"]) == {"stand", "block"}
        await c.call("sim.control.set", {"mode": "auto", "enabled": True})
        st = await c.wait(lambda s: s["result"] is not None, seconds=40, what="the autopilot to finish")
        assert st["result"]["success"] is True, st["result"]

    serve(check)


# --------------------------------------------------------------- the builder --
def test_the_builder_reads_writes_and_checks_a_scenario(folder):
    """What Build mode in Studio does: a scenario is made, changed and checked through the service."""
    async def check(c):
        full = await c.call("sim.catalog.get", {"full": True})
        types = {t["type"]: t for t in full["types"]}
        assert len(types) == len(sdk.parts()) >= 96
        assert {p["name"]: p for p in types["hex_bolt"]["params"]}["size"]["kind"] == "size" and types["box"]["title"]
        assert "types" not in await c.call("sim.catalog.get"), "the short catalog stays short"

        sizes = (await c.call("sim.catalog.sizes", {"type": "hex_nut"}))["sizes"]["size"]
        assert {"M8", "1/4"} <= set(sizes) and sizes.index("M3") < sizes.index("M8") < sizes.index("M16")
        assert (await c.call("sim.catalog.sizes", {"type": "box"}))["sizes"] == {}
        with pytest.raises(RpcError) as unknown:
            await c.call("sim.catalog.sizes", {"type": "boxx"})
        assert unknown.value.code == -32602

        # A new scenario: empty, then with parts. Each one that is valid is on disk.
        empty = {"robotsim": "0.4", "name": "Bench", "robot": {"head": "gripper"}, "objects": [], "goals": []}
        made = await c.call("sim.scenario.write", {"name": "bench", "scenario": empty, "overwrite": False})
        assert made["ok"] is True and made["key"] == "my/bench" and made["outline"] == []
        assert json.loads((folder / "bench.json").read_text(encoding="utf-8"))["name"] == "Bench"
        with pytest.raises(RpcError) as taken:
            await c.call("sim.scenario.write", {"name": "bench", "scenario": empty, "overwrite": False})
        assert taken.value.code == -32012

        parts = {**empty, "objects": [
            {"type": "hex_bolt", "name": "bolt", "size": "M8", "at": [0.45, 0.0]},
            {"type": "ball", "name": "marble", "count": 2, "at": [0.5, 0.15]},
            {"type": "bin", "name": "tub", "at": [0.4, -0.2], "contents": [{"type": "box", "name": "cube", "size": 0.03}]},
        ], "goals": [{"type": "inside", "object": "bolt", "container": "tub"}]}
        saved = await c.call("sim.scenario.write", {"name": "bench", "scenario": parts})
        assert saved["ok"] is True and saved["errors"] == []
        outline = {row["name"]: row for row in saved["outline"]}
        assert outline["bolt"] == {"name": "bolt", "type": "hex_bolt", "path": "objects[0]"}
        assert outline["cube"]["path"] == "objects[2].contents[0]"
        several = [row for row in saved["outline"] if row["path"] == "objects[1]"]
        assert len(several) == 2 and len({row["name"] for row in several}) == 2

        # A change with a mistake in it is answered, not written: the file keeps the last good one.
        before = (folder / "bench.json").read_text(encoding="utf-8")
        wrong = {**parts, "objects": parts["objects"] + [{"type": "hex_nut", "name": "nut", "size": "M9"}]}
        refused = await c.call("sim.scenario.write", {"name": "bench", "scenario": wrong})
        assert refused["ok"] is False and refused["errors"][0]["path"] == "objects[3].size"
        assert (folder / "bench.json").read_text(encoding="utf-8") == before
        for bad_name in ("../bench", "Bench", "", "a/b"):
            with pytest.raises(RpcError) as bad:
                await c.call("sim.scenario.write", {"name": bad_name, "scenario": empty})
            assert bad.value.code == -32602
        assert sorted(p.name for p in folder.iterdir()) == ["bench.json"]

        # Reading it back gives the file, and it runs.
        read = await c.call("sim.scenario.read", {"key": "my/bench"})
        assert read["editable"] is True and read["scenario"] == parts and read["file"] == str(folder / "bench.json")
        assert [row["name"] for row in read["outline"]] == [row["name"] for row in saved["outline"]]
        r = await c.call("sim.reset", {"seed": 0, "scenario": "my/bench"})
        assert {"bolt", "tub", "cube"} <= set(r["obs"]["objects"])

        bundled = await c.call("sim.scenario.read", {"key": "washer_and_nut"})
        assert bundled["editable"] is False and bundled["file"] is None and bundled["scenario"]["objects"]
        for key, code in (("my/nothing_here", -32011), ("../../etc/passwd", -32602), ("my/../bench", -32602),
                          (str(folder / "bench.json"), -32602), ("", -32602)):
            with pytest.raises(RpcError) as missing:
                await c.call("sim.scenario.read", {"key": key})
            assert missing.value.code == code, key
        write(folder, "torn", "{not json")
        with pytest.raises(RpcError) as torn:
            await c.call("sim.scenario.read", {"key": "my/torn"})
        assert torn.value.code == -32010

        # The check is the SDK's, by key or on a scenario that is not saved anywhere.
        checked = await c.call("sim.scenario.check", {"key": "my/bench"})
        assert checked["ok"] is True and checked["autopilot"]["available"] is True
        afar = {**empty, "objects": [{"type": "box", "name": "far", "at": [0.95, 0.0]}],
                "goals": [{"type": "lifted", "object": "far"}]}
        told = await c.call("sim.scenario.check", {"scenario": afar})
        assert any("far" in w["message"] for w in told["warnings"]), told["warnings"]
        idle = await c.call("sim.scenario.check", {"scenario": empty})
        assert idle["ok"] is True and idle["autopilot"]["available"] is False
        with pytest.raises(RpcError):
            await c.call("sim.scenario.check", {})

    serve(check)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
