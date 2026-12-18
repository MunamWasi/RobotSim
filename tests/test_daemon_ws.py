"""End-to-end integration test over the daemon's WebSocket RPC layer.

Spins up the real daemon (headless) in-process, connects a WebSocket client
and drives it the way Studio does: the autopilot on every task, pause and
resume, an agent file, and a complete pick by hand through the manual-control
calls.

    .venv/bin/python tests/test_daemon_ws.py
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import websockets  # noqa: E402

from robotsim.controllers import flat_yaw  # noqa: E402
from robotsim.daemon import handle_client  # noqa: E402

HOST = "127.0.0.1"
SPEED = 6.0     # run the sim faster than real time so the test stays short
TICK = 0.02


class Client:
    def __init__(self, ws):
        self.ws = ws
        self._id = 0

    async def call(self, method, params=None):
        self._id += 1
        await self.ws.send(json.dumps({"id": self._id, "method": method, "params": params or {}}))
        resp = json.loads(await self.ws.recv())
        if "error" in resp:
            raise RuntimeError(f"{method} -> {resp['error']}")
        return resp["result"]

    async def wait(self, predicate, seconds=20.0, what="condition"):
        """Poll sim.state.get until predicate(state) holds."""
        state = None
        for _ in range(int(seconds / TICK)):
            state = await self.call("sim.state.get")
            assert "error" not in state.get("info", {}), state["info"].get("error")
            if predicate(state):
                return state
            await asyncio.sleep(TICK)
        raise AssertionError(f"timed out waiting for {what}; last state: "
                             f"control={state['control']} result={state['result']} info={state['info']}")


def _dist(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


async def _check_hello(c):
    hello = await c.call("sim.hello")
    caps = hello["capabilities"]
    assert caps["gripper"] is True and caps["target_pose"] is True
    assert {"manual", "auto", "agent"} <= set(caps["modes"]), caps["modes"]
    assert caps["mode_aliases"] == {"pick_place": "auto"}
    assert "pick_place_v0" in caps["scenarios"], caps["scenarios"]
    scenarios = (await c.call("sim.scenarios.list"))["scenarios"]
    assert {s["key"] for s in scenarios} >= {"reach_cube_v0", "pick_place_v0", "stack_v0"}
    assert all(s["autopilot"] for s in scenarios if s["key"].endswith("_v0") and "test" not in s["key"])
    print("hello OK:", caps["modes"], caps["scenarios"])


async def _check_autopilot_pick_place(c):
    r = await c.call("sim.reset", {"seed": 1, "scenario": "pick_place_v0"})
    assert r["info"]["scenario"] == "pick_place_v0"
    assert r["obs"]["target_position"] is not None, "pick_place obs must carry a target"

    info = await c.call("sim.robot.info")
    assert info["uses_gripper"] is True and info["has_autopilot"] is True
    assert len(info["home_joint_positions"]) == info["dof"] == 6
    assert abs(info["gripper_max_opening"] - 0.124) < 1e-6

    # "pick_place" is the old name of the autopilot mode and must keep working.
    await c.call("sim.control.set", {"enabled": True, "mode": "pick_place", "control_hz": 240})
    phases = []

    def placed(st):
        ph = st["control"]["phase"]
        if ph and (not phases or phases[-1] != ph):
            phases.append(ph)
        return st["result"] is not None

    st = await c.wait(placed, what="the autopilot to place the cube")
    assert st["control"]["mode"] == "auto"
    assert st["result"]["success"] is True and st["result"]["steps"] > 0, st["result"]
    assert st["info"]["placed"] is True
    assert phases[:6] == ["approach", "descend", "grasp", "lift", "transfer", "place"], phases
    print("autopilot pick & place OK:", phases, st["result"])

    # The daemon ends the run itself: once the arm has backed away, control
    # switches off and the step counter stands still instead of counting idle time.
    st = await c.wait(lambda s: not s["control"]["enabled"], what="the run to end")
    assert st["obs"]["grasped"] is False, "the cube should be released at the end"
    assert st["control"]["run_active"] is False
    t_stopped = st["info"]["t"]
    await asyncio.sleep(0.3)
    st = await c.call("sim.state.get")
    assert st["info"]["t"] == t_stopped, "idle time must not advance the step counter"
    assert st["info"]["dist_cube_target"] < 0.005


async def _check_pause_and_resume(c):
    await c.call("sim.reset", {"seed": 3, "scenario": "pick_place_v0"})
    await c.call("sim.control.set", {"enabled": True, "mode": "auto", "control_hz": 120})
    st = await c.wait(lambda s: s["control"]["phase"] == "transfer", what="the cube to be lifted")
    assert st["obs"]["grasped"] is True

    await c.call("sim.control.set", {"enabled": False})
    st = await c.call("sim.state.get")
    t_paused = st["info"]["t"]
    await asyncio.sleep(0.4)
    st = await c.call("sim.state.get")
    assert st["control"]["enabled"] is False and st["control"]["run_active"] is True
    assert st["info"]["t"] == t_paused, "a paused run must not count steps"
    assert st["obs"]["grasped"] is True and st["obs"]["cube_position"][2] > 0.5, \
        "pausing must keep hold of the cube"

    # Resuming carries on with the same run instead of starting over.
    await c.call("sim.control.set", {"enabled": True})
    st = await c.wait(lambda s: s["result"] is not None, what="the resumed run to finish")
    assert st["result"]["success"] is True and st["result"]["steps"] > t_paused
    await c.wait(lambda s: not s["control"]["enabled"], what="the run to end")
    print("pause and resume OK:", st["result"])


async def _check_a_paused_run_is_frozen(c):
    """Pause stops the world, not only the arm: what is falling stays where it is."""
    await c.call("sim.reset", {"seed": 0, "scenario": "dominoes"})
    await c.call("sim.control.set", {"enabled": True, "mode": "auto", "control_hz": 120})

    def falling(s):
        goals = s["obs"]["goals"]
        return any(g["detail"].startswith(("leaning", "still moving")) for g in goals) and not goals[-1]["met"]

    await c.wait(falling, seconds=40.0, what="a domino to start falling")
    await c.call("sim.control.set", {"enabled": False})
    first = await c.call("sim.state.get", {"poses": True})
    await asyncio.sleep(0.5)                      # three simulated seconds at this speed: a whole row falls in one
    second = await c.call("sim.state.get", {"poses": True})
    assert second["control"]["enabled"] is False and second["control"]["run_active"] is True
    assert second["info"]["t"] == first["info"]["t"], "a paused run must not count steps"
    assert second["obs"]["objects"] == first["obs"]["objects"], "things kept moving while the run was paused"
    assert second["obs"]["object_orientations"] == first["obs"]["object_orientations"]
    assert second["poses"] == first["poses"], "the arm moved while the run was paused"
    assert not second["obs"]["goals"][-1]["met"], "the row finished falling during the pause"

    # A single step moves the world on by one step and no more.
    await c.call("sim.control.step_once")
    stepped = await c.wait(lambda s: s["info"]["t"] > first["info"]["t"], what="the single step")
    await asyncio.sleep(0.2)
    after = await c.call("sim.state.get")
    assert after["info"]["t"] == stepped["info"]["t"] == first["info"]["t"] + 1
    assert after["obs"]["objects"] == stepped["obs"]["objects"]

    # Resumed, the row falls and the run completes.
    await c.call("sim.control.set", {"enabled": True})
    st = await c.wait(lambda s: s["result"] is not None, seconds=40.0, what="the resumed run to finish")
    assert st["result"]["success"] is True and all(g["met"] for g in st["obs"]["goals"])
    await c.wait(lambda s: not s["control"]["enabled"], what="the run to end")
    print("a paused run is frozen OK:", st["result"])


async def _check_scene_and_camera(c):
    scene = await c.call("sim.scene.get")
    st = await c.call("sim.state.get", {"poses": True})
    kinds = {b["kind"] for b in scene["bodies"]}
    assert {"robot", "table", "object", "target"} <= kinds, kinds
    assert scene["scene_version"] == st["scene_version"]
    for body in scene["bodies"]:
        poses = st["poses"][str(body["id"])]
        assert len(poses) == len(body["links"]) and all(len(pose) == 7 for pose in poses)
    robot = next(b for b in scene["bodies"] if b["kind"] == "robot")
    names = [link["name"] for link in robot["links"]]
    assert scene["ee_link"] == "tcp" and "tcp" in names
    assert {"finger_left", "finger_right", scene["camera_link"]} <= set(names), names
    assert all(s["type"] in ("box", "cylinder", "sphere") for link in robot["links"] for s in link["shapes"])
    assert abs(scene["gripper_max_opening"] - 0.124) < 1e-6 and abs(scene["table_top"] - 0.42) < 1e-9

    cam = await c.call("sim.camera.get", {"view": "wrist", "width": 80, "height": 60})
    png = base64.b64decode(cam["png_base64"])
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and cam["width"] == 80
    print("scene and camera OK:", len(scene["bodies"]), "bodies,", len(png), "byte PNG")


async def _check_autopilot_other_tasks(c):
    r = await c.call("sim.reset", {"seed": 2, "scenario": "stack_v0"})
    assert set(r["obs"]["objects"]) == {"cube", "base"}
    await c.call("sim.control.set", {"enabled": True, "mode": "auto", "control_hz": 60})
    st = await c.wait(lambda s: s["result"] is not None, what="the autopilot to stack the cube")
    assert st["result"]["success"] is True and st["info"]["stacked"] is True, st["info"]
    await c.wait(lambda s: not s["control"]["enabled"], what="the run to end")
    print("autopilot stack OK:", st["result"])

    # Reach has its own autopilot: it stops with the open gripper around the
    # cube and does not go on to pick it up.
    await c.call("sim.reset", {"seed": 5, "scenario": "reach_cube_v0"})
    await c.call("sim.control.set", {"enabled": True, "mode": "auto", "control_hz": 120})
    st = await c.wait(lambda s: s["result"] is not None, what="the autopilot to reach the cube")
    assert st["result"]["success"] is True
    st = await c.wait(lambda s: not s["control"]["enabled"], what="the run to end")
    await asyncio.sleep(0.3)
    st = await c.call("sim.state.get")
    assert _dist(st["obs"]["ee_position"], st["obs"]["cube_position"]) < 0.005
    assert st["obs"]["grasped"] is False and st["obs"]["gripper_opening"] > 0.105
    assert st["obs"]["cube_position"][2] < 0.47, "reaching must not move the cube"
    print("autopilot reach OK:", st["result"])

    # Step: one control tick at a time.
    await c.call("sim.reset", {"seed": 5, "scenario": "reach_cube_v0"})
    await c.call("sim.control.step_once")
    st = await c.wait(lambda s: s["info"]["t"] >= 1, seconds=3, what="one step")
    await asyncio.sleep(0.2)
    st = await c.call("sim.state.get")
    assert st["info"]["t"] == 1 and st["control"]["enabled"] is False, st["info"]


async def _check_agent_mode(c):
    agents = (await c.call("sim.agents.list"))["agents"]
    assert "ik_agent.py" in agents and "pick_place_agent.py" in agents, agents
    await c.call("sim.reset", {"seed": 4, "scenario": "reach_cube_v0"})
    await c.call("sim.control.set", {"enabled": True, "mode": "agent", "agent": "ik_agent.py"})
    st = await c.wait(lambda s: s["result"] is not None, what="ik_agent.py to reach the cube")
    assert st["result"]["success"] is True, st["result"]
    await c.wait(lambda s: not s["control"]["enabled"], what="the run to end")
    try:
        await c.call("sim.control.set", {"mode": "agent", "agent": "../../etc/passwd"})
        raise AssertionError("agent paths outside the agents dir must be rejected")
    except RuntimeError as e:
        assert "Unknown agent" in str(e), e
    print("agent mode OK")


async def _check_manual_control(c):
    """Pick the cube up by hand: pose goals for the tool, then the gripper."""
    r = await c.call("sim.reset", {"seed": 6, "scenario": "pick_place_v0"})
    cube = np.array(r["obs"]["cube_position"], dtype=float)
    yaw = flat_yaw(r["obs"]["cube_orientation"])

    # Goals only work in manual mode (the previous test left agent mode on).
    home = (await c.call("sim.robot.info"))["home_joint_positions"]
    for method, params in (("sim.target.pose", {"position": [0.5, 0.0, 0.6]}),
                           ("sim.target.set", {"joint_positions": home})):
        try:
            await c.call(method, params)
            raise AssertionError(f"{method} outside manual mode must be refused")
        except RuntimeError as e:
            assert "manual" in str(e), e
    await c.call("sim.control.set", {"mode": "manual"})

    st = await c.call("sim.state.get")
    assert st["info"]["t"] == 0 and st["manual"]["engaged"] is False

    above = (cube + [0, 0, 0.10]).tolist()
    res = await c.call("sim.target.pose", {"position": above, "yaw": yaw})
    assert res["reachable"] is True and res["clamped"] is False and len(res["joint_positions"]) == 6
    st = await c.wait(lambda s: _dist(s["obs"]["ee_position"], above) < 0.003, what="the tool above the cube")
    assert st["info"]["t"] > 0, "manual driving counts steps from the first move"

    res = await c.call("sim.target.pose", {"position": cube.tolist()})      # yaw is kept
    assert abs(res["yaw"] - yaw) < 1e-6
    await c.wait(lambda s: _dist(s["obs"]["ee_position"], cube) < 0.002, what="the tool around the cube")

    g = await c.call("sim.gripper.set", {"open": False})
    assert g["ok"] is True and g["open"] is False
    st = await c.wait(lambda s: s["obs"]["grasped"], what="the fingers to close on the cube")
    assert abs(st["obs"]["gripper_opening"] - 0.08) < 0.003

    lifted = (cube + [0, 0, 0.15]).tolist()
    await c.call("sim.target.pose", {"position": lifted})
    st = await c.wait(lambda s: _dist(s["obs"]["ee_position"], lifted) < 0.003, what="the lift")
    assert st["obs"]["grasped"] is True and st["obs"]["cube_position"][2] > cube[2] + 0.14
    assert st["manual"]["goal_position"] is not None and st["manual"]["gripper"] == 0.0

    # Carry it to the pad and let go: finishing the task by hand counts.
    target = np.array(st["obs"]["target_position"], dtype=float)
    await c.call("sim.target.pose", {"position": [target[0], target[1], lifted[2]], "yaw": 0.0})
    await c.wait(lambda s: _dist(s["obs"]["ee_position"][:2], target[:2]) < 0.003, what="the carry")
    # Ask for a place well below the table, as holding the "down" key does:
    # the arm stops by itself and places the cube on the table.
    res = await c.call("sim.target.pose", {"position": [target[0], target[1], target[2] - 0.03]})
    assert res["clamped"] is True                       # the tool never goes below its floor
    st = await c.wait(lambda s: s["manual"]["resting"] == "cube", what="the cube to be set down")
    assert st["manual"]["resting_on"] == "table" and st["obs"]["grasped"] is True
    assert st["manual"]["blocked"] is None, "placing the cube is not a protective stop"
    assert abs(st["obs"]["cube_position"][2] - target[2]) < 0.0005, "reported as resting before it was down"
    res = await c.call("sim.target.pose", {"position": [target[0], target[1], target[2] - 0.03]})
    assert res["clamped"] is True and abs(res["position"][2] - target[2]) < 0.0005, "it must not press on"
    await c.call("sim.gripper.set", {"opening": 1.0})
    st = await c.wait(lambda s: s["result"] is not None, what="the task to complete by hand")
    assert st["result"]["success"] is True and st["control"]["mode"] == "manual"
    st = await c.wait(lambda s: s["manual"]["resting"] is None, what="the set-down to end once the cube is let go")
    assert st["manual"]["resting_on"] is None and st["manual"]["blocked"] is None
    print("manual pick and place OK:", st["result"])

    # Goals the arm cannot honour come back corrected, not silently accepted.
    res = await c.call("sim.target.pose", {"position": [0.5, 0.0, 0.30]})      # below the table
    assert res["clamped"] is True and res["position"][2] > 0.44
    res = await c.call("sim.target.pose", {"position": [1.6, 0.0, 0.7]})       # far out of reach
    assert res["reachable"] is False and _dist(res["position"], [0, 0, 0.6]) < 1.2

    # Joint goals: back to the home pose.
    res = await c.call("sim.target.set", {"joint_positions": home})
    assert res["clamped"] is False and _dist(res["joint_positions"], home) < 1e-9
    await c.wait(lambda s: _dist(s["obs"]["joint_positions"], home) < 0.01, what="the arm to go home")

    for bad in ({"open": "yes"}, {"opening": 2.0}, {}):
        try:
            await c.call("sim.gripper.set", bad)
            raise AssertionError(f"sim.gripper.set {bad} should be rejected")
        except RuntimeError:
            pass
    print("manual limits and joint goals OK")


async def _run():
    # Port 0 asks the system for any free port, so the test never collides with
    # a simulator (or another test run) that is already listening.
    server = await websockets.serve(lambda ws: handle_client(ws, gui=False, speed=SPEED), HOST, 0)
    port = server.sockets[0].getsockname()[1]
    try:
        async with websockets.connect(f"ws://{HOST}:{port}", open_timeout=10) as ws:
            c = Client(ws)
            await _check_hello(c)
            await _check_autopilot_pick_place(c)
            await _check_pause_and_resume(c)
            await _check_scene_and_camera(c)
            await _check_a_paused_run_is_frozen(c)
            await _check_autopilot_other_tasks(c)
            await _check_agent_mode(c)
            await _check_manual_control(c)
            await c.call("sim.close")
    finally:
        server.close()
        await server.wait_closed()

    print("\nPASS  test_daemon_ws")


def test_daemon_ws():
    asyncio.run(_run())


if __name__ == "__main__":
    try:
        test_daemon_ws()
        sys.exit(0)
    except Exception as e:  # noqa: BLE001
        print(f"\nFAIL  {type(e).__name__}: {e}")
        sys.exit(1)
