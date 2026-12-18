"""Replay a recorded episode.

    python -m robotsim.replay runs/ep_000.jsonl            # watch it in the GUI
    python -m robotsim.replay runs/ep_000.jsonl --headless # just verify it

The recorded actions are re-applied to a fresh env with the same scenario and
seed, and what happens is compared with the recording: where every object is
along the way, where it all ends up, and which goals are met.

A recording of a scenario that was written as data carries the scenario
itself, so it replays even if the file has changed since.
"""
from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, Optional

import numpy as np

from .env import RobotEnv, EnvConfig
from .recording import load_recording


def _scenario(header: Dict[str, Any]) -> Any:
    """The scenario a recording was made on: the copy it carries, else the one its key names."""
    if isinstance(header.get("spec"), dict):
        from .build import from_data
        return from_data(header["spec"], key=str(header.get("scenario") or "inline"))
    return header["scenario"]


def _apart(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """The largest distance between the same object in two snapshots (m)."""
    worst = 0.0
    for name, pos in a.items():
        if name in b:
            worst = max(worst, float(np.linalg.norm(np.asarray(pos, dtype=np.float64)
                                                    - np.asarray(b[name], dtype=np.float64))))
    return worst


def replay(path: str, gui: bool = False, realtime: bool = False) -> Dict[str, Any]:
    header, steps, footer = load_recording(path)
    cfg = EnvConfig(
        gui=gui,
        realtime=realtime,
        scenario=_scenario(header),
        robot_key=header.get("robot_key", "six_axis_arm"),
        timestep=float(header.get("timestep", 1.0 / 240.0)),
        sim_substeps=int(header.get("sim_substeps", 1)),
        max_joint_velocity=float(header.get("max_joint_velocity", 2.5)),
        head=header.get("head") or None,
    )
    if "grip_force" in header:
        cfg.grip_force = float(header["grip_force"])
    if "grip_speed" in header:
        cfg.grip_speed = float(header["grip_speed"])
    if isinstance(header.get("design"), dict):
        from .design import RobotDesign
        cfg.design = RobotDesign.from_dict(header["design"])
    env = RobotEnv(cfg)
    goals: Optional[list] = None
    try:
        obs = env.reset(seed=int(header["seed"]))
        max_dev = 0.0
        max_object_dev = 0.0
        success = False
        done = False
        n = 0
        for row in steps:
            obs, _reward, done, info = env.step(row["action"])
            n += 1
            success = success or bool(info.get("success", False))
            dev = float(np.linalg.norm(
                np.asarray(obs["cube_position"], dtype=np.float64)
                - np.asarray(row["cube_position"], dtype=np.float64)
            ))
            max_dev = max(max_dev, dev)
            if row.get("objects"):
                max_object_dev = max(max_object_dev, _apart(row["objects"], obs["objects"]))
            if done:
                break
        goals = [bool(g.get("met", False)) for g in (obs.get("goals") or [])]
        if footer is not None and footer.get("objects") and n == len(steps):
            max_object_dev = max(max_object_dev, _apart(footer["objects"], obs["objects"]))
    finally:
        env.close()

    recorded_goals = None if footer is None else footer.get("goals")
    return {
        "path": path,
        "recorded_with": header.get("robotsim"),
        "scenario": header["scenario"],
        "seed": int(header["seed"]),
        "steps": n,
        "done": bool(done),
        "success": bool(success),
        "recorded_success": None if footer is None else bool(footer.get("success", False)),
        "goals": goals,
        "recorded_goals": recorded_goals,
        "max_cube_deviation": max_dev,
        "max_object_deviation": max(max_dev, max_object_dev),
    }


def matches(result: Dict[str, Any], tolerance: float = 1e-3) -> bool:
    """Did the replay go the way the recording says it went?"""
    if result["max_object_deviation"] > tolerance:
        return False
    if result["recorded_success"] is not None and result["recorded_success"] != result["success"]:
        return False
    if result["recorded_goals"] is not None and list(result["recorded_goals"]) != list(result["goals"] or []):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay a RobotSim episode recording")
    ap.add_argument("path", type=str)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--realtime", action="store_true", help="Slow GUI playback to real time")
    ap.add_argument("--tolerance", type=float, default=1e-3,
                    help="How far (m) any object may be from where the recording has it before reporting a mismatch")
    args = ap.parse_args()

    r = replay(args.path, gui=not args.headless, realtime=args.realtime)
    print(f"replayed {r['steps']} steps of {r['scenario']} (seed {r['seed']}): "
          f"success={r['success']} max_object_deviation={r['max_object_deviation']:.6f} m")
    if not matches(r, args.tolerance):
        print("MISMATCH: replay diverged from the recording")
        from . import __version__
        if r["recorded_with"] != __version__:
            print(f"(recorded with RobotSim {r['recorded_with'] or 'before 0.3'}, this is {__version__}: "
                  "recordings only replay exactly on the version that made them)")
        sys.exit(1)


if __name__ == "__main__":
    main()
