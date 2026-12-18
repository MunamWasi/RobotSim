"""Episode recording to JSON Lines, and loading for replay.

File layout (one JSON object per line):

    {"type": "header", "version": 3, "robotsim": "0.4.0", "scenario": ..., "robot_key": ..., "seed": ..., "spec": {...}}
    {"type": "step", "t": 1, "action": {...}, "reward": ..., "done": ..., ...}
    ...
    {"type": "footer", "steps": N, "success": bool, "return": float, "goals": [...], "objects": {...}}

A scenario that was written as data (one from the library, from the scenarios
folder or from any file) is copied into the header as ``spec``, so the
recording still replays after the file has been edited or deleted. A head
that was swapped in is recorded as ``head``.

Replaying the recorded actions on the same scenario + seed reproduces the
episode (see ``python -m robotsim.replay``).
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .protocol import jsonable

# 2: recorded with the physical gripper (RobotSim 0.3).
# 3: RobotSim 0.4. The header carries the scenario itself and the head; where every
#    object is goes down ten times a second, and where it ended up in the footer.
# Older files load, but they will not replay faithfully: the robots and the grasp changed.
RECORDING_VERSION = 3
# Every object's position is written down this often (control steps), and on the last step.
OBJECTS_EVERY = 24


def recording_name(scenario: str, seed: int) -> str:
    """A file name for an episode of a scenario, whatever its key looks like (``my/sort``, a path)."""
    text = str(scenario)
    if text.endswith(".json"):
        text = os.path.splitext(os.path.basename(text))[0]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._") or "scenario"
    return f"{stem}_seed{int(seed):04d}.jsonl"


def _positions(obs: Dict[str, Any]) -> Dict[str, List[float]]:
    return {str(name): [round(float(v), 6) for v in pos] for name, pos in (obs.get("objects") or {}).items()}


def _joint_values(obs: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    return {str(name): {str(k): round(float(v), 6) for k, v in joints.items()}
            for name, joints in (obs.get("joints") or {}).items()}


class EpisodeRecorder:
    def __init__(self, path: str, env, seed: int, extra: Optional[Dict[str, Any]] = None):
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        self.path = path
        self._f = open(path, "w", encoding="utf-8")
        self._steps = 0
        self._return = 0.0
        self._success = False
        self._last: Optional[Dict[str, Any]] = None
        from . import __version__

        scenario = env.scenario
        header = {
            "type": "header",
            "version": RECORDING_VERSION,
            "robotsim": __version__,
            "scenario": scenario.key,
            "robot_key": env.config.robot_key,
            "seed": int(seed),
            "timestep": float(env.config.timestep),
            "sim_substeps": int(env.config.sim_substeps),
            "max_joint_velocity": float(env.config.max_joint_velocity),
            "grip_force": float(env.config.grip_force),
            "grip_speed": float(env.config.grip_speed),
        }
        source = getattr(getattr(scenario, "spec", None), "source", None)
        if isinstance(source, dict):
            header["spec"] = source
        if env.config.head:
            header["head"] = env.config.head
        if env.config.design is not None:
            header["design"] = env.config.design.to_dict()
        if extra:
            header.update(extra)
        self._write(header)

    def _write(self, obj: Dict[str, Any]) -> None:
        self._f.write(json.dumps(jsonable(obj)) + "\n")

    def record(self, action: Dict[str, Any], obs: Dict[str, Any], reward: float, done: bool,
               info: Dict[str, Any]) -> None:
        self._steps += 1
        self._return += float(reward)
        self._success = self._success or bool(info.get("success", False))
        self._last = obs
        # One command works every head: ``tool`` 1 is on, and ``gripper`` is the same thing the other way round.
        if action.get("tool") is not None:
            gripper = 1.0 - min(1.0, max(0.0, float(action["tool"])))
        else:
            gripper = min(1.0, max(0.0, float(action.get("gripper", 1.0))))
        row = {
            "type": "step",
            "t": int(info.get("t", self._steps)),
            "action": {
                "joint_positions": np.asarray(action["joint_positions"], dtype=np.float32),
                "gripper": gripper,
            },
            "reward": float(reward),
            "done": bool(done),
            "ee_position": obs["ee_position"],
            "cube_position": obs["cube_position"],
            "grasped": bool(obs.get("grasped", False)),
        }
        if done or self._steps % OBJECTS_EVERY == 0:
            row["objects"] = _positions(obs)
        self._write(row)

    def close(self) -> None:
        if self._f.closed:
            return
        footer: Dict[str, Any] = {"type": "footer", "steps": self._steps, "success": self._success,
                                  "return": self._return}
        if self._last is not None:
            footer["goals"] = [bool(g.get("met", False)) for g in (self._last.get("goals") or [])]
            footer["objects"] = _positions(self._last)
            footer["joints"] = _joint_values(self._last)
        self._write(footer)
        self._f.close()

    def __enter__(self) -> "EpisodeRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_recording(path: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Return ``(header, steps, footer)``. ``footer`` is None for a truncated file."""
    header: Optional[Dict[str, Any]] = None
    footer: Optional[Dict[str, Any]] = None
    steps: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            kind = row.get("type")
            if kind == "header":
                header = row
            elif kind == "step":
                steps.append(row)
            elif kind == "footer":
                footer = row
    if header is None:
        raise ValueError(f"{path}: not a RobotSim recording (no header line)")
    if int(header.get("version", 0)) > RECORDING_VERSION:
        raise ValueError(f"{path}: recording version {header.get('version')} is newer than this build")
    return header, steps, footer
