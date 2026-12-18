"""High-level motion primitives ("skills") built on the scripted controllers.

A primitive is a small object you call once per control tick:

    prim = Pick("cube")
    prim.start(obs)
    while not prim.done:
        action = prim.step(obs, ik)      # {"joint_positions": ..., "gripper": ...}
        obs, reward, done, info = env.step(action)
    print(prim.result)                   # {"ok": True, "message": "..."}

``SkillExecutor`` runs them by name with JSON-style arguments, which is the
interface planners (including the LLM agent) use. Keeping planners on this
layer means they never emit raw joint angles.

Every primitive reports what really happened. ``Pick`` succeeds only if the
env says both fingers are squeezing the object once it is in the air.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .controllers import (
    FINGERTIP_BELOW_TCP,
    FINGERTIP_CLEARANCE,
    PickPlaceController,
    PoseServo,
    ReachController,
    flat_yaw,
    tool_yaw,
    top_down_quat,
)

CUBE_SIZE = 0.08
TABLE_TOP = 0.42
# Lowest height for the tool centre point: fingertips just clear of the table.
TOOL_FLOOR = TABLE_TOP + FINGERTIP_BELOW_TCP + FINGERTIP_CLEARANCE
# Box the bundled arms can reach with the gripper pointing straight down.
WORKSPACE = {"x": (0.25, 0.72), "y": (-0.32, 0.32), "z": (round(TOOL_FLOOR, 3), 0.85)}

Action = Dict[str, Any]


def _fmt(v) -> List[float]:
    return [round(float(x), 3) for x in v]


def _object_positions(obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
    objects = obs.get("objects") or {"cube": obs["cube_position"]}
    return {k: np.asarray(v, dtype=np.float32) for k, v in objects.items()}


def _in_workspace(pos: np.ndarray, tol: float = 1e-6) -> bool:
    return all(
        WORKSPACE[a][0] - tol <= float(pos[i]) <= WORKSPACE[a][1] + tol for i, a in enumerate("xyz")
    )


class Primitive:
    """Base class. Subclasses set ``done`` and ``result`` when they finish."""

    name = "primitive"

    def __init__(self) -> None:
        self.done = False
        self.result: Dict[str, Any] = {"ok": False, "message": "not started"}
        self._last_action: Optional[Action] = None

    def start(self, obs: Dict[str, Any]) -> None:
        """Called once with the current observation before the first step."""

    def step(self, obs: Dict[str, Any], ik: Callable[..., Any]) -> Action:
        raise NotImplementedError

    def _finish(self, ok: bool, message: str) -> None:
        self.done = True
        self.result = {"ok": bool(ok), "message": message}

    def _hold(self, obs: Dict[str, Any]) -> Action:
        if self._last_action is not None:
            return self._last_action
        return {"joint_positions": np.asarray(obs["joint_positions"], dtype=np.float32),
                "gripper": float(obs.get("gripper", 1.0))}


class MoveTo(Primitive):
    """Move the tool centre point, gripper pointing straight down, to a world position.

    The tool travels in a straight line. ``yaw`` turns the finger axis; leave it
    out to keep the current heading. The gripper keeps doing what it was doing,
    so a held object comes along.
    """

    name = "move_to"

    def __init__(self, position, yaw: Optional[float] = None, tol: float = 0.004,
                 budget: float = 10.0) -> None:
        super().__init__()
        self.position = np.asarray(position, dtype=np.float64).reshape(3)
        self.yaw = yaw
        self.tol = float(tol)
        self.budget = float(budget)       # seconds
        self._servo = PoseServo()
        self._elapsed = 0.0
        self._settled = 0.0
        self._last_time: Optional[float] = None

    def start(self, obs: Dict[str, Any]) -> None:
        if not _in_workspace(self.position):
            self._finish(False, f"position {_fmt(self.position)} is outside the reachable "
                                f"workspace {WORKSPACE}")
            return
        if self.yaw is None:
            self.yaw = tool_yaw(obs["ee_orientation"])
        self._servo.reset(obs["ee_position"], obs["ee_orientation"])

    def step(self, obs: Dict[str, Any], ik: Callable[..., Any]) -> Action:
        if self.done:
            return self._hold(obs)
        now = float(obs.get("time", 0.0))
        dt = (now - self._last_time) if self._last_time is not None else 1.0 / 240.0
        dt = min(0.1, dt) if dt > 0.0 else 1.0 / 240.0
        self._last_time = now
        self._elapsed += dt

        quat = top_down_quat(self.yaw).astype(np.float64)
        pos, q = self._servo.step(self.position, quat, dt)
        joints = np.array(ik(pos, q), dtype=np.float32)
        self._last_action = {"joint_positions": joints, "gripper": float(obs.get("gripper", 1.0))}

        ee = np.asarray(obs["ee_position"], dtype=np.float64)
        err = float(np.linalg.norm(ee - self.position))
        arrived = self._servo.distance_to(self.position) < 1e-6 and err < self.tol
        self._settled = self._settled + dt if arrived else 0.0
        if self._settled >= 0.05:
            self._finish(True, f"tool is at {_fmt(ee)}")
        elif self._elapsed >= self.budget:
            self._finish(False, f"could not reach the position (still {err:.3f} m away); it may be "
                                f"out of reach or blocked")
        return self._last_action


class Reach(Primitive):
    """Lower the open gripper around a named object, lined up with its sides."""

    name = "reach"

    def __init__(self, object_name: str = "cube") -> None:
        super().__init__()
        self.object_name = object_name
        self._ctrl = ReachController(object_name=object_name)

    def start(self, obs: Dict[str, Any]) -> None:
        objects = _object_positions(obs)
        if self.object_name not in objects:
            self._finish(False, f"unknown object '{self.object_name}'; known: {sorted(objects)}")
        elif obs.get("grasped"):
            self._finish(False, f"already holding '{obs.get('grasped_object')}'; place it first")

    def step(self, obs: Dict[str, Any], ik: Callable[..., Any]) -> Action:
        if self.done:
            return self._hold(obs)
        joints, gripper = self._ctrl.step(obs, ik)
        self._last_action = {"joint_positions": joints, "gripper": gripper}
        if self._ctrl.phase == "done":
            if self._ctrl.failed:
                self._finish(False, self._ctrl.message)
            else:
                self._finish(True, f"gripper is open around '{self.object_name}'")
        return self._last_action


class Pick(Primitive):
    """Grasp a named object and lift it clear of whatever it rests on."""

    name = "pick"

    def __init__(self, object_name: str = "cube") -> None:
        super().__init__()
        self.object_name = object_name
        self._ctrl = PickPlaceController(object_name=object_name)

    def start(self, obs: Dict[str, Any]) -> None:
        objects = _object_positions(obs)
        if self.object_name not in objects:
            self._finish(False, f"unknown object '{self.object_name}'; known: {sorted(objects)}")
        elif obs.get("grasped"):
            self._finish(False, f"already holding '{obs.get('grasped_object')}'; place it first")
        else:
            # Lift straight up: use the pick-up spot as the nominal target.
            self._ctrl.target = objects[self.object_name].astype(np.float64)

    def step(self, obs: Dict[str, Any], ik: Callable[..., Any]) -> Action:
        if self.done:
            return self._hold(obs)
        joints, gripper = self._ctrl.step(obs, ik)
        self._last_action = {"joint_positions": joints, "gripper": gripper}
        if self._ctrl.phase == "transfer":
            # Lifted. Report what the fingers are really holding.
            held = obs.get("grasped_object") if obs.get("grasped") else None
            if held == self.object_name:
                self._finish(True, f"holding '{self.object_name}'")
            elif held is None:
                self._finish(False, f"'{self.object_name}' slipped out of the gripper")
            else:
                self._finish(False, f"grabbed '{held}' instead of '{self.object_name}'")
            self._last_action = {"joint_positions": joints, "gripper": 0.0}
        elif self._ctrl.phase == "done":
            self._finish(False, self._ctrl.message or f"could not grasp '{self.object_name}'")
        return self._last_action


class PlaceAt(Primitive):
    """Carry the held object so its center ends at ``position``, then release."""

    name = "place_at"

    def __init__(self, position, yaw: float = 0.0) -> None:
        super().__init__()
        self.position = np.asarray(position, dtype=np.float64).reshape(3)
        self.yaw = float(yaw)
        self._ctrl: Optional[PickPlaceController] = None
        self._object: Optional[str] = None

    def start(self, obs: Dict[str, Any]) -> None:
        if not obs.get("grasped"):
            self._finish(False, "not holding anything; pick an object first")
            return
        # The object's centre sits at the tool centre point, so the same box applies.
        if not _in_workspace(self.position):
            self._finish(False, f"position {_fmt(self.position)} is outside the reachable "
                                f"workspace {WORKSPACE}")
            return
        self._object = obs.get("grasped_object") or "cube"
        self._ctrl = PickPlaceController(object_name=self._object, target=self.position,
                                         target_yaw=self.yaw)
        self._ctrl.begin_place(obs)

    def step(self, obs: Dict[str, Any], ik: Callable[..., Any]) -> Action:
        if self.done or self._ctrl is None:
            return self._hold(obs)
        joints, gripper = self._ctrl.step(obs, ik)
        self._last_action = {"joint_positions": joints, "gripper": gripper}
        if self._ctrl.phase == "done":
            if self._ctrl.failed:
                self._finish(False, self._ctrl.message)
            else:
                pos = _object_positions(obs).get(self._object, self.position)
                err = float(np.linalg.norm(pos - self.position))
                ok = err < 0.02
                self._finish(ok, f"released '{self._object}' at {_fmt(pos)} "
                                 f"({err * 100:.1f} cm from the requested spot)")
        return self._last_action


class PlaceOn(PlaceAt):
    """Stack the held object on top of another named object."""

    name = "place_on"

    def __init__(self, object_name: str) -> None:
        super().__init__([0.5, 0.0, 0.5])
        self.support = object_name

    def start(self, obs: Dict[str, Any]) -> None:
        objects = _object_positions(obs)
        if self.support not in objects:
            self._finish(False, f"unknown object '{self.support}'; known: {sorted(objects)}")
            return
        if obs.get("grasped_object") == self.support:
            self._finish(False, f"cannot place '{self.support}' on itself")
            return
        self.position = objects[self.support].astype(np.float64) + np.array([0.0, 0.0, CUBE_SIZE])
        orientations = obs.get("object_orientations") or {}
        if self.support in orientations:
            self.yaw = flat_yaw(orientations[self.support])     # square the stack up
        super().start(obs)


class OpenGripper(Primitive):
    """Open the gripper where it is (drops anything held)."""

    name = "open_gripper"

    def __init__(self, ticks: int = 240) -> None:
        super().__init__()
        self._left = int(ticks)

    def step(self, obs: Dict[str, Any], ik: Callable[..., Any]) -> Action:
        self._left -= 1
        self._last_action = {"joint_positions": np.asarray(obs["joint_positions"], dtype=np.float32),
                             "gripper": 1.0}
        if self.done:
            return self._last_action
        opened = float(obs.get("gripper_opening", 1.0)) > 0.10 and not obs.get("grasped")
        if opened or self._left <= 0:
            self._finish(True, "gripper open")
        return self._last_action


# name -> factory taking the JSON arguments
SKILLS: Dict[str, Callable[[Dict[str, Any]], Primitive]] = {
    "pick": lambda a: Pick(str(a["object"])),
    "place_at": lambda a: PlaceAt([a["x"], a["y"], a["z"]]),
    "place_on": lambda a: PlaceOn(str(a["object"])),
    "reach": lambda a: Reach(str(a["object"])),
    "move_to": lambda a: MoveTo([a["x"], a["y"], a["z"]]),
    "open_gripper": lambda a: OpenGripper(),
}


def describe_state(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Compact, JSON-friendly world state for planners and logs."""
    def r(v) -> List[float]:
        return [round(float(x), 3) for x in v]

    out: Dict[str, Any] = {
        "tool_position": r(obs["ee_position"]),
        "objects": {k: r(v) for k, v in _object_positions(obs).items()},
        "holding": obs.get("grasped_object") if obs.get("grasped") else None,
        "gripper": "closed" if float(obs.get("gripper", 1.0)) < 0.5 else "open",
    }
    if obs.get("target_position") is not None:
        out["goal_position"] = r(obs["target_position"])
    return out


class SkillExecutor:
    """Runs one named skill at a time across control ticks."""

    def __init__(self, ik: Callable[..., Any]) -> None:
        self.ik = ik
        self.current: Optional[Primitive] = None
        self._hold: Optional[Action] = None

    @property
    def busy(self) -> bool:
        return self.current is not None and not self.current.done

    def start(self, name: str, args: Optional[Dict[str, Any]], obs: Dict[str, Any]) -> Primitive:
        if name not in SKILLS:
            raise KeyError(f"Unknown skill '{name}'. Known: {', '.join(sorted(SKILLS))}")
        prim = SKILLS[name](args or {})
        prim.start(obs)
        self.current = prim
        return prim

    def step(self, obs: Dict[str, Any]) -> Action:
        """Advance the running skill, or hold the last pose when idle."""
        if self.current is not None and not self.current.done:
            self._hold = self.current.step(obs, self.ik)
            return self._hold
        if self._hold is None:
            self._hold = {"joint_positions": np.asarray(obs["joint_positions"], dtype=np.float32),
                          "gripper": float(obs.get("gripper", 1.0))}
        # Idle: keep the arm and the gripper exactly as the last skill left them.
        return self._hold
