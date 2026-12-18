"""Scenarios made from data: a scenario file, a dict, or the bundled library.

:class:`SpecScenario` turns a checked :class:`~robotsim.spec.ScenarioSpec`
into a running task: it mounts the robot the file asks for, puts every object
where the file says, and scores the episode by the file's goals. It plugs
into everything that takes a scenario (the runner, the benchmark, the daemon
and Studio) under a key:

* the name of a bundled scenario, such as ``sort_bolts``;
* ``my/<name>`` for ``scenarios/<name>.json`` in the project folder;
* the path of any scenario file.

A file is read again every time its scenario is reset, so editing it and
pressing Reset is the whole loop.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import goals as goal_lib
from . import spec as spec_lib
from .design import RobotDesign
from .geometry import quat_from_rpy, quat_multiply, quat_to_matrix
from .scenarios import Scenario, add_scenario_lister, add_scenario_resolver
from .spec import ObjectSpec, ScenarioSpec, SpecError, TABLE_TOP

LIBRARY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "library")
USER_PREFIX = "my/"
SETTLE_TIME = 2.0


def user_scenarios_dir() -> str:
    """Where your own scenario files live: ``$ROBOTSIM_SCENARIOS``, or ``scenarios/`` in the project folder."""
    override = os.getenv("ROBOTSIM_SCENARIOS")
    if override:
        return os.path.abspath(override)
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scenarios")


def safe_name(name: str) -> bool:
    """Is this the plain name of a file in the scenarios folder (and not a way out of it)?"""
    return bool(name) and not name.startswith(".") and os.path.basename(name) == name \
        and "/" not in name and "\\" not in name


def _yaw_of(quat: Sequence[float]) -> float:
    R = quat_to_matrix(quat)
    return float(math.atan2(R[1, 0], R[0, 0]))


class SpecScenario(Scenario):
    """A scenario that was written as data."""

    spawns_cube = False
    settle_time = SETTLE_TIME
    random_yaw = False

    def __init__(self, spec: ScenarioSpec, key: Optional[str] = None, path: Optional[str] = None,
                 group: Optional[str] = None) -> None:
        self.spec = spec
        self.key = key or "inline"
        self.path = path
        self.display_name = spec.name
        self.description = spec.description
        self.instruction = spec.instruction
        self.group = group or spec.group or "Scenarios"
        self.table_material = spec.table
        self.gravity = tuple(spec.gravity)
        self.focus = spec.focus
        self.uses_gripper = bool(spec.robot.make_head().switch)
        self.max_steps = int(round(spec.time_limit * 240.0))
        self.memory: Dict[Any, Any] = {}
        self.spawned: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}     # where each thing was put, before settling
        self._held_steps = 0
        self._broken: Optional[str] = None
        self._status: List[Dict[str, Any]] = []
        self._status_at = -1
        self._keep: List[Dict[str, Any]] = []

    # ---- the scenario interface ----
    def fresh(self) -> "SpecScenario":
        spec = self.spec
        if self.path is not None:
            # Read the file again, so an edit shows up on the next reset. A file
            # that has since been broken raises SpecError with what is wrong.
            spec = spec_lib.load(self.path)
        return SpecScenario(spec, key=self.key, path=self.path, group=self.group if not spec.group else None)

    def robot_design(self) -> RobotDesign:
        return self.spec.robot

    @property
    def has_autopilot(self) -> bool:
        return self.autopilot()[0]

    def autopilot(self, head: Any = None) -> Tuple[bool, str]:
        """Can the autopilot attempt this scenario, with ``head`` mounted in place of its own? ``(yes or no, why not)``."""
        from .autopilot import can_plan
        return can_plan(self.spec, head=head)

    def make_controller(self, head: Any = None, **kwargs):
        from .autopilot import TaskController
        return TaskController(self.spec, head=head, **kwargs)

    def setup(self, env, rng: np.random.Generator) -> None:
        spec = self.spec
        spec.register_materials()
        self.max_steps = int(round(spec.time_limit / env.control_dt))
        self.memory = {}
        self.spawned = {}
        self._held_steps = 0
        self._broken = None
        self._status_at = -1
        layouts: Dict[str, List[Tuple[float, float, float, bool]]] = {}
        waiting: Dict[str, List[ObjectSpec]] = {}
        for o in spec.objects:
            if o.place[0] == "in" and o.place[2] is None:
                waiting.setdefault(o.place[1], []).append(o)
        taken: List[Tuple[float, float, float]] = []            # (x, y, radius) of what stands on the table
        for o in spec.objects:
            plan = o.plan()
            yaw = float(rng.uniform(-math.pi, math.pi)) if o.yaw == "random" else float(o.yaw)
            quat = quat_from_rpy(*o.rotation) if o.rotation is not None else quat_from_rpy(0.0, 0.0, yaw)
            kind = o.place[0]
            on_surface = True
            if kind == "point":
                position = [float(o.place[1]), float(o.place[2]), float(o.place[3])]
                on_surface = False
            elif kind == "table":
                x, y = float(o.place[1]), float(o.place[2])
                position = [x, y, self._surface_at(env, x, y)]
                taken.append((x, y, plan.footprint()))
            elif kind == "random":
                x, y = self._free_spot(rng, o.place[1:5], plan.footprint(), taken)
                position = [x, y, self._surface_at(env, x, y)]
                taken.append((x, y, plan.footprint()))
            elif kind == "on":
                parent = env.things[o.place[1]]
                ppos, porn = env.object_pose(o.place[1])
                low, high = parent.plan.bounds()
                top = float(parent.plan.top) if parent.plan.top is not None else float(high[2])
                offset = quat_to_matrix(porn) @ np.array([float(o.place[2]), float(o.place[3]), top])
                position = [float(ppos[0] + offset[0]), float(ppos[1] + offset[1]), float(ppos[2] + offset[2])]
                if o.rotation is None:
                    quat = quat_from_rpy(0.0, 0.0, _yaw_of(porn) + yaw)
            else:                                                   # in
                parent = env.things[o.place[1]]
                cavity = parent.plan.cavity
                frame_pos, frame_orn = env.part_pose(o.place[1], cavity.part)
                dx, dy, dz, turned = o.place[2], o.place[3], 0.0, False
                if dx is None:
                    if o.place[1] not in layouts:
                        group = waiting[o.place[1]]
                        layout = spec_lib.arrange(cavity.size, [g.plan().size() for g in group],
                                                  closed=not cavity.open_top)
                        if layout is None:                          # one thing alone always has a spot
                            layout = [(0.0, 0.0, 0.0, False)] * len(group)
                        layouts[o.place[1]] = layout
                    index = [g.name for g in waiting[o.place[1]]].index(o.name)
                    dx, dy, dz, turned = layouts[o.place[1]][index]
                mid_x = (cavity.low[0] + cavity.high[0]) / 2
                mid_y = (cavity.low[1] + cavity.high[1]) / 2
                local = np.array([mid_x + float(dx), mid_y + float(dy), cavity.low[2] + float(dz)])
                world = np.asarray(frame_pos, dtype=np.float64) + quat_to_matrix(frame_orn) @ local
                position = [float(world[0]), float(world[1]), float(world[2])]
                if o.rotation is None:
                    quat = quat_from_rpy(0.0, 0.0, _yaw_of(frame_orn) + yaw + (math.pi / 2 if turned else 0.0))
            thing = env.add_thing(o.name, plan, position, rotation=quat, on_surface=on_surface)
            thing.group = o.place[1] if kind in ("in", "on") else ""
            self.spawned[o.name] = env.object_pose(o.name)
        self._keep = list(spec.keep)

    # ---- placing ----
    @staticmethod
    def _surface_at(env, x: float, y: float) -> float:
        """The height something put "on the table" at (x, y) stands at: the table, or a mat that lies there."""
        height = TABLE_TOP
        for name, thing in env.things.items():
            if thing.plan.type != "mat":
                continue
            pos, orn = env.object_pose(name)
            local = quat_to_matrix(orn).T @ (np.array([x, y, pos[2]]) - pos)
            sx, sy, sz = thing.plan.size()
            if abs(local[0]) <= sx / 2 and abs(local[1]) <= sy / 2:
                height = max(height, float(pos[2] + sz / 2))
        return height

    @staticmethod
    def _free_spot(rng: np.random.Generator, region: Sequence[float], radius: float,
                   taken: Sequence[Tuple[float, float, float]]) -> Tuple[float, float]:
        """A random spot in the region that is clear of what already stands on the table."""
        x_lo, x_hi, y_lo, y_hi = (float(v) for v in region)
        best, best_room = (0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)), -1e9
        for _ in range(400):
            x, y = float(rng.uniform(x_lo, x_hi)), float(rng.uniform(y_lo, y_hi))
            room = min([math.hypot(x - tx, y - ty) - tr - radius for tx, ty, tr in taken] + [1.0])
            room = min(room, math.hypot(x, y) - 0.22 - radius)       # clear of the robot's base
            if room >= 0.012:
                return x, y
            if room > best_room:
                best, best_room = (x, y), room
        return best

    # ---- scoring ----
    def goal_status(self, env) -> List[Dict[str, Any]]:
        if self._status_at != env._steps or not self._status:
            self._status = goal_lib.status(env, self.spec.goals, self.memory)
            self._status_at = env._steps
        return self._status

    def reward_done(self, env, obs: Dict[str, Any], t: int):
        status = obs.get("goals")
        if status is None:
            status = self.goal_status(env)
        total = len(status)
        met = sum(1 for g in status if g["met"])
        all_met = total > 0 and met == total
        self._held_steps = self._held_steps + 1 if all_met else 0
        if self._keep and self._broken is None:
            for rule in goal_lib.status(env, self._keep, self.memory):
                if not rule["met"]:
                    self._broken = rule["text"]
                    break
        failed = self._broken is not None
        success = all_met and not failed and self._held_steps * env.control_dt >= float(self.spec.hold)
        done = success or failed or t >= self.max_steps
        info: Dict[str, Any] = {"success": bool(success), "goals_met": met, "goals_total": total}
        if failed:
            info["broken_rule"] = self._broken
        return (met / total - 1.0) if total else 0.0, done, info

    def describe(self) -> Dict[str, Any]:
        """What the scenario is, for lists and for agents (plain data)."""
        spec = self.spec
        return {
            "key": self.key, "name": spec.name, "description": spec.description, "instruction": spec.instruction,
            "group": self.group, "file": self.path,
            "robot": spec.robot.to_dict(),
            "objects": len(spec.objects),
            "goals": [goal_lib.goal_text(g) for g in spec.goals],
            "rules": [goal_lib.goal_text(g) for g in spec.keep],
            "time_limit": spec.time_limit,
        }


# ------------------------------------------------------------------ finding --
def from_data(data: Any, key: str = "inline", source: str = "") -> SpecScenario:
    """A scenario from a dict or a JSON string. Raises :class:`~robotsim.spec.SpecError` if it has problems."""
    return SpecScenario(spec_lib.parse(data, source), key=key)


def from_file(path: str, key: Optional[str] = None, group: Optional[str] = None) -> SpecScenario:
    """A scenario from a file. It is read again on every reset."""
    path = os.path.abspath(path)
    return SpecScenario(spec_lib.load(path), key=key or path, path=path, group=group)


def library_keys() -> List[str]:
    if not os.path.isdir(LIBRARY_DIR):
        return []
    return sorted(name[:-5] for name in os.listdir(LIBRARY_DIR) if name.endswith(".json"))


_LIBRARY: Dict[str, Tuple[float, SpecScenario]] = {}


def library_scenario(key: str) -> Optional[SpecScenario]:
    path = os.path.join(LIBRARY_DIR, f"{key}.json")
    if not os.path.isfile(path):
        return None
    stamp = os.path.getmtime(path)
    cached = _LIBRARY.get(key)
    if cached is None or cached[0] != stamp:
        _LIBRARY[key] = (stamp, from_file(path, key=key))
    return _LIBRARY[key][1]


def library_scenarios() -> List[SpecScenario]:
    """The bundled scenarios, in the order Studio lists them."""
    found = [library_scenario(key) for key in library_keys()]
    order = {group: i for i, group in enumerate(LIBRARY_GROUPS)}
    return sorted((s for s in found if s is not None),
                  key=lambda s: (order.get(s.group, len(order)), s.spec.source.get("order", 50), s.display_name))


# The order of the groups in Studio's scenario list.
LIBRARY_GROUPS = ("Pick and place", "Sorting", "Stacking and building", "Hardware", "Fixtures", "Pushing",
                  "Welding", "Physics", "Robot design")


_STAMP: List[Any] = [0.0, "", ""]


def user_scenarios_stamp(max_age: float = 1.0) -> str:
    """A short text that changes when a file in the scenarios folder is added, changed or removed.

    The folder is looked at no more than once in ``max_age`` seconds, so
    this can be asked for on every screen refresh.
    """
    import hashlib
    import time
    folder = user_scenarios_dir()
    now = time.monotonic()
    if _STAMP[2] == folder and now - _STAMP[0] < max_age:
        return _STAMP[1]
    seen = []
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".json"):
                continue
            try:
                stat = os.stat(os.path.join(folder, name))
            except OSError:
                continue
            seen.append(f"{name}:{stat.st_mtime_ns}:{stat.st_size}")
    _STAMP[:] = [now, hashlib.sha1("|".join(seen).encode("utf-8")).hexdigest()[:12], folder]
    return _STAMP[1]


def user_scenario_files() -> List[Tuple[str, str]]:
    """``(key, path)`` for every file in the user's scenarios folder."""
    folder = user_scenarios_dir()
    if not os.path.isdir(folder):
        return []
    return [(USER_PREFIX + name[:-5], os.path.join(folder, name))
            for name in sorted(os.listdir(folder)) if name.endswith(".json")]


_DESCRIBED: Dict[str, Tuple[Tuple[int, int], Dict[str, Any]]] = {}


def describe_user_scenarios() -> List[Dict[str, Any]]:
    """Your own scenario files, each with whether it loads and, if not, what is wrong with it.

    A file is read and checked again only when it has changed, so this can
    be asked for as often as a list on screen is refreshed.
    """
    out = []
    seen = set()
    for key, path in user_scenario_files():
        seen.add(path)
        try:
            stat = os.stat(path)
            stamp = (int(stat.st_mtime_ns), int(stat.st_size))
        except OSError:
            stamp = (-1, -1)
        kept = _DESCRIBED.get(path)
        if kept is None or kept[0] != stamp:
            kept = _DESCRIBED[path] = (stamp, _describe_user_scenario(key, path, stamp[0] / 1e9))
        out.append(dict(kept[1]))
    for path in [q for q in _DESCRIBED if q not in seen]:
        del _DESCRIBED[path]
    return out


def _describe_user_scenario(key: str, path: str, modified: float) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"key": key, "file": path, "group": "Your scenarios", "modified": modified}
    name = os.path.basename(path)[:-5]
    # A file that does not load has no head to name: the list must not say "gripper" for it.
    blank = dict(display_name=name, description="", instruction="", uses_gripper=False, max_steps=0,
                 autopilot=False, head=None, arm=None)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            parsed, problems = spec_lib.validate(fh.read(), source=path)
    except (OSError, UnicodeDecodeError) as exc:
        entry.update(blank, ok=False, problems=[{"path": "", "level": "error", "message": str(exc), "hint": ""}])
        return entry
    entry["problems"] = [q.to_dict() for q in problems]
    entry["ok"] = parsed is not None
    if parsed is None:
        entry.update(blank)
    else:
        scenario = SpecScenario(parsed, key=key, path=path, group="Your scenarios")
        from .scenarios import describe_scenario
        entry.update(describe_scenario(scenario))
        entry["group"] = "Your scenarios"
    return entry


def resolve(name: str) -> Optional[Scenario]:
    """Find a scenario by a library key, ``my/<name>``, or a file path."""
    text = str(name)
    if text.startswith(USER_PREFIX):
        if not safe_name(text[len(USER_PREFIX):]):
            return None
        path = os.path.join(user_scenarios_dir(), text[len(USER_PREFIX):] + ".json")
        if os.path.isfile(path):
            return from_file(path, key=text, group="Your scenarios")
        return None
    if text.endswith(".json") or os.sep in text or "/" in text:
        if os.path.isfile(text):
            return from_file(text)
        return None
    return library_scenario(text)


add_scenario_resolver(resolve)
add_scenario_lister(library_scenarios)

__all__: Sequence[str] = (
    "SpecScenario", "from_data", "from_file", "library_keys", "library_scenario", "library_scenarios",
    "user_scenarios_dir", "user_scenario_files", "describe_user_scenarios", "resolve", "SpecError", "safe_name",
    "user_scenarios_stamp",
)
