"""Scenario files: a whole task written down as data.

A scenario says which robot is used, what is on the table and what has to be
true at the end. It is plain JSON (or the same thing as a Python dict), so a
person can read it, a program can generate it, and a language model can write
it from a sentence:

    {
      "name": "Bolts into the bin",
      "robot": {"head": "magnet"},
      "objects": [
        {"type": "bin", "name": "bin", "at": [0.5, -0.22]},
        {"type": "bolt", "count": 3, "at": "random"}
      ],
      "goals": [{"type": "inside", "object": "bolt*", "container": "bin"}]
    }

:func:`validate` checks a scenario without running anything. Every problem
comes back with the place it was found (``objects[1].size``), what is wrong and
what to write instead, so whoever wrote the file can fix it in one go. Errors
stop the scenario from loading; warnings point at things that will load but
probably not do what was meant (a part too heavy for the seal, a goal the
head cannot reach).

Units: metres, kilograms, seconds, degrees. Positions are measured from the
robot's base: x forward, y to the robot's left, z up. The table top is at
z = 0.42.
"""
from __future__ import annotations

import dataclasses
import difflib
import fnmatch
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import catalog, command, goals as goal_lib
from .design import RobotDesign, joint_index, stock_joint_table
from .geometry import IDENTITY, quat_from_rpy
from .heads import HEAD_ALIASES, HEAD_TYPES, head_key, make_head
from .heads import hold_warning, tuned_to_hold
from .heads import can_hold as head_can_hold
from .materials import (Material, get_material, has_material, in_catalog, list_materials, material_key, parse_color,
                        color_names, register_material)
from .robots import list_robot_specs
from .things import BodyPlan


FORMAT = "0.4"
TABLE_TOP = 0.42
TABLE_X = (-0.30, 1.20)
TABLE_Y = (-0.60, 0.60)
# Where random things are put: every bundled arm reaches all of it with any head pointing down.
WORKSPACE = (0.36, 0.66, -0.24, 0.24)
REACH = 0.80                     # further from the base than this, no bundled arm reaches the table
# Where every bundled arm gets with the tool pointing down, as measured (tests/test_sdk.py checks it).
REACH_NOTE = ("With the tool pointing down, every bundled arm reaches x 0.25 to 0.75 for |y| up to 0.25, and "
              "less toward the corners: x 0.20 to 0.65 at |y| = 0.45.")
REACH_HIGH = ("Higher up the reach is shorter: 40 cm above the table it ends at x = 0.68 for |y| up to 0.25, "
              "60 cm above at x = 0.48, and above that not every arm gets at all.")
GRAVITY = {"earth": 9.81, "moon": 1.62, "mars": 3.71, "jupiter": 24.79, "zero": 0.0, "none": 0.0}
RESERVED_NAMES = ("table", "floor", "robot", "tool", "world", "random")
MAX_OBJECTS = 80
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

TOP_KEYS = ("robotsim", "name", "description", "instruction", "group", "order", "robot", "world", "materials",
            "objects", "goals", "keep", "time_limit", "hold", "focus", "notes")
OBJECT_KEYS = ("name", "type", "material", "color", "mass", "friction", "restitution", "fixed", "at", "on",
               "in", "offset", "yaw", "rotation", "count", "step", "contents", "note")
ROBOT_KEYS = ("arm", "head", "strength", "speed", "joints")
WORLD_KEYS = ("gravity", "table")
MATERIAL_KEYS = ("like", "title", "density", "friction", "restitution", "rolling", "magnetic", "seal",
                 "weldable", "color", "roughness", "metalness", "opacity", "note")
JOINT_KEYS = ("range", "max_torque", "max_speed")


# ------------------------------------------------------------------ results --
@dataclass
class Problem:
    path: str                    # where: "objects[2].size", "goals[0].container", "" for the whole file
    message: str                 # what is wrong
    hint: str = ""               # what to write instead
    level: str = "error"         # "error" stops the scenario loading; "warning" does not

    def to_dict(self) -> Dict[str, str]:
        return {"path": self.path, "level": self.level, "message": self.message, "hint": self.hint}

    def __str__(self) -> str:
        where = f"{self.path}: " if self.path else ""
        hint = f" {self.hint}" if self.hint else ""
        return f"{self.level}: {where}{self.message}{hint}"


class SpecError(ValueError):
    """A scenario that cannot be loaded. ``problems`` says why, one entry per problem."""

    def __init__(self, problems: Sequence[Problem], source: str = "") -> None:
        self.problems = list(problems)
        self.source = source
        errors = [q for q in self.problems if q.level == "error"]
        head = f"{source}: " if source else ""
        lines = [f"{head}{len(errors)} problem{'s' if len(errors) != 1 else ''} in the scenario"]
        lines += [f"  {q}" for q in errors]
        super().__init__("\n".join(lines))


@dataclass
class ObjectSpec:
    name: str
    type: str
    args: Dict[str, Any] = field(default_factory=dict)       # the type's own parameters
    material: Optional[str] = None
    color: Any = None
    mass: Optional[float] = None
    friction: Optional[float] = None
    restitution: Optional[float] = None
    fixed: Optional[bool] = None
    # ("table", x, y) | ("point", x, y, z) | ("random", x_lo, x_hi, y_lo, y_hi)
    # | ("on", parent, dx, dy) | ("in", parent, dx, dy) | ("in", parent, None, None) = wherever it fits
    place: Tuple[Any, ...] = ("random",) + WORKSPACE
    yaw: Any = 0.0                                             # radians, or "random"
    rotation: Optional[Tuple[float, float, float]] = None     # roll, pitch, yaw (rad); wins over yaw
    note: str = ""
    path: str = ""                                             # where in the file it was written

    @property
    def parent(self) -> Optional[str]:
        return self.place[1] if self.place[0] in ("on", "in") else None

    def options(self) -> Dict[str, Any]:
        """Keyword arguments for ``catalog.make_plan``."""
        return {"args": dict(self.args), "material": self.material, "color": self.color, "static": self.fixed,
                "mass": self.mass, "friction": self.friction, "restitution": self.restitution}

    def plan(self) -> BodyPlan:
        return catalog.make_plan(self.type, **self.options())


@dataclass
class ScenarioSpec:
    name: str = "Untitled scenario"
    description: str = ""
    instruction: str = ""
    group: str = ""
    robot: RobotDesign = field(default_factory=RobotDesign)
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)
    table: str = "laminate"
    materials: Dict[str, Material] = field(default_factory=dict)
    objects: List[ObjectSpec] = field(default_factory=list)   # in the order they have to be built
    goals: List[Dict[str, Any]] = field(default_factory=list)
    keep: List[Dict[str, Any]] = field(default_factory=list)
    time_limit: float = 60.0
    hold: float = 0.5
    focus: Optional[str] = None
    notes: str = ""
    source: Dict[str, Any] = field(default_factory=dict)      # the data it was read from, as written

    def object(self, name: str) -> Optional[ObjectSpec]:
        return next((o for o in self.objects if o.name == name), None)

    def lie(self, name: str) -> Tuple[float, float, float, float]:
        """How a thing is turned from the way it is made, as it is put into the scene (a quaternion)."""
        o = self.object(name)
        if o is None or o.rotation is None:
            return IDENTITY
        return quat_from_rpy(*o.rotation)

    def register_materials(self) -> None:
        """Put this scenario's own materials in place, for as long as it is the one in use."""
        for material in self.materials.values():
            register_material(material, replace=True, scenario=True)

    def to_dict(self) -> Dict[str, Any]:
        """The scenario as it was written (what to save, send or embed in a recording)."""
        return json.loads(json.dumps(self.source))


# ------------------------------------------------------------------ helpers --
def _suggest(word: Any, options: Sequence[str]) -> str:
    close = difflib.get_close_matches(str(word).lower(), [str(o) for o in options], n=1, cutoff=0.6)
    return f"Did you mean '{close[0]}'?" if close else ""


def _listing(options: Sequence[str], limit: int = 14) -> str:
    options = list(options)
    if len(options) <= limit:
        return ", ".join(options)
    return ", ".join(options[:limit]) + f", and {len(options) - limit} more"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _natural(name: str) -> Tuple[Any, ...]:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name))


def _g(value: float) -> str:
    return f"{float(value):g}"


class _Check:
    def __init__(self) -> None:
        self.problems: List[Problem] = []
        # Objects that did not load because of mistakes of their own. A goal that names one is
        # not wrong on that account, and is not reported: one mistake, one message.
        self.lost_names: set = set()
        self.lost_unnamed = False         # ... and one of them has no name that could be told

    def error(self, path: str, message: str, hint: str = "") -> None:
        self.problems.append(Problem(path, message, hint, "error"))

    def warn(self, path: str, message: str, hint: str = "") -> None:
        self.problems.append(Problem(path, message, hint, "warning"))

    @property
    def failed(self) -> bool:
        return any(q.level == "error" for q in self.problems)

    def keys(self, path: str, data: Dict[str, Any], allowed: Sequence[str], what: str) -> None:
        for key in data:
            if key not in allowed and not str(key).startswith("//"):
                where = f"{path}.{key}" if path else str(key)
                self.error(where, f"{what} has no setting called '{key}'.",
                           _suggest(key, allowed) or f"It takes: {_listing(allowed, 30)}.")

    def number(self, path: str, value: Any, low: Optional[float] = None, high: Optional[float] = None,
               what: str = "a number", length: bool = False, integer: bool = False,
               usual: Any = None) -> Optional[float]:
        if not _is_number(value) or (integer and float(value) != int(value)):
            kind = "a whole number" if integer else "a number"
            self.error(path, f"This has to be {kind}, not {json.dumps(value)}.")
            return None
        v = float(value)
        if (low is not None and v < low - 1e-12) or (high is not None and v > high + 1e-12):
            hint = ""
            if length:
                meant = []
                for factor, unit in ((100.0, "cm"), (1000.0, "mm")):
                    scaled = v / factor
                    if (low is None or scaled >= low) and (high is None or scaled <= high):
                        meant.append(f"{_g(scaled)} (that is {_g(v)} {unit})")
                if meant:
                    hint = f"Lengths are in metres. Did you mean {' or '.join(meant)}?"
            if not hint and _is_number(usual):
                hint = f"The default is {_g(usual)}."
            if low is not None and high is not None:
                span = f"between {_g(low)} and {_g(high)}"
            elif low is not None:
                span = f"at least {_g(low)}"
            else:
                span = f"at most {_g(high)}"
            self.error(path, f"{_g(v)} is out of range: {what} has to be {span}.", hint)
            return None
        return int(v) if integer else v

    def vector(self, path: str, value: Any, sizes: Sequence[int], what: str, low: Optional[float] = None,
               high: Optional[float] = None, length: bool = False) -> Optional[List[float]]:
        if not isinstance(value, (list, tuple)) or len(value) not in sizes:
            shape = " or ".join(f"{n} numbers" for n in sizes)
            self.error(path, f"{what} has to be a list of {shape}, not {json.dumps(value)}.")
            return None
        out = []
        for i, item in enumerate(value):
            v = self.number(f"{path}[{i}]", item, low, high, what, length=length)
            if v is None:
                return None
            out.append(float(v))
        return out

    def text(self, path: str, value: Any, limit: int = 2000) -> Optional[str]:
        if not isinstance(value, str):
            self.error(path, f"This has to be text, not {json.dumps(value)}.")
            return None
        if len(value) > limit:
            self.error(path, f"This is {len(value)} characters long; keep it under {limit}.")
            return None
        return value

    def flag(self, path: str, value: Any) -> Optional[bool]:
        if not isinstance(value, bool):
            self.error(path, f"This has to be true or false, not {json.dumps(value)}.")
            return None
        return value


# ---------------------------------------------------------------- materials --
def _material_names(custom: Sequence[str]) -> List[str]:
    return [m.key for m in list_materials() if m.key not in custom] + list(custom)


def _check_material(c: _Check, path: str, value: Any, custom: Dict[str, Material]) -> Optional[str]:
    if not isinstance(value, str):
        c.error(path, f"A material is given by its name, not {json.dumps(value)}.",
                f"Materials: {_listing(_material_names(list(custom)), 20)}.")
        return None
    key = material_key(value)
    if key in custom or in_catalog(key):               # not one that another scenario defined for itself
        return key
    names = _material_names(list(custom))
    c.error(path, f"There is no material called '{value}'.",
            (_suggest(key, names) + " " if _suggest(key, names) else "")
            + f"Materials: {_listing(names, 20)}. Your own go under \"materials\" at the top of the file.")
    return None


def _check_color(c: _Check, path: str, value: Any) -> Any:
    if parse_color(value) is None:
        c.error(path, f"{json.dumps(value)} is not a colour.",
                f"Use a name ({', '.join(color_names())}), \"#rrggbb\", or three numbers from 0 to 1.")
        return None
    return value


def _materials(c: _Check, data: Any) -> Dict[str, Material]:
    out: Dict[str, Material] = {}
    if data is None:
        return out
    if not isinstance(data, dict):
        c.error("materials", "This has to be an object: a name for each material, and its properties.",
                'For example: {"teflon": {"like": "plastic", "friction": 0.2}}')
        return out
    for name, raw in data.items():
        path = f"materials.{name}"
        if not isinstance(name, str) or not _NAME.match(name):
            c.error(path, "A material's name is lower case letters, digits and underscores, starting with a letter.")
            continue
        if not isinstance(raw, dict):
            c.error(path, "A material is an object with its properties.",
                    'For example: {"like": "plastic", "friction": 0.2}')
            continue
        c.keys(path, raw, MATERIAL_KEYS, "A material")
        like = raw.get("like")
        if in_catalog(name):
            c.error(path, f"'{name}' is a built-in material and cannot be redefined.",
                    f"Give yours another name and start from it: \"{name}_2\": {{\"like\": \"{name}\", ...}}")
            continue
        base = get_material("plastic")
        if like is not None:
            if isinstance(like, str) and material_key(like) in out:
                base = out[material_key(like)]
            elif isinstance(like, str) and in_catalog(like):
                base = get_material(like)
            else:
                known = sorted(m.key for m in list_materials()) + list(out)
                c.error(f"{path}.like", f"There is no material called {json.dumps(like)} to start from.",
                        _suggest(like, known) or f"Materials: {_listing(known, 20)}.")
                continue
        changes: Dict[str, Any] = {}
        ok = True
        for key, low, high, what in (
            ("density", 1.0, 25000.0, "density (kg per cubic metre)"),
            ("friction", 0.0, 1.5, "a friction factor"),
            ("restitution", 0.0, 0.98, "a bounce factor"),
            ("rolling", 0.0, 0.5, "rolling resistance"),
            ("seal", 0.0, 1.0, "how well a suction cup seals"),
            ("roughness", 0.0, 1.0, "roughness"),
            ("metalness", 0.0, 1.0, "metalness"),
            ("opacity", 0.05, 1.0, "opacity"),
        ):
            if raw.get(key) is None:
                continue
            before = len(c.problems)
            value = c.number(f"{path}.{key}", raw[key], low, high, what)
            if value is None:
                ok = False
                if key == "density" and _is_number(raw[key]) and 0 < float(raw[key]) < 1.0 * 30:
                    c.problems[before].hint = (f"Density is in kilograms per cubic metre (water is 1000). "
                                               f"Did you mean {_g(float(raw[key]) * 1000)}?")
                continue
            if key == "density" and value < 30:
                c.warn(f"{path}.density", f"A density of {_g(value)} kg per cubic metre is lighter than foam.",
                       f"Density is in kilograms per cubic metre (water is 1000). Did you mean {_g(value * 1000)}?")
            changes[key] = float(value)
        for key in ("magnetic", "weldable"):
            if raw.get(key) is not None:
                value = c.flag(f"{path}.{key}", raw[key])
                if value is None:
                    ok = False
                else:
                    changes[key] = value
        if raw.get("color") is not None:
            if _check_color(c, f"{path}.color", raw["color"]) is None:
                ok = False
            else:
                changes["color"] = parse_color(raw["color"])
        for key in ("title", "note"):
            if raw.get(key) is not None:
                value = c.text(f"{path}.{key}", raw[key], 200)
                if value is None:
                    ok = False
                else:
                    changes[key] = value
        if not ok:
            continue
        changes.setdefault("title", name.replace("_", " ").capitalize())
        if "note" not in changes:
            changes["note"] = f"Like {base.title.lower()}, with changes."
        out[name] = dataclasses.replace(base, key=name, **changes)
    return out


# -------------------------------------------------------------------- robot --
def _assets_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")


def _check_params(c: _Check, path: str, raw: Dict[str, Any], params: Sequence[catalog.Param], what: str,
                  custom: Dict[str, Material], skip: Sequence[str] = ()) -> Dict[str, Any]:
    """Check the settings of a catalog type or a head against its parameter list."""
    out: Dict[str, Any] = {}
    by_name = {q.name: q for q in params}
    for key, value in raw.items():
        if key in skip or key not in by_name:
            continue
        q = by_name[key]
        where = f"{path}.{key}"
        if value is None:
            continue
        if q.kind == "length":
            v = c.number(where, value, q.low, q.high, f"{key} of {what}", length=True, usual=q.default)
        elif q.kind in ("number", "mass", "angle"):
            v = c.number(where, value, q.low, q.high, f"{key} of {what}", usual=q.default)
        elif q.kind == "integer":
            v = c.number(where, value, q.low, q.high, f"{key} of {what}", integer=True, usual=q.default)
        elif q.kind == "boolean":
            v = c.flag(where, value)
        elif q.kind == "choice":
            v = value if value in q.choices else None
            if v is None:
                c.error(where, f"{json.dumps(value)} is not one of the choices for {key}.",
                        _suggest(value, q.choices) or f"Choices: {', '.join(q.choices)}.")
        elif q.kind in ("size3", "size2"):
            n = 3 if q.kind == "size3" else 2
            if _is_number(value):
                v = c.number(where, value, q.low, q.high, f"{key} of {what}", length=True)
                if v is not None:
                    v = [float(v)] * n
            else:
                labels = "[x, y, z]" if n == 3 else "[x, y]"
                v = c.vector(where, value, (n,), f"{key} of {what} ({labels}, or one number)", q.low, q.high,
                             length=True)
        elif q.kind in ("size", "measure"):
            # A designation ("M8", "1/4-20", "13 mm") or a length with its unit ("40 mm", "1-1/2 in"): the
            # type's own reader says whether it exists and what to write instead.
            v = None
            try:
                v = q.check(value) if q.check is not None else value
            except ValueError as exc:
                c.error(where, str(getattr(exc, "message", exc)), str(getattr(exc, "hint", "")))
            if v is not None and q.kind == "measure":
                outside = (q.low is not None and v < q.low) or (q.high is not None and v > q.high)
                if isinstance(value, str) and outside and q.low is not None and q.high is not None:
                    # It was written with its unit, so the unit is not the mistake: say the range in plain words.
                    c.error(where, f'"{value}" is out of range: {key} of {what} has to be between '
                                   f"{_plain_length(q.low)} and {_plain_length(q.high)}.",
                            "Leave it out and it gets the usual one for its size." if q.default == "auto"
                            else f"For example {json.dumps(q.default)}.")
                    v = None
                else:
                    v = c.number(where, v, q.low, q.high, f"{key} of {what}", length=True, usual=q.default)
        elif q.kind == "color":
            v = _check_color(c, where, value)
        elif q.kind == "material":
            v = _check_material(c, where, value, custom)
        elif q.kind == "pieces":
            v = _check_pieces(c, where, value, custom)
        else:
            v = value
        if v is not None:
            out[key] = v
    return out


def _plain_length(metres: float) -> str:
    """A length the way a person says it: 1 mm, 60 cm, 2 m."""
    if metres < 0.01:
        return f"{_g(metres * 1000)} mm"
    if metres < 1.0:
        return f"{_g(metres * 100)} cm"
    return f"{_g(metres)} m"


_PIECES = {
    "box": ("size",), "ball": ("radius",), "cylinder": ("radius", "height"), "capsule": ("radius", "length"),
}
_PIECE_ALIASES = {"sphere": "ball", "cube": "box", "block": "box", "pill": "capsule", "rod": "cylinder"}


def _check_pieces(c: _Check, path: str, value: Any, custom: Dict[str, Material]) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(value, list) or not value:
        c.error(path, "A compound needs a list of at least one piece.",
                'For example: [{"shape": "box", "size": [0.1, 0.02, 0.02]}, '
                '{"shape": "cylinder", "radius": 0.01, "height": 0.06, "at": [0, 0, 0.04]}]')
        return None
    if len(value) > 40:
        c.error(path, f"{len(value)} pieces is too many for one compound; keep it to 40.")
        return None
    out = []
    for i, raw in enumerate(value):
        where = f"{path}[{i}]"
        if not isinstance(raw, dict):
            c.error(where, "A piece is an object with a shape and its size.")
            return None
        shape = _PIECE_ALIASES.get(str(raw.get("shape", "")).lower(), str(raw.get("shape", "")).lower())
        if shape not in _PIECES:
            c.error(f"{where}.shape", f"A piece's shape is box, ball, cylinder or capsule, not "
                    f"{json.dumps(raw.get('shape'))}.", _suggest(raw.get("shape"), list(_PIECES)))
            return None
        c.keys(where, raw, ("shape", "at", "rotation", "material", "color") + _PIECES[shape], f"A {shape} piece")
        piece: Dict[str, Any] = {"shape": shape}
        if raw.get("size") is not None and shape == "box":
            if _is_number(raw["size"]):
                v = c.number(f"{where}.size", raw["size"], 0.002, 1.0, "the size of a piece", length=True)
                size = [float(v)] * 3 if v is not None else None
            else:
                size = c.vector(f"{where}.size", raw["size"], (3,), "The size of a box piece ([x, y, z])",
                                0.002, 1.0, length=True)
            if size is None:
                return None
            piece["size"] = size
        for key in ("radius", "height", "length"):
            if key in _PIECES[shape] and raw.get(key) is not None:
                v = c.number(f"{where}.{key}", raw[key], 0.0 if key == "length" else 0.002, 1.0,
                             f"the {key} of a piece", length=True)
                if v is None:
                    return None
                piece[key] = float(v)
        if raw.get("at") is not None:
            at = c.vector(f"{where}.at", raw["at"], (3,), "Where a piece sits ([x, y, z] from the middle)",
                          -1.0, 1.0, length=True)
            if at is None:
                return None
            piece["at"] = at
        if raw.get("rotation") is not None:
            rot = c.vector(f"{where}.rotation", raw["rotation"], (3,),
                           "A rotation ([roll, pitch, yaw] in degrees)", -360.0, 360.0)
            if rot is None:
                return None
            piece["rotation"] = rot
        if raw.get("material") is not None:
            material = _check_material(c, f"{where}.material", raw["material"], custom)
            if material is None:
                return None
            piece["material"] = material
        if raw.get("color") is not None:
            if _check_color(c, f"{where}.color", raw["color"]) is None:
                return None
            piece["color"] = raw["color"]
        out.append(piece)
    return out


def _robot(c: _Check, data: Any, custom: Dict[str, Material]) -> RobotDesign:
    design = RobotDesign()
    if data is None:
        return design
    if isinstance(data, str):
        data = {"head": data} if head_key(data) in HEAD_TYPES else {"arm": data}
    if not isinstance(data, dict):
        c.error("robot", "This has to be an object.", 'For example: {"arm": "ur5_like", "head": "suction"}')
        return design
    c.keys("robot", data, ROBOT_KEYS, "The robot")
    arms = [s["key"] for s in list_robot_specs()]
    arm = data.get("arm")
    if arm is not None:
        if arm in arms:
            design.arm = arm
        else:
            c.error("robot.arm", f"There is no arm called {json.dumps(arm)}.",
                    _suggest(arm, arms) or f"Arms: {', '.join(arms)}.")
    head = data.get("head")
    if head is not None:
        params: Dict[str, Any] = {}
        kind = head
        if isinstance(head, dict):
            kind = head.get("type", "gripper")
            params = {k: v for k, v in head.items() if k != "type"}
        known = list(HEAD_TYPES)
        if not isinstance(kind, str) or head_key(kind) not in HEAD_TYPES:
            c.error("robot.head.type" if isinstance(head, dict) else "robot.head",
                    f"There is no tool head called {json.dumps(kind)}.",
                    _suggest(kind, known + list(HEAD_ALIASES)) or f"Heads: {', '.join(known)}.")
        else:
            key = head_key(kind)
            cls = HEAD_TYPES[key]
            names = [q.name for q in cls.PARAMS]
            for name in params:
                if name not in names:
                    c.error(f"robot.head.{name}", f"A {cls.title.lower()} has no setting called '{name}'.",
                            _suggest(name, names) or (f"It takes: {', '.join(names)}." if names
                                                      else "It has no settings."))
            design.head = key
            design.head_params = _check_params(c, "robot.head", params, cls.PARAMS, f"a {cls.title.lower()}", custom)
    for key, low, high in (("strength", 0.05, 20.0), ("speed", 0.05, 4.0)):
        if data.get(key) is not None:
            value = c.number(f"robot.{key}", data[key], low, high,
                             f"{key} (1 is the stock arm, 2 is twice as {'strong' if key == 'strength' else 'fast'})")
            if value is not None:
                setattr(design, key, float(value))
    joints = data.get("joints")
    if joints is not None:
        if not isinstance(joints, dict):
            c.error("robot.joints", "This has to be an object keyed by joint number.",
                    'For example: {"2": {"range": [-90, 60], "max_torque": 80}}')
        else:
            design.joints = _joints(c, joints, design.arm or arms[0], arms if design.arm is None else [design.arm])
    return design


def _joints(c: _Check, joints: Dict[str, Any], arm: str, arms: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    try:
        tables = {a: stock_joint_table(a, _assets_dir()) for a in arms}
    except Exception:                              # the model files are not where they should be
        tables = {}
    table = tables.get(arm, [])
    names = [j.name for j in table] or [f"joint{i}" for i in range(1, 7)]
    for key, raw in joints.items():
        path = f"robot.joints.{key}"
        index = joint_index(key, names)
        if index is None:
            c.error(path, f"The arm has no joint '{key}'.",
                    f"Joints are numbered 1 (the base) to {len(names)} (the wrist roll).")
            continue
        if not isinstance(raw, dict):
            c.error(path, "A joint's limits are an object.",
                    'For example: {"range": [-90, 60], "max_torque": 80, "max_speed": 120}')
            continue
        c.keys(path, raw, JOINT_KEYS, "A joint")
        change: Dict[str, Any] = {}
        if raw.get("range") is not None:
            span = c.vector(f"{path}.range", raw["range"], (2,), "A joint's range ([low, high] in degrees)",
                            -720.0, 720.0)
            if span is not None:
                if span[0] >= span[1]:
                    c.error(f"{path}.range", f"The range runs from low to high, and {_g(span[0])} is not below "
                            f"{_g(span[1])}.")
                else:
                    # A joint cannot be given more travel than the arm is built with (on any arm it may run on).
                    lows = [math.degrees(t[index].lower) for t in tables.values()]
                    highs = [math.degrees(t[index].upper) for t in tables.values()]
                    if lows and (span[0] < max(lows) - 0.01 or span[1] > min(highs) + 0.01):
                        c.error(f"{path}.range", f"Joint {index + 1} is built to turn from {max(lows):.0f} to "
                                f"{min(highs):.0f} degrees; a design can narrow that but not widen it.",
                                "The scenario names no arm, so the range has to suit every bundled arm. Name one "
                                "with \"arm\" to use all of its travel." if len(tables) > 1 else
                                f"Keep the range within {max(lows):.0f} to {min(highs):.0f}.")
                    else:
                        change["range"] = span
                        if all(abs(v) <= 2 * math.pi + 1e-9 for v in span) and span[1] - span[0] < 13:
                            c.warn(f"{path}.range", f"A range of {_g(span[0])} to {_g(span[1])} degrees leaves this "
                                   "joint almost no travel.", "Ranges are in degrees, not radians.")
        if raw.get("max_torque") is not None:
            v = c.number(f"{path}.max_torque", raw["max_torque"], 0.5, 5000.0, "a joint's torque limit (N m)")
            if v is not None:
                change["max_torque"] = float(v)
        if raw.get("max_speed") is not None:
            v = c.number(f"{path}.max_speed", raw["max_speed"], 1.0, 720.0, "a joint's speed limit (degrees per second)")
            if v is not None:
                change["max_speed"] = float(v)
        if change:
            out[str(index + 1)] = change
    return out


# -------------------------------------------------------------------- world --
def _world(c: _Check, data: Any, custom: Dict[str, Material]) -> Tuple[Tuple[float, float, float], str]:
    gravity = (0.0, 0.0, -9.81)
    table = "laminate"
    if data is None:
        return gravity, table
    if not isinstance(data, dict):
        c.error("world", "This has to be an object.", 'For example: {"gravity": "moon", "table": "ice"}')
        return gravity, table
    c.keys("world", data, WORLD_KEYS, "The world")
    g = data.get("gravity")
    if g is not None:
        if isinstance(g, str):
            if g.lower() in GRAVITY:
                gravity = (0.0, 0.0, -GRAVITY[g.lower()])
            else:
                c.error("world.gravity", f"'{g}' is not a gravity this knows by name.",
                        _suggest(g, list(GRAVITY)) or f"Use {', '.join(GRAVITY)}, a number in metres per second "
                        "squared, or a vector [x, y, z].")
        elif _is_number(g):
            v = c.number("world.gravity", g, 0.0, 30.0, "gravity (metres per second squared, pulling down)")
            if v is not None:
                gravity = (0.0, 0.0, -float(v))
        else:
            vec = c.vector("world.gravity", g, (3,), "Gravity as a vector ([x, y, z])", -30.0, 30.0)
            if vec is not None:
                gravity = (vec[0], vec[1], vec[2])
                if vec[2] > 0:
                    c.warn("world.gravity", "This gravity points up: everything loose will leave the table.",
                           "z is up, so gravity that pulls down has a negative z, like [0, 0, -9.81].")
    if data.get("table") is not None:
        material = _check_material(c, "world.table", data["table"], custom)
        if material is not None:
            table = material
    return gravity, table


# ------------------------------------------------------------------ objects --
def arrange(cavity: Sequence[float], sizes: Sequence[Sequence[float]], closed: bool = False,
            gap: float = 0.004) -> Optional[List[Tuple[float, float, float, bool]]]:
    """Where things go when they are put into a container without saying where.

    ``cavity`` is the room inside ([x, y, z]); ``sizes`` are the bounding boxes
    of the things, in order. They are laid out in rows on the floor, and in a
    second layer above when the floor is full. Returns, for each thing,
    ``(dx, dy, height above the floor, turned a quarter)`` measured from the
    middle of the floor, or None if they cannot all go in.
    """
    cx, cy, cz = (float(v) for v in cavity)
    placed: List[Tuple[float, float, float, bool]] = []
    layer_z = 0.0
    items = list(sizes)
    index = 0
    layers = 0
    while index < len(items):
        layers += 1
        rows: List[List[Tuple[int, float, float, bool]]] = [[]]
        row_x = 0.0
        row_depth = 0.0
        used_y = 0.0
        tallest = 0.0
        while index < len(items):
            sx, sy, sz = (float(v) for v in items[index])
            turned = False
            if sx > cx - gap or sy > cy - gap:
                if sy <= cx - gap and sx <= cy - gap:
                    sx, sy, turned = sy, sx, True
                else:
                    return None                      # it does not fit even alone
            if row_x + sx + gap > cx + 1e-9:         # this row is full
                if not rows[-1]:
                    return None
                used_y += row_depth + gap
                rows.append([])
                row_x, row_depth = 0.0, 0.0
            if used_y + sy + gap > cy + 1e-9:        # the floor is full
                break
            rows[-1].append((index, sx, sy, turned))
            row_x += sx + gap
            row_depth = max(row_depth, sy)
            tallest = max(tallest, sz)
            index += 1
        rows = [row for row in rows if row]
        if not rows:
            return None
        if closed and layer_z + tallest > cz + 1e-9:
            return None
        if not closed and layer_z > 2.0 * cz:
            return None
        depth = sum(max(sy for _i, _sx, sy, _t in row) for row in rows) + gap * (len(rows) - 1)
        y = -depth / 2
        for row in rows:
            width = sum(sx for _i, sx, _sy, _t in row) + gap * (len(row) - 1)
            deep = max(sy for _i, _sx, sy, _t in row)
            x = -width / 2
            for _i, sx, sy, turned in row:
                placed.append((x + sx / 2, y + deep / 2, layer_z, turned))
                x += sx + gap
            y += deep + gap
        layer_z += tallest + gap
        if layers > 6:
            return None
    return placed


def _flatten(c: _Check, raw_objects: Any) -> List[Tuple[str, Dict[str, Any], Optional[int]]]:
    """Every object entry with its path and the entry that contains it (by index into the result)."""
    out: List[Tuple[str, Dict[str, Any], Optional[int]]] = []

    def walk(items: Any, path: str, parent: Optional[int]) -> None:
        if not isinstance(items, list):
            c.error(path, "This has to be a list of objects.", 'For example: [{"type": "box", "at": [0.5, 0.0]}]')
            return
        for i, raw in enumerate(items):
            where = f"{path}[{i}]"
            if isinstance(raw, str):
                raw = {"type": raw}
            if not isinstance(raw, dict):
                c.error(where, "An object is written as {\"type\": ..., ...}.",
                        'For example: {"type": "ball", "radius": 0.03, "material": "rubber", "at": [0.5, 0.1]}')
                continue
            out.append((where, raw, parent))
            if raw.get("contents") is not None:
                walk(raw["contents"], f"{where}.contents", len(out) - 1)

    walk(raw_objects, "objects", None)
    return out


def _check_at(c: _Check, path: str, value: Any) -> Optional[Tuple[Any, ...]]:
    if isinstance(value, str):
        if value.lower() == "random":
            return ("random",) + WORKSPACE
        c.error(path, f"'{value}' is not a place.",
                "Use [x, y] to stand it on the table, [x, y, z] for a point in space, or \"random\".")
        return None
    if isinstance(value, dict):
        c.keys(path, value, ("x", "y"), "A random region")
        box = list(WORKSPACE)
        for i, axis in enumerate(("x", "y")):
            if value.get(axis) is None:
                continue
            span = c.vector(f"{path}.{axis}", value[axis], (2,), f"The {axis} range ([low, high])",
                            TABLE_X[0] if axis == "x" else TABLE_Y[0], TABLE_X[1] if axis == "x" else TABLE_Y[1],
                            length=True)
            if span is None:
                return None
            if span[0] > span[1]:
                c.error(f"{path}.{axis}", "The range runs from low to high.")
                return None
            box[2 * i], box[2 * i + 1] = span[0], span[1]
        return ("random",) + tuple(box)
    vec = None
    if isinstance(value, (list, tuple)) and len(value) in (2, 3) and all(_is_number(v) for v in value):
        vec = [float(v) for v in value]
    if vec is None:
        c.error(path, f"A place is [x, y], [x, y, z] or \"random\", not {json.dumps(value)}.",
                "x is forward from the robot's base and y is to its left, in metres. [0.5, 0.0] is the middle of "
                "the table in front of the robot.")
        return None
    x, y = vec[0], vec[1]
    if abs(x) > 3.0 or abs(y) > 3.0:
        for factor, unit in ((100.0, "centimetres"), (1000.0, "millimetres")):
            if abs(x / factor) <= 1.2 and abs(y / factor) <= 0.6:
                scaled = [round(v / factor, 4) for v in vec]
                c.error(path, f"{json.dumps(value)} is far off the table.",
                        f"Positions are in metres. Did you mean {json.dumps(scaled)} (that is {unit})?")
                return None
        c.error(path, f"{json.dumps(value)} is far off the table.",
                "Positions are in metres from the robot's base. The table runs from x = -0.3 to 1.2 and "
                "y = -0.6 to 0.6.")
        return None
    if len(vec) == 3:
        if vec[2] < 0.0 or vec[2] > 2.0:
            c.error(f"{path}[2]", f"A height of {_g(vec[2])} is outside the scene.",
                    "z is the height of the object's middle above the floor, in metres. The table top is at "
                    "0.42. Leave z out to stand the object on the table.")
            return None
        return ("point", x, y, vec[2])
    return ("table", x, y)


def _objects(c: _Check, data: Any, custom: Dict[str, Material]) -> Tuple[List[ObjectSpec], Dict[str, BodyPlan]]:
    if data is None:
        return [], {}
    entries = _flatten(c, data)
    type_names = [t.key for t in catalog.list_types()]

    # Names first, so that anything can refer to anything.
    explicit: Dict[str, str] = {}
    bases: List[Optional[str]] = []
    for path, raw, _parent in entries:
        name = raw.get("name")
        if name is None:
            bases.append(None)
            continue
        if not isinstance(name, str) or not _NAME.match(name):
            c.error(f"{path}.name", f"{json.dumps(name)} cannot be used as a name.",
                    "A name is lower case letters, digits and underscores, starting with a letter: bolt, "
                    "left_bin, cube2.")
            bases.append(None)
            continue
        if name in RESERVED_NAMES:
            c.error(f"{path}.name", f"'{name}' is a name the simulator uses itself.", "Pick another one.")
            bases.append(None)
            continue
        if name in explicit:
            c.error(f"{path}.name", f"There are two objects called '{name}' (the other is {explicit[name]}).",
                    "Every object needs its own name. To make several of one thing, use \"count\".")
            bases.append(None)
            continue
        explicit[name] = path
        bases.append(name)

    counts: List[int] = []
    types: List[Optional[str]] = []
    final: List[List[str]] = []                   # the names each entry ends up with
    for i, (path, raw, _parent) in enumerate(entries):
        kind = raw.get("type")
        if kind is None:
            c.error(path, "This object has no \"type\".",
                    f"Types: {_listing(type_names, 16)}. `{command('catalog')}` lists them all.")
            types.append(None)
        elif not catalog.has_type(kind):
            known = type_names + list(catalog._ALIASES)
            c.error(f"{path}.type", f"There is no object type called {json.dumps(kind)}.",
                    (_suggest(kind, known) + " " if isinstance(kind, str) and _suggest(kind, known) else "")
                    + f"Types: {_listing(type_names, 16)}. `{command('catalog')}` lists them all.")
            types.append(None)
        else:
            types.append(catalog.type_key(kind))
        count = 1
        if raw.get("count") is not None:
            v = c.number(f"{path}.count", raw["count"], 1, 40, "count", integer=True)
            count = int(v) if v is not None else 1
        counts.append(count)

    # Named entries: the name itself, or name1..nameN for copies.
    taken = set(explicit)
    for i, (path, raw, _parent) in enumerate(entries):
        if bases[i] is None:
            final.append([])
            continue
        if counts[i] == 1:
            final.append([bases[i]])
            continue
        copies = [f"{bases[i]}{k}" for k in range(1, counts[i] + 1)]
        clash = next((n for n in copies if n in taken), None)
        if clash is not None:
            c.error(f"{path}.count", f"The copies would be called {copies[0]} to {copies[-1]}, and there is "
                    f"already a '{clash}'.", "Rename one of the two.")
            final.append([])
            continue
        taken.update(copies)
        final.append(copies)
    # The rest are called after their type: "bin" if it is the only one, else bolt1, bolt2, ... in file order.
    unnamed: Dict[str, int] = {}
    for i, (_path, raw, _parent) in enumerate(entries):
        if types[i] is not None and raw.get("name") is None:
            unnamed[types[i]] = unnamed.get(types[i], 0) + counts[i]
    next_number: Dict[str, int] = {}
    for i, (_path, raw, _parent) in enumerate(entries):
        kind_ = types[i]
        if kind_ is None or raw.get("name") is not None:
            continue
        if unnamed[kind_] == 1 and kind_ not in taken:
            final[i] = [kind_]
            taken.add(kind_)
            continue
        made: List[str] = []
        n = next_number.get(kind_, 1)
        while len(made) < counts[i]:
            if f"{kind_}{n}" not in taken:
                made.append(f"{kind_}{n}")
                taken.add(f"{kind_}{n}")
            n += 1
        next_number[kind_] = n
        final[i] = made

    def names_of(i: int) -> List[str]:
        return final[i]

    all_names: Dict[str, int] = {}
    for i in range(len(entries)):
        for name in names_of(i):
            all_names[name] = i

    specs: List[ObjectSpec] = []
    plans: Dict[str, BodyPlan] = {}
    auto_in: Dict[str, List[str]] = {}            # container -> the things to arrange inside it
    for i, (path, raw, parent) in enumerate(entries):
        kind = types[i]
        if kind is None or not final[i]:
            continue
        thing_type = catalog.get_type(kind)
        param_names = [q.name for q in thing_type.params]
        for key in raw:
            if key not in OBJECT_KEYS and key not in param_names and not str(key).startswith("//"):
                options = list(OBJECT_KEYS) + param_names
                c.error(f"{path}.{key}", f"A {thing_type.title.lower()} has no setting called '{key}'.",
                        _suggest(key, options) or (f"Its own settings: {', '.join(param_names)}. "
                                                   if param_names else "")
                        + f"Every object takes: {', '.join(OBJECT_KEYS)}.")
        before = len([q for q in c.problems if q.level == "error"])
        args = _check_params(c, path, raw, thing_type.params, f"a {thing_type.title.lower()}", custom, skip=())
        material = None
        if raw.get("material") is not None:
            material = _check_material(c, f"{path}.material", raw["material"], custom)
        color = None
        if raw.get("color") is not None:
            color = _check_color(c, f"{path}.color", raw["color"])
        mass = None
        if raw.get("mass") is not None:
            mass = c.number(f"{path}.mass", raw["mass"], 0.0005, 500.0, "mass (kg)")
        friction = None
        if raw.get("friction") is not None:
            friction = c.number(f"{path}.friction", raw["friction"], 0.0, 1.5, "a friction factor")
        restitution = None
        if raw.get("restitution") is not None:
            restitution = c.number(f"{path}.restitution", raw["restitution"], 0.0, 0.98, "a bounce factor")
        fixed = None
        if raw.get("fixed") is not None:
            fixed = c.flag(f"{path}.fixed", raw["fixed"])
        note = c.text(f"{path}.note", raw["note"], 400) if raw.get("note") is not None else ""

        # Where it goes.
        given = [k for k in ("at", "on", "in") if raw.get(k) is not None]
        if parent is not None:
            if given:
                c.error(f"{path}.{given[0]}", "Something listed under \"contents\" is already inside its container.",
                        f"Remove \"{given[0]}\" (use \"offset\": [dx, dy] to say where inside).")
            given = ["in"]
            container_names = names_of(parent)
            target: Any = container_names[0] if container_names else None
            if len(container_names) > 1:
                c.error(f"{path}", "\"contents\" on an object with a count would have to be copied into each one.",
                        "Give each container its own entry.")
        else:
            target = raw.get(given[0]) if given and given[0] in ("on", "in") else None
        if len(given) > 1:
            c.error(f"{path}.{given[1]}", f"An object is placed one way: \"{given[0]}\" or \"{given[1]}\", not both.",
                    "\"at\" is a place on the table, \"on\" another object to stand on, \"in\" a container.")
        offset = None
        if raw.get("offset") is not None:
            offset = c.vector(f"{path}.offset", raw["offset"], (2,), "An offset ([dx, dy] from the middle)",
                              -1.0, 1.0, length=True)
            if not given or given[0] == "at":
                c.error(f"{path}.offset", "\"offset\" goes with \"on\" or \"in\".",
                        "For a place on the table, use \"at\": [x, y].")
        step = None
        if raw.get("step") is not None:
            step = c.vector(f"{path}.step", raw["step"], (2,), "A step ([dx, dy] from one copy to the next)",
                            -1.0, 1.0, length=True)
            if counts[i] == 1:
                c.warn(f"{path}.step", "\"step\" spaces out the copies of an object, and this one has no \"count\".")

        yaw: Any = 0.0
        if raw.get("yaw") is not None:
            if isinstance(raw["yaw"], str) and raw["yaw"].lower() == "random":
                yaw = "random"
            else:
                v = c.number(f"{path}.yaw", raw["yaw"], -360.0, 360.0, "yaw (degrees)")
                yaw = math.radians(v) if v is not None else 0.0
        rotation = None
        if raw.get("rotation") is not None:
            rot = c.vector(f"{path}.rotation", raw["rotation"], (3,), "A rotation ([roll, pitch, yaw] in degrees)",
                           -360.0, 360.0)
            if rot is not None:
                rotation = (math.radians(rot[0]), math.radians(rot[1]), math.radians(rot[2]))
            if raw.get("yaw") is not None:
                c.error(f"{path}.yaw", "Give \"yaw\" or \"rotation\", not both.",
                        "The third number of \"rotation\" is the yaw.")

        if len([q for q in c.problems if q.level == "error"]) > before:
            continue
        options = {"args": args, "material": material, "color": color, "static": fixed, "mass": mass,
                   "friction": friction, "restitution": restitution}
        try:
            plan = catalog.make_plan(kind, **options)
            mass_now = plan.total_mass()
        except catalog.BuildError as exc:                           # a size this part does not come in
            c.error(f"{path}.{exc.param}" if exc.param else path, exc.message, exc.hint)
            continue
        except Exception as exc:                                    # a combination the builder cannot make
            c.error(path, f"This {thing_type.title.lower()} cannot be built: {exc}")
            continue
        if not plan.static and not (mass_now > 0):
            c.error(path, f"This {thing_type.title.lower()} would weigh nothing.", "Give it a \"mass\".")
            continue
        sx, sy, _sz = plan.size()

        place: Tuple[Any, ...]
        places: List[Tuple[Any, ...]] = []
        names = names_of(i)
        if not given:
            places = [("random",) + WORKSPACE] * len(names)
        elif given[0] == "at":
            place_or_none = _check_at(c, f"{path}.at", raw["at"])
            if place_or_none is None:
                continue
            place = place_or_none
            if place[0] == "random":
                places = [place] * len(names)
            else:
                dx, dy = step if step is not None else (0.0, round(sy + 0.02, 4))
                for k in range(len(names)):
                    moved = (place[0], round(place[1] + k * dx, 6), round(place[2] + k * dy, 6)) + tuple(place[3:])
                    places.append(moved)
        else:
            how = given[0]
            if not isinstance(target, str) or target not in all_names:
                if isinstance(target, str) and any(not names_ for names_ in final):
                    continue          # it may be the one above whose name could not be told: that is reported
                options_ = sorted(all_names, key=_natural)
                c.error(f"{path}.{how}", f"There is no object called {json.dumps(target)} to put this {how}.",
                        (_suggest(target, options_) + " " if isinstance(target, str) and _suggest(target, options_)
                         else "") + (f"Objects: {_listing(options_, 16)}." if options_ else ""))
                continue
            if target in names:
                c.error(f"{path}.{how}", "An object cannot be placed on or in itself.")
                continue
            if offset is None and how == "in" and step is None:
                places = [("in", target, None, None)] * len(names)
                auto_in.setdefault(target, []).extend(names)
            else:
                ox, oy = offset if offset is not None else (0.0, 0.0)
                dx, dy = step if step is not None else ((0.0, 0.0) if len(names) == 1 else (0.0, round(sy + 0.02, 4)))
                for k in range(len(names)):
                    places.append((how, target, round(ox + k * dx, 6), round(oy + k * dy, 6)))
        for name, where in zip(names, places):
            specs.append(ObjectSpec(name=name, type=kind, args=args, material=material, color=color, mass=mass,
                                    friction=friction, restitution=restitution, fixed=fixed, place=where, yaw=yaw,
                                    rotation=rotation, note=note or "", path=path))
            plans[name] = plan

    if len(specs) > MAX_OBJECTS:
        c.error("objects", f"{len(specs)} objects is more than the simulator runs smoothly; keep it to {MAX_OBJECTS}.")

    # Parents have to exist before what stands on or in them.
    by_name = {o.name: o for o in specs}
    ordered: List[ObjectSpec] = []
    state: Dict[str, int] = {}

    def visit(o: ObjectSpec, trail: Tuple[str, ...]) -> bool:
        if state.get(o.name) == 2:
            return True
        if state.get(o.name) == 1:
            c.error(f"{o.path}", f"These objects are placed on or in each other in a circle: "
                    f"{' -> '.join(trail + (o.name,))}.")
            return False
        state[o.name] = 1
        parent_name = o.parent
        if parent_name is not None:
            parent_spec = by_name.get(parent_name)
            if parent_spec is None:
                state[o.name] = 2
                return False                         # its parent had problems of its own
            if not visit(parent_spec, trail + (o.name,)):
                state[o.name] = 2
                return False
        state[o.name] = 2
        ordered.append(o)
        return True

    for o in specs:
        visit(o, ())

    _check_places(c, ordered, plans, auto_in)
    loaded = {o.name for o in ordered}
    c.lost_names = {name for name in all_names if name not in loaded}
    c.lost_unnamed = any(not final[i] for i in range(len(entries)))
    return ordered, {o.name: plans[o.name] for o in ordered}


def _check_places(c: _Check, specs: Sequence[ObjectSpec], plans: Dict[str, BodyPlan],
                  auto_in: Dict[str, List[str]]) -> None:
    by_name = {o.name: o for o in specs}
    for o in specs:
        plan = plans[o.name]
        sx, sy, sz = plan.size()
        kind = o.place[0]
        if kind in ("table", "point"):
            x, y = float(o.place[1]), float(o.place[2])
            if not (TABLE_X[0] <= x <= TABLE_X[1] and TABLE_Y[0] <= y <= TABLE_Y[1]):
                if kind == "table":
                    c.error(f"{o.path}.at", f"{o.name} would be put at ({_g(x)}, {_g(y)}), which is off the table.",
                            "The table runs from x = -0.3 to 1.2 and y = -0.6 to 0.6. In front of the robot is "
                            "around [0.5, 0.0].")
            elif math.hypot(x, y) < 0.16 and kind == "table":
                c.warn(f"{o.path}.at", f"{o.name} would stand at the robot's base, where the arm is bolted down.",
                       "Things the robot works with go in front of it, around x = 0.35 to 0.7.")
            if kind == "point" and float(o.place[3]) - sz / 2 < TABLE_TOP - 0.002 \
                    and TABLE_X[0] <= x <= TABLE_X[1] and TABLE_Y[0] <= y <= TABLE_Y[1] and o.rotation is None:
                c.error(f"{o.path}.at", f"At z = {_g(float(o.place[3]))}, {o.name} would be partly inside the table.",
                        f"The table top is at z = 0.42 and {o.name} is {_g(round(sz, 4))} m tall, so its middle "
                        f"has to be at {_g(round(TABLE_TOP + sz / 2, 4))} or higher. Leave z out to stand it on "
                        "the table.")
        elif kind == "on":
            parent = by_name.get(o.parent or "")
            if parent is None:
                continue
            top = plans[parent.name]
            if top.top is None:
                c.warn(f"{o.path}.on", f"{parent.name} (a {top.title.lower() or top.type}) has no flat top, so "
                       f"{o.name} will be put on its highest point and may slide off.",
                       "Stand it on something flat (a platform, a shelf, a box), or give its place with \"at\".")
            else:
                px, py, _pz = top.size()
                if abs(float(o.place[2])) > px / 2 or abs(float(o.place[3])) > py / 2:
                    c.error(f"{o.path}.offset", f"This offset is beyond the edge of {parent.name}, which is "
                            f"{_g(round(px, 3))} by {_g(round(py, 3))} m.")
        elif kind == "in":
            parent = by_name.get(o.parent or "")
            if parent is None:
                continue
            container = plans[parent.name]
            if container.cavity is None:
                extra = " A box holds things when it is \"hollow\": true." if container.type == "box" else ""
                c.error(f"{o.path}.in", f"{parent.name} is a {container.title.lower() or container.type}, and "
                        f"nothing can be put inside one.{extra}", _holders_hint())
                continue
            cx, cy, cz = container.cavity.size
            fits = (sx <= cx and sy <= cy) or (sy <= cx and sx <= cy) or o.rotation is not None
            if fits and not container.cavity.open_top and sz > cz and o.rotation is None:
                fits = False
            if not fits:
                c.error(f"{o.path}", f"{o.name} is {_g(round(sx, 3))} by {_g(round(sy, 3))} by {_g(round(sz, 3))} m "
                        f"and does not fit inside {parent.name}, which has room for {_g(round(cx, 3))} by "
                        f"{_g(round(cy, 3))} by {_g(round(cz, 3))} m.",
                        f"Make {o.name} smaller, or give {parent.name} a bigger \"size\".")
    for container_name, names in auto_in.items():
        if container_name not in plans or plans[container_name].cavity is None:
            continue
        if any(name not in plans for name in names):
            continue
        cavity = plans[container_name].cavity
        layout = arrange(cavity.size, [plans[n].size() for n in names], closed=not cavity.open_top)
        if layout is None and len(names) > 1:
            first = by_name[names[0]]
            c.error(first.path, f"{len(names)} things do not all fit inside {container_name}.",
                    "Put in fewer, make them smaller, or use a bigger container.")


# -------------------------------------------------------------------- goals --
def _matches(pattern: str, names: Sequence[str]) -> List[str]:
    if any(ch in pattern for ch in "*?["):
        return sorted((n for n in names if fnmatch.fnmatchcase(n, pattern)), key=_natural)
    return [pattern] if pattern in names else []


def _goals(c: _Check, data: Any, path: str, plans: Dict[str, BodyPlan]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if data is None:
        return out
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        c.error(path, "This has to be a list of goals.",
                'For example: [{"type": "inside", "object": "bolt", "container": "bin"}]')
        return out
    for i, raw in enumerate(data):
        out.extend(_goal(c, f"{path}[{i}]", raw, plans))
    return out


def _unknown_object(c: _Check, path: str, value: Any, names: Sequence[str]) -> None:
    if isinstance(value, str) and (c.lost_unnamed or _matches(value, sorted(c.lost_names))):
        return        # it names an object that did not load, which has been reported where the mistake is
    listing = f"Objects: {_listing(sorted(names, key=_natural), 16)}." if names else "The scenario has no objects."
    hint = _suggest(value, names) if isinstance(value, str) else ""
    c.error(path, f"There is no object called {json.dumps(value)}.", (hint + " " if hint else "") + listing)


def _goal(c: _Check, path: str, raw: Any, plans: Dict[str, BodyPlan]) -> List[Dict[str, Any]]:
    kinds = list(goal_lib.GOAL_TYPES)
    if not isinstance(raw, dict):
        c.error(path, "A goal is written as {\"type\": ..., ...}.",
                'For example: {"type": "on", "object": "cube", "support": "platform"}')
        return []
    kind = raw.get("type")
    if kind not in goal_lib.GOAL_TYPES:
        if kind is None:
            c.error(path, "This goal has no \"type\".", f"Goal types: {', '.join(kinds)}.")
        else:
            c.error(f"{path}.type", f"There is no goal type called {json.dumps(kind)}.",
                    _suggest(kind, kinds) or f"Goal types: {', '.join(kinds)}.")
        return []
    goal_type = goal_lib.GOAL_TYPES[kind]
    fields = {f.name: f for f in goal_type.fields}
    allowed = ("type", "label", "note") + tuple(fields)
    c.keys(path, raw, allowed, f"A goal of type '{kind}'")
    names = list(plans)
    goal: Dict[str, Any] = {"type": kind}
    if raw.get("label") is not None:
        label = c.text(f"{path}.label", raw["label"], 120)
        if label:
            goal["label"] = label
    expand: Optional[List[str]] = None
    ok = True
    for f in goal_type.fields:
        where = f"{path}.{f.name}"
        value = raw.get(f.name)
        if value is None:
            if f.required:
                c.error(path, f"A goal of type '{kind}' needs \"{f.name}\".",
                        (f.help + " " if f.help else "") + f"For example: {json.dumps(goal_type.example)}")
                ok = False
            elif f.default is not None:
                goal[f.name] = f.default
            continue
        if f.kind in ("object", "container", "support", "zone"):
            if f.kind == "support" and value == "table":
                goal[f.name] = "table"
                continue
            if not isinstance(value, str):
                _unknown_object(c, where, value, names)
                ok = False
                continue
            found = _matches(value, names)
            if not found:
                _unknown_object(c, where, value, names)
                ok = False
                continue
            if f.kind == "object" and f.name == "object":
                if any(ch in value for ch in "*?["):
                    # A pattern picks out the things to act on, not the markers that say where they go.
                    found = [n for n in found if plans[n].kind != "zone"] or found
                if len(found) > 1 or any(ch in value for ch in "*?["):
                    expand = found
                goal[f.name] = found[0]
            elif len(found) > 1:
                c.error(where, f"'{value}' matches {len(found)} objects ({_listing(found, 6)}); this needs one.")
                ok = False
            else:
                goal[f.name] = found[0]
        elif f.kind == "objects":
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                c.error(where, f"This has to be a list of object names, not {json.dumps(value)}.")
                ok = False
                continue
            listed: List[str] = []
            for j, item in enumerate(value):
                found = _matches(item, names)
                if not found:
                    _unknown_object(c, f"{where}[{j}]", item, names)
                    ok = False
                listed.extend(n for n in found if n not in listed)
            goal[f.name] = listed
        elif f.kind == "position":
            vec = c.vector(where, value, (2, 3), "A position ([x, y] or [x, y, z])", -2.0, 2.0, length=True)
            if vec is None:
                ok = False
            else:
                goal[f.name] = vec
        elif f.kind == "number":
            v = c.number(where, value, None, None, f.name)
            if v is None:
                ok = False
            else:
                goal[f.name] = float(v)
        elif f.kind in ("joint", "state"):
            text = c.text(where, value, 40)
            if text is None:
                ok = False
            else:
                goal[f.name] = text
        elif f.kind == "goal":
            inner = _goal(c, where, value, plans)
            if not inner:
                ok = False
            else:
                goal[f.name] = inner
        elif f.kind == "goals":
            if not isinstance(value, list) or not value:
                c.error(where, "This has to be a list of at least one goal.")
                ok = False
                continue
            inner = []
            for j, item in enumerate(value):
                inner.extend(_goal(c, f"{where}[{j}]", item, plans))
            if not inner:
                ok = False
            goal[f.name] = inner
    if not ok:
        return []
    if not _goal_rules(c, path, goal, raw, plans):
        return []
    if kind == "not":
        # "not: every bolt is in the bin" is read as "no bolt is in the bin": one rule per bolt.
        return [dict(goal, goal=inner) for inner in goal["goal"]]
    if expand is None:
        return [goal]
    out = []
    for name in expand:
        each = dict(goal, object=name)
        if "label" in each and len(expand) > 1:
            each["label"] = f"{each['label']} ({name})"
        out.append(each)
    return out


_HOLDERS: List[str] = []


def _holders_hint() -> str:
    """The object types that have a space inside to put things in."""
    if not _HOLDERS:
        _HOLDERS.extend(t.key for t in catalog.list_types() if catalog.make_plan(t.key).cavity is not None)
    return f"Things that hold others: {', '.join(_HOLDERS)}, or a box that is \"hollow\"."


def _goal_rules(c: _Check, path: str, goal: Dict[str, Any], raw: Dict[str, Any], plans: Dict[str, BodyPlan]) -> bool:
    """What a goal needs beyond well-formed fields. False if it cannot be used."""
    kind = goal["type"]
    if kind == "inside":
        container = plans[goal["container"]]
        if container.cavity is None:
            extra = " A box holds things when it is \"hollow\": true." if container.type == "box" else ""
            c.error(f"{path}.container", f"{goal['container']} is a {container.title.lower() or container.type}, "
                    f"and nothing can be put inside one.{extra}", _holders_hint())
            return False
        if raw.get("object") == goal["container"]:
            c.error(f"{path}.object", "An object cannot be inside itself.")
            return False
    elif kind == "in_zone":
        if plans[goal["zone"]].type != "zone":
            c.error(f"{path}.zone", f"{goal['zone']} is a {plans[goal['zone']].type}, not a zone.",
                    "Add a marker with {\"type\": \"zone\", \"name\": ...}, or use the goal type \"on\" or \"at\".")
            return False
    elif kind == "at":
        if not (0.0 < float(goal["tolerance"]) <= 0.5):
            c.error(f"{path}.tolerance", "The tolerance has to be more than 0 and at most 0.5 m.")
            return False
    elif kind == "stacked":
        if len(goal["objects"]) < 2:
            c.error(f"{path}.objects", "A stack needs at least two objects, bottom first.")
            return False
    elif kind == "lifted":
        if not (0.005 <= float(goal["height"]) <= 0.6):
            c.error(f"{path}.height", "The height has to be between 0.005 and 0.6 m above the table.")
            return False
    elif kind in ("joint", "pressed"):
        plan = plans[goal["object"]]
        if not plan.parts:
            movers = [t.key for t in catalog.list_types() if t.group == "fixture"]
            c.error(f"{path}.object", f"{goal['object']} is a {plan.title.lower() or plan.type} and has no moving "
                    f"part.", f"Things with moving parts: {', '.join(movers)}.")
            return False
        joints = [part.joint for part in plan.parts]
        joint = joints[0]
        if goal.get("joint") is not None:
            joint = plan.joint(goal["joint"])
            if joint is None:
                c.error(f"{path}.joint", f"{goal['object']} has no joint called '{goal['joint']}'.",
                        f"Its joints: {', '.join(j.name for j in joints)}.")
                return False
        if kind == "joint":
            asked = [k for k in ("state", "value", "at_least", "at_most") if goal.get(k) is not None]
            if len(asked) != 1:
                states = ", ".join(joint.states) or "none"
                c.error(path, "A joint goal needs exactly one of \"state\", \"value\", \"at_least\" or \"at_most\".",
                        f"Named states of {goal['object']}: {states}. For example: "
                        f"{{\"type\": \"joint\", \"object\": \"{goal['object']}\", \"state\": "
                        f"\"{next(iter(joint.states), 'open')}\"}}")
                return False
            if goal.get("state") is not None and goal["state"] not in joint.states:
                c.error(f"{path}.state", f"{goal['object']} has no state called '{goal['state']}'.",
                        _suggest(goal["state"], list(joint.states)) or f"Its states: {', '.join(joint.states)}.")
                return False
    elif kind == "welded":
        if len(goal["objects"]) != 2:
            c.error(f"{path}.objects", "A weld joins exactly two objects.")
            return False
        if float(goal.get("coverage", 0.9)) <= 0 or float(goal.get("coverage", 0.9)) > 1:
            c.error(f"{path}.coverage", "Coverage is the share of the seam that is fused, from 0 to 1.")
            return False
        metals = []
        for name in goal["objects"]:
            material = get_material(plans[name].material)
            if not material.weldable:
                c.error(f"{path}.objects", f"{name} is made of {material.title.lower()}, which does not weld.",
                        "Steel welds to steel and aluminium to aluminium.")
                return False
            metals.append(material.key)
        if metals[0] != metals[1]:
            c.error(f"{path}.objects", f"{goal['objects'][0]} is {metals[0]} and {goal['objects'][1]} is {metals[1]}: "
                    "two different metals do not weld together here.", "Make both of the same metal.")
            return False
    elif kind == "reached":
        if (goal.get("object") is None) == (goal.get("position") is None):
            c.error(path, "A \"reached\" goal needs either \"object\" or \"position\".")
            return False
        if goal.get("position") is not None and len(goal["position"]) != 3:
            c.error(f"{path}.position", "A point to reach needs all three of [x, y, z].")
            return False
        if not (0.001 <= float(goal["distance"]) <= 0.5):
            c.error(f"{path}.distance", "The distance has to be between 0.001 and 0.5 m.")
            return False
    return True


def _walk_goals(goals: Sequence[Dict[str, Any]]):
    for goal in goals:
        yield goal
        if goal["type"] == "any":
            for inner in _walk_goals(goal["of"]):
                yield inner
        elif goal["type"] == "not":
            for inner in _walk_goals([goal["goal"]]):
                yield inner


# -------------------------------------------------------------- feasibility --
_CARRY = ("inside", "on", "stacked", "lifted", "held")


def can_hold(design: RobotDesign, plan: BodyPlan, gravity: float = 9.81,
             rotation: Sequence[float] = IDENTITY) -> Tuple[bool, str]:
    """Can this robot's head pick this thing up? (yes or no, and why not), from the design alone."""
    return head_can_hold(design.make_head(), plan, gravity, rotation)


def moved_by(goal: Dict[str, Any]) -> List[str]:
    """The things one goal has the robot move from where they are."""
    kind = goal["type"]
    if kind in ("inside", "on", "at", "in_zone", "lifted", "held"):
        return [goal["object"]]
    if kind == "stacked":
        return list(goal["objects"][1:])
    if kind in ("any", "all"):
        return [name for inner in goal.get("of", ()) for name in moved_by(inner)]
    return []


def _feasibility(c: _Check, spec: ScenarioSpec, plans: Dict[str, BodyPlan], goal_paths: Sequence[Tuple[str, Dict[str, Any]]]) -> None:
    design = spec.robot
    head = design.make_head()
    g = float(math.sqrt(sum(v * v for v in spec.gravity)))
    fixed = {o.name for o in spec.objects if plans[o.name].static}
    told: set = set()

    def once(key: Tuple[Any, ...]) -> bool:
        if key in told:
            return False
        told.add(key)
        return True

    for path, goal in goal_paths:
        kind = goal["type"]
        for name in moved_by(goal):
            if name in fixed and once(("fixed", name)):
                c.warn(path, f"{name} is fixed in place, so the robot cannot move it.",
                       f"Add \"fixed\": false to {name} if it is meant to be carried.")
                continue
            if name in fixed:
                continue
            if kind in _CARRY or head.holds:
                ok, why = can_hold(design, plans[name], g, spec.lie(name))
                if not ok and once(("hold", name)):
                    if head.holds:
                        c.warn(path, f"The {head.title.lower()} cannot pick up {name}: {why}.",
                               _hold_hint(plans[name], design, g, spec.lie(name)))
                    elif kind in _CARRY:
                        c.warn(path, f"This goal needs {name} to be carried, and {why}.",
                               "Mount a head that holds things: \"robot\": {\"head\": \"gripper\"} "
                               "(or suction, or magnet).")
                # It comes off the table and may be dropped on the way: lifted and swung about a load
                # pulls harder than its weight, and one held off balance tips.
                doubt = hold_warning(head, plans[name], g, spec.lie(name)) if ok and head.holds else None
                if doubt is not None and once(("hold", name)):
                    c.warn(path, f"{name} {doubt['why']}.", doubt["hint"])
        if kind == "welded" and head.key != "welder" and once(("welder",)):
            c.warn(path, f"This goal needs a welding torch, and the robot has a {head.title.lower()}.",
                   "Set \"robot\": {\"head\": \"welder\"}.")
        if kind == "joint" and head.key in ("suction", "magnet", "welder") and once(("joint", goal["object"])):
            plan = plans[goal["object"]]
            if plan.type in ("drawer", "door") and goal.get("state") == "open":
                c.warn(path, f"Opening {goal['object']} means pulling its handle, which takes a gripper; the "
                       f"robot has a {head.title.lower()}.", "Set \"robot\": {\"head\": \"gripper\"}.")
    for o in spec.objects:
        if o.place[0] in ("table", "point"):
            x, y = float(o.place[1]), float(o.place[2])
            needed = any(o.name in _names_in(goal) for _path, goal in goal_paths)
            if needed and (math.hypot(x, y) > REACH or x < 0.12) and once(("reach", o.name)):
                c.warn(f"{o.path}.at", f"{o.name} is at ({_g(x)}, {_g(y)}), which the arm probably cannot reach.",
                       f"{REACH_NOTE} `{command('check')}` tests the real reach.")
    for path, goal in goal_paths:
        if goal["type"] == "at":
            x, y = float(goal["position"][0]), float(goal["position"][1])
            if math.hypot(x, y) > REACH or x < 0.12:
                c.warn(f"{path}.position", f"({_g(x)}, {_g(y)}) is probably beyond the arm's reach.", REACH_NOTE)


def _names_in(goal: Dict[str, Any]) -> List[str]:
    out = []
    for key in ("object", "container", "support", "zone"):
        if isinstance(goal.get(key), str):
            out.append(goal[key])
    out.extend(goal.get("objects") or [])
    return out


def _hold_hint(plan: BodyPlan, design: RobotDesign, gravity: float = 9.81,
               rotation: Sequence[float] = IDENTITY) -> str:
    """What to change so that the robot can pick this thing up: another head, or this one set up for it."""
    others = [key for key in ("gripper", "suction", "magnet") if key != design.head]
    # A stock head that carries it with room to spare comes first: nothing else has to change.
    stock = [key for key in others if tuned_to_hold(make_head(key), plan, gravity, rotation) == {}]
    if stock:
        return f"A {' or a '.join(stock)} head could: \"robot\": {{\"head\": \"{stock[0]}\"}}."

    def setting(key: str, change: Dict[str, Any]) -> str:
        return "\"head\": " + json.dumps({"type": key, **change})

    own = design.make_head()
    change = tuned_to_hold(own, plan, gravity, rotation) if own.holds else None
    if change:
        what = " and ".join(word for word, name in (("wider", "opening"), ("stronger", "force")) if name in change)
        return f"A {what} {own.title.lower()} could: {setting(own.key, change)}. Or make the object lighter."
    for key in others:
        change = tuned_to_hold(make_head(key), plan, gravity, rotation)
        if change:
            what = " and ".join(word for word, name in (("wider", "opening"), ("stronger", "force")) if name in change)
            return f"A {what} {key} head could: {setting(key, change)}. Or make the object lighter."
    return "No head can carry it as it is: make it lighter or smaller."


# ----------------------------------------------------------------- validate --
def validate(data: Any, source: str = "") -> Tuple[Optional[ScenarioSpec], List[Problem]]:
    """Check a scenario. Returns ``(spec, problems)``; ``spec`` is None if any problem is an error."""
    c = _Check()
    if isinstance(data, (str, bytes)):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as exc:
            c.error("", f"This is not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}.",
                    "A scenario is one JSON object: {\"name\": ..., \"objects\": [...], \"goals\": [...]}.")
            return None, c.problems
    if not isinstance(data, dict):
        c.error("", "A scenario is an object with \"objects\" and \"goals\".",
                f"Start from `{command('example')}`, or see docs/SCENARIOS.md.")
        return None, c.problems
    c.keys("", data, TOP_KEYS, "A scenario")
    spec = ScenarioSpec(source=data)

    version = data.get("robotsim")
    if version is not None:
        text = str(version)
        try:
            major, minor = (int(v) for v in text.split(".")[:2])
            if (major, minor) > tuple(int(v) for v in FORMAT.split(".")):
                c.warn("robotsim", f"This file says it is written for RobotSim {text}; this is {FORMAT}.",
                       "Newer settings will be reported as unknown.")
        except ValueError:
            c.error("robotsim", f"The format version looks like \"{FORMAT}\", not {json.dumps(version)}.")
    for key, limit in (("name", 80), ("description", 600), ("instruction", 2000), ("group", 40), ("notes", 4000)):
        if data.get(key) is not None:
            text = c.text(key, data[key], limit)
            if text is not None:
                setattr(spec, key, text.strip())
    if not spec.name:
        spec.name = "Untitled scenario"

    spec.materials = _materials(c, data.get("materials"))
    spec.register_materials()               # so that weights and grips below are worked out with them
    spec.robot = _robot(c, data.get("robot"), spec.materials)
    spec.gravity, spec.table = _world(c, data.get("world"), spec.materials)
    spec.objects, plans = _objects(c, data.get("objects"), spec.materials)

    goal_paths: List[Tuple[str, Dict[str, Any]]] = []
    for key in ("goals", "keep"):
        raw = data.get(key)
        if raw is None:
            continue
        items = [raw] if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            c.error(key, "This has to be a list of goals.",
                    'For example: [{"type": "inside", "object": "bolt", "container": "bin"}]')
            continue
        collected: List[Dict[str, Any]] = []
        for i, item in enumerate(items):
            made = _goal(c, f"{key}[{i}]", item, plans)
            collected.extend(made)
            if key == "goals":
                goal_paths.extend((f"{key}[{i}]", g) for g in made)
        setattr(spec, key, collected)

    if data.get("time_limit") is not None:
        v = c.number("time_limit", data["time_limit"], 1.0, 900.0, "the time limit (seconds)")
        if v is not None:
            spec.time_limit = float(v)
    if data.get("hold") is not None:
        v = c.number("hold", data["hold"], 0.0, 30.0, "how long the goals must stay true (seconds)")
        if v is not None:
            spec.hold = float(v)
    names = [o.name for o in spec.objects]
    if data.get("focus") is not None:
        if data["focus"] in names:
            spec.focus = data["focus"]
        else:
            _unknown_object(c, "focus", data["focus"], names)
    if spec.focus is None:
        for goal in _walk_goals(spec.goals):
            mentioned = [n for n in _names_in(goal) if n in names and not plans[n].static]
            if mentioned:
                spec.focus = mentioned[0]
                break
        if spec.focus is None:
            spec.focus = next((n for n in names if not plans[n].static), None)
    if not spec.instruction:
        spec.instruction = describe_task(spec)

    if not c.failed:
        _feasibility(c, spec, plans, goal_paths)
    if c.failed:
        return None, c.problems
    return spec, c.problems


def describe_task(spec: ScenarioSpec) -> str:
    """The task in a sentence or two, for an agent that has not seen the file."""
    if not spec.goals:
        return "There is no set task: explore the scene."
    lines = [goal_lib.goal_text(g) for g in spec.goals]
    text = "Make all of this true at the same time: " + "; ".join(lines) + "."
    if spec.keep:
        text += " Throughout, keep this true: " + "; ".join(goal_lib.goal_text(g) for g in spec.keep) + "."
    return text


def parse(data: Any, source: str = "") -> ScenarioSpec:
    """Check a scenario and return it, or raise :class:`SpecError` listing what is wrong."""
    spec, problems = validate(data, source)
    if spec is None:
        raise SpecError(problems, source)
    return spec


def load(path: str) -> ScenarioSpec:
    """Read a scenario file. Raises :class:`SpecError` if it has problems, ``FileNotFoundError`` if it is not there."""
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    return parse(text, source=path)


def example() -> Dict[str, Any]:
    """A small complete scenario to start from."""
    return {
        "robotsim": FORMAT,
        "name": "Bolts into the bin",
        "description": "Three steel bolts stand on the table. The magnet picks each one up and drops it in the bin.",
        "robot": {"head": "magnet"},
        "world": {"table": "wood"},
        "objects": [
            {"type": "bin", "name": "bin", "at": [0.50, -0.22]},
            {"type": "bolt", "count": 3, "at": {"x": [0.40, 0.62], "y": [0.0, 0.22]}, "yaw": "random"},
        ],
        "goals": [{"type": "inside", "object": "bolt*", "container": "bin"}],
        "time_limit": 60,
    }


def json_schema() -> Dict[str, Any]:
    """A JSON Schema for scenario files, built from the catalog (for editors and for structured model output).

    It is looser than :func:`validate`: it knows the shape of the file and
    the names that exist, and leaves ranges and cross-references to it.
    """
    number = {"type": "number"}
    vec2 = {"type": "array", "items": number, "minItems": 2, "maxItems": 2}
    vec3 = {"type": "array", "items": number, "minItems": 3, "maxItems": 3}
    place = {"anyOf": [
        {"type": "array", "items": number, "minItems": 2, "maxItems": 3},
        {"const": "random"},
        {"type": "object", "properties": {"x": vec2, "y": vec2}, "additionalProperties": False},
    ]}
    materials = [m.key for m in list_materials()]
    type_names = [t.key for t in catalog.list_types()]
    params: Dict[str, Any] = {}
    for t in catalog.list_types():
        for q in t.params:
            params.setdefault(q.name, {"description": ""})
            params[q.name]["description"] = (params[q.name]["description"] + f" {t.key}: {q.help}").strip()[:600]
    object_schema: Dict[str, Any] = {
        "type": "object",
        "required": ["type"],
        "properties": {
            "name": {"type": "string", "pattern": _NAME.pattern},
            "type": {"enum": type_names},
            "material": {"type": "string", "description": "One of: " + ", ".join(materials)
                         + ", or one defined under materials."},
            "color": {"description": "A name (" + ", ".join(color_names()) + "), #rrggbb, or [r, g, b] 0..1."},
            "mass": number, "friction": number, "restitution": number, "fixed": {"type": "boolean"},
            "at": place, "on": {"type": "string"}, "in": {"type": "string"}, "offset": vec2,
            "yaw": {"anyOf": [number, {"const": "random"}]}, "rotation": vec3,
            "count": {"type": "integer", "minimum": 1, "maximum": 40}, "step": vec2,
            "contents": {"type": "array", "items": {"$ref": "#/$defs/object"}},
            "note": {"type": "string"},
            **params,
        },
    }
    goal_schema: Dict[str, Any] = {
        "type": "object",
        "required": ["type"],
        "properties": {"type": {"enum": list(goal_lib.GOAL_TYPES)}, "label": {"type": "string"}},
    }
    head_names = list(HEAD_TYPES)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "RobotSim scenario",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "robotsim": {"type": "string"},
            "name": {"type": "string"}, "description": {"type": "string"}, "instruction": {"type": "string"},
            "group": {"type": "string"}, "notes": {"type": "string"},
            "robot": {"type": "object", "additionalProperties": False, "properties": {
                "arm": {"enum": [s["key"] for s in list_robot_specs()]},
                "head": {"anyOf": [{"enum": head_names},
                                   {"type": "object", "required": ["type"],
                                    "properties": {"type": {"enum": head_names}}}]},
                "strength": number, "speed": number,
                "joints": {"type": "object", "additionalProperties": {
                    "type": "object", "additionalProperties": False,
                    "properties": {"range": vec2, "max_torque": number, "max_speed": number}}},
            }},
            "world": {"type": "object", "additionalProperties": False, "properties": {
                "gravity": {"anyOf": [{"enum": list(GRAVITY)}, number, vec3]},
                "table": {"type": "string"},
            }},
            "materials": {"type": "object", "additionalProperties": {
                "type": "object", "additionalProperties": False,
                "properties": {k: ({"type": "boolean"} if k in ("magnetic", "weldable") else
                                   {"type": "string"} if k in ("like", "title", "note") else
                                   {} if k == "color" else number) for k in MATERIAL_KEYS}}},
            "objects": {"type": "array", "items": {"$ref": "#/$defs/object"}},
            "goals": {"type": "array", "items": {"$ref": "#/$defs/goal"}},
            "keep": {"type": "array", "items": {"$ref": "#/$defs/goal"}},
            "time_limit": number, "hold": number, "focus": {"type": "string"},
        },
        "$defs": {"object": object_schema, "goal": goal_schema},
    }


__all__: Sequence[str] = (
    "FORMAT", "Problem", "SpecError", "ObjectSpec", "ScenarioSpec", "validate", "parse", "load", "example",
    "json_schema", "arrange", "can_hold", "moved_by", "describe_task", "WORKSPACE", "TABLE_TOP",
)
