"""Goals: what has to be true for a task to be done.

A goal is a small piece of data, such as ``{"type": "inside", "object":
"bolt", "container": "bin"}``. Each one is checked against what the simulator
measures (where things are, what touches what, what the head is holding), and
never against what a controller meant to do. A task is done when all its goals
are true at the same time and have stayed true for a moment.

Every goal type is listed in :data:`GOAL_TYPES` with the fields it takes, so
the scenario validator, the command line and the agent tools all describe the
same thing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p

from .geometry import quat_conjugate, quat_multiply, quat_to_matrix

TABLE_TOP = 0.42
STILL_SPEED = 0.05          # m/s: slower than this counts as lying still
STILL_SPIN = 1.0            # rad/s

Check = Tuple[bool, str]    # (is it true, a few words on how far off it is)


@dataclass(frozen=True)
class Field:
    name: str
    kind: str               # object | container | support | zone | position | number | joint | state | goal | goals
    required: bool = True
    default: Any = None
    help: str = ""


@dataclass(frozen=True)
class GoalType:
    key: str
    summary: str
    fields: Tuple[Field, ...]
    check: Callable[..., Check]
    text: Callable[[Dict[str, Any]], str]
    moves: bool = False     # does reaching it mean carrying the object somewhere?
    example: Optional[Dict[str, Any]] = None

    def describe(self) -> Dict[str, Any]:
        return {
            "type": self.key,
            "summary": self.summary,
            "fields": [
                {"name": f.name, "kind": f.kind, "required": f.required,
                 **({"default": f.default} if f.default is not None else {}), "help": f.help}
                for f in self.fields
            ],
            "example": self.example or {"type": self.key},
        }


# ------------------------------------------------------------ measurements --
def _cm(value: float) -> str:
    return f"{abs(value) * 100:.1f} cm"


def is_held(env, name: str) -> bool:
    if not env.grasped:
        return False
    if env.grasped_object == name:
        return True
    return name in getattr(env.head, "holding", ())


def is_still(env, name: str) -> bool:
    speed, spin = env.object_speed(name)
    return speed < STILL_SPEED and spin < STILL_SPIN


def lowest_z(env, name: str) -> float:
    """World height of the lowest point of a named body."""
    pos, orn = env.object_pose(name)
    thing = env.things.get(name)
    if thing is None:
        aabb = p.getAABB(env.objects[name], physicsClientId=env.cid)
        return float(aabb[0][2])
    return float(pos[2] + thing.plan.lowest(tuple(orn)))


def tilt(env, name: str) -> float:
    """Angle between a body's own up axis and straight up (rad)."""
    R = quat_to_matrix(env.object_pose(name)[1])
    return math.acos(max(-1.0, min(1.0, float(R[2, 2]))))


def touching(env, a: str, b: str, reach: float = 0.002) -> bool:
    body_a = env.objects[a]
    body_b = env.table_id if b == "table" else env.objects[b]
    return bool(p.getClosestPoints(body_a, body_b, reach, physicsClientId=env.cid))


def _settled(env, name: str) -> Optional[str]:
    """None if the object has been let go and lies still, else what is in the way."""
    if is_held(env, name):
        return "still held"
    if not is_still(env, name):
        return "still moving"
    return None


def _in_frame(pos: np.ndarray, frame: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return quat_to_matrix(frame[1]).T @ (np.asarray(pos, dtype=np.float64) - np.asarray(frame[0], dtype=np.float64))


# ------------------------------------------------------------------ checks --
def check_inside(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    name, container = goal["object"], goal["container"]
    plan = env.things[container].plan
    cavity = plan.cavity
    frame = env.part_pose(container, cavity.part)
    pos, orn = env.object_pose(name)
    local = _in_frame(pos, frame)
    thing = env.things.get(name)
    # How far the object's lowest point is below its origin, seen from the container.
    relative = quat_multiply(quat_conjugate(frame[1]), orn)
    drop = -thing.plan.lowest(relative) if thing is not None else 0.04
    height = 2 * drop
    depth = cavity.high[2] - cavity.low[2]
    margin = 0.003
    off = max(cavity.low[0] - local[0], local[0] - cavity.high[0], cavity.low[1] - local[1],
              local[1] - cavity.high[1])
    if off > margin:
        gap = float(np.linalg.norm(local[:2] - np.clip(local[:2], cavity.low[:2], cavity.high[:2])))
        return False, f"{_cm(gap)} outside"
    bottom = local[2] - drop
    engage = min(0.02, 0.5 * depth, 0.5 * height)
    if bottom > cavity.high[2] - engage:
        return False, f"{_cm(bottom - cavity.low[2])} above the bottom"
    if bottom < cavity.low[2] - 0.006:
        return False, "below it"
    if not cavity.open_top and local[2] > cavity.high[2]:
        return False, "sticking out"
    waiting = _settled(env, name)
    return (False, waiting) if waiting else (True, "")


def _threaded_on(env, name: str, support_name: str) -> Optional[bool]:
    """Whether a part with a hole is on a bolt or a pin that passes through it: a nut or a washer on its stud.

    It is on a round piece of the support when its middle lies inside the
    piece along its length, no further from its axis than the hole is wide,
    and its hole points along the piece (within 25 degrees: a nut that hangs
    askew on the end of a bolt is not on it). None when the two are not made
    for it: no hole, or nothing round about as wide as the hole.
    """
    part, support = env.things.get(name), env.things.get(support_name)
    hole = float(part.plan.features.get("hole", 0.0) or 0.0) if part is not None else 0.0
    if hole <= 0.0 or support is None:
        return None
    pos, orn = env.object_pose(name)
    frame = env.object_pose(support_name)
    local = _in_frame(pos, frame)
    axis = quat_to_matrix(frame[1]).T @ quat_to_matrix(orn)[:, 2]          # the way the hole points, seen from it
    fits = None
    for e in support.plan.all_elements():
        if e.kind != "cylinder" or not e.collide or not 0.5 * hole <= 2 * float(e.size[0]) <= 1.5 * hole:
            continue
        fits = False
        turn = quat_to_matrix(e.rotation)
        along = turn.T @ (np.asarray(local, dtype=np.float64) - np.asarray(e.position))
        if 2 * float(e.size[0]) <= hole and abs(float(along[2])) <= float(e.size[1]) / 2 \
                and math.hypot(float(along[0]), float(along[1])) <= hole / 2 \
                and abs(float(turn[:, 2] @ axis)) >= math.cos(math.radians(25.0)):
            return True
    return fits


def check_on(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    name, support = goal["object"], goal["support"]
    pos, _orn = env.object_pose(name)
    if support == "table":
        if not touching(env, name, "table"):
            return False, f"{_cm(lowest_z(env, name) - TABLE_TOP)} above the table"
    else:
        spos, sorn = env.object_pose(support)
        local = _in_frame(pos, (spos, sorn))
        thing = env.things.get(support)
        if thing is not None:
            low, high = thing.plan.bounds()
            half = (high - low) / 2
            centre = (high + low) / 2
        else:
            half, centre = np.array([0.04, 0.04, 0.04]), np.zeros(3)
        away = np.abs(local[:2] - centre[:2]) - half[:2]
        if float(np.max(away)) > 0.0:
            return False, f"{_cm(float(np.linalg.norm(np.maximum(away, 0.0))))} off to the side"
        threaded = _threaded_on(env, name, support)
        if threaded is False and touching(env, name, support):
            return False, "resting on its end, not around it"
        if lowest_z(env, name) < spos[2] + centre[2] and not threaded:
            return False, "not on top of it"
        if not touching(env, name, support):
            return False, "not resting on it"
    waiting = _settled(env, name)
    return (False, waiting) if waiting else (True, "")


def check_at(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    name = goal["object"]
    target = np.asarray(goal["position"], dtype=np.float64)
    pos, _orn = env.object_pose(name)
    distance = float(np.linalg.norm(pos[:len(target)] - target))
    if distance > float(goal["tolerance"]):
        return False, f"{_cm(distance)} away"
    waiting = _settled(env, name)
    return (False, waiting) if waiting else (True, "")


def check_in_zone(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    name, zone = goal["object"], goal["zone"]
    features = env.things[zone].plan.features
    local = _in_frame(env.object_pose(name)[0], env.object_pose(zone))
    sx, sy = features["size"]
    if features.get("shape") == "round":
        away = float(np.linalg.norm(local[:2])) - sx / 2
    else:
        away = float(max(abs(local[0]) - sx / 2, abs(local[1]) - sy / 2))
    if away > 0.0:
        return False, f"{_cm(away)} outside"
    if abs(lowest_z(env, name) - (env.object_pose(zone)[0][2] - 0.001)) > 0.012:
        return False, "not down on it"
    waiting = _settled(env, name)
    return (False, waiting) if waiting else (True, "")


def check_stacked(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    names = goal["objects"]
    for lower, upper in zip(names, names[1:]):
        ok, why = check_on(env, {"object": upper, "support": lower}, memory)
        if not ok:
            return False, f"{upper}: {why}"
    return True, ""


def check_lifted(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    name = goal["object"]
    clear = lowest_z(env, name) - TABLE_TOP
    if clear < float(goal["height"]):
        return False, f"{_cm(max(0.0, clear))} up"
    if not is_held(env, name):
        return False, "not held"
    return True, ""


def check_upright(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    name = goal["object"]
    angle = math.degrees(tilt(env, name))
    if angle > 20.0:
        return False, f"leaning {angle:.0f} degrees"
    return True, ""


def check_toppled(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    name = goal["object"]
    angle = math.degrees(tilt(env, name))
    if angle < 45.0:
        return False, "still standing" if angle < 10.0 else f"leaning {angle:.0f} degrees"
    if not is_still(env, name):
        return False, "still moving"
    return True, ""


def joint_target(plan, goal: Dict[str, Any]) -> Tuple[Any, str, float, float]:
    """(joint, what is asked: "value" | "at_least" | "at_most", the number, the tolerance)."""
    joint = plan.joint(goal["joint"]) if goal.get("joint") else plan.parts[0].joint
    span = float(joint.upper - joint.lower)
    if goal.get("state") is not None:
        value = float(joint.states[goal["state"]])
        # A named end of the travel is reached from the inside: "open" means nearly all the way out.
        if abs(value - joint.upper) < 1e-9:
            return joint, "at_least", value - 0.08 * span, 0.0
        if abs(value - joint.lower) < 1e-9:
            return joint, "at_most", value + 0.08 * span, 0.0
        return joint, "value", value, 0.08 * span
    scale = math.pi / 180.0 if joint.kind == "revolute" else 1.0
    if goal.get("at_least") is not None:
        return joint, "at_least", float(goal["at_least"]) * scale, 0.0
    if goal.get("at_most") is not None:
        return joint, "at_most", float(goal["at_most"]) * scale, 0.0
    tolerance = goal.get("tolerance")
    return joint, "value", float(goal["value"]) * scale, (float(tolerance) * scale if tolerance is not None
                                                           else 0.05 * span)


def check_joint(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    name = goal["object"]
    plan = env.things[name].plan
    joint, how, target, tolerance = joint_target(plan, goal)
    value = env.joint_positions_of(name)[joint.name]

    def show(v: float) -> str:
        # Rounded before it is printed, so a hair below zero reads "0" and not "-0".
        if joint.kind == "revolute":
            return f"{int(round(math.degrees(v)))}\N{DEGREE SIGN}"
        return f"{round(v * 100, 1) + 0.0:.1f} cm"

    if how == "at_least" and value < target:
        return False, f"at {show(value)}, needs {show(target)} or more"
    if how == "at_most" and value > target:
        return False, f"at {show(value)}, needs {show(target)} or less"
    if how == "value" and abs(value - target) > tolerance:
        return False, f"at {show(value)}, needs {show(target)}"
    return True, ""


def check_pressed(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    name = goal["object"]
    plan = env.things[name].plan
    joint = plan.joint(goal["joint"]) if goal.get("joint") else plan.parts[0].joint
    value = env.joint_positions_of(name)[joint.name]
    key = ("pressed", name, joint.name)
    if value >= joint.lower + 0.8 * (joint.upper - joint.lower):
        memory[key] = True
    if memory.get(key):
        return True, ""
    return False, f"{_cm(value)} down of {_cm(joint.upper)}"


def check_welded(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    a, b = goal["objects"]
    seam = env.welds.seam_between(a, b)
    if seam is None:
        return False, "no seam: they do not touch"
    if goal.get("length") is not None:
        if seam.fused_length < float(goal["length"]):
            return False, f"{_cm(seam.fused_length)} of {_cm(float(goal['length']))} fused"
        return True, ""
    if seam.coverage < float(goal["coverage"]):
        return False, f"{seam.coverage * 100:.0f}% of the seam fused"
    return True, ""


def check_reached(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    tool = np.asarray(p.getLinkState(env.robot_id, env.ee_link_index, computeForwardKinematics=True,
                                     physicsClientId=env.cid)[4], dtype=np.float64)
    if goal.get("object") is not None:
        target = env.object_pose(goal["object"])[0]
    else:
        target = np.asarray(goal["position"], dtype=np.float64)
    distance = float(np.linalg.norm(tool - target))
    if distance > float(goal["distance"]):
        return False, f"{_cm(distance)} away"
    return True, ""


def check_held(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    return (True, "") if is_held(env, goal["object"]) else (False, "not held")


def check_any(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    reasons = []
    for inner in goal["of"]:
        ok, why = evaluate(env, inner, memory)
        if ok:
            return True, ""
        reasons.append(why)
    return False, "none of them yet"


def check_not(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    ok, _why = evaluate(env, goal["goal"], memory)
    return (False, "it is") if ok else (True, "")


# -------------------------------------------------------------------- text --
def _position_text(position: Sequence[float]) -> str:
    return "(" + ", ".join(f"{float(v):.2f}" for v in position) + ")"


def _joint_text(goal: Dict[str, Any]) -> str:
    name = goal["object"]
    if goal.get("state") is not None:
        return f"{name} is {goal['state']}"
    joint = goal.get("joint") or "joint"
    if goal.get("at_least") is not None:
        return f"{name}: {joint} at least {goal['at_least']:g}"
    if goal.get("at_most") is not None:
        return f"{name}: {joint} at most {goal['at_most']:g}"
    return f"{name}: {joint} at {goal['value']:g}"


def _welded_text(goal: Dict[str, Any]) -> str:
    a, b = goal["objects"]
    if goal.get("length") is not None:
        return f"{a} and {b} are welded along {float(goal['length']) * 100:.0f} cm"
    return f"{a} and {b} are welded ({float(goal['coverage']) * 100:.0f}% of the seam)"


def _not_text(inner: Dict[str, Any]) -> str:
    """A goal that must stay false, said the way a person would say the rule."""
    if not inner.get("label"):
        kind = inner.get("type")
        if kind == "inside":
            return f"{inner['object']} stays out of the {inner['container']}"
        if kind == "on":
            return f"{inner['object']} stays off the {inner['support']}"
        if kind == "in_zone":
            return f"{inner['object']} stays off the {inner['zone']}"
        if kind == "toppled":
            return f"{inner['object']} does not fall over"
        if kind == "held":
            return f"{inner['object']} is not picked up"
        if kind == "pressed":
            return f"{inner['object']} is not pressed"
    return "never: " + goal_text(inner)


F = Field
_EVERY = " `name*` means every object whose name starts that way."
GOAL_TYPES: Dict[str, GoalType] = {}


def _register(goal_type: GoalType) -> None:
    GOAL_TYPES[goal_type.key] = goal_type


_register(GoalType(
    "inside", "An object has been put into a container (a bin, crate, cup, drawer, or the hole of a plate) "
    "and let go.",
    (F("object", "object", help="What to put in. `bolt*` means every object whose name starts with bolt."),
     F("container", "container", help="What it goes into.")),
    check_inside, lambda g: f"{g['object']} is in the {g['container']}", moves=True,
    example={"type": "inside", "object": "bolt*", "container": "bin"},
))
_register(GoalType(
    "on", "An object rests on top of another one (or on the table) and has been let go. A part with a hole, such "
          "as a nut or a washer, is also on a bolt or a pin that passes through it.",
    (F("object", "object", help="What has to rest there." + _EVERY),
     F("support", "support", help="What it rests on: an object's name, or `table`.")),
    check_on, lambda g: f"{g['object']} is on the {g['support']}",
    moves=True, example={"type": "on", "object": "cube", "support": "platform"},
))
_register(GoalType(
    "at", "An object lies at a position on the table and has been let go.",
    (F("object", "object", help="What has to lie there."),
     F("position", "position", help="[x, y] in metres (or [x, y, z] for its centre)."),
     F("tolerance", "number", False, 0.03, "How far off it may be (m).")),
    check_at, lambda g: f"{g['object']} is at {_position_text(g['position'])}", moves=True,
    example={"type": "at", "object": "puck", "position": [0.6, 0.1], "tolerance": 0.04},
))
_register(GoalType(
    "in_zone", "An object lies inside a zone marker and has been let go.",
    (F("object", "object", help="What has to lie on the zone." + _EVERY),
     F("zone", "zone", help="The name of a `zone` object.")),
    check_in_zone, lambda g: f"{g['object']} is on the {g['zone']}", moves=True,
    example={"type": "in_zone", "object": "cube", "zone": "goal"},
))
_register(GoalType(
    "stacked", "Objects are stacked on one another, listed from the bottom up.",
    (F("objects", "objects", help="Two or more names, bottom first."),),
    check_stacked, lambda g: " on ".join(reversed(g["objects"])), moves=True,
    example={"type": "stacked", "objects": ["base", "middle", "top"]},
))
_register(GoalType(
    "lifted", "The head is holding an object clear of the table.",
    (F("object", "object", help="What the head has to be holding up."),
     F("height", "number", False, 0.10, "How far its underside must be off the table (m).")),
    check_lifted, lambda g: f"{g['object']} is held {float(g['height']) * 100:.0f} cm up", moves=True,
    example={"type": "lifted", "object": "weight", "height": 0.15},
))
_register(GoalType(
    "upright", "An object is standing (within 20 degrees of straight up).",
    (F("object", "object", help="What has to be standing." + _EVERY),),
    check_upright, lambda g: f"{g['object']} is standing",
    example={"type": "upright", "object": "bottle"},
))
_register(GoalType(
    "toppled", "An object has fallen over and come to rest.",
    (F("object", "object", help="What has to be lying down." + _EVERY),),
    check_toppled, lambda g: f"{g['object']} has fallen over",
    example={"type": "toppled", "object": "domino*"},
))
_register(GoalType(
    "joint", "A moving part of a fixture is where you want it: a drawer open, a door closed, a lever on.",
    (F("object", "object", help="The fixture (a drawer, door, lever or button)."),
     F("joint", "joint", False, None, "Which joint, if it has more than one."),
     F("state", "state", False, None, "A named position: open | closed (drawer, door), on | off (lever)."),
     F("value", "number", False, None, "An exact position: metres for a slide, degrees for a hinge."),
     F("at_least", "number", False, None, "At least this far."),
     F("at_most", "number", False, None, "At most this far."),
     F("tolerance", "number", False, None, "How close to `value` it must be.")),
    check_joint, _joint_text,
    example={"type": "joint", "object": "cabinet", "state": "open"},
))
_register(GoalType(
    "pressed", "A button has been pushed down (it counts once, even after it springs back).",
    (F("object", "object", help="The button."), F("joint", "joint", False, None, "Which joint, if not the first.")),
    check_pressed, lambda g: f"{g['object']} has been pressed",
    example={"type": "pressed", "object": "button"},
))
_register(GoalType(
    "welded", "Two parts are joined along the seam between them.",
    (F("objects", "objects", help="The two parts."),
     F("coverage", "number", False, 0.9, "The share of the seam that must be fused, 0 to 1."),
     F("length", "number", False, None, "Or: this many metres of it.")),
    check_welded, _welded_text,
    example={"type": "welded", "objects": ["plate_a", "plate_b"], "coverage": 0.9},
))
_register(GoalType(
    "reached", "The tool centre point is at an object's centre, or at a point in space.",
    (F("object", "object", False, None, "Reach this object,"),
     F("position", "position", False, None, "or this point [x, y, z]."),
     F("distance", "number", False, 0.02, "How close (m).")),
    check_reached,
    lambda g: f"the tool is at {'the ' + g['object'] if g.get('object') else _position_text(g['position'])}",
    example={"type": "reached", "object": "cube", "distance": 0.02},
))
_register(GoalType(
    "held", "The head is holding an object (a pinch, a vacuum seal, or steel on the magnet).",
    (F("object", "object", help="What the head has to be holding."),),
    check_held, lambda g: f"{g['object']} is held",
    example={"type": "held", "object": "wrench"},
))
_register(GoalType(
    "any", "At least one of several goals is true.",
    (F("of", "goals", help="A list of goals."),),
    check_any, lambda g: " or ".join(goal_text(inner) for inner in g["of"]),
    example={"type": "any", "of": [{"type": "inside", "object": "ball", "container": "cup"},
                                   {"type": "inside", "object": "ball", "container": "bin"}]},
))
_register(GoalType(
    "not", "A goal is not true. Under `keep` it is a rule: something that must never happen.",
    (F("goal", "goal", help="The goal that must stay false."),),
    check_not, lambda g: _not_text(g["goal"]),
    example={"type": "not", "goal": {"type": "toppled", "object": "bottle"}},
))


# ---------------------------------------------------------------- using it --
def goal_text(goal: Dict[str, Any]) -> str:
    if goal.get("label"):
        return str(goal["label"])
    return GOAL_TYPES[goal["type"]].text(goal)


def evaluate(env, goal: Dict[str, Any], memory: Dict[str, Any]) -> Check:
    """Is this goal true right now? ``memory`` carries what a goal has to remember (a button pressed)."""
    try:
        ok, why = GOAL_TYPES[goal["type"]].check(env, goal, memory)
    except KeyError as exc:                 # something the goal names is no longer in the scene
        return False, f"missing {exc}"
    return bool(ok), str(why)


def status(env, goals: Sequence[Dict[str, Any]], memory: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The checklist for a set of goals: one line each, with whether it is true now."""
    out = []
    for goal in goals:
        ok, why = evaluate(env, goal, memory)
        out.append({"type": goal["type"], "text": goal_text(goal), "met": ok, "detail": why})
    return out


def names_in(goal: Dict[str, Any]) -> List[str]:
    """Every object a goal names, the goals nested in it included."""
    names: List[str] = []
    kind = GOAL_TYPES.get(goal.get("type"))
    if kind is None:
        return names
    for field in kind.fields:
        value = goal.get(field.name)
        if value is None:
            continue
        if field.kind in ("object", "container", "support", "zone"):
            names.append(str(value))
        elif field.kind == "objects":
            names.extend(str(v) for v in value)
        elif field.kind == "goal" and isinstance(value, dict):
            names.extend(names_in(value))
        elif field.kind == "goals":
            for inner in value:
                if isinstance(inner, dict):
                    names.extend(names_in(inner))
    return names


def catalog_goals() -> List[Dict[str, Any]]:
    return [g.describe() for g in GOAL_TYPES.values()]


__all__: Sequence[str] = ("GOAL_TYPES", "GoalType", "Field", "evaluate", "status", "goal_text", "catalog_goals",
                          "is_held", "is_still", "lowest_z", "tilt", "touching", "joint_target", "names_in")
