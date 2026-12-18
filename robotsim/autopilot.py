"""The general autopilot: it works a scenario out from its goals.

The three stock tasks each have a hand-written controller. A scenario written
as data has none, so this one reads the goals ("bolt1 is in the bin", "the
drawer is closed", "the two plates are welded") and does what each one needs
with whatever head is mounted: pick things up and put them down, stack them,
open and close drawers and doors, press buttons, flip levers, knock things
over, push them along, and run a weld along a seam.

Like the other controllers it uses only what an agent gets: the observation
(where things are, what the head holds, which goals are true) and inverse
kinematics, plus the scenario itself for the shapes of the things in it. It
is not clever: it works from straight above, one goal at a time, and gives
up on a goal after three tries. Its use is to show that a scenario can be
solved, and to be read by people writing their own agents.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple

import numpy as np

from . import catalog
from . import goals as goal_lib
from .controllers import IkFn, _TopDownController, flat_yaw, tool_yaw, top_down_quat, wrap_angle
from .geometry import bounds, quat_from_axis_angle, quat_to_matrix
from .heads import can_hold as head_can_hold
from .spec import ScenarioSpec, TABLE_TOP, WORKSPACE, arrange, can_hold

Move = Tuple[np.ndarray, np.ndarray]
Script = Generator[Move, None, Any]
UP = np.array([0.0, 0.0, 1.0])
DOWN = np.array([0.0, 0.0, -1.0])
MAX_TRAVEL_Z = 0.80             # every bundled arm reaches this high over the whole work area
STILL = 0.005                   # a joint turning slower than this (rad/s) has stopped
FACE_PRESS = 3.0                # N: a magnet or a cup putting something down stops when its face pushes this hard
FINGER_WIDTH = 0.026            # how much of a handle one finger pad covers


class Stuck(Exception):
    """A step that could not be done. The message says what, in words for the status line."""


class OutOfReach(Stuck):
    """The arm cannot get the tool there. Trying again would end the same way."""


def _nearest(yaw: float, reference: float, period: float = math.pi) -> float:
    """The equivalent of ``yaw`` (it repeats every ``period``) that is closest to ``reference``."""
    return yaw + period * round((reference - yaw) / period)


def _wrap(angle: float, period: float) -> float:
    return angle - period * round(angle / period)


# ------------------------------------------------------- where to take hold --
def _support(elements: Sequence[Any], R: np.ndarray, direction: Sequence[float]) -> float:
    """How far a thing turned by ``R`` reaches from its origin along a world direction."""
    local = R.T @ np.asarray(direction, dtype=np.float64)
    return float(max(e.support(local) for e in elements))


def _heading(R: np.ndarray, quat: Sequence[float]) -> float:
    """Which way a thing is turned on the table: the heading of its own x axis when it stands the way it was made."""
    if R[2, 2] > 0.7:
        return float(math.atan2(R[1, 0], R[0, 0]))
    return float(flat_yaw(quat))


def weight_point(plan: Any, pos: Sequence[float], R: np.ndarray) -> Optional[np.ndarray]:
    """Where the weight of a thing sits, as it lies now. None for a thing with moving parts."""
    if plan.parts:
        return None
    return np.asarray(pos, dtype=np.float64) + R @ np.asarray(plan.mass_properties().com, dtype=np.float64)


def off_balance(option: Tuple[np.ndarray, float, float], weight: Optional[np.ndarray]) -> float:
    """How far to one side of a grip the weight of the thing hangs (m).

    Two pads hold a thing on a line between them, and it can turn about that
    line. Weight to one side of the line is what turns it: taken by the far
    end of its handle, a hammer swings head down in the fingers.
    """
    if weight is None:
        return 0.0
    point, yaw, _width = option
    across = np.array([-math.sin(yaw), math.cos(yaw)])
    return float(abs((weight[:2] - np.asarray(point, dtype=np.float64)[:2]) @ across))


def _balanced(elements: Sequence[Any], R: np.ndarray, pos: np.ndarray, centre: np.ndarray, weight: np.ndarray,
              d: np.ndarray, n: np.ndarray, room: float) -> Optional[Tuple[np.ndarray, float]]:
    """A grip nearer the weight than the middle of a thing, where the fingers still fit across it."""
    lean = float((weight - centre) @ n)
    half = FINGER_WIDTH / 2
    reach = min(_support(elements, R, n), _support(elements, R, -n))
    solid = [e for e in elements if e.collide]
    for k in range(int(abs(lean) / 0.005) + 1):
        shift = lean - math.copysign(0.005 * k, lean)
        station = float((centre - pos) @ n) + shift
        if abs(shift) < 0.005 or abs(station) > max(reach - half, 0.0):
            continue
        # What the fingers would close on there: every piece that crosses the strip they cover.
        here = [e for e in solid if -_support([e], R, -n) < station + half and _support([e], R, n) > station - half]
        if not here:
            continue
        ahead, behind = _support(here, R, d), _support(here, R, -d)
        if ahead + behind <= room:
            return pos + d * (ahead - behind) / 2 + n * station, ahead + behind
    return None


def grasp_options(plan: Any, pos: Sequence[float], quat: Sequence[float], room: float, reference: float,
                  elements: Optional[Sequence[Any]] = None) -> List[Tuple[np.ndarray, float, float]]:
    """Every way two fingers can take a thing from above as it lies now.

    Each is (the middle of the grip, the heading the fingers close along,
    how thick the thing is there). ``room`` is how far the fingers open, less
    the clearance they need; ``reference`` is the heading the hand has now,
    and of the equal ways round a grip the one nearest to it is offered.
    Nothing is returned when the thing is too wide whichever way it is taken.

    A thing with no grip of its own is taken across its middle, or nearer to
    where its weight is when that is well off the middle, so it hangs level.
    """
    pos = np.asarray(pos, dtype=np.float64)
    R = quat_to_matrix(quat)
    if elements is None:
        elements = plan.all_elements()
    options: List[Tuple[np.ndarray, float, float]] = []
    if R[2, 2] > 0.9:                                    # standing the way it was made
        for grasp in plan.grasps:
            if grasp.part or grasp.width > room:
                continue
            axis = R @ np.asarray(grasp.axis, dtype=np.float64)
            if abs(axis[2]) > 0.3:
                continue
            point = pos + R @ np.asarray(grasp.position, dtype=np.float64)
            base = math.atan2(axis[1], axis[0])
            if grasp.symmetry == 0.0:                    # round: any heading will do
                for k in range(4):
                    options.append((point, _nearest(reference + k * math.pi / 4, reference), grasp.width))
            else:
                options.append((point, _nearest(base, reference), grasp.width))
    if not options:                                      # lying some other way: across its narrower side
        weight = weight_point(plan, pos, R)
        base = _heading(R, quat)
        top = float(pos[2] + _support(elements, R, UP))
        bottom = float(pos[2] - _support(elements, R, DOWN))
        for k in (0, 1):
            yaw = base + k * math.pi / 2
            d = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            n = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            ahead, behind = _support(elements, R, d), _support(elements, R, -d)
            width = ahead + behind
            if width > room:
                continue
            centre = pos + d * (ahead - behind) / 2 + n * (_support(elements, R, n) - _support(elements, R, -n)) / 2
            if weight is not None and abs(float((weight - centre) @ n)) > 0.01:
                nearer = _balanced(elements, R, pos, centre, weight, d, n, room)
                if nearer is not None:
                    centre, width = nearer
            z = (top + bottom) / 2 if top - bottom <= 0.09 else top - 0.04
            options.append((np.array([centre[0], centre[1], z]), _nearest(yaw, reference), width))
    return options


def grip_height(head: Any, point_z: float, top: float, bottom: float) -> float:
    """How low the tool centre goes to close two fingers on a thing: around its middle, but never palm first."""
    thin = top - bottom < 0.02
    low = bottom + (0.028 if thin else float(head.floor))
    # Something tall is taken near its top: the palm sits a finger's length above the fingertips.
    palm = float(head.params.get("finger_length", 0.08)) - 0.025 - 0.010
    return float(max(point_z, low, top - palm))


def magnet_point(plan: Any, pos: Sequence[float], R: np.ndarray, head: Any = None) -> np.ndarray:
    """Where a magnet comes down on a thing as it lies now: over the middle of its steel (a hammer's head).

    With the ``head`` given, the height is where its face stops on the thing
    (``heads.magnet_landing``); without, the middle of the steel itself.
    """
    from .geometry import matrix_to_quat
    from .heads import magnet_landing, steel_middle
    pos = np.asarray(pos, dtype=np.float64)
    local = steel_middle(plan)
    if local is None:
        return pos
    if head is not None and head.key == "magnet":
        landing = magnet_landing(head, plan, matrix_to_quat(R))
        if landing is not None:
            return pos + np.asarray(landing["point"], dtype=np.float64)
    return pos + R @ local


def hang_below(env: Any, over: str = "") -> float:
    """How far what the head carries reaches below the tool centre (0 with an empty hand, or over the load itself)."""
    held = env.grasped_object if env.grasped else None
    if not held or held == over or held not in env.objects:
        return 0.0
    import pybullet as p
    lowest = float(p.getAABB(env.objects[held], physicsClientId=env.cid)[0][2])
    thing = env.things.get(held)
    if thing is not None and not thing.plan.parts:
        pos, quat = (np.asarray(v, dtype=np.float64) for v in env.object_pose(held))
        lowest = float(pos[2] - _support(thing.plan.all_elements(), quat_to_matrix(quat), DOWN))
    tool_z = float(np.asarray(env._get_ee_pose()[0])[2])
    return float(max(0.0, tool_z - lowest))


def approach(env: Any, name: str, hand_yaw: float = 0.0) -> Dict[str, Any]:
    """Where the mounted head takes hold of a thing from above, as the autopilot would.

    For a person driving by hand: "above the hammer" means above the place on
    its handle where the fingers go, turned to close across it, and "above
    the cabinet" means above the bar on its drawer. ``position`` is where the
    tool centre is when the head takes hold, ``top`` how high the thing
    stands (hover above that), ``yaw`` the heading to turn the tool to (None
    when the head does not care), and ``grip`` names the place when it is not
    simply the middle of the thing. ``hang`` is how far whatever the head
    carries reaches below the tool centre: to pass over this thing, or to
    put the load down on it, the tool has to stay that much higher.
    """
    if name not in env.objects:
        raise KeyError(f"There is nothing called '{name}' in this scene.")
    pos, quat = (np.asarray(v, dtype=np.float64) for v in env.object_pose(name))
    R = quat_to_matrix(quat)
    head = env.head
    thing = env.things.get(name)
    out: Dict[str, Any] = {"name": name, "position": [float(v) for v in pos], "top": float(pos[2]),
                           "yaw": None, "grip": "", "hang": hang_below(env, name)}
    if thing is None:
        # A stock cube: square the fingers to its sides.
        import pybullet as p
        low, high = p.getAABB(env.objects[name], physicsClientId=env.cid)
        out["top"] = float(high[2])
        if head.key == "gripper":
            out["yaw"] = _nearest(_heading(R, quat), hand_yaw, math.pi / 2)
            out["position"][2] = grip_height(head, float(pos[2]), float(high[2]), float(low[2]))
        else:
            out["position"][2] = float(high[2])
        return out

    plan = thing.plan
    elements = plan.all_elements()
    top = float(pos[2] + _support(elements, R, UP))
    bottom = float(pos[2] - _support(elements, R, DOWN))
    out["top"] = top
    point = np.array([pos[0], pos[1], top])
    key = head.key

    if key == "gripper":
        handle = next((g for g in plan.grasps if g.part), None) if plan.parts else None
        if handle is not None:
            ppos, pquat = env.part_pose(name, handle.part)
            pR = quat_to_matrix(pquat)
            axis = pR @ np.asarray(handle.axis, dtype=np.float64)
            point = np.asarray(ppos, dtype=np.float64) + pR @ np.asarray(handle.position, dtype=np.float64)
            point[2] = max(point[2], bottom + float(head.floor))
            out["yaw"] = _nearest(math.atan2(axis[1], axis[0]), hand_yaw)
            out["grip"] = handle.label or "handle"
        elif not plan.static:
            room = float(head.params["opening"]) - catalog.GRASP_ROOM
            options = grasp_options(plan, pos, quat, room, hand_yaw, elements)
            if options:
                weight = weight_point(plan, pos, R)
                spot, yaw, _width = min(options, key=lambda o: (round(off_balance(o, weight) / 0.005),
                                                               abs(wrap_angle(o[1] - hand_yaw))))
                point = np.array([spot[0], spot[1], grip_height(head, float(spot[2]), top, bottom)])
                out["yaw"] = float(yaw)
                if float(np.linalg.norm(spot[:2] - pos[:2])) > 0.01 and R[2, 2] > 0.9:
                    first = next((g for g in plan.grasps if not g.part), None)
                    out["grip"] = (first.label if first else "") or ""
    elif key == "magnet" and not plan.static:
        point = magnet_point(plan, pos, R, head)            # where its face stops on the thing
    elif key == "welder":
        seams = [s for s in env.welds.summary(env) if name in s["between"] and s["path"]] if env.welds else []
        seams.sort(key=lambda s: s["coverage"])
        if seams:
            start = np.asarray(seams[0]["path"][0][0], dtype=np.float64)
            point = start.copy()
            out["grip"] = "seam"
    out["position"] = [float(v) for v in point]
    return out


def put_down(planner: "TaskController", obs: Dict[str, Any], held: str, over: str, hand_yaw: float
             ) -> Optional[Dict[str, Any]]:
    """Where the tool hovers to bring what it carries down in its place in, or on, another thing.

    For a person driving by hand with something in the gripper: "above the
    tray" then means above a free place in the tray for what is held, turned
    to lie along it, as the autopilot would put it. ``planner`` is the
    scenario's autopilot, used here only for its arithmetic. Returns the tool
    position on the table (``xy``), the heading for the tool (``yaw``) and
    where the thing will lie (``place``); None when ``over`` is not somewhere
    things are put (the tool then goes above it as with an empty hand).
    """
    plans = planner.plans
    if held not in plans or over not in plans or held == over or plans[held].static:
        return None
    planner.obs = obs
    planner._slots = {}
    target = plans[over]
    if target.cavity is not None:
        where: Tuple[Any, ...] = ("inside", over)
    elif target.kind == "zone":
        where = ("zone", over)
    elif held in planner._bound_for(("on", over)) or (target.top is not None and target.static):
        where = ("on", over)
    else:
        return None
    try:
        spot = planner._clear_place(held, over, planner._spot(held, where))
    except Stuck:
        return None
    size = plans[held].size()
    round_ = abs(size[0] - size[1]) < 0.002
    turn = 0.0
    if spot["yaw"] is not None and not (round_ and not spot.get("square")):
        turn = _wrap(spot["yaw"] - planner._yaw_of(held), math.pi / 2 if round_ else math.pi)
    offset = planner._ee()[:2] - planner._pos(held)[:2]
    c, s = math.cos(turn), math.sin(turn)
    offset = np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])
    xy = np.asarray(spot["xy"], dtype=np.float64) + offset
    return {"xy": [float(xy[0]), float(xy[1])], "yaw": float(hand_yaw + turn),
            "place": [float(spot["xy"][0]), float(spot["xy"][1])]}


# ------------------------------------------------------------- what it can do --
def _plannable(goal: Dict[str, Any], spec: ScenarioSpec, plans: Dict[str, Any], head: Any, g: float) -> Tuple[bool, str]:
    kind = goal["type"]
    title = head.title.lower()

    def holdable(name: str) -> Tuple[bool, str]:
        if plans[name].static:
            return False, f"{name} is fixed in place"
        ok, why = can_hold(spec.robot, plans[name], g, spec.lie(name))
        return ok, ("" if ok else f"the {title} cannot pick up {name}: {why}")

    if kind in ("inside", "on", "lifted", "held"):
        ok, why = holdable(goal["object"])
        if not ok:
            return False, why
        if kind == "inside":
            container = plans[goal["container"]]
            if not container.cavity.open_top:
                return False, f"{goal['container']} is closed on top, and the autopilot only works from above"
            if container.cavity.part and head.key != "gripper":
                return False, f"{goal['container']} has to be pulled open first, which takes a gripper"
        return True, ""
    if kind == "stacked":
        for name in goal["objects"][1:]:
            ok, why = holdable(name)
            if not ok:
                return False, why
        return True, ""
    if kind in ("at", "in_zone"):
        ok, why = holdable(goal["object"])
        if ok or (head.key == "pusher" and not plans[goal["object"]].static):
            return True, ""
        return False, why
    if kind == "toppled":
        if head.key in ("pusher", "gripper"):
            return True, ""
        return False, f"knocking things over takes a pusher or a gripper, not a {title}"
    if kind == "pressed":
        if head.key == "suction":
            return False, "a suction cup is too soft to press a button"
        return True, ""
    if kind == "joint":
        plan = plans[goal["object"]]
        joint, how, value, _tol = goal_lib.joint_target(plan, goal)
        if plan.type in ("drawer", "door"):
            opening = how == "at_least" or (how == "value" and value > joint.lower + 0.05 * (joint.upper - joint.lower))
            if (opening or plan.type == "door") and head.key != "gripper":
                return False, f"moving {goal['object']} by its handle takes a gripper"
            if head.key == "suction":
                return False, "a suction cup is too soft to push a drawer shut"
            return True, ""
        if head.key == "suction":
            return False, f"a suction cup is too soft to move {goal['object']}"
        return True, ""
    if kind == "welded":
        return (True, "") if head.key == "welder" else (False, f"welding takes a welding torch, not a {title}")
    if kind == "reached":
        return True, ""
    if kind == "any":
        reasons = []
        for inner in goal["of"]:
            ok, why = _plannable(inner, spec, plans, head, g)
            if ok:
                return True, ""
            reasons.append(why)
        return False, reasons[0] if reasons else "nothing to choose from"
    return True, ""                                  # "not" and "upright" need nothing done


def can_plan(spec: ScenarioSpec, head: Any = None) -> Tuple[bool, str]:
    """Can the autopilot attempt every goal of this scenario? ``(yes or no, the first reason why not)``.

    ``head`` is the tool head that is mounted, if it is not the scenario's own.
    """
    if not spec.goals:
        return False, "this scenario has no goals"
    spec.register_materials()
    plans = {o.name: o.plan() for o in spec.objects}
    head = head if head is not None else spec.robot.make_head()
    g = float(np.linalg.norm(spec.gravity))
    for goal in spec.goals:
        ok, why = _plannable(goal, spec, plans, head, g)
        if not ok:
            return False, why
    return True, ""


def _acts(goal: Dict[str, Any]) -> bool:
    """Is there anything to do for this goal? ("not" and "upright" are only ever watched.)"""
    if goal["type"] == "any":
        return any(_acts(inner) for inner in goal["of"])
    return goal["type"] not in ("not", "upright")


# ------------------------------------------------------------ the controller --
class TaskController(_TopDownController):
    """Works through a scenario's goals. ``step(obs, ik)`` returns ``(joint_targets, gripper)``.

    ``phase`` is the goal being worked on (one of ``PHASES``, ending at
    ``"done"``), ``activity`` says what the arm is doing for it right now,
    and ``failed`` with ``message`` say what could not be done.
    """

    MAX_TRIES = 3

    def __init__(self, spec: ScenarioSpec, elbow: str = "auto", wrist: str = "auto", speed: float = 0.30,
                 head: Any = None) -> None:
        super().__init__(elbow=elbow, wrist=wrist, object_name=spec.focus or "")
        spec.register_materials()
        self.spec = spec
        self.speed = float(speed)
        self.plans = {o.name: o.plan() for o in spec.objects}
        self._elements = {name: plan.all_elements() for name, plan in self.plans.items()}
        # The head that is mounted: the scenario's own unless another was swapped in.
        self.head = head if head is not None else spec.robot.make_head()
        self.gravity = float(np.linalg.norm(spec.gravity))
        self.goals: List[Dict[str, Any]] = list(spec.goals)
        self.PHASES = tuple(goal_lib.goal_text(g) for g in self.goals) + ("done",)
        self.phase = self.PHASES[0]
        self.activity = "Starting"
        self.tool = 0.0                              # the tool command, 0 off .. 1 on
        self.obs: Dict[str, Any] = {}
        self.dt = 1.0 / 240.0
        self._script: Optional[Script] = None
        self._final: Optional[Move] = None
        self._asked: Optional[np.ndarray] = None     # the joint angles last sent to the motors
        self._quat = np.array([1.0, 0.0, 0.0, 0.0])
        self._tries: Dict[int, int] = {}
        self._slots: Dict[Tuple[str, str], Dict[str, Tuple[float, float, float, bool]]] = {}
        key = self.head.key
        # How far the lowest part of the head hangs below the tool centre point, and how wide it is there.
        self.drop = 0.025 if key == "gripper" else 0.0
        self.radius = {
            "gripper": 0.018, "suction": float(self.head.params.get("cup_radius", 0.015)),
            "magnet": float(self.head.params.get("radius", 0.028)), "welder": 0.006,
            "pusher": float(self.head.params.get("tip_radius", 0.016)),
        }.get(key, 0.02)

    # ------------------------------------------------------------- the loop --
    def step(self, obs: Dict[str, Any], ik: IkFn) -> Tuple[np.ndarray, float]:
        self.dt = self._dt(obs)
        self.obs = obs
        if not self.servo.ready:
            self.servo.reset(obs["ee_position"], obs["ee_orientation"])
            self._quat = self.servo.quat.copy()
        if self._script is None:
            self._script = self._run()
        if self._final is None:
            try:
                pos, quat = next(self._script)
            except StopIteration:
                self._final = (self.servo.pos.copy(), self.servo.quat.copy())
                pos, quat = self._final
        else:
            pos, quat = self._final
        joints = self._command(ik, pos, quat)
        self._asked = np.asarray(joints, dtype=np.float64)
        return joints, 1.0 - float(self.tool)

    def _run(self) -> Script:
        notes: List[str] = []
        while True:
            index = self._next_goal()
            if index is None:
                break
            self.phase = self.PHASES[index]
            self._tries[index] = self._tries.get(index, 0) + 1
            try:
                yield from self._achieve(self.goals[index])
                yield from self._confirm(index)
            except Stuck as exc:
                notes.append(str(exc))
                self.message = str(exc)
                if isinstance(exc, OutOfReach):
                    self._tries[index] = self.MAX_TRIES      # the place comes no nearer by trying again
                yield from self._recover()
        status = self.obs.get("goals") or []
        unmet = [s["text"] for s in status if not s["met"]]
        keeps = any(g["type"] in ("lifted", "held") for g in self.goals)
        if unmet:
            self.failed = True
            self.message = notes[-1] if notes else f"could not make this true: {unmet[0]}"
            self.activity = "Gave up: " + self.message
        else:
            self.message = ""
            self.activity = "Done"
        if not keeps or unmet:
            yield from self._park()
        self.phase = "done"

    def _next_goal(self) -> Optional[int]:
        status = self.obs.get("goals") or []
        pending = [i for i, s in enumerate(status)
                   if not s["met"] and self._tries.get(i, 0) < self.MAX_TRIES and _acts(self.goals[i])]
        if not pending:
            return None
        carried = {self.goals[i]["object"]: i for i in pending
                   if self.goals[i]["type"] in ("inside", "on", "at", "in_zone")}
        blocked = set()
        for i in pending:
            goal = self.goals[i]
            kind = goal["type"]
            if kind == "joint" and self._is_closing(goal) and any(
                    self.goals[j]["type"] == "inside" and self.goals[j]["container"] == goal["object"]
                    for j in pending):
                blocked.add(i)                       # fill the drawer before shutting it
            elif kind == "on" and carried.get(goal["support"], i) != i:
                blocked.add(i)                       # what it stands on has to be in place first
            elif kind == "inside" and goal["container"] in carried:
                blocked.add(i)
            elif kind in ("lifted", "held") and len(pending) > 1:
                blocked.add(i)                       # ends with the thing in the hand, so it comes last
        free = [i for i in pending if i not in blocked] or pending
        return min(free, key=lambda i: (self._tries.get(i, 0), i))

    def _is_closing(self, goal: Dict[str, Any]) -> bool:
        plan = self.plans[goal["object"]]
        joint, how, value, _tol = goal_lib.joint_target(plan, goal)
        return how == "at_most" or (how == "value" and value < joint.lower + 0.5 * (joint.upper - joint.lower))

    def _confirm(self, index: int) -> Script:
        """Give things a moment to come to rest, and see whether the goal now holds."""
        t = 0.0
        while t < 2.5:
            status = self.obs.get("goals") or []
            if index < len(status) and status[index]["met"]:
                return True
            t += self.dt
            yield self._stay()
        return False

    def _achieve(self, goal: Dict[str, Any]) -> Script:
        kind = goal["type"]
        if kind == "inside":
            yield from self._carry(goal["object"], ("inside", goal["container"]))
        elif kind == "on":
            yield from self._carry(goal["object"], ("on", goal["support"]))
        elif kind in ("at", "in_zone"):
            name = goal["object"]
            where = ("at", goal["position"]) if kind == "at" else ("zone", goal["zone"])
            if self.head.holds and can_hold(self.spec.robot, self.plans[name], self.gravity,
                                            self.spec.lie(name))[0]:
                yield from self._carry(name, where)
            else:
                target = goal["position"][:2] if kind == "at" else self._pos(goal["zone"])[:2]
                tolerance = float(goal.get("tolerance", 0.03)) if kind == "at" else \
                    0.35 * min(self.plans[goal["zone"]].features["size"])
                yield from self._push(name, np.asarray(target, dtype=np.float64), tolerance)
        elif kind == "stacked":
            names = goal["objects"]
            for lower, upper in zip(names, names[1:]):
                if not self._rests_on(upper, lower):
                    yield from self._carry(upper, ("on", lower))
        elif kind in ("lifted", "held"):
            yield from self._pick(goal["object"])
            if kind == "lifted":
                yield from self._raise(goal["object"], float(goal["height"]))
        elif kind == "toppled":
            yield from self._topple(goal["object"])
        elif kind == "pressed":
            yield from self._press(goal["object"], goal.get("joint"))
        elif kind == "joint":
            yield from self._set_joint(goal)
        elif kind == "welded":
            yield from self._weld(goal["objects"][0], goal["objects"][1])
        elif kind == "reached":
            yield from self._touch(goal)
        elif kind == "any":
            g = self.gravity
            for inner in goal["of"]:
                if _acts(inner) and _plannable(inner, self.spec, self.plans, self.head, g)[0]:
                    yield from self._achieve(inner)
                    return
            raise Stuck("none of the choices is something this head can do")

    # -------------------------------------------------------------- reading --
    def _pos(self, name: str) -> np.ndarray:
        return np.asarray(self.obs["objects"][name], dtype=np.float64)

    def _rot(self, name: str) -> np.ndarray:
        return quat_to_matrix(self.obs["object_orientations"][name])

    def _yaw_of(self, name: str) -> float:
        """Which way a thing is turned on the table."""
        return _heading(self._rot(name), self.obs["object_orientations"][name])

    def _extent(self, name: str, direction: Sequence[float]) -> float:
        """How far a thing reaches from its origin along a world direction, as it lies now."""
        return _support(self._elements[name], self._rot(name), direction)

    def _bottom(self, name: str) -> float:
        return float(self._pos(name)[2] - self._extent(name, DOWN))

    def _top(self, name: str) -> float:
        return float(self._pos(name)[2] + self._extent(name, UP))

    def _ee(self) -> np.ndarray:
        return np.asarray(self.obs["ee_position"], dtype=np.float64)

    def _hand_yaw(self) -> float:
        return float(tool_yaw(self.servo.quat))

    def _holding(self, name: Optional[str] = None) -> bool:
        if not self.obs.get("grasped"):
            return False
        if name is None or self.obs.get("grasped_object") == name:
            return True
        return name in ((self.obs.get("tool") or {}).get("holding_all") or ())

    def _joint(self, name: str, joint: str) -> float:
        return float(((self.obs.get("joints") or {}).get(name) or {}).get(joint, 0.0))

    def _frame(self, name: str, part: str = "") -> Tuple[np.ndarray, np.ndarray]:
        """World position and rotation of a thing's frame, or of one of its moving parts."""
        pos, R = self._pos(name), self._rot(name)
        if not part:
            return pos, R
        joint = self.plans[name].part(part).joint
        q = self._joint(name, joint.name)
        origin = np.asarray(joint.origin, dtype=np.float64)
        axis = np.asarray(joint.axis, dtype=np.float64)
        if joint.kind == "prismatic":
            return pos + R @ (origin + q * axis), R
        return pos + R @ origin, R @ quat_to_matrix(quat_from_axis_angle(axis, q))

    def _rests_on(self, upper: str, lower: str) -> bool:
        offset = self._pos(upper)[:2] - self._pos(lower)[:2]
        return bool(np.linalg.norm(offset) < 0.02 and abs(self._bottom(upper) - self._top(lower)) < 0.006
                    and not self._holding(upper))

    def _travel_z(self, carrying: Optional[str] = None, to: Optional[Sequence[float]] = None) -> float:
        """How high the tool has to be to cross the table without touching anything.

        That is over the tallest thing there is, up to a height every arm
        reaches everywhere. What stands taller than that is cleared only where
        the way leads over it: from where the tool is, straight to ``to``
        (default: staying where it is). An arm reaches higher near its base
        than far out, so whether it gets that high there is for it to find out.
        """
        if carrying is not None:
            hang = 0.04 + (self._ee()[2] - self._bottom(carrying))
            width = max(0.08, self.plans[carrying].footprint())
        else:
            hang = 0.05 + self.drop
            width = 0.08
        here = np.asarray(self.servo.pos[:2], dtype=np.float64)
        there = here if to is None else np.asarray(to, dtype=np.float64)[:2]
        tallest = below = TABLE_TOP
        for name, plan in self.plans.items():
            if name == carrying or plan.kind == "zone" or self._holding(name):
                continue
            top = self._top(name)
            tallest = max(tallest, top)
            if top > below and self._on_the_way(name, here, there, width):
                below = top
        z = min(max(tallest + hang, TABLE_TOP + 0.16), MAX_TRAVEL_Z)
        return float(max(z, below + hang))

    def _ground(self, held: str) -> float:
        """How high whatever is under a held thing reaches: the table, or what stands on it there."""
        spot = self._pos(held)[:2]
        ground = TABLE_TOP
        for name, plan in self.plans.items():
            if name == held or plan.kind == "zone" or self._holding(name):
                continue
            if self._on_the_way(name, spot, spot, self.plans[held].footprint()):
                ground = max(ground, self._top(name))
        return ground

    def _on_the_way(self, name: str, start: np.ndarray, end: np.ndarray, width: float) -> bool:
        """Does something ``width`` to each side pass over a thing on the straight way from start to end?"""
        centre = self._pos(name)[:2]
        along = end - start
        length2 = float(along @ along)
        t = 0.0 if length2 < 1e-12 else min(1.0, max(0.0, float((centre - start) @ along) / length2))
        offset = start + t * along - centre
        gap = float(np.linalg.norm(offset))
        if gap < 1e-6:
            return True
        # A drawer pulled out or a door swung open reaches further than the thing does shut.
        swing = max((float(np.linalg.norm(bounds(part.elements)[1] - bounds(part.elements)[0]))
                     for part in self.plans[name].parts), default=0.0)
        return gap < self._extent(name, [offset[0] / gap, offset[1] / gap, 0.0]) + swing + width + 0.03

    # --------------------------------------------------------------- moving --
    def _stay(self) -> Move:
        return self.servo.pos.copy(), self.servo.quat.copy()

    def _go(self, pos: Sequence[float], quat: Optional[Sequence[float]] = None, speed: Optional[float] = None,
            tol: float = 0.003, hold: float = 0.05, budget: Optional[float] = None,
            keep: Optional[str] = None, press: Optional[float] = None) -> Script:
        """Move the tool in a straight line. Returns whether it arrived. ``keep`` names what must stay held.

        With ``press`` the move also ends, where it is, once the head pushes
        on something that many newtons harder than it did when it set off.
        """
        goal = np.asarray(pos, dtype=np.float64)
        if quat is not None:
            self._quat = np.asarray(quat, dtype=np.float64)
        speed = self.speed if speed is None else float(speed)
        if budget is None:
            budget = 3.0 + 2.5 * self.servo.distance_to(goal) / max(speed, 1e-3) + self.servo.angle_to(self._quat)
        self._settled = 0.0
        t = 0.0
        lost = 0.0
        still = 0.0
        before: Optional[np.ndarray] = None
        base: Optional[float] = None
        while True:
            if self._arrived(self.obs, goal, self._quat, self.dt, tol=tol, hold=max(hold, 1e-4)):
                return True
            if keep is not None:
                lost = 0.0 if self._holding(keep) else lost + self.dt
                if lost > 0.1:
                    raise Stuck(f"dropped {keep} on the way")
            if press is not None:
                touch = float((self.obs.get("tool") or {}).get("touch", 0.0))
                base = touch if base is None else min(base, touch)
                if touch - base >= press:
                    self.servo.reset(self._ee(), self.servo.quat)       # stay here: no leaning on what is below
                    return False
            # The setpoint is at the goal, the tool is not, and no joint is moving any more:
            # it gets no closer than this, so there is nothing to wait for.
            joints = np.asarray(self.obs.get("joint_positions", ()), dtype=np.float64)
            moving = (before is None or joints.shape != before.shape or not joints.size
                      or float(np.max(np.abs(joints - before))) > STILL * self.dt)
            before = joints
            waiting = (not moving and self._settled == 0.0 and self.servo.distance_to(goal) < 1e-6
                       and self.servo.angle_to(self._quat) < 1e-4)
            still = still + self.dt if waiting else 0.0
            t += self.dt
            if t > budget or still >= 0.25:
                return False
            yield self.servo.step(goal, self._quat, self.dt, speed)

    def _held_back(self) -> bool:
        """Did the motors fail to get the joints where they were sent?

        Joints that are where they were sent mean the arm is as close as its
        geometry allows: the place is out of reach. Joints still short of it
        mean the motors could not get them there: the arm or its load is too
        heavy for them, or something is in the way.
        """
        asked = self._asked
        joints = np.asarray(self.obs.get("joint_positions", ()), dtype=np.float64)
        if asked is None or joints.shape != asked.shape or not joints.size:
            return False
        return float(np.max(np.abs(joints - asked))) > math.radians(2.0)

    def _reach(self, pos: Sequence[float], quat: Optional[Sequence[float]] = None, speed: Optional[float] = None,
               tol: float = 0.004, keep: Optional[str] = None, what: str = "get there") -> Script:
        """Like :meth:`_go`, and stuck if the arm ends up well short of the goal."""
        ok = yield from self._go(pos, quat, speed, tol=tol, keep=keep)
        if not ok and float(np.linalg.norm(self._ee() - np.asarray(pos, dtype=np.float64))) > 0.015:
            held_back = self._held_back()
            # Stay where the tool is, not where it was headed: no leaning toward a place it cannot get to.
            self.servo.reset(self._ee(), self.servo.quat)
            if held_back:
                raise Stuck(f"could not {what}: the motors could not get the arm there "
                            "(too weak for what it carries, or something is in the way)")
            raise OutOfReach(f"could not {what}: it is out of reach")
        return ok

    def _rise(self, carrying: Optional[str] = None, speed: Optional[float] = None,
              to: Optional[Sequence[float]] = None) -> Script:
        here = self.servo.pos
        z = self._travel_z(carrying, to)
        if here[2] < z - 0.004:
            yield from self._go([here[0], here[1], z], speed=speed, tol=0.006, keep=carrying)

    def _hop(self, xy: Sequence[float], quat: Optional[Sequence[float]] = None, carrying: Optional[str] = None,
             what: str = "get there") -> Script:
        """Rise clear of everything on the way, cross to above a spot and stop there."""
        yield from self._rise(carrying, to=xy)
        z = max(self._travel_z(carrying, xy), min(float(self.servo.pos[2]), MAX_TRAVEL_Z))
        yield from self._reach([float(xy[0]), float(xy[1]), z], quat, tol=0.005, keep=carrying, what=what)

    def _wait(self, seconds: float, until: Optional[Callable[[], bool]] = None, at_least: float = 0.0) -> Script:
        t = 0.0
        while t < seconds:
            if until is not None and t >= at_least and until():
                return True
            t += self.dt
            yield self._stay()
        return until is None

    def _park(self) -> Script:
        self.tool = 0.0 if not self._holding() else self.tool
        here = self.servo.pos
        z = self._travel_z()
        if here[2] < z - 0.004:
            yield from self._go([here[0], here[1], z], tol=0.008)

    def _recover(self) -> Script:
        """After a step failed: put down whatever is in the hand, switch off and get clear."""
        if self._holding():
            held = self.obs.get("grasped_object")
            if held in self.plans and not self.plans[held].static:
                here = self.servo.pos
                lower = here[2] - max(0.0, self._bottom(held) - self._ground(held) - 0.004)
                yield from self._go([here[0], here[1], lower], speed=0.12, tol=0.004, budget=6.0)
        self.tool = 0.0
        yield from self._wait(0.5)
        here = self.servo.pos
        z = self._travel_z()
        if here[2] < z - 0.004:
            yield from self._go([here[0], here[1], z], tol=0.008, budget=6.0)

    # ------------------------------------------------------------- picking --
    def _pick(self, name: str) -> Script:
        if self.plans[name].static:
            raise Stuck(f"{name} is fixed in place")
        for _ in range(2):
            if self._holding(name):
                return
            # The plan was made for the thing as it was put. What counts now is how it lies.
            ok, why = head_can_hold(self.head, self.plans[name], self.gravity, self.obs["object_orientations"][name])
            if not ok:
                raise Stuck(f"the {self.head.title.lower()} cannot pick up {name} as it lies: {why}")
            self.activity = f"Picking up {name}"
            held = yield from getattr(self, f"_pick_{self.head.key}")(name)
            if held:
                return
            self.tool = 0.0
            yield from self._wait(0.3)
            yield from self._rise()
        raise Stuck(f"could not get hold of {name}")

    def _grasp(self, name: str, prefer: Optional[float] = None) -> Tuple[np.ndarray, float, float]:
        """Where two fingers take a thing from above: (the middle of the grip, finger heading, its width there)."""
        room = float(self.head.params["opening"]) - catalog.GRASP_ROOM
        reference = self._hand_yaw() if prefer is None else prefer
        options = grasp_options(self.plans[name], self._pos(name), self.obs["object_orientations"][name],
                                room, reference, self._elements[name])
        if not options:
            raise Stuck(f"{name} is too wide for the gripper the way it lies")
        # Of the grips the open fingers have room for, the one that leaves the least weight
        # hanging to one side; with no room anywhere, the one with the most.
        weight = weight_point(self.plans[name], self._pos(name), self._rot(name))
        rooms = [self._finger_room(name, o) for o in options]
        clear = [i for i, room_i in enumerate(rooms) if room_i >= 0.004]
        if not clear:
            return options[max(range(len(options)), key=lambda i: rooms[i])]
        best = min(clear, key=lambda i: (round(off_balance(options[i], weight) / 0.005),
                                         abs(wrap_angle(options[i][1] - reference))))
        return options[best]

    def _finger_room(self, name: str, option: Tuple[np.ndarray, float, float]) -> float:
        """How much space the open fingers would have beside a grip, clear of the other things."""
        point, yaw, width = option
        d = np.array([math.cos(yaw), math.sin(yaw)])
        reach = min(float(self.head.params["opening"]), width + 0.04) / 2 + 0.008
        tips = [point[:2] + d * reach, point[:2] - d * reach]
        room = 1.0
        for other, plan in self.plans.items():
            if other == name or plan.kind == "zone" or self._top(other) < point[2] - self.drop:
                continue
            if plan.cavity is not None and self._inside_outline(other, point[:2]):
                continue                                     # it is the box the thing lies in
            centre, R = self._pos(other), self._rot(other)
            low, high = plan.bounds()
            for tip in tips:
                if R[2, 2] > 0.9:
                    # It lies the way it was made: measure to its outline, not to a circle round it.
                    local = R.T @ np.array([tip[0] - centre[0], tip[1] - centre[1], 0.0])
                    out = np.maximum(np.maximum(low[:2] - local[:2], local[:2] - high[:2]), 0.0)
                    gap = float(np.linalg.norm(out))
                    if gap == 0.0:
                        gap = -float(min(np.min(local[:2] - low[:2]), np.min(high[:2] - local[:2])))
                    room = min(room, gap - FINGER_WIDTH / 2 - 0.004)
                else:
                    room = min(room, float(np.linalg.norm(tip - centre[:2])) - plan.footprint() - 0.008)
        return room

    def _inside_outline(self, name: str, xy: Sequence[float]) -> bool:
        pos, R = self._pos(name), self._rot(name)
        local = R.T @ (np.array([xy[0], xy[1], pos[2]]) - pos)
        low, high = self.plans[name].bounds()
        return bool(low[0] <= local[0] <= high[0] and low[1] <= local[1] <= high[1])

    def _pick_gripper(self, name: str) -> Script:
        point, yaw, width = self._grasp(name)
        quat = top_down_quat(yaw).astype(np.float64)
        self.tool = 0.0
        yield from self._hop(point[:2], quat, what=f"get above {name}")
        point, yaw, width = self._grasp(name, prefer=yaw)    # it may have been nudged since
        quat = top_down_quat(yaw).astype(np.float64)
        z = grip_height(self.head, float(point[2]), self._top(name), self._bottom(name))
        yield from self._reach([point[0], point[1], z], quat, self.speed * 0.5, tol=0.002,
                               what=f"lower the gripper around {name}")
        held = yield from self._close_on(name)
        return held

    def _close_on(self, name: str, budget: float = 2.5) -> Script:
        """Close the fingers and wait until they have stopped on the thing."""
        self.tool = 1.0
        last: Optional[float] = None
        still = 0.0
        t = 0.0
        while t < budget:
            opening = float(self.obs.get("gripper_opening", 0.0))
            moved = abs(opening - last) if last is not None else 1.0
            last = opening
            still = still + self.dt if moved < 2e-5 else 0.0
            if self._holding(name) and still >= 0.1:
                return True
            if still >= 0.25 and not self._holding(name):
                return False
            t += self.dt
            yield self._stay()
        return self._holding(name)

    def _pick_suction(self, name: str) -> Script:
        quat = self._quat
        xy = self._pos(name)[:2]
        yield from self._hop(xy, quat, what=f"get above {name}")
        xy, top = self._pos(name)[:2], self._top(name)
        yield from self._reach([xy[0], xy[1], top + 0.012], quat, self.speed * 0.5, what=f"reach the top of {name}")
        self.tool = 1.0
        # Press the cup on: its stem gives a few millimetres.
        yield from self._go([xy[0], xy[1], top - 0.003], quat, 0.04, tol=0.004, budget=2.0)
        held = yield from self._wait(1.5, until=lambda: self._holding(name), at_least=0.15)
        return held

    def _magnet_point(self, name: str) -> np.ndarray:
        """Where the middle of the magnet's face meets a thing as it lies now: over the middle of its steel."""
        return magnet_point(self.plans[name], self._pos(name), self._rot(name), self.head)

    def _pick_magnet(self, name: str) -> Script:
        quat = self._quat
        point = self._magnet_point(name)
        yield from self._hop(point[:2], quat, what=f"get above {name}")
        point = self._magnet_point(name)
        yield from self._reach([point[0], point[1], point[2] + 0.010], quat, self.speed * 0.5,
                               what=f"reach the top of {name}")
        # Set the face down on it and then switch on, the way a hand does it. Nothing jumps at the
        # magnet, and a thing that lies a little off level is pressed level under the face.
        # Something of a gram or two is set down on lightly: leaned on with the usual push, a small nut
        # is pressed a millimetre and more into the table (measured: an M5 square nut, 1.3 g, under 3 N).
        weight = float(self.plans[name].total_mass()) * self.gravity
        yield from self._set_down(self._magnet_point(name), push=min(3.0, max(0.3, 100.0 * weight)))
        self.tool = 1.0
        held = yield from self._wait(1.0, until=lambda: self._holding(name), at_least=0.15)
        return held

    def _set_down(self, point: Sequence[float], push: float = 3.0, further: float = 0.002) -> Script:
        """Lower the head onto what is under it until it rests there with a light push (N)."""
        goal = np.array([point[0], point[1], point[2] - further], dtype=np.float64)
        t = 0.0
        while t < 4.0 and self.servo.distance_to(goal) > 1e-6:
            if float((self.obs.get("tool") or {}).get("touch", 0.0)) >= push:
                break
            t += self.dt
            yield self.servo.step(goal, self._quat, self.dt, 0.015)
        # Stay where the tool is, not where it was headed: no leaning on the thing.
        self.servo.reset(self._ee(), self.servo.quat)
        yield from self._wait(0.1)

    def _lift(self, name: str) -> Script:
        self.activity = f"Lifting {name}"
        here = self.servo.pos.copy()
        z = self._travel_z(carrying=name)
        if z > here[2] + 0.004:
            yield from self._go([here[0], here[1], min(z, here[2] + 0.03)], speed=0.06, tol=0.004, keep=name)
            yield from self._reach([here[0], here[1], z], speed=self.speed * 0.7, tol=0.006, keep=name,
                                   what=f"lift {name}")

    def _raise(self, name: str, height: float) -> Script:
        self.activity = f"Holding {name} up"
        here = self.servo.pos.copy()
        need = TABLE_TOP + height + 0.015 - self._bottom(name)
        if need > 0:
            yield from self._go([here[0], here[1], here[2] + min(need, 0.03)], speed=0.06, tol=0.004, keep=name)
            yield from self._reach([here[0], here[1], here[2] + need], speed=self.speed * 0.5, tol=0.004,
                                   keep=name, what=f"lift {name} that high")

    # ------------------------------------------------------------- placing --
    def _carry(self, name: str, where: Tuple[Any, ...]) -> Script:
        if where[0] == "inside":
            yield from self._make_room(where[1])
        yield from self._pick(name)
        yield from self._lift(name)
        yield from self._deliver(name, where)

    def _make_room(self, container: str) -> Script:
        """A drawer has to be pulled out before anything can be put in from above."""
        plan = self.plans[container]
        if not plan.cavity.part:
            return
        joint = plan.part(plan.cavity.part).joint
        if joint.kind == "prismatic" and self._joint(container, joint.name) < joint.upper - 0.1 * (joint.upper - joint.lower):
            yield from self._slide(container, joint.upper)

    def _bound_for(self, key: Tuple[str, str]) -> List[str]:
        """Everything the goals send to one place, in the order of the goals."""
        kind, target = key
        out: List[str] = []
        for goal in self.goals:
            if kind == "inside" and goal["type"] == "inside" and goal["container"] == target:
                out.append(goal["object"])
            elif kind == "on" and goal["type"] == "on" and goal["support"] == target:
                out.append(goal["object"])
            elif kind == "on" and goal["type"] == "stacked" and target in goal["objects"][:-1]:
                out.append(goal["objects"][goal["objects"].index(target) + 1])
            elif kind == "zone" and goal["type"] == "in_zone" and goal["zone"] == target:
                out.append(goal["object"])
        return out

    def _slot(self, key: Tuple[str, str], name: str, region: Sequence[float], gap: float
              ) -> Tuple[float, float, float, bool]:
        if key not in self._slots:
            names = self._bound_for(key)
            if name not in names:
                names.append(name)
            layout = arrange(region, [self.plans[n].size() for n in names], closed=False, gap=gap)
            if layout is None:
                layout = arrange(region, [self.plans[n].size() for n in names], closed=False, gap=0.003)
            if layout is None:
                layout = [(0.0, 0.0, 0.0, False)] * len(names)
            self._slots[key] = dict(zip(names, layout))
        return self._slots[key].get(name, (0.0, 0.0, 0.0, False))

    def _spot(self, name: str, where: Tuple[Any, ...]) -> Dict[str, Any]:
        """Where a thing is to be put: the place of its origin on the table, the height of the surface, and more."""
        kind = where[0]
        gap = 0.03 if self.head.key == "gripper" else 0.008
        if kind == "inside":
            container = where[1]
            plan = self.plans[container]
            cavity = plan.cavity
            fpos, fR = self._frame(container, cavity.part)
            low = np.asarray(cavity.low, dtype=np.float64).copy()
            high = np.asarray(cavity.high, dtype=np.float64).copy()
            if cavity.part:
                # Only what sticks out of the cabinet can be reached from above.
                joint = plan.part(cavity.part).joint
                q = self._joint(container, joint.name)
                body_low, _body_high = bounds(plan.elements)
                edge = float(body_low[0] - joint.origin[0] + q)       # the cabinet's front edge, in the drawer's frame
                high[0] = min(high[0], edge - 0.012)
                if high[0] - low[0] < min(self.plans[name].size()[:2]) + 0.006:
                    raise Stuck(f"{container} is not open far enough to put {name} in")
            region = high - low
            mid = (low + high) / 2
            dx, dy, dz, turned = self._slot(("inside", container), name, (region[0], region[1], region[2]), 0.006)
            world = fpos + fR @ np.array([mid[0] + dx, mid[1] + dy, low[2]])
            rim = float((fpos + fR @ np.array([mid[0], mid[1], high[2]]))[2])
            wall = min(region[0] / 2 - abs(dx), region[1] / 2 - abs(dy))
            many = len(self._slots[("inside", container)]) > 1
            return {"xy": world[:2], "floor": float(world[2]) + dz, "rim": rim, "wall": float(wall),
                    "yaw": (math.atan2(fR[1, 0], fR[0, 0]) + (math.pi / 2 if turned else 0.0))
                    if (many or turned or max(self.plans[name].size()[:2]) > min(region[:2]) - 0.01) else None,
                    "label": container, "frame": (fpos, fR), "region": (low, high), "slot": (dx, dy, turned)}
        if kind == "on":
            support = where[1]
            if support == "table":
                xy = self._free_spot(name)
                return {"xy": xy, "floor": TABLE_TOP, "rim": None, "yaw": None, "label": "the table"}
            pos, R = self._pos(support), self._rot(support)
            sx, sy, _sz = self.plans[support].size()
            dx, dy, _dz, turned = self._slot(("on", support), name, (sx, sy, 1.0), gap)
            many = len(self._slots[("on", support)]) > 1
            offset = R @ np.array([dx, dy, 0.0])
            top = float(self.plans[support].bounds()[1][2])
            return {"xy": pos[:2] + offset[:2], "floor": self._top(support), "rim": None,
                    "yaw": self._yaw_of(support) + (math.pi / 2 if turned else 0.0), "square": not many,
                    "label": support, "frame": (pos, R), "slot": (dx, dy, turned),
                    "region": (np.array([-sx / 2, -sy / 2, top]), np.array([sx / 2, sy / 2, top]))}
        if kind == "zone":
            zone = where[1]
            pos, R = self._pos(zone), self._rot(zone)
            sx, sy = self.plans[zone].features["size"]
            dx, dy, _dz, turned = self._slot(("zone", zone), name, (sx, sy, 1.0), gap)
            offset = R @ np.array([dx, dy, 0.0])
            many = len(self._slots[("zone", zone)]) > 1
            return {"xy": pos[:2] + offset[:2], "floor": self._surface(pos[:2] + offset[:2]), "rim": None,
                    "yaw": (self._yaw_of(zone) + (math.pi / 2 if turned else 0.0)) if many else None, "label": zone,
                    "frame": (pos, R), "slot": (dx, dy, turned),
                    "region": (np.array([-sx / 2, -sy / 2, 0.0]), np.array([sx / 2, sy / 2, 0.0]))}
        position = [float(v) for v in where[1]]
        floor = self._surface(position[:2])
        if len(position) == 3:
            floor = position[2] - (self._pos(name)[2] - self._bottom(name))
        return {"xy": np.array(position[:2]), "floor": floor, "rim": None, "yaw": None, "label": "its place"}

    def _clear_place(self, name: str, target: str, spot: Dict[str, Any]) -> Dict[str, Any]:
        """A place for a thing in or on another, moved over when something already lies where it was to go.

        The autopilot lays things out side by side and keeps to that. A person
        putting things down by hand does not: the first may lie anywhere, and
        the next has to go beside it, not on it.
        """
        if "frame" not in spot:
            return spot
        fpos, fR = spot["frame"]
        low, high = spot["region"]
        dx, dy, turned = spot["slot"]
        mid = (low + high) / 2
        size = self.plans[name].size()
        taken: List[Tuple[np.ndarray, np.ndarray]] = []
        for other, plan in self.plans.items():
            if other in (name, target) or plan.kind == "zone" or self._holding(other):
                continue
            pos, R = self._pos(other), self._rot(other)
            lo, hi = plan.bounds()
            corners = np.array([fR.T @ (pos + R @ np.array([x, y, z]) - fpos)
                                for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            a, b = corners.min(axis=0), corners.max(axis=0)
            if (b[0] < low[0] or a[0] > high[0] or b[1] < low[1] or a[1] > high[1]
                    or a[2] < low[2] - 0.01 or a[2] > low[2] + 0.30):
                continue                                     # it is not lying there
            taken.append((a[:2], b[:2]))
        if not taken:
            return spot

        def half(quarter: bool) -> Tuple[float, float]:
            return (size[1] / 2, size[0] / 2) if quarter else (size[0] / 2, size[1] / 2)

        def clear(cx: float, cy: float, quarter: bool) -> bool:
            hx, hy = half(quarter)
            gap = 0.006
            return all(cx + hx + gap <= a[0] or cx - hx - gap >= b[0] or cy + hy + gap <= a[1]
                       or cy - hy - gap >= b[1] for a, b in taken)

        def fits(cx: float, cy: float, quarter: bool) -> bool:
            hx, hy = half(quarter)
            return bool(cx - hx >= low[0] + 0.003 and cx + hx <= high[0] - 0.003
                        and cy - hy >= low[1] + 0.003 and cy + hy <= high[1] - 0.003)

        cx0, cy0 = float(mid[0] + dx), float(mid[1] + dy)
        if clear(cx0, cy0, turned):
            return spot
        best: Optional[Tuple[float, float, float, bool]] = None
        for quarter in (turned, not turned):
            for cx in np.arange(low[0], high[0] + 1e-9, 0.01):
                for cy in np.arange(low[1], high[1] + 1e-9, 0.01):
                    if fits(cx, cy, quarter) and clear(cx, cy, quarter):
                        score = (cx - cx0) ** 2 + (cy - cy0) ** 2 + (0.0 if quarter == turned else 1e-4)
                        if best is None or score < best[0]:
                            best = (float(score), float(cx), float(cy), quarter)
        if best is None:
            return spot                                      # no room beside what is there: it goes on top
        _score, cx, cy, quarter = best
        world = fpos + fR @ np.array([cx, cy, low[2]])
        moved = dict(spot)
        moved["xy"] = world[:2]
        moved["yaw"] = math.atan2(fR[1, 0], fR[0, 0]) + (math.pi / 2 if quarter else 0.0)
        moved["square"] = False
        return moved

    def _surface(self, xy: Sequence[float]) -> float:
        """The height of the table at a spot, or of a mat that lies there."""
        height = TABLE_TOP
        for name, plan in self.plans.items():
            if plan.type == "mat" and self._inside_outline(name, xy):
                height = max(height, self._top(name))
        return height

    def _free_spot(self, name: str) -> np.ndarray:
        """A clear spot on the table for putting a thing down, as near to where it is as there is room."""
        here = self._pos(name)[:2]
        radius = self.plans[name].footprint()
        best, best_score = here, -1e9
        x_lo, x_hi, y_lo, y_hi = WORKSPACE
        for x in np.linspace(x_lo, x_hi, 9):
            for y in np.linspace(y_lo, y_hi, 13):
                room = 1.0
                for other, plan in self.plans.items():
                    if other == name or plan.kind == "zone":
                        continue
                    room = min(room, float(np.linalg.norm(self._pos(other)[:2] - np.array([x, y])))
                               - plan.footprint() - radius)
                score = min(room, 0.04) - 0.05 * float(np.linalg.norm(here - np.array([x, y])))
                if room > 0.01 and score > best_score:
                    best, best_score = np.array([x, y]), score
        return best

    def _deliver(self, name: str, where: Tuple[Any, ...]) -> Script:
        spot = self._spot(name, where)
        self.activity = f"Carrying {name} to {spot['label']}"
        size = self.plans[name].size()
        round_ = abs(size[0] - size[1]) < 0.002
        turn = 0.0
        if spot["yaw"] is not None and not (round_ and not spot.get("square")):
            period = math.pi / 2 if round_ else math.pi
            turn = _wrap(spot["yaw"] - self._yaw_of(name), period)
        quat = top_down_quat(self._hand_yaw() + turn).astype(np.float64)
        offset = self._ee()[:2] - self._pos(name)[:2]
        c, s = math.cos(turn), math.sin(turn)
        offset = np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])
        yield from self._hop(spot["xy"] + offset, quat, carrying=name, what=f"get above {spot['label']}")
        for _ in range(2):                                   # the thing may sit a little off in the hand
            spot = self._spot(name, where)
            error = spot["xy"] - self._pos(name)[:2]
            if float(np.linalg.norm(error)) < 0.0015:
                break
            here = self.servo.pos
            yield from self._go([here[0] + error[0], here[1] + error[1], here[2]], quat, 0.10, tol=0.002, keep=name)
        self.activity = f"Putting {name} down"
        spot = self._spot(name, where)
        hang = self._ee()[2] - self._bottom(name)
        z = spot["floor"] + 0.0015 + hang
        if spot["rim"] is not None:
            clear = spot["rim"] + 0.005 + self.drop
            slim = self.head.key != "gripper" and self.radius + 0.008 <= spot.get("wall", 0.0)
            if not slim:
                z = max(z, clear)                            # let go above the rim: the head does not fit inside
        here = self.servo.pos
        # A magnet or a cup comes down face first, and what it carries may have a hole: measured, an M8 nut was
        # lowered over an M8 bolt standing in the tray, and the face then pressed the bolt 2 cm into the table.
        # So the lowering ends where the face starts to push on something, and the thing is let go from there.
        yield from self._go([here[0], here[1], z], quat, 0.12, tol=0.002, keep=name,
                            press=None if self.head.key == "gripper" else FACE_PRESS)
        yield from self._release(name)

    def _release(self, name: str) -> Script:
        if self.head.key == "gripper":
            # Open just enough to let go: wide fingers knock over what stands next to it.
            opening = float(self.obs.get("gripper_opening", 0.0))
            self.tool = 1.0 - min(1.0, (opening + 0.03) / float(self.head.params["opening"]))
        else:
            self.tool = 0.0
        yield from self._wait(2.0, until=lambda: not self._holding(name), at_least=0.35)
        here = self.servo.pos
        yield from self._go([here[0], here[1], here[2] + 0.06], speed=0.15, tol=0.006)
        self.tool = 0.0

    # ------------------------------------------------------------ fixtures --
    def _set_joint(self, goal: Dict[str, Any]) -> Script:
        name = goal["object"]
        plan = self.plans[name]
        joint, how, value, tolerance = goal_lib.joint_target(plan, goal)
        if how == "at_least":
            want = min(joint.upper, value + 0.6 * (joint.upper - value))
        elif how == "at_most":
            want = max(joint.lower, value - 0.6 * (value - joint.lower))
        else:
            want = value
        if plan.type == "button":
            yield from self._press(name, joint.name)
        elif plan.type == "lever":
            yield from self._flip(name, want)
        elif joint.kind == "prismatic":
            closing = want < self._joint(name, joint.name)
            if closing and self.head.key != "gripper":
                yield from self._shove_shut(name, want)
            else:
                yield from self._slide(name, want)
        else:
            yield from self._swing(name, want)

    def _handle(self, name: str) -> Tuple[Any, Any]:
        plan = self.plans[name]
        part = plan.parts[0]
        grasp = next((g for g in plan.grasps if g.part == part.name), None)
        if grasp is None or self.head.key != "gripper":
            raise Stuck(f"{name} has no handle this head can take")
        return part, grasp

    def _take_handle(self, name: str) -> Script:
        part, grasp = self._handle(name)

        def where() -> Tuple[np.ndarray, float]:
            fpos, fR = self._frame(name, part.name)
            axis = fR @ np.asarray(grasp.axis, dtype=np.float64)
            return fpos + fR @ np.asarray(grasp.position, dtype=np.float64), math.atan2(axis[1], axis[0])

        point, yaw = where()
        yaw = _nearest(yaw, self._hand_yaw())
        quat = top_down_quat(yaw).astype(np.float64)
        # Open only as far as the bar needs: the drawer front is right behind it.
        self.tool = 1.0 - min(1.0, (grasp.width + 0.05) / float(self.head.params["opening"]))
        yield from self._hop(point[:2], quat, what=f"get above the handle of {name}")
        point, _yaw = where()
        z = max(point[2], self._bottom(name) + float(self.head.floor))
        yield from self._reach([point[0], point[1], z], quat, self.speed * 0.5, tol=0.002,
                               what=f"reach the handle of {name}")
        held = yield from self._close_on(name)
        if not held:
            self.tool = 0.0
            raise Stuck(f"could not get hold of the handle of {name}")
        return yaw

    def _leave_handle(self, name: str) -> Script:
        self.tool = 1.0 - min(1.0, 0.06 / float(self.head.params["opening"]))
        yield from self._wait(1.5, until=lambda: not self._holding(name), at_least=0.4)
        here = self.servo.pos
        yield from self._go([here[0], here[1], here[2] + 0.08], speed=0.15, tol=0.006)
        self.tool = 0.0

    def _slide(self, name: str, want: float) -> Script:
        """Pull a drawer out, or push it in, by its handle."""
        part, _grasp = self._handle(name)
        joint = part.joint
        self.activity = f"{'Opening' if want > self._joint(name, joint.name) else 'Closing'} {name}"
        yaw = yield from self._take_handle(name)
        quat = top_down_quat(yaw).astype(np.float64)
        direction = self._rot(name) @ np.asarray(joint.axis, dtype=np.float64)
        start = self.servo.pos.copy()
        q0 = self._joint(name, joint.name)
        sign = 1.0 if want > q0 else -1.0
        travelled = 0.0
        limit = abs(want - q0) + 0.025
        while travelled < limit:
            q = self._joint(name, joint.name)
            if sign * (q - want) >= 0.0:
                break
            if not self._holding(name):
                break                                        # the grip let go at the end of the travel
            travelled += 0.06 * self.dt
            yield self.servo.step(start + sign * direction * travelled, quat, self.dt, 0.10)
        yield from self._wait(0.2)
        yield from self._leave_handle(name)

    def _swing(self, name: str, want: float) -> Script:
        """Swing a door by its handle, following the arc."""
        part, _grasp = self._handle(name)
        joint = part.joint
        self.activity = f"{'Opening' if want > self._joint(name, joint.name) else 'Closing'} {name}"
        yaw0 = yield from self._take_handle(name)
        pos, R = self._pos(name), self._rot(name)
        hinge = pos + R @ np.asarray(joint.origin, dtype=np.float64)
        axis = R @ np.asarray(joint.axis, dtype=np.float64)
        turn_sign = 1.0 if axis[2] >= 0 else -1.0             # which way the hand turns as the joint opens
        start = self.servo.pos.copy()
        arm = start[:2] - hinge[:2]
        q0 = self._joint(name, joint.name)
        sign = 1.0 if want > q0 else -1.0
        swept = 0.0
        limit = abs(want - q0) + 0.12
        while swept < limit:
            q = self._joint(name, joint.name)
            if sign * (q - want) >= 0.0 or not self._holding(name):
                break
            swept += 0.35 * self.dt
            angle = turn_sign * sign * swept
            c, s = math.cos(angle), math.sin(angle)
            goal = np.array([hinge[0] + c * arm[0] - s * arm[1], hinge[1] + s * arm[0] + c * arm[1], start[2]])
            quat = top_down_quat(yaw0 + angle).astype(np.float64)
            self._quat = quat
            yield self.servo.step(goal, quat, self.dt, 0.12)
        yield from self._wait(0.2)
        yield from self._leave_handle(name)

    def _pusher_quat(self, direction: Sequence[float]) -> np.ndarray:
        """Turn the head so that its broad side does the pushing (it matters for closed fingers)."""
        yaw = math.atan2(direction[1], direction[0]) + math.pi / 2
        return top_down_quat(_nearest(yaw, self._hand_yaw())).astype(np.float64)

    def _stroke(self, start: Sequence[float], end: Sequence[float], quat: np.ndarray, speed: float,
                done: Optional[Callable[[], bool]] = None, what: str = "push") -> Script:
        """Come down behind something and push through in a straight line."""
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        if self.head.key == "gripper":
            self.tool = 1.0                                  # closed fingers make a firm pusher
        elif self.head.switch:
            self.tool = 0.0
        yield from self._hop(start[:2], quat, what=f"get in place to {what}")
        yield from self._reach(start, quat, self.speed * 0.5, what=f"get in place to {what}")
        budget = 3.0 + 2.0 * float(np.linalg.norm(end - start)) / max(speed, 1e-3)
        t = 0.0
        while t < budget and self.servo.distance_to(end) > 1e-6:
            if done is not None and done():
                break
            t += self.dt
            yield self.servo.step(end, quat, self.dt, speed)
        yield from self._wait(0.15)
        here = self.servo.pos
        yield from self._go([here[0], here[1], self._travel_z()], quat, tol=0.008)
        if self.head.key == "gripper":
            self.tool = 0.0

    def _shove_shut(self, name: str, want: float) -> Script:
        """Push a drawer in by its front."""
        plan = self.plans[name]
        part = plan.parts[0]
        joint = part.joint
        self.activity = f"Closing {name}"
        fpos, fR = self._frame(name, part.name)
        front = np.asarray(plan.features.get("front", (0.0, 0.0, 0.0)), dtype=np.float64)
        inward = -(self._rot(name) @ np.asarray(joint.axis, dtype=np.float64))
        side = float(plan.size()[1]) * 0.28                   # beside the handle, not on it
        face = fpos + fR @ (front + np.array([0.0, side, 0.0]))
        z = face[2] + self.drop
        start = face - inward * (self.radius + 0.03)
        start[2] = z
        q = self._joint(name, joint.name)
        end = face + inward * (q - want + 0.004 - self.radius)
        end[2] = z
        yield from self._stroke(start, end, self._pusher_quat(inward), 0.08,
                                done=lambda: self._joint(name, joint.name) <= want, what=f"close {name}")

    def _flip(self, name: str, want: float) -> Script:
        """Push a lever over."""
        plan = self.plans[name]
        part = plan.parts[0]
        joint = part.joint
        q = self._joint(name, joint.name)
        sign = 1.0 if want > q else -1.0
        self.activity = f"Flipping {name}"
        length = float(plan.features.get("length", 0.08))
        fpos, fR = self._frame(name, part.name)
        knob = fpos + fR @ np.array([0.0, 0.0, length])
        axis = np.asarray(joint.axis, dtype=np.float64)
        along = self._rot(name) @ np.cross(axis, UP)          # the way the knob travels as the joint opens
        push = sign * along / (np.linalg.norm(along) or 1.0)
        z = knob[2] - 0.012 + self.drop
        start = knob - push * (0.014 + self.radius + 0.02)
        start[2] = z
        span = 2.0 * length * math.sin(min(abs(want - q), math.pi / 2) / 2.0 + 0.05)
        end = knob + push * (span + 0.02)
        end[2] = z
        yield from self._stroke(start, end, self._pusher_quat(push), 0.10,
                                done=lambda: sign * (self._joint(name, joint.name) - want) >= 0.0,
                                what=f"flip {name}")

    def _press(self, name: str, joint_name: Optional[str] = None) -> Script:
        plan = self.plans[name]
        joint = plan.joint(joint_name) if joint_name else plan.parts[0].joint
        self.activity = f"Pressing {name}"
        point = self._pos(name) + self._rot(name) @ np.asarray(
            plan.features.get("press_point", (0.0, 0.0, plan.size()[2] / 2)), dtype=np.float64)
        travel = float(joint.upper - joint.lower)
        quat = self._quat
        if self.head.key == "gripper":
            self.tool = 1.0
        elif self.head.switch:
            self.tool = 0.0
        yield from self._hop(point[:2], quat, what=f"get above {name}")
        yield from self._reach([point[0], point[1], point[2] + 0.006 + self.drop], quat, self.speed * 0.5,
                               what=f"reach {name}")
        down = [point[0], point[1], point[2] - travel - 0.003 + self.drop]
        t = 0.0
        while t < 3.0 and self.servo.distance_to(down) > 1e-6:
            if self._joint(name, joint.name) >= joint.lower + 0.9 * travel:
                break
            t += self.dt
            yield self.servo.step(down, quat, self.dt, 0.04)
        yield from self._wait(0.2)
        here = self.servo.pos
        yield from self._go([here[0], here[1], self._travel_z()], quat, tol=0.008)
        if self.head.key == "gripper":
            self.tool = 0.0

    # ------------------------------------------------------------- pushing --
    def _topple(self, name: str) -> Script:
        self.activity = f"Knocking {name} over"
        pos, R = self._pos(name), self._rot(name)
        # It goes over most easily across its thin side.
        sides = []
        for i in (0, 1):
            d = np.array([R[0, i], R[1, i], 0.0])
            if np.linalg.norm(d) < 0.3:
                continue
            d = d / np.linalg.norm(d)
            sides.append((self._extent(name, d) + self._extent(name, -d), d))
        if not sides:
            raise Stuck(f"{name} is not standing")
        _width, thin = min(sides, key=lambda s: s[0])
        # Towards the next one that has to fall, so that a row goes down in one push.
        others = [g["object"] for g, s in zip(self.goals, self.obs.get("goals") or [])
                  if g["type"] == "toppled" and not s["met"] and g["object"] != name]
        if others:
            nearest = min(others, key=lambda o: float(np.linalg.norm(self._pos(o)[:2] - pos[:2])))
            if float(np.dot(thin[:2], self._pos(nearest)[:2] - pos[:2])) < 0.0:
                thin = -thin
        height = self._top(name) - self._bottom(name)
        z = self._bottom(name) + 0.8 * height + self.drop
        start = pos - thin * (self._extent(name, -thin) + self.radius + 0.02)
        start[2] = z
        end = pos + thin * min(0.6 * height, 0.05)
        end[2] = z
        yield from self._stroke(start, end, self._pusher_quat(thin), 0.12, what=f"knock {name} over")
        yield from self._wait(1.0)

    def _push(self, name: str, target: np.ndarray, tolerance: float) -> Script:
        """Slide a thing across the table to a spot, in short strokes that are re-aimed each time."""
        for _ in range(14):
            pos = self._pos(name)
            gap = target - pos[:2]
            distance = float(np.linalg.norm(gap))
            if distance < 0.6 * tolerance:
                return
            self.activity = f"Pushing {name} ({distance * 100:.0f} cm to go)"
            d = np.array([gap[0] / distance, gap[1] / distance, 0.0])
            height = self._top(name) - self._bottom(name)
            z = self._bottom(name) + min(0.5 * height, 0.02) + self.drop
            behind = self._extent(name, -d) + self.radius
            start = pos - d * (behind + 0.015)
            start[2] = max(z, TABLE_TOP + float(self.head.floor) + 0.001)
            reach = min(distance, 0.10)
            end = pos + d * (reach - behind)
            end[2] = start[2]
            yield from self._stroke(start, end, self._pusher_quat(d), 0.06, what=f"push {name}")
            yield from self._wait(0.3)
        raise Stuck(f"could not push {name} to its place")

    # ------------------------------------------------------------- welding --
    def _weld(self, a: str, b: str) -> Script:
        self.activity = f"Welding {a} to {b}"
        quat = self._quat
        for travel in (0.020, 0.012):
            seams = [s for s in ((self.obs.get("tool") or {}).get("seams") or [])
                     if set(s.get("between") or ()) == {a, b}]
            if not seams:
                raise Stuck(f"{a} and {b} do not touch, so there is no seam to weld")
            if all(s["coverage"] >= 0.995 for s in seams):
                return
            lift = np.array([0.0, 0.0, 0.001])
            for seam in seams:
                # A seam is a list of straight runs, each (start, end). Runs that meet are welded in one go.
                runs = [(np.asarray(s, dtype=np.float64), np.asarray(e, dtype=np.float64)) for s, e in seam["path"]]
                lit = False
                for start, end in runs:
                    if not lit or float(np.linalg.norm(self.servo.pos - (start + lift))) > 0.004:
                        if lit:
                            self.tool = 0.0
                            here = self.servo.pos
                            yield from self._go([here[0], here[1], self._travel_z()], quat, tol=0.008)
                        yield from self._hop(start[:2], quat, what="get above the seam")
                        yield from self._reach(start + lift, quat, self.speed * 0.5, tol=0.002,
                                               what="reach the seam")
                        self.tool = 1.0
                        lit = True
                        yield from self._wait(0.35)
                    yield from self._go(end + lift, quat, travel, tol=0.002, hold=0.0)
                    yield from self._wait(0.3)
                self.tool = 0.0
                here = self.servo.pos
                yield from self._go([here[0], here[1], self._travel_z()], quat, tol=0.008)

    # ------------------------------------------------------------ reaching --
    def _touch(self, goal: Dict[str, Any]) -> Script:
        if goal.get("position") is not None:
            point = np.asarray(goal["position"], dtype=np.float64)
            self.activity = "Reaching the point"
            yield from self._hop(point[:2], self._quat, what="get above the point")
            yield from self._reach(point, self._quat, self.speed * 0.5, what="reach the point")
            return
        name = goal["object"]
        self.activity = f"Reaching {name}"
        if self.head.key == "gripper":
            point, yaw, _width = self._grasp(name)
            quat = top_down_quat(yaw).astype(np.float64)
            self.tool = 0.0
            yield from self._hop(point[:2], quat, what=f"get above {name}")
            centre = self._pos(name)
            z = max(centre[2], self._bottom(name) + float(self.head.floor))
            yield from self._reach([centre[0], centre[1], z], quat, self.speed * 0.5, what=f"reach {name}")
        else:
            centre = self._pos(name)
            yield from self._hop(centre[:2], self._quat, what=f"get above {name}")
            yield from self._reach([centre[0], centre[1], self._top(name) + float(self.head.floor) + 0.001],
                                   self._quat, self.speed * 0.5, what=f"reach {name}")


__all__: Sequence[str] = ("TaskController", "can_plan", "Stuck", "approach", "grasp_options", "grip_height",
                          "magnet_point", "weight_point", "off_balance", "hang_below", "put_down")
