"""The scenario SDK: design a robot, a world and a task, then check it in the simulator.

Everything here takes a *scenario* in any of these forms: a :class:`Scenario`
you are building, a dict, JSON text, the path of a file, the key of a bundled
scenario (``sort_bolts``) or of one of your own (``my/<name>``).

Reading what exists::

    sdk.catalog()            # object types, materials, tool heads, goals, arms
    sdk.describe("drawer")   # every setting of one of them
    sdk.example()            # a small complete scenario

Building and checking::

    s = sdk.Scenario("Bolts into the bin")
    s.robot(head="magnet", arm="ur5_like")
    s.add("bin", name="bin", at=(0.5, -0.2))
    s.add("bolt", count=3, at={"x": (0.40, 0.62), "y": (0.0, 0.22)})
    s.goal("inside", object="bolt*", container="bin")

    s.validate()             # problems, each with where it is and what to write instead
    s.check(solve=True)      # built in the simulator: what moved, what is in reach, does the autopilot solve it
    s.render("scene.png")    # a picture of it
    s.save("bolts")          # scenarios/bolts.json: Studio lists it under "Your scenarios"

The command line (``robotsim ...``) and the MCP server (``robotsim mcp``)
are thin layers over these functions.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import command
from . import catalog as catalog_lib
from . import goals as goal_lib
from . import spec as spec_lib
from .heads import CARRY_SHARE
from .heads import can_hold as head_can_hold
from .heads import catalog_heads, hold_warning
from .materials import color_names, list_materials
from .robots import list_robot_specs
from .spec import FORMAT, GRAVITY, TABLE_TOP, WORKSPACE, Problem, SpecError
from .things import details_of, round_mass

ScenarioLike = Union["Scenario", Dict[str, Any], str]

# The part of the table every bundled arm can work on, tool pointing down (metres).
REACH = {"x": (0.25, 0.75), "y": (-0.45, 0.45), "note": "narrower toward the corners: x up to 0.65 at |y| = 0.45"}
TABLE = {"top": TABLE_TOP, "x": (-0.30, 1.20), "y": (-0.60, 0.60)}
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
# What the arm's motors hold still is worked out from its joint torques. Measured against real lifts on both
# arms, a load up to 85% of that figure was always lifted and one over 115% never was.
ARM_SURE = 1.15


# ------------------------------------------------------------------ reading --
def catalog(group: Optional[str] = None) -> Dict[str, Any]:
    """Everything a scenario can be made of, as plain data.

    ``objects`` are the types by group, each with a one-line summary;
    :func:`describe` gives the settings of one. ``group`` narrows the answer
    to one group of object types (``shape``, ``container``, ``surface``,
    ``fixture``, ``tool``, ``part``, ``zone``).
    """
    types = catalog_lib.catalog_types()
    groups = []
    for key, title in catalog_lib.GROUPS:
        if group is not None and key != group:
            continue
        members = [t for t in types if t["group"] == key]
        groups.append({
            "group": key, "title": title,
            "types": [{"type": t["type"], "title": t["title"], "summary": t["summary"],
                       "material": t["material"], "fixed": t["fixed"]} for t in members],
        })
    if group is not None:
        if not groups:
            names = ", ".join(key for key, _title in catalog_lib.GROUPS)
            raise KeyError(f"There is no group called '{group}'. Groups: {names}.")
        return {"objects": groups}
    return {
        "format": FORMAT,
        "units": "metres, kilograms, seconds, newtons; angles in degrees",
        "table": TABLE,
        "reach": REACH,
        "workspace": {"x": list(WORKSPACE[:2]), "y": list(WORKSPACE[2:]),
                      "note": "where things land when no place is given"},
        "objects": groups,
        "materials": [m.describe() for m in list_materials()],
        "heads": catalog_heads(),
        "goals": goal_lib.catalog_goals(),
        "arms": [{"arm": r["key"], "title": r["display_name"]} for r in list_robot_specs()],
        "gravity": sorted(GRAVITY),
        "colors": color_names(),
        "sizes": "Fasteners and tools come in real sizes, written as text (\"M8\", \"1/4-20\", \"#8\", "
                 "\"13 mm\"). describe(\"sizes\") lists them and describe(\"M8\") gives one size's card.",
    }


def describe(name: str) -> Dict[str, Any]:
    """Every setting of one object type, tool head, goal type or material, by name.

    A thread size (``"M8"``, ``"1/4-20"``) gives that size's card: the wrench,
    key and bit it takes and what its hardware measures. ``"sizes"`` lists
    every size there is.
    """
    key = str(name).strip().lower()
    if catalog_lib.has_type(key):
        return {"kind": "object", **next(t for t in catalog_lib.catalog_types()
                                         if t["type"] == catalog_lib.type_key(key))}
    for head in catalog_heads():
        if head["type"] == key:
            return {"kind": "head", **head}
    for goal in goal_lib.catalog_goals():
        if goal["type"] == key:
            return {"kind": "goal", **goal}
    for material in list_materials():
        if material.key == key:
            return {"kind": "material", **material.describe()}
    from . import fasteners
    if key in ("sizes", "size"):
        return fasteners.size_chart()
    if fasteners.is_size(str(name).strip()):
        return fasteners.describe_size(str(name).strip())
    known = [t["type"] for t in catalog_lib.catalog_types()] + [h["type"] for h in catalog_heads()] \
        + [g["type"] for g in goal_lib.catalog_goals()] + [m.key for m in list_materials()]
    import difflib
    close = difflib.get_close_matches(key, known, n=3, cutoff=0.6)
    hint = f" Did you mean {', '.join(close)}?" if close else ""
    if not close and re.match(r"^\s*(m\s*\d|#?\d)", key):
        try:
            fasteners.thread(str(name).strip())
        except fasteners.SizeError as exc:               # it reads as a size, but not one there is
            raise KeyError(f"{exc.message} {exc.hint}".strip())
    raise KeyError(f"Nothing in the catalog is called '{name}'.{hint}")


def parts() -> List[Dict[str, Any]]:
    """Every object type with all of its settings: what a parts panel needs to offer and edit them."""
    return [dict(t) for t in catalog_lib.catalog_types()]


_SIZE_LISTS: Dict[str, Dict[str, List[str]]] = {}


def _size_order(text: str) -> Tuple[int, float]:
    """Sizes in the order a chart lists them: metric threads, millimetres, number sizes, then inches."""
    from . import fasteners as F
    t = text.strip()
    m = re.match(r"^M(\d+(\.\d+)?)", t)
    if m:
        return (0, float(m.group(1)))
    m = re.match(r"^(\d+(\.\d+)?) mm$", t)
    if m:
        return (1, float(m.group(1)))
    m = re.match(r"^#(\d+)", t)
    if m:
        return (2, float(m.group(1)))
    m = re.match(r"^T(\d+)$", t)
    if m:
        return (4, float(m.group(1)))
    try:
        return (3, F.length(t + " in"))
    except Exception:
        return (5, 0.0)


def sizes_of(type_name: str) -> Dict[str, List[str]]:
    """The sizes a sized part comes in, per setting that takes one: ``{"size": ["M3", "M4", ...]}``.

    Only sizes the part can really be built in are listed, metric first. A
    part without such a setting gives ``{}``. Other spellings are accepted
    too (``"M8x1.0"`` for a fine pitch); these are the ones to offer.
    """
    key = catalog_lib.type_key(str(type_name).strip().lower()) if catalog_lib.has_type(str(type_name).strip().lower()) \
        else str(type_name)
    if key in _SIZE_LISTS:
        return _SIZE_LISTS[key]
    from . import fasteners as F
    thing = catalog_lib.get_type(key)           # raises KeyError for a type there is not
    tables: List[List[str]] = [
        F.sizes_for("thread"), F.sizes_for("gauge"), F.sizes_for("shoulder"), F.sizes_for("screw_eye"),
        [f"{v:g} mm" for v in F.WRENCH_MM], list(F.WRENCH_INCH),
        [f"{v:g} mm" for v in F.HEX_KEY_MM], [str(v) for v in F.HEX_KEY_INCH],
        list(F.PHILLIPS_MM), list(F.STAR_MM),
    ]
    out: Dict[str, List[str]] = {}
    for param in thing.params:
        if param.kind != "size":
            continue

        def builds(value: str) -> bool:
            try:
                catalog_lib.make_plan(key, args={param.name: value})
            except Exception:
                return False
            return True

        shown = [str(v) for v in tuple(param.examples) + (param.default,) if isinstance(v, str) and v != "auto"]
        # "1/4-20" and "M8x1.25" belong to the table that lists "1/4" and "M8".
        plain = {re.split(r"(?<=\d)-(?=\d+$)|x", v)[0].strip() for v in shown} | set(shown)
        if param.name == "tip":
            # A driver tip reads any number as a size; the tips there are: slotted widths, Phillips, star.
            families = [tables[6], tables[8], tables[9]]
        else:
            families = tables
        made = [[v for v in family if builds(v)] for family in families]
        # The tables its examples come from: the one that explains most of them first, and of two that
        # explain as much, the one it comes in more sizes of. A table that adds nothing new is left
        # out, so a bolt is not offered wrench openings.
        good: List[str] = []
        covered: set = set()
        for family in sorted(made, key=lambda f: (-len(plain & set(f)), -len(f))):
            fresh = (plain & set(family)) - covered
            if fresh or param.name == "tip":
                covered |= fresh
                good += [v for v in family if v not in good]
        good.sort(key=_size_order)
        out[param.name] = good
    _SIZE_LISTS[key] = out
    return out


def example() -> Dict[str, Any]:
    """A small complete scenario to start from."""
    return spec_lib.example()


def schema() -> Dict[str, Any]:
    """A JSON Schema for scenario files (for editors and for structured model output)."""
    return spec_lib.json_schema()


# ------------------------------------------------------------- scenario I/O --
def _source(scenario: ScenarioLike) -> Tuple[Any, str]:
    """``(data or JSON text, where it came from)`` for anything that names a scenario."""
    if isinstance(scenario, Scenario):
        return scenario.to_dict(), scenario.name
    if isinstance(scenario, dict):
        return scenario, str(scenario.get("name") or "")
    if not isinstance(scenario, (str, os.PathLike)):
        return scenario, ""                      # not a scenario at all: the checker says what one looks like
    text = os.fspath(scenario)
    if text.lstrip().startswith("{"):
        return text, ""
    path = find(text)
    if path is None:
        from .scenarios import all_scenarios
        if any(s.key == text for s in all_scenarios()):
            raise FileNotFoundError(
                f"'{text}' is one of the tasks written as code, not as a scenario file: it can be run "
                f"(in Studio, or with the benchmark) but there is no file to read, check or change. "
                f"Start from a bundled scenario instead, for example cube_to_platform.")
        raise FileNotFoundError(
            f"There is no scenario called '{text}'. Give a file path, a bundled scenario "
            f"(see `{command('scenarios')}`) or one of your own as my/<name>.")
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read(), path


def find(name: str) -> Optional[str]:
    """The file behind a scenario name: a path, a bundled key, or ``my/<name>``. None if there is none."""
    from . import build
    text = str(name)
    if os.path.isfile(text):
        return os.path.abspath(text)
    if text.startswith(build.USER_PREFIX):
        own = text[len(build.USER_PREFIX):]
        if not build.safe_name(own):
            return None
        path = os.path.join(build.user_scenarios_dir(), own + ".json")
        return path if os.path.isfile(path) else None
    for folder in (build.LIBRARY_DIR, build.user_scenarios_dir()):
        path = os.path.join(folder, text + ".json")
        if os.path.isfile(path):
            return path
    return None


def load(name: str) -> Dict[str, Any]:
    """The contents of a scenario file as a dict (not checked: see :func:`validate`)."""
    data, _where = _source(name)
    return json.loads(data) if isinstance(data, str) else data


def scenarios() -> List[Dict[str, Any]]:
    """Every scenario there is: the bundled library, then your own files."""
    from . import build
    from .scenarios import describe_scenario, all_scenarios
    out = [describe_scenario(s) for s in all_scenarios()]
    out += build.describe_user_scenarios()
    return out


def save(scenario: ScenarioLike, name: str, overwrite: bool = True) -> Dict[str, Any]:
    """Write a scenario to your scenarios folder, where Studio and every command find it as ``my/<name>``.

    It is checked first and not written if it has errors.
    """
    from . import build
    name = str(name).strip()
    if name.endswith(".json"):
        name = name[:-5]
    if not _NAME.match(name):
        raise ValueError(f"'{name}' cannot be a scenario name: use lower-case letters, digits, _ and -, "
                         f"such as sort_bolts.")
    data, _where = _source(scenario)
    if isinstance(data, str):
        parsed, problems = spec_lib.validate(data)
        if parsed is None:
            raise SpecError(problems, name)
        data = json.loads(data)
    else:
        parsed, problems = spec_lib.validate(data)
        if parsed is None:
            raise SpecError(problems, name)
    folder = build.user_scenarios_dir()
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ".json")
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} already exists.")
    data = dict(data)
    data.setdefault("robotsim", FORMAT)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(to_json(data))
    return {"key": build.USER_PREFIX + name, "file": path,
            "warnings": [q.to_dict() for q in problems if q.level != "error"]}


def to_json(data: Dict[str, Any]) -> str:
    """Scenario JSON the way the bundled files are written: one object or goal per line."""
    order = ["robotsim", "name", "description", "instruction", "group", "order", "robot", "world", "materials",
             "objects", "goals", "keep", "time_limit", "hold", "focus", "notes"]
    keys = [k for k in order if k in data] + [k for k in data if k not in order]
    lines = []
    for key in keys:
        value = data[key]
        if key in ("objects", "goals", "keep") and isinstance(value, list) and value:
            rows = ",\n".join("    " + json.dumps(row, ensure_ascii=False) for row in value)
            lines.append(f"  {json.dumps(key)}: [\n{rows}\n  ]")
        elif key == "materials" and isinstance(value, dict) and value:
            rows = ",\n".join(f"    {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in value.items())
            lines.append(f"  {json.dumps(key)}: {{\n{rows}\n  }}")
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}")
    return "{\n" + ",\n".join(lines) + "\n}\n"


# ----------------------------------------------------------------- checking --
def _problems(problems: Sequence[Problem]) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    errors = [q.to_dict() for q in problems if q.level == "error"]
    warnings = [q.to_dict() for q in problems if q.level != "error"]
    return errors, warnings


def validate(scenario: ScenarioLike) -> Dict[str, Any]:
    """Check a scenario without running it.

    ``ok`` is false if anything would stop it loading. Every problem says
    where it is (``objects[2].size``), what is wrong and what to write
    instead. ``warnings`` are things that load but probably will not work,
    such as a load too heavy for the head.
    """
    try:
        data, where = _source(scenario)
    except FileNotFoundError as exc:
        return {"ok": False, "errors": [{"path": "", "level": "error", "message": str(exc), "hint": ""}],
                "warnings": []}
    parsed, problems = spec_lib.validate(data, source=where)
    errors, warnings = _problems(problems)
    out: Dict[str, Any] = {"ok": parsed is not None, "errors": errors, "warnings": warnings}
    if parsed is not None:
        out["name"] = parsed.name
        out["task"] = spec_lib.describe_task(parsed)
        out["objects"] = [o.name for o in parsed.objects]
        out["robot"] = parsed.robot.to_dict()
    return out


def open_env(scenario: ScenarioLike, arm: Optional[str] = None, seed: int = 0, gui: bool = False):
    """A simulator with the scenario loaded and settled: ``(env, obs)``. Close it with ``env.close()``.

    Raises :class:`~robotsim.spec.SpecError` if the scenario has errors.
    """
    from . import build
    from .env import EnvConfig, RobotEnv
    data, where = _source(scenario)
    built = build.SpecScenario(spec_lib.parse(data, source=where), key=where or "inline",
                               path=where if where and os.path.isfile(where) else None)
    config = EnvConfig(gui=gui, scenario=built)
    if arm:
        config.robot_key = arm
    env = RobotEnv(config)
    try:
        obs = env.reset(seed=seed)
    except Exception:
        env.close()
        raise
    return env, obs


def _tilt_between(a: Sequence[float], b: Sequence[float]) -> float:
    from .geometry import quat_to_matrix
    za = quat_to_matrix(a)[:, 2]
    zb = quat_to_matrix(b)[:, 2]
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(za, zb))))))


def _reachable(env, position: Sequence[float], height: float) -> bool:
    from .controllers import top_down_quat
    target = [float(position[0]), float(position[1]), float(height)]
    for yaw in (0.0, math.pi / 2):
        if env.solve_ik(target, top_down_quat(yaw).astype(np.float64), start=env.home_joints).reachable:
            return True
    return False


def _run_autopilot(env, obs: Dict[str, Any]) -> Dict[str, Any]:
    scenario = env.scenario
    controller = scenario.make_controller()
    limit = int(float(scenario.spec.time_limit) / env.control_dt)
    info: Dict[str, Any] = {}
    done = False
    steps = [controller.activity]
    for _ in range(limit):
        joints, gripper = controller.step(obs, env.ik)
        obs, _reward, done, info = env.step({"joint_positions": joints, "gripper": gripper})
        if controller.activity != steps[-1]:
            steps.append(controller.activity)
        if done or (controller.phase == "done" and controller.failed):
            break
    success = bool(info.get("success"))
    out: Dict[str, Any] = {
        "success": success,
        "time": round(float(obs["time"]), 2),
        "goals": [{"text": g["text"], "met": bool(g["met"]), "detail": g["detail"]} for g in obs["goals"]],
        "steps": steps[1:][-40:],
        # Where everything was when the attempt ended, to see what a failed one left behind.
        "positions": {o.name: [round(float(v), 3) for v in obs["objects"][o.name]]
                      for o in scenario.spec.objects if o.name in obs["objects"]},
    }
    if info.get("broken_rule"):
        out["broken_rule"] = info["broken_rule"]
        out["message"] = f"A rule was broken: {info['broken_rule']}."
    elif not success:
        out["message"] = controller.message or (
            "Ran out of time." if not controller.failed else "The autopilot gave up.")
    return out


APART = "Things that start inside each other are thrown apart when the world is let go."


def _at(*point: float) -> str:
    """A place for a message: "(0.45, 0.00, 0.72)". Never "-0.00"."""
    return "(" + ", ".join(f"{round(float(v), 2) + 0.0:.2f}" for v in point) + ")"


def _clash(env, name: str) -> Tuple[str, str]:
    """What a thing was put inside of, as ``(what, "they overlap by 2.5 cm")``. Two empty strings if nothing."""
    found = env.clashes.get(name)
    if found is None:
        return "", ""
    other, depth = found
    by = f"{depth * 100:.1f} cm"
    if other == "robot tool":
        return f"where the robot's tool rests, at {_at(*env.fk(env.home_joints)[0])}", by
    if other == "robot arm":
        return "where the robot's arm stands", by
    if other in ("table", "floor"):
        return f"into the {other}", by
    return f"where {other} is", by


def check(scenario: ScenarioLike, arm: Optional[str] = None, seed: int = 0, solve: bool = False) -> Dict[str, Any]:
    """Build a scenario in the simulator and report what actually happens.

    Beyond :func:`validate`, this finds what only physics shows: things that
    slide, fall or tip over when the world is let go, things the arm cannot
    reach, goals that are already true, rules that are broken from the
    start, and whether the built-in autopilot has a plan. With
    ``solve=True`` the autopilot also attempts the task and the outcome is
    reported under ``solve``.
    """
    try:
        data, where = _source(scenario)
    except FileNotFoundError as exc:
        return {"ok": False, "errors": [{"path": "", "level": "error", "message": str(exc), "hint": ""}],
                "warnings": []}
    parsed, problems = spec_lib.validate(data, source=where)
    errors, warnings = _problems(problems)
    if parsed is None:
        return {"ok": False, "errors": errors, "warnings": warnings}

    from . import build
    from .autopilot import can_plan
    from .env import EnvConfig, RobotEnv

    built = build.SpecScenario(parsed, key=where or "inline")
    config = EnvConfig(gui=False, scenario=built)
    if arm:
        config.robot_key = arm
    env = RobotEnv(config)
    try:
        obs = env.reset(seed=seed)
        live = env.scenario
        things = []
        named_in_goals = set()
        for goal in list(parsed.goals) + list(parsed.keep):
            named_in_goals.update(goal_lib.names_in(goal))
        carried = {name for goal in parsed.goals for name in spec_lib.moved_by(goal)}
        g = float(np.linalg.norm(env.gravity))
        for o in parsed.objects:
            pos, orn = env.object_pose(o.name)
            start_pos, start_orn = live.spawned[o.name]
            plan = env.things[o.name].plan
            entry: Dict[str, Any] = {
                "name": o.name, "type": o.type, "material": plan.material,
                "mass": round_mass(env.things[o.name].mass),
                "position": [round(float(v), 3) for v in pos],
            }
            if plan.title:
                entry["what"] = plan.title               # "M8 x 1.25 x 40 mm hex bolt"
            if details_of(plan):
                entry["details"] = dict(details_of(plan))
            slid = float(np.linalg.norm(np.asarray(pos[:2]) - np.asarray(start_pos[:2])))
            fell = float(start_pos[2] - pos[2])
            tipped = _tilt_between(start_orn, orn)
            dropped_in = o.place[0] == "point"
            off_table = pos[2] < TABLE_TOP - 0.05 or not (TABLE["x"][0] <= pos[0] <= TABLE["x"][1]
                                                           and TABLE["y"][0] <= pos[1] <= TABLE["y"][1])
            path = o.path or f"objects.{o.name}"
            # What it was put inside of, if anything: that is then why it moved.
            into, by = _clash(env, o.name)
            pushed = f"It was put {into}: they overlapped by {by}. {APART}" if into else ""
            if into:
                entry["overlaps"] = {"with": env.clashes[o.name][0], "by": round(env.clashes[o.name][1], 4)}
            if off_table:
                entry["problem"] = "fell off the table"
                errors.append({"path": path, "level": "error",
                               "message": f"{o.name} fell off the table when the world was let go.",
                               "hint": pushed or "Keep it on the table: x from -0.30 to 1.20 and y from -0.60 "
                                                 "to 0.60, and inside what is meant to hold it."})
            elif tipped > 12.0 and not plan.static:
                entry["moved"] = f"tipped over by {tipped:.0f} degrees"
                warnings.append({"path": path, "level": "warning",
                                 "message": f"{o.name} tipped over by {tipped:.0f} degrees before the task began.",
                                 "hint": pushed or "It does not stand on its own where it was put. Give it a "
                                                   "wider base, a flat support, or lay it down with `rotation`."})
            elif (slid > 0.012 or (fell > 0.012 and not dropped_in)) and not plan.static:
                how = f"slid {slid * 100:.1f} cm" if slid >= fell else f"dropped {fell * 100:.1f} cm"
                entry["moved"] = how
                warnings.append({"path": path, "level": "warning",
                                 "message": f"{o.name} {how} before the task began.",
                                 "hint": pushed or "Something pushed it, or what it stands on does not hold it. "
                                                   "Move it or make room."})
            elif into:
                warnings.append({"path": path, "level": "warning",
                                 "message": f"{o.name} is put {into}: they overlap by {by}.",
                                 "hint": f"{APART} Move one of them."})
            if o.name in carried and env.head.holds and not plan.static and "problem" not in entry:
                # What the head makes of it the way it has come to rest, where that is not the way it was put.
                placed = parsed.lie(o.name)
                able = env.can_hold(o.name)
                doubt = hold_warning(env.head, plan, g, orn)
                how = (f"{o.name} came to rest {tipped:.1f} degrees from the way it was put" if tipped >= 0.3
                       else f"{o.name} is right at the limit")
                if able is not None and not able[0] and head_can_hold(env.head, plan, g, placed)[0]:
                    entry["hold"] = able[1]
                    warnings.append({"path": path, "level": "warning",
                                     "message": f"The {env.head.title.lower()} cannot pick up {o.name} as it "
                                                f"lies: {able[1]}.",
                                     "hint": f"{how}. Lay it the way it rests with `rotation`, or carry it "
                                             f"with another head."})
                elif doubt is not None and hold_warning(env.head, plan, g, placed) is None \
                        and head_can_hold(env.head, plan, g, placed)[0]:     # one that cannot be held has been said
                    entry["hold"] = doubt["why"]
                    warnings.append({"path": path, "level": "warning",
                                     "message": f"As it lies, {o.name} {doubt['why']}.",
                                     "hint": f"{how}. {doubt['hint']}"})
            if o.name in named_in_goals and plan.kind != "zone" and "problem" not in entry:
                top = float(env.extent(o.name)[1][2])
                if not _reachable(env, pos, top + 0.06):
                    entry["reach"] = False
                    high = top > TABLE_TOP + 0.20
                    up = f", {(top - TABLE_TOP) * 100:.0f} cm above the table," if high else ""
                    warnings.append({"path": path, "level": "warning",
                                     "message": f"The arm cannot get above {o.name} at "
                                                f"{_at(pos[0], pos[1])}{up} with the tool pointing down.",
                                     "hint": spec_lib.REACH_NOTE + (" " + spec_lib.REACH_HIGH if high else "")})
            things.append(entry)

        _arm_strength(env, parsed, things, warnings)
        _lift_heights(env, parsed, things, warnings)
        goals = [{"text": g["text"], "met": bool(g["met"]), "detail": g["detail"]} for g in obs["goals"]]
        if goals and all(g["met"] for g in goals):
            warnings.append({"path": "goals", "level": "warning",
                             "message": "Every goal is already true at the start, so there is nothing to do.",
                             "hint": "Move the objects away from where the goals want them."})
        if not goals:
            warnings.append({"path": "goals", "level": "warning", "message": "There are no goals: nothing to do.",
                             "hint": "Add at least one goal, for example "
                                     "{\"type\": \"inside\", \"object\": \"ball\", \"container\": \"bin\"}."})
        for rule in goal_lib.status(env, parsed.keep, {}):
            if not rule["met"]:
                errors.append({"path": "keep", "level": "error",
                               "message": f"This rule is broken before the task begins: {rule['text']} "
                                          f"({rule['detail']}).",
                               "hint": "The episode would fail at once. Change the rule or the scene."})
        plannable, reason = can_plan(parsed)
        payload = env.payload()
        report: Dict[str, Any] = {
            "ok": not errors,
            "name": parsed.name,
            "task": spec_lib.describe_task(parsed),
            "errors": errors,
            "warnings": warnings,
            "robot": {
                "arm": env.spec.key, "head": env.head.key,
                "payload_kg": round(float(payload["kg"]), 3), "payload_limited_by": payload["limited_by"],
                "arm_kg": payload["arm_kg"], "arm_kg_least": payload["arm_kg_least"],
                "head_force": payload["head_force"], "holds": payload["examples"],
            },
            "objects": things,
            "goals": goals,
            "autopilot": {"available": bool(plannable), **({} if plannable else {"reason": reason})},
        }
        if solve:
            if not plannable:
                report["solve"] = {"success": False, "message": f"The autopilot has no plan: {reason}"}
            elif errors:
                report["solve"] = {"success": False, "message": "Not attempted: fix the errors first."}
            else:
                report["solve"] = _run_autopilot(env, obs)
        return report
    finally:
        env.close()


def _lift_heights(env, parsed, things: List[Dict[str, Any]], warnings: List[Dict[str, str]]) -> None:
    """Warn about a thing that is to be held up higher than the arm gets its tool above where the thing lies."""
    entries = {t["name"]: t for t in things}
    written = parsed.source.get("goals") if isinstance(parsed.source, dict) else None
    for goal in parsed.goals:
        if goal.get("type") != "lifted" or goal.get("object") not in env.things:
            continue
        name = goal["object"]
        entry = entries.get(name, {})
        if "problem" in entry or entry.get("reach") is False:
            continue
        pos, _orn = env.object_pose(name)
        low, high = env.extent(name)
        height = float(goal["height"])
        # The lowest the tool can be with the thing that high: fingers take it from just above its
        # foot at the least, the other heads from its top. Higher grips only need more reach.
        grip = 0.03 if env.head.key == "gripper" else float(high[2] - low[2])
        if _reachable(env, pos, TABLE_TOP + height + grip):
            continue
        index = next((i for i, g in enumerate(written or ()) if isinstance(g, dict) and g.get("type") == "lifted"
                      and str(g.get("object", "")).rstrip("*") and name.startswith(str(g["object"]).rstrip("*"))), None)
        warnings.append({"path": "goals" if index is None else f"goals[{index}].height", "level": "warning",
                         "message": f"The arm cannot hold {name} {height * 100:.0f} cm up over {_at(pos[0], pos[1])}: "
                                    f"its tool does not get that high there.",
                         "hint": spec_lib.REACH_HIGH + " Ask for less height, or put it nearer the robot."})


def _hauled(goals: Sequence[Dict[str, Any]]) -> Dict[str, List[Any]]:
    """Everything the goals have the robot carry, each with where it is taken: names of things, or [x, y] points."""
    out: Dict[str, List[Any]] = {}

    def walk(goal: Dict[str, Any]) -> None:
        kind = goal["type"]
        if kind == "inside":
            out.setdefault(goal["object"], []).append(goal["container"])
        elif kind == "on":
            out.setdefault(goal["object"], []).append(goal["support"])
        elif kind == "in_zone":
            out.setdefault(goal["object"], []).append(goal["zone"])
        elif kind == "at":
            out.setdefault(goal["object"], []).append([float(v) for v in goal["position"][:2]])
        elif kind == "stacked":
            for lower, upper in zip(goal["objects"], goal["objects"][1:]):
                out.setdefault(upper, []).append(lower)
        elif kind in ("lifted", "held"):
            out.setdefault(goal["object"], [])
        elif kind == "any":
            for inner in goal.get("of", ()):
                walk(inner)

    for goal in goals:
        walk(goal)
    return out


def _arm_strength(env, parsed, things: List[Dict[str, Any]], warnings: List[Dict[str, str]]) -> None:
    """Warn about loads the arm's own motors cannot carry.

    A head can hold more than the arm can lift, above all on a robot whose
    joints were made weaker, and an arm holds least stretched out and low.
    So this asks the motors what they hold still at the tool, on the way up
    from where each thing is picked up and from where it is put down.
    """
    if not env.head.holds:
        return
    entries = {t["name"]: t for t in things}
    names = list(env.chain.joint_names)
    told_bare = False
    for name, places in _hauled(parsed.goals).items():
        entry = entries.get(name)
        thing = env.things.get(name)
        if entry is None or thing is None or thing.plan.static or "problem" in entry:
            continue
        tall = float(thing.plan.size()[2])
        pos, _orn = env.object_pose(name)
        spots = [(float(pos[0]), float(pos[1]), float(pos[2]) + tall / 2, f"where it lies")]
        for place in places:
            if isinstance(place, str):
                if place not in env.things:
                    continue                                   # the table: wherever it is put down
                at, _turn = env.object_pose(place)
                top = float(at[2]) + float(env.things[place].plan.size()[2]) / 2
                spots.append((float(at[0]), float(at[1]), top + tall, f"over {place}"))
            else:
                spots.append((float(place[0]), float(place[1]), TABLE_TOP + tall, "where it is taken"))
        worst: Optional[Tuple[float, Optional[str], str, float, float]] = None
        for x, y, z, where in spots:
            kg, joint = env.arm_payload_at(x, y, z - 0.04, z + 0.20)
            if kg is not None and (worst is None or kg < worst[0]):
                worst = (kg, joint, where, x, y)
        if worst is None:
            continue
        kg, joint, where, x, y = worst
        which = f"joint {names.index(joint) + 1}" if joint in names else "a joint"
        path = next((o.path for o in parsed.objects if o.name == name), "") or f"objects.{name}"
        stronger = (f"Give the robot more \"strength\", or {which} more \"max_torque\" under \"joints\", "
                    f"or keep the work closer to the robot's base.")
        mass = float(entry["mass"])
        if kg <= 1e-6:
            if not told_bare:
                told_bare = True
                entry["arm"] = "the arm cannot hold itself there"
                warnings.append({"path": "robot", "level": "warning",
                                 "message": f"The arm's motors cannot hold the arm itself at {_at(x, y)}, "
                                            f"{where.replace('it', name, 1) if where.startswith('where') else where}: "
                                            f"{which} runs out of torque before anything is picked up.",
                                 "hint": stronger})
        elif mass > ARM_SURE * kg:
            entry["arm"] = f"too heavy for the arm there ({kg:.2f} kg)"
            warnings.append({"path": path, "level": "warning",
                             "message": f"The arm cannot lift {name} {where}: it weighs {mass:.2f} kg and the "
                                        f"arm's motors hold {kg:.2f} kg at {_at(x, y)}, where {which} "
                                        f"gives out first.",
                             "hint": f"Make it lighter. {stronger}"})
        elif mass > CARRY_SHARE * kg:
            entry["arm"] = f"close to what the arm lifts there ({kg:.2f} kg)"
            warnings.append({"path": path, "level": "warning",
                             "message": f"{name} weighs {mass:.2f} kg, and the arm's motors hold about {kg:.2f} kg "
                                        f"{where}, at {_at(x, y)}, where {which} gives out first. That "
                                        f"close to the limit the arm may stall on the way.",
                             "hint": f"Keep loads under {CARRY_SHARE * 100:.0f}% of the limit. {stronger}"})


def solve(scenario: ScenarioLike, arm: Optional[str] = None, seed: int = 0) -> Dict[str, Any]:
    """Let the built-in autopilot attempt a scenario. The same report as :func:`check` with ``solve``."""
    return check(scenario, arm=arm, seed=seed, solve=True)


def render(scenario: ScenarioLike, path: Optional[str] = None, view: str = "overview", width: int = 960,
           height: int = 720, seed: int = 0, arm: Optional[str] = None, when: str = "start") -> bytes:
    """A picture of a scenario as PNG bytes; written to ``path`` too if one is given.

    ``view`` is ``overview``, ``plan`` (straight down on the work area, robot
    left out), ``top``, ``side`` or ``wrist``. ``when="end"`` shows the scene
    after the autopilot has attempted the task.
    """
    from .utils import encode_png
    if when not in ("start", "end"):
        raise ValueError("`when` is \"start\" or \"end\".")
    env, obs = open_env(scenario, arm=arm, seed=seed)
    try:
        if when == "end":
            _run_autopilot(env, obs)
        png = encode_png(env.render_camera(view=view, width=int(width), height=int(height)))
    finally:
        env.close()
    if path:
        with open(path, "wb") as fh:
            fh.write(png)
    return png


# ------------------------------------------------------------- the builder --
class Scenario:
    """A scenario being written in Python. It holds the same data as a scenario file."""

    def __init__(self, name: str, description: str = "", **settings: Any) -> None:
        self.name = name
        self._data: Dict[str, Any] = {"robotsim": FORMAT, "name": name}
        if description:
            self._data["description"] = description
        self._data.update(settings)
        self._data.setdefault("objects", [])
        self._data.setdefault("goals", [])

    # ---- the robot and the world ----
    def robot(self, arm: Optional[str] = None, head: Optional[str] = None, strength: Optional[float] = None,
              speed: Optional[float] = None, joints: Optional[Dict[str, Dict[str, Any]]] = None,
              **head_settings: Any) -> "Scenario":
        """Choose the arm and the tool head, and change what the robot can do.

        ``head_settings`` are the head's own (``force=80``, ``opening=0.2``).
        ``strength`` and ``speed`` scale every joint; ``joints`` sets one at a
        time: ``{"2": {"range": [-90, 10], "max_torque": 60, "max_speed": 120}}``.
        """
        robot = dict(self._data.get("robot") or {})
        if arm is not None:
            robot["arm"] = arm
        if head is not None or head_settings:
            current = robot.get("head", "gripper")
            kind = head or (current.get("type") if isinstance(current, dict) else current)
            robot["head"] = {"type": kind, **head_settings} if head_settings else kind
        if strength is not None:
            robot["strength"] = strength
        if speed is not None:
            robot["speed"] = speed
        if joints is not None:
            robot["joints"] = joints
        self._data["robot"] = robot
        return self

    def world(self, gravity: Any = None, table: Optional[str] = None) -> "Scenario":
        """Gravity (``"moon"``, ``3.7``, a vector) and what the table top is made of."""
        world = dict(self._data.get("world") or {})
        if gravity is not None:
            world["gravity"] = gravity
        if table is not None:
            world["table"] = table
        self._data["world"] = world
        return self

    def material(self, name: str, like: Optional[str] = None, **properties: Any) -> "Scenario":
        """Define a material: ``s.material("ice", like="glass", friction=0.03)``."""
        entry = dict(properties)
        if like is not None:
            entry["like"] = like
        self._data.setdefault("materials", {})[name] = entry
        return self

    # ---- what is in it ----
    def add(self, type: str, name: Optional[str] = None, inside: Optional[str] = None, **settings: Any) -> "Scenario":
        """Put an object in the scene. ``inside="crate"`` is the file's ``"in": "crate"``."""
        entry: Dict[str, Any] = {"type": type}
        if name is not None:
            entry["name"] = name
        if inside is not None:
            entry["in"] = inside
        for key, value in settings.items():
            entry[key] = _plain(value)
        self._data["objects"].append(entry)
        return self

    def goal(self, type: str, **fields: Any) -> "Scenario":
        """Something that has to be true at the end: ``s.goal("on", object="cube", support="shelf")``."""
        self._data["goals"].append({"type": type, **{k: _plain(v) for k, v in fields.items()}})
        return self

    def keep(self, type: str, **fields: Any) -> "Scenario":
        """Something that has to stay true throughout: ``s.keep("upright", object="bottle")``."""
        self._data.setdefault("keep", []).append({"type": type, **{k: _plain(v) for k, v in fields.items()}})
        return self

    def set(self, **settings: Any) -> "Scenario":
        """Any top-level setting: ``time_limit``, ``hold``, ``instruction``, ``group``, ``notes``."""
        self._data.update({k: _plain(v) for k, v in settings.items()})
        return self

    # ---- using it ----
    def to_dict(self) -> Dict[str, Any]:
        return json.loads(json.dumps(self._data))

    def to_json(self) -> str:
        return to_json(self.to_dict())

    def validate(self) -> Dict[str, Any]:
        return validate(self)

    def check(self, arm: Optional[str] = None, seed: int = 0, solve: bool = False) -> Dict[str, Any]:
        return check(self, arm=arm, seed=seed, solve=solve)

    def solve(self, arm: Optional[str] = None, seed: int = 0) -> Dict[str, Any]:
        return solve(self, arm=arm, seed=seed)

    def render(self, path: Optional[str] = None, **options: Any) -> bytes:
        return render(self, path, **options)

    def save(self, name: str, overwrite: bool = True) -> Dict[str, Any]:
        return save(self, name, overwrite=overwrite)

    def env(self, arm: Optional[str] = None, seed: int = 0, gui: bool = False):
        """A simulator with this scenario loaded: ``env, obs = s.env()``."""
        return open_env(self, arm=arm, seed=seed, gui=gui)

    def __repr__(self) -> str:
        objects, goals = len(self._data["objects"]), len(self._data["goals"])
        return (f"Scenario({self.name!r}, {objects} object{'' if objects == 1 else 's'}, "
                f"{goals} goal{'' if goals == 1 else 's'})")


def _plain(value: Any) -> Any:
    """Tuples and numpy values as the lists and numbers JSON has."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


__all__: Sequence[str] = (
    "Scenario", "catalog", "describe", "example", "schema", "validate", "check", "solve", "render", "save", "load",
    "find", "scenarios", "open_env", "to_json", "SpecError", "TABLE_TOP", "WORKSPACE", "REACH", "TABLE",
)
