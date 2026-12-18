"""The ``robotsim`` command: browse the catalog, check scenarios, and run them.

    robotsim catalog                 what scenarios can be made of
    robotsim catalog drawer          every setting of one object, head, goal or material
    robotsim example                 a small scenario to start from
    robotsim new sort_bolts          start scenarios/sort_bolts.json from the example
    robotsim validate FILE           check a scenario without running it
    robotsim check FILE              build it in the simulator and report what happens
    robotsim solve FILE              let the autopilot attempt it
    robotsim render FILE -o a.png    a picture of it
    robotsim scenarios               every scenario there is
    robotsim schema                  JSON Schema of the file format
    robotsim guide                   how to write a scenario, start to finish
    robotsim mcp                     serve all of this to an AI agent (Model Context Protocol)

FILE is a path, a bundled scenario (sort_bolts) or one of your own (my/sort_bolts).
Add --json to any command for machine-readable output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from typing import Any, Dict, List, Optional, Sequence

from . import command

BOLD, DIM, RED, YELLOW, GREEN, RESET = "\033[1m", "\033[2m", "\033[31m", "\033[33m", "\033[32m", "\033[0m"


def _style(out) -> Dict[str, str]:
    on = hasattr(out, "isatty") and out.isatty() and not os.getenv("NO_COLOR")
    names = ("bold", "dim", "red", "yellow", "green", "reset")
    codes = (BOLD, DIM, RED, YELLOW, GREEN, RESET)
    return {n: (c if on else "") for n, c in zip(names, codes)}


def _wrap(text: str, indent: int, width: int = 96) -> str:
    pad = " " * indent
    return textwrap.fill(text, width=width, initial_indent=pad, subsequent_indent=pad)


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


# ------------------------------------------------------------------ catalog --
def _print_params(params: Sequence[Dict[str, Any]], s: Dict[str, str]) -> None:
    for prm in params:
        unit = f" {prm['unit']}" if prm.get("unit") else ""
        span = ""
        if prm.get("min") is not None and prm.get("max") is not None:
            span = f", {prm['min']} to {prm['max']}{unit}"
        elif prm.get("choices"):
            span = ", one of " + " | ".join(str(c) for c in prm["choices"])
        elif prm.get("examples"):
            span = ", such as " + " | ".join(str(c) for c in prm["examples"])
        default = "" if prm.get("default") is None else f" = {_value(prm['default'])}"
        print(f"  {s['bold']}{prm['name']}{s['reset']}{default}  {s['dim']}({prm['kind']}{span}){s['reset']}")
        if prm.get("help"):
            print(_wrap(prm["help"], 6))


def _print_sizes(item: Dict[str, Any], s: Dict[str, str]) -> None:
    def rows(title: str, values: Any) -> None:
        if isinstance(values, dict):
            for key, inner in values.items():
                rows(f"{title}, {key}", inner)
            return
        print(f"  {s['bold']}{title}{s['reset']}")
        print(_wrap(", ".join(str(v) for v in values), 6))

    if item["kind"] == "sizes":
        print(f"{s['bold']}Sizes{s['reset']}")
        print(_wrap(item["how"], 2))
        for key, title in (("threads", "Threads"), ("screw_gauges", "Wood and sheet metal screws"),
                           ("lag_bolts", "Lag bolts"), ("wrenches", "Wrenches and sockets"),
                           ("hex_keys", "Hex keys")):
            rows(title, item[key])
        print(_wrap(f"`{command('catalog M8')}` shows one size: the wrench, key and bit it takes and what its "
                    "hardware measures.", 2))
        print(_wrap(item["note"], 2))
        return
    unit = item["units"]
    print(f"{s['bold']}{item['thread']}{s['reset']}  size: {'metric' if item['system'] == 'metric' else 'inch'} thread, {item['series']}")
    print(f"  diameter {item['diameter_mm']:g} mm ({item['diameter_in']:g} in)"
          + (f", pitch {item['pitch_mm']:g} mm" if item.get("pitch_mm") else "")
          + (f", {item['tpi']:g} threads per inch" if item.get("tpi") else ""))
    print(_wrap("Threads in this size: " + ", ".join(item["threads"]), 2))
    print(f"  Hardware in this size {s['dim']}({unit}){s['reset']}:")
    for part, facts in item["hardware"].items():
        text = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in facts.items())
        print(f"    {s['bold']}{part:<20}{s['reset']} {text}")
    if item.get("note"):
        print(_wrap(item["note"], 2))


def _print_item(item: Dict[str, Any], s: Dict[str, str]) -> None:
    kind = item["kind"]
    if kind in ("size", "sizes"):
        _print_sizes(item, s)
        return
    if kind == "material":
        print(f"{s['bold']}{item['key']}{s['reset']}  material: {item['title']}")
        print(f"  density {item['density']} kg/m3, friction {item['friction']}, bounce {item['restitution']}, "
              f"rolling resistance {item['rolling']}")
        traits = [name for name, on in (("magnetic", item["magnetic"]), ("weldable", item["weldable"])) if on]
        print(f"  suction seal {item['seal']}" + (", " + ", ".join(traits) if traits else ""))
        if item.get("note"):
            print(_wrap(item["note"], 2))
        return
    title = item.get("title") or item["type"]
    print(f"{s['bold']}{item['type']}{s['reset']}  {kind}: {title}")
    print(_wrap(item["summary"], 2))
    if kind == "goal":
        for field in item["fields"]:
            need = "" if field["required"] else "optional, "
            default = f" = {_value(field['default'])}" if field.get("default") is not None else ""
            print(f"  {s['bold']}{field['name']}{s['reset']}{default}  {s['dim']}({need}{field['kind']}){s['reset']}")
            if field.get("help"):
                print(_wrap(field["help"], 6))
    else:
        if kind == "object":
            fixed = "fixed in place" if item["fixed"] else "movable"
            print(f"  {s['dim']}made of {item['material']} unless you say otherwise, {fixed}{s['reset']}")
        if item.get("params"):
            print("  Settings:")
            _print_params(item["params"], s)
        if kind == "object":
            print(_wrap("Every object also takes: name, material, color, mass, friction, restitution, fixed, "
                        "at | on | in, offset, yaw, rotation, count, step, contents, note.", 2))
    if item.get("notes"):
        print(_wrap(item["notes"], 2))
    if item.get("example"):
        print(f"  Example: {_value(item['example'])}")


def cmd_catalog(args) -> int:
    from . import sdk
    s = _style(sys.stdout)
    if args.name:
        groups = [g for g, _t in __import__("robotsim.catalog", fromlist=["GROUPS"]).GROUPS]
        if args.name in groups:
            data = sdk.catalog(group=args.name)
            if args.json:
                _print_json(data)
                return 0
            _print_groups(data["objects"], s)
            return 0
        try:
            item = sdk.describe(args.name)
        except KeyError as exc:
            print(str(exc.args[0] if exc.args else exc), file=sys.stderr)
            return 2
        if args.json:
            _print_json(item)
        else:
            _print_item(item, s)
        return 0
    data = sdk.catalog()
    if args.json:
        _print_json(data)
        return 0
    print(f"{s['bold']}RobotSim catalog{s['reset']}  {s['dim']}{data['units']}{s['reset']}")
    print(f"  table top at z = {data['table']['top']}, every arm reaches x {data['reach']['x'][0]} to "
          f"{data['reach']['x'][1]} and y {data['reach']['y'][0]} to {data['reach']['y'][1]}")
    print()
    _print_groups(data["objects"], s)
    print(f"{s['bold']}Materials{s['reset']}")
    print(_wrap(", ".join(m["key"] for m in data["materials"]), 2))
    print()
    print(f"{s['bold']}Tool heads{s['reset']}")
    for head in data["heads"]:
        print(f"  {s['bold']}{head['type']:<10}{s['reset']} {head['summary'].split('. ')[0]}.")
    print()
    print(f"{s['bold']}Goals{s['reset']}")
    for goal in data["goals"]:
        print(f"  {s['bold']}{goal['type']:<10}{s['reset']} {goal['summary'].split('. ')[0].rstrip('.')}.")
    print()
    print(f"{s['bold']}Arms{s['reset']}     {', '.join(a['arm'] for a in data['arms'])}")
    print(f"{s['bold']}Gravity{s['reset']}  {', '.join(data['gravity'])}, a number (m/s2) or a vector")
    print()
    print(f"{s['dim']}`{command('catalog <name>')}` shows every setting of one of these. Fasteners and tools "
          f"come in real sizes: `{command('catalog sizes')}`, `{command('catalog M8')}`.{s['reset']}")
    return 0


def _print_groups(groups: Sequence[Dict[str, Any]], s: Dict[str, str]) -> None:
    for group in groups:
        print(f"{s['bold']}{group['title']}{s['reset']}")
        for t in group["types"]:
            first = t["summary"].split(". ")[0].rstrip(".")
            print(f"  {s['bold']}{t['type']:<14}{s['reset']} {first}.")
        print()


# ---------------------------------------------------------------- scenarios --
def _print_problems(report: Dict[str, Any], s: Dict[str, str], out=None) -> None:
    out = out or sys.stdout
    for level, color, rows in (("error", s["red"], report.get("errors", [])),
                               ("warning", s["yellow"], report.get("warnings", []))):
        for q in rows:
            where = f"{q['path']}: " if q.get("path") else ""
            print(f"{color}{level}{s['reset']}  {where}{q['message']}", file=out)
            if q.get("hint"):
                print(_wrap(q["hint"], 9), file=out)


def cmd_validate(args) -> int:
    from . import sdk
    report = sdk.validate(args.file)
    if args.json:
        _print_json(report)
        return 0 if report["ok"] else 1
    s = _style(sys.stdout)
    _print_problems(report, s)
    if report["ok"]:
        extra = f" ({len(report['warnings'])} warning{'s' if len(report['warnings']) != 1 else ''})" \
            if report["warnings"] else ""
        count = len(report["objects"])
        print(f"{s['green']}ok{s['reset']}  {report['name']}: {count} object{'' if count == 1 else 's'}{extra}")
        print(_wrap(report["task"], 4))
        return 0
    print(f"{len(report['errors'])} error{'s' if len(report['errors']) != 1 else ''}. "
          f"Nothing was loaded.")
    return 1


def _print_check(report: Dict[str, Any], s: Dict[str, str]) -> None:
    _print_problems(report, s)
    if "objects" not in report:
        print(f"{len(report['errors'])} error{'s' if len(report['errors']) != 1 else ''}. Nothing was loaded.")
        return
    robot = report["robot"]
    print(f"{s['bold']}{report['name']}{s['reset']}")
    print(_wrap(report["task"], 2))
    holds = ", ".join(f"{h['kg']:.2f} kg of {h['of']}" for h in robot.get("holds") or [])
    from .heads import HEAD_TYPES
    head = HEAD_TYPES[robot["head"]].title.lower() if robot["head"] in HEAD_TYPES else robot["head"]
    line = f"  Robot: {robot['arm']} with the {head}"
    if holds:
        line += f". The head holds up to {holds}"
    if robot.get("arm_kg") is not None:
        far = robot.get("arm_kg_least")
        line += f"{'; the' if holds else '. The'} arm's motors hold {robot['arm_kg']:.1f} kg at rest"
        if far is not None and far < robot["arm_kg"]:
            line += f" and {far:.1f} kg at full stretch"
    print(_wrap(line.strip() + ".", 2))
    print("  Objects after the world is let go:")
    for o in report["objects"]:
        note = o.get("problem") or o.get("moved") or ""
        if o.get("reach") is False:
            note = (note + ", " if note else "") + "out of reach"
        if o.get("arm"):
            note = (note + ", " if note else "") + o["arm"]
        color = s["red"] if o.get("problem") else (s["yellow"] if note else "")
        pos = ", ".join(f"{v:.3f}" for v in o["position"])
        print(f"    {o['name']:<16} {o['type']:<12} {o['mass']:>7.3f} kg  at ({pos})"
              + (f"  {color}{note}{s['reset']}" if note else ""))
    if report["goals"]:
        print("  Goals at the start:")
        for g in report["goals"]:
            mark = f"{s['green']}true {s['reset']}" if g["met"] else "not yet"
            print(f"    {mark}  {g['text']}  {s['dim']}({g['detail']}){s['reset']}")
    auto = report["autopilot"]
    print(_wrap("Autopilot: " + ("has a plan" if auto["available"] else f"no plan: {auto['reason']}."), 2))
    solved = report.get("solve")
    if solved is not None:
        if solved["success"]:
            print(f"  {s['green']}Solved{s['reset']} in {solved['time']} s of simulated time.")
        elif not auto["available"]:
            # The line above has said why; saying it twice helps nobody.
            print(f"  {s['red']}Not solved{s['reset']}: there was nothing for the autopilot to try.")
        else:
            print(f"  {s['red']}Not solved{s['reset']}: {solved.get('message', '')}")
            for g in solved.get("goals", []):
                if not g["met"]:
                    print(f"    still not true: {g['text']}  {s['dim']}({g['detail']}){s['reset']}")


def cmd_check(args) -> int:
    from . import sdk
    report = sdk.check(args.file, arm=args.arm, seed=args.seed, solve=args.solve or args.command == "solve")
    if args.json:
        _print_json(report)
    else:
        _print_check(report, _style(sys.stdout))
    if not report["ok"]:
        return 1
    if "solve" in report and not report["solve"]["success"]:
        return 1
    return 0


def cmd_render(args) -> int:
    from . import sdk
    from .spec import SpecError
    try:
        width, height = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        print("--size looks like 960x720", file=sys.stderr)
        return 2
    out = args.output or (os.path.splitext(os.path.basename(args.file))[0] + ".png")
    try:
        sdk.render(args.file, out, view=args.view, width=width, height=height, seed=args.seed, arm=args.arm,
                   when="end" if args.end else "start")
    except SpecError as exc:
        print(exc, file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(out)
    return 0


def cmd_scenarios(args) -> int:
    from . import sdk
    rows = sdk.scenarios()
    if args.json:
        _print_json(rows)
        return 0
    s = _style(sys.stdout)
    group = None
    for row in rows:
        if row.get("group") != group:
            group = row.get("group")
            print(f"{s['bold']}{group}{s['reset']}")
        name = row.get("display_name") or row["key"]
        flag = "" if row.get("ok", True) else f"  {s['red']}has errors: {command('validate ' + row['key'])}{s['reset']}"
        print(f"  {row['key']:<26} {name}{flag}")
    return 0


def cmd_example(args) -> int:
    from . import sdk
    text = sdk.to_json(sdk.example())
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(args.output)
    else:
        sys.stdout.write(text)
    return 0


def _title(name: str) -> str:
    """``my_cell`` as a name to show: "My cell"."""
    words = str(name).strip()
    if words.endswith(".json"):
        words = words[:-5]
    words = " ".join(words.replace("_", " ").replace("-", " ").split())
    return words[:1].upper() + words[1:]


def cmd_new(args) -> int:
    from . import sdk
    scenario = sdk.example()
    # Its own name, so that it is not listed as a second "Bolts into the bin".
    scenario["name"] = _title(args.name) or scenario["name"]
    try:
        saved = sdk.save(scenario, args.name, overwrite=False)
    except (ValueError, FileExistsError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(saved["file"])
    print(f"Edit it, then: {command('check ' + saved['key'] + ' --solve')}")
    print("Studio lists it under \"Your scenarios\"; Reset reads the file again.")
    return 0


def cmd_schema(args) -> int:
    from . import sdk
    _print_json(sdk.schema())
    return 0


def cmd_guide(args) -> int:
    from .guide import GUIDE
    if args.json:
        _print_json({"guide": GUIDE})
    else:
        print(GUIDE.strip())
    return 0


def cmd_mcp(args) -> int:
    from . import mcp
    return mcp.main()


def build_parser() -> argparse.ArgumentParser:
    prog = command()
    ap = argparse.ArgumentParser(prog=prog, description=(__doc__ or "").replace("    robotsim ", f"    {prog} "),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", metavar="command")

    def add(name: str, func, help: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help)
        sp.set_defaults(func=func)
        sp.add_argument("--json", action="store_true", help="machine-readable output")
        return sp

    sp = add("catalog", cmd_catalog, "what scenarios can be made of")
    sp.add_argument("name", nargs="?", help="an object type, head, goal, material or group")

    sp = add("example", cmd_example, "a small scenario to start from")
    sp.add_argument("-o", "--output", help="write it to this file")

    sp = add("new", cmd_new, "start a scenario of your own from the example")
    sp.add_argument("name", help="its name, such as sort_bolts")

    sp = add("validate", cmd_validate, "check a scenario without running it")
    sp.add_argument("file")

    for name, help in (("check", "build a scenario in the simulator and report what happens"),
                       ("solve", "let the autopilot attempt a scenario")):
        sp = add(name, cmd_check, help)
        sp.add_argument("file")
        sp.add_argument("--arm", help="six_axis_arm or ur5_like (default: the scenario's, else six_axis_arm)")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--solve", action="store_true", help="also let the autopilot attempt it")

    sp = add("render", cmd_render, "a picture of a scenario")
    sp.add_argument("file")
    sp.add_argument("-o", "--output", help="PNG file to write (default: <name>.png)")
    sp.add_argument("--view", default="overview", choices=("overview", "plan", "top", "side", "wrist"))
    sp.add_argument("--size", default="960x720")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--arm")
    sp.add_argument("--end", action="store_true", help="show the scene after the autopilot has run")

    add("scenarios", cmd_scenarios, "every scenario there is")
    add("schema", cmd_schema, "JSON Schema of the scenario file format")
    add("guide", cmd_guide, "how to write a scenario, start to finish")
    add("mcp", cmd_mcp, "serve the SDK to an AI agent over stdio (Model Context Protocol)")
    return ap


def _load_pybullet_quietly() -> None:
    """PyBullet prints a build banner when it loads (to stdout or stderr, depending on the build).

    Keep it out of what a command prints, so that ``--json`` output is only JSON.
    """
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        saved = [(fd, os.dup(fd)) for fd in (1, 2)]
    except (OSError, ValueError, AttributeError):
        return                                        # no real streams to protect (a test harness)
    sink = os.open(os.devnull, os.O_WRONLY)
    try:
        for fd, _copy in saved:
            os.dup2(sink, fd)
        import pybullet  # noqa: F401
        try:                                          # the banner sits in C's own buffer until it is flushed
            import ctypes
            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass
    except ImportError:
        pass
    finally:
        for fd, copy in saved:
            os.dup2(copy, fd)
            os.close(copy)
        os.close(sink)


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return 0
    if args.command != "mcp":
        _load_pybullet_quietly()
    try:
        return int(args.func(args) or 0)
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
