"""RobotSim for AI agents: a Model Context Protocol server over stdio.

An agent that connects (Claude Code, Claude Desktop, Cursor and others) can
look up what scenarios are made of, write one, have it checked and simulated,
look at a picture of it and save it for Studio, all while talking to a person
about what they want built.

    robotsim mcp            (or: ./run mcp, or: python -m robotsim.mcp)

It needs nothing beyond the standard library and RobotSim itself, and speaks
both the stateless protocol (2026-07-28) and the earlier ones that begin
with ``initialize``.
"""
from __future__ import annotations

import base64
import difflib
import json
import os
import sys
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

SERVER = {"name": "robotsim", "title": "RobotSim", "version": "0.6.0"}
MODERN = "2026-07-28"                                    # no handshake: every request carries its version
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SUPPORTED = (MODERN,) + LEGACY
VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
UNSUPPORTED_PROTOCOL_VERSION = -32022

INSTRUCTIONS = (
    "RobotSim is a robot arm simulator. Use these tools to build scenarios for it: which robot and tool head, "
    "what is on the table (objects with materials and physics) and what has to be true at the end. "
    "Work in this order: `guide` once to learn the file format; `catalog` to see what exists and "
    "`catalog` with a name for the settings of one thing; write the scenario as JSON; `validate` it and fix "
    "every error; `check` it with solve=true to build it in the simulator and learn what moved, what is out of "
    "reach and whether the autopilot completes it; `render` it and look at the picture; then `save` it. "
    "Saved scenarios appear in Studio under \"Your scenarios\". Units are metres, kilograms and degrees."
)

_SCENARIO = {
    "scenario": {"type": "object", "description": "The scenario itself, as a JSON object."},
    "name": {"type": "string", "description": "Instead of `scenario`: a saved scenario (my/<name>), a bundled "
                                              "one (see `scenarios`), or the path of a scenario file."},
}


def _tool(name: str, title: str, description: str, properties: Dict[str, Any], required: Tuple[str, ...] = (),
          read_only: bool = True) -> Dict[str, Any]:
    return {
        "name": name, "title": title, "description": description,
        "inputSchema": {"type": "object", "properties": properties, "required": list(required),
                        "additionalProperties": False},
        "annotations": {"title": title, "readOnlyHint": read_only, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False},
    }


TOOLS: List[Dict[str, Any]] = [
    _tool("guide", "Scenario guide",
          "How to write a RobotSim scenario: the file format, placement, goals, rules, what each tool head can do "
          "and common mistakes. Read it once before writing your first scenario.", {}),
    _tool("catalog", "Catalog",
          "What scenarios can be made of. Without `name`: every object type by group, the materials, tool heads, "
          "goal types and arms. With `name`: every setting of one object type (drawer), tool head (magnet), goal "
          "type (inside) or material (steel), with its ranges, defaults and an example.",
          {"name": {"type": "string", "description": "An object type, tool head, goal type, material or group."}}),
    _tool("example", "Example scenario", "A small complete scenario to start from.", {}),
    _tool("validate", "Validate a scenario",
          "Check a scenario without running it. Returns errors (it will not load) and warnings (it loads but "
          "probably will not work), each with the place in the file, what is wrong and what to write instead.",
          dict(_SCENARIO)),
    _tool("check", "Check a scenario in the simulator",
          "Build a scenario in the physics simulator and report what happens: where every object ends up once the "
          "world is let go, what slid, fell or tipped over, what the arm cannot reach, which goals are already "
          "true, what the robot can carry, and whether the built-in autopilot has a plan. With solve=true the "
          "autopilot also attempts the task and the result says whether every goal was met, in how many "
          "simulated seconds, and what it did.",
          {**_SCENARIO,
           "solve": {"type": "boolean", "description": "Also let the autopilot attempt the task."},
           "arm": {"type": "string", "enum": ["six_axis_arm", "ur5_like"],
                   "description": "Which arm to try it with, if the scenario does not name one."},
           "seed": {"type": "integer", "description": "Random placements differ by seed. Default 0."}}),
    _tool("render", "Picture of a scenario",
          "Render a scenario as an image so you can see what you built. `when` is \"start\" (default) or \"end\" "
          "(after the autopilot has attempted the task).",
          {**_SCENARIO,
           "view": {"type": "string", "enum": ["overview", "plan", "top", "side", "wrist"],
                    "description": "overview (default) shows the robot and the table. plan looks straight down "
                                   "on the work area with the robot left out: the base is at the bottom "
                                   "edge, +x points up the picture and +y to the left."},
           "when": {"type": "string", "enum": ["start", "end"],
                    "description": "start (default): before anything has moved. end: after the autopilot's attempt."},
           "arm": {"type": "string", "enum": ["six_axis_arm", "ur5_like"],
                   "description": "Which arm to show, if the scenario does not name one."},
           "seed": {"type": "integer", "description": "Random placements differ by seed. Default 0."}}),
    _tool("save", "Save a scenario",
          "Save a scenario to the project's scenarios folder as <save_as>.json. It is validated first and not "
          "written if it has errors. Studio then lists it under \"Your scenarios\" as my/<save_as>, and every "
          "other tool accepts that name.",
          {"scenario": _SCENARIO["scenario"],
           "save_as": {"type": "string", "description": "Lower-case letters, digits, _ and -, such as sort_bolts."}},
          required=("scenario", "save_as"), read_only=False),
    _tool("scenarios", "List scenarios", "Every scenario there is: the bundled library and the saved ones.", {}),
    _tool("read", "Read a scenario", "The JSON of a bundled or saved scenario, to learn from or to change.",
          {"name": {"type": "string", "description": "A saved scenario (my/<name>), a bundled one (see "
                                                     "`scenarios`), or the path of a scenario file."}},
          required=("name",)),
]


class ToolError(Exception):
    """The call could not be carried out; the text goes back to the agent."""


_KINDS = {"string": "text in quotes", "boolean": "true or false", "integer": "a whole number",
          "object": "a JSON object"}


def _check_arguments(tool: Dict[str, Any], args: Dict[str, Any]) -> None:
    """What an agent sent against what the tool takes.

    A slip in a name or in a value is answered with how to put it right and
    is never passed over: an agent that wrote ``sovle`` for ``solve`` would
    otherwise believe the autopilot had tried its scenario.
    """
    name = tool["name"]
    takes: Dict[str, Any] = tool["inputSchema"]["properties"]
    listed = ", ".join(f"`{key}`" for key in takes)
    for key in args:
        if key in takes:
            continue
        if not takes:
            raise ToolError(f"`{name}` takes no arguments, and was given `{key}`.")
        near = difflib.get_close_matches(str(key), list(takes), n=1, cutoff=0.6)
        raise ToolError(f"`{name}` has no argument called `{key}`." + (f" Did you mean `{near[0]}`?" if near else "")
                        + f" It takes: {listed}.")
    for key in tool["inputSchema"]["required"]:
        if args.get(key) in (None, ""):
            about = takes[key].get("description", "")
            raise ToolError(f"`{name}` needs `{key}`" + (f": {about[0].lower()}{about[1:]}" if about else "."))
    for key, value in args.items():
        if value is None:
            continue
        kind = takes[key].get("type")
        if key == "scenario":
            good = isinstance(value, (dict, str))        # the scenario as JSON text is accepted too
        elif kind == "boolean":
            good = isinstance(value, bool)
        elif kind == "integer":
            good = not isinstance(value, bool) and (isinstance(value, int)
                                                    or (isinstance(value, float) and value.is_integer()))
        elif kind == "string":
            good = isinstance(value, str)
        else:
            good = True
        if not good:
            given = json.dumps(value, ensure_ascii=False)
            raise ToolError(f"`{key}` is {_KINDS.get(kind, kind)}, and was given "
                            f"{given if len(given) <= 60 else given[:57] + '...'}.")
        choices = takes[key].get("enum")
        if choices and value not in choices:
            near = difflib.get_close_matches(str(value), choices, n=1, cutoff=0.6)
            raise ToolError(f"`{key}` is one of: {', '.join(choices)}." + (f" Did you mean {near[0]}?" if near else ""))


def _scenario_arg(args: Dict[str, Any]) -> Any:
    scenario = args.get("scenario")
    name = args.get("name")
    if scenario is not None:
        if isinstance(scenario, str):
            return scenario                          # JSON text is accepted too
        if not isinstance(scenario, dict):
            raise ToolError("`scenario` is a JSON object.")
        return scenario
    if isinstance(name, str) and name.strip():
        return name.strip()
    raise ToolError("Pass `scenario` (the scenario as a JSON object) or `name` (a saved or bundled scenario).")


def _text(data: Any) -> List[Dict[str, Any]]:
    body = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=1)
    return [{"type": "text", "text": body}]


def _catalog_overview() -> Dict[str, Any]:
    from . import sdk
    data = sdk.catalog()
    return {
        "units": data["units"], "table": data["table"], "reach": data["reach"],
        "objects": [{"group": g["title"],
                     "types": {t["type"]: t["summary"].split(". ")[0].rstrip(".") + "." for t in g["types"]}}
                    for g in data["objects"]],
        "materials": {m["key"]: {"density": m["density"], "friction": m["friction"],
                                 "magnetic": m["magnetic"], "weldable": m["weldable"], "seal": m["seal"]}
                      for m in data["materials"]},
        "heads": {h["type"]: h["summary"] for h in data["heads"]},
        "goals": {g["type"]: g["summary"] for g in data["goals"]},
        "arms": [a["arm"] for a in data["arms"]],
        "gravity": data["gravity"],
        "next": "Call catalog with a name for every setting of one of these.",
    }


def call_tool(name: str, args: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Run one tool and return its content blocks. Raises :class:`ToolError` with a message for the agent."""
    from . import sdk
    from .spec import SpecError

    if name == "guide":
        from .guide import GUIDE
        return _text(GUIDE)
    if name == "catalog":
        key = args.get("name")
        if not key:
            return _text(_catalog_overview())
        groups = [g["group"] for g in sdk.catalog()["objects"]]
        try:
            return _text(sdk.catalog(group=key) if key in groups else sdk.describe(str(key)))
        except KeyError as exc:
            raise ToolError(str(exc.args[0] if exc.args else exc))
    if name == "example":
        return _text(sdk.to_json(sdk.example()))
    if name == "validate":
        return _text(sdk.validate(_scenario_arg(args)))
    if name == "check":
        return _text(sdk.check(_scenario_arg(args), arm=args.get("arm"), seed=int(args.get("seed") or 0),
                               solve=bool(args.get("solve"))))
    if name == "render":
        view = args.get("view") or "overview"
        when = args.get("when") or "start"
        try:
            png = sdk.render(_scenario_arg(args), view=view, when=when, arm=args.get("arm"),
                             seed=int(args.get("seed") or 0), width=800, height=600)
        except SpecError as exc:
            raise ToolError(str(exc))
        except FileNotFoundError as exc:
            raise ToolError(str(exc))
        note = f"The scene from the {view} camera" + (", after the autopilot ran." if when == "end" else
                                                      ", before anything has moved.")
        if view == "plan":
            note += (" The robot is left out. Its base is at the bottom edge; +x points up the picture and +y "
                     "to the left. The picture is about 1.04 m tall and 1.39 m wide, centred on x = 0.5, y = 0.")
        return [{"type": "image", "data": base64.b64encode(png).decode("ascii"), "mimeType": "image/png"},
                {"type": "text", "text": note}]
    if name == "save":
        scenario = args.get("scenario")
        if not isinstance(scenario, (dict, str)):
            raise ToolError("`scenario` is the scenario as a JSON object.")
        try:
            saved = sdk.save(scenario, str(args.get("save_as") or ""))
        except SpecError as exc:
            raise ToolError(f"Not saved: {exc}")
        except ValueError as exc:
            raise ToolError(str(exc))
        saved["next"] = (f"Saved. In Studio it is under \"Your scenarios\"; pressing Reset there reads the file "
                         f"again. Use the name {saved['key']} with check, render and read.")
        return _text(saved)
    if name == "scenarios":
        rows = [{"name": r["key"], "title": r.get("display_name"), "group": r.get("group"),
                 "description": r.get("description") or "", **({"has_errors": True} if not r.get("ok", True) else {})}
                for r in sdk.scenarios()]
        return _text(rows)
    if name == "read":
        try:
            return _text(sdk.to_json(sdk.load(str(args.get("name") or ""))))
        except FileNotFoundError as exc:
            raise ToolError(str(exc))
        except ValueError as exc:
            raise ToolError(f"That file is not valid JSON: {exc}")
    raise KeyError(name)


# ----------------------------------------------------------------- protocol --
def _error(msg_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": error}


def handle(message: Any) -> Optional[Dict[str, Any]]:
    """Answer one JSON-RPC message. None for a notification."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return _error(message.get("id") if isinstance(message, dict) else None, -32600, "Not a JSON-RPC 2.0 message.")
    method = message.get("method")
    msg_id = message.get("id")
    if not isinstance(method, str):
        return None                                   # a response to something we never asked: ignore
    if "id" not in message:
        return None                                   # notifications (initialized, cancelled) need no answer
    params = message.get("params") or {}
    if not isinstance(params, dict):
        return _error(msg_id, -32602, "`params` must be an object.")

    # A request that carries its protocol version is served statelessly (2026-07-28). One that
    # does not belongs to a client that opened with `initialize`.
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    asked = meta.get(VERSION_KEY)
    modern = asked is not None or method == "server/discover"
    if asked is not None and asked not in SUPPORTED:
        return _error(msg_id, UNSUPPORTED_PROTOCOL_VERSION, "Unsupported protocol version",
                      {"supported": list(SUPPORTED), "requested": asked})

    def result(body: Dict[str, Any], cacheable: bool = False) -> Dict[str, Any]:
        if modern:
            body = {"resultType": "complete", **body,
                    "_meta": {"io.modelcontextprotocol/serverInfo": SERVER}}
            if cacheable:
                body.update(ttlMs=3600000, cacheScope="public")
        return {"jsonrpc": "2.0", "id": msg_id, "result": body}

    if method == "initialize":
        wanted = params.get("protocolVersion")
        version = wanted if wanted in LEGACY else LEGACY[0]
        return result({"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                       "serverInfo": SERVER, "instructions": INSTRUCTIONS})
    if method == "server/discover":
        return result({"supportedVersions": list(SUPPORTED), "capabilities": {"tools": {"listChanged": False}},
                       "instructions": INSTRUCTIONS}, cacheable=True)
    if method == "ping" and not modern:               # the stateless protocol has no ping
        return result({})
    if method == "tools/list":
        return result({"tools": TOOLS}, cacheable=True)
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        tool = next((t for t in TOOLS if t["name"] == name), None) if isinstance(name, str) else None
        if tool is None:
            return _error(msg_id, -32602, f"Unknown tool: {name}")
        if not isinstance(args, dict):
            return _error(msg_id, -32602, "`arguments` must be an object.")
        try:
            _check_arguments(tool, args)
            return result({"content": call_tool(name, args), "isError": False})
        except ToolError as exc:
            return result({"content": _text(str(exc)), "isError": True})
        except Exception as exc:                      # a bug here must not take the server down
            traceback.print_exc(file=sys.stderr)
            return result({"content": _text(f"RobotSim failed on this call: {type(exc).__name__}: {exc}"),
                           "isError": True})
    return _error(msg_id, -32601, f"Method not found: {method}")


def _claim_stdout():
    """Keep the protocol stream clean.

    Only protocol messages may go to stdout, and PyBullet prints a banner
    there when it loads. So the real stdout is kept for the protocol and
    everything else that writes to "stdout" from now on lands on stderr.
    """
    sys.stdout.flush()
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return channel


def serve(reader, writer) -> None:
    for line in reader:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            reply: Any = _error(None, -32700, f"Parse error: {exc.msg}")
        else:
            if isinstance(message, list):             # a batch (protocol 2025-03-26)
                replies = [r for r in (handle(m) for m in message) if r is not None]
                reply = replies or None
            else:
                reply = handle(message)
        if reply is not None:
            writer.write(json.dumps(reply, ensure_ascii=False, separators=(",", ":")) + "\n")
            writer.flush()


def main() -> int:
    writer = _claim_stdout()
    reader = open(0, "r", encoding="utf-8", newline="\n", closefd=False)
    print("[robotsim] MCP server ready on stdio", file=sys.stderr)
    try:
        serve(reader, writer)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
