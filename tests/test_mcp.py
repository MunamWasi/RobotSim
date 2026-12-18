"""The MCP server: how an AI agent reaches the SDK.

It answers the stateless protocol (2026-07-28), where every request carries
its version, and the earlier ones that open with ``initialize``. Tool failures
go back to the agent as text it can act on; only a broken request is a
protocol error.
"""
import base64
import io
import json
import os
import struct
import subprocess
import sys

import pytest

from robotsim import mcp, sdk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = ["guide", "catalog", "example", "validate", "check", "render", "save", "scenarios", "read"]
MODERN = {"_meta": {mcp.VERSION_KEY: "2026-07-28"}}


def ask(method, params=None, msg_id=1):
    message = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        message["params"] = params
    return mcp.handle(message)


def call(tool, **arguments):
    """The content blocks of a tool call, and whether it was an error."""
    reply = ask("tools/call", {"name": tool, "arguments": arguments})
    assert "error" not in reply, reply
    return reply["result"]["content"], reply["result"]["isError"]


def told(tool, **arguments):
    """The JSON a tool answered with."""
    content, is_error = call(tool, **arguments)
    assert not is_error, content[0]["text"]
    return json.loads(content[0]["text"])


@pytest.fixture
def own(tmp_path, monkeypatch):
    folder = tmp_path / "scenarios"
    monkeypatch.setenv("ROBOTSIM_SCENARIOS", str(folder))
    return folder


# ----------------------------------------------------------------- protocol --
def test_a_client_that_opens_with_initialize_is_answered_in_its_own_version():
    reply = ask("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                               "clientInfo": {"name": "test", "version": "1"}})
    result = reply["result"]
    assert reply["id"] == 1 and result["protocolVersion"] == "2025-06-18"
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"]["name"] == "robotsim" and "guide" in result["instructions"]
    assert "resultType" not in result
    newest = ask("initialize", {"protocolVersion": "2031-01-01"})["result"]["protocolVersion"]
    assert newest == "2025-11-25", "an unknown version is answered with the newest one that begins this way"
    assert ask("ping")["result"] == {}
    assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_the_tools_are_listed_with_what_they_take():
    tools = ask("tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == TOOLS
    for tool in tools:
        assert tool["description"] and tool["inputSchema"]["type"] == "object"
        assert tool["annotations"]["readOnlyHint"] is (tool["name"] != "save")
    check = next(t for t in tools if t["name"] == "check")["inputSchema"]["properties"]
    assert set(check) == {"scenario", "name", "solve", "arm", "seed"}


def test_the_stateless_protocol_needs_no_handshake():
    found = ask("server/discover")["result"]
    assert found["resultType"] == "complete" and "2026-07-28" in found["supportedVersions"]
    assert found["ttlMs"] > 0 and found["cacheScope"] == "public"
    listed = ask("tools/list", dict(MODERN))["result"]
    assert listed["resultType"] == "complete" and len(listed["tools"]) == 9 and listed["ttlMs"] > 0
    called = ask("tools/call", {"name": "example", "arguments": {}, **MODERN})["result"]
    assert called["resultType"] == "complete" and called["isError"] is False
    assert called["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "robotsim"
    assert "ttlMs" not in called
    assert ask("ping", dict(MODERN))["error"]["code"] == -32601, "the stateless protocol has no ping"


def test_requests_the_server_cannot_serve_are_protocol_errors():
    unsupported = ask("tools/list", {"_meta": {mcp.VERSION_KEY: "2040-01-01"}})["error"]
    assert unsupported["code"] == -32022 and unsupported["message"] == "Unsupported protocol version"
    assert unsupported["data"]["requested"] == "2040-01-01" and "2026-07-28" in unsupported["data"]["supported"]
    assert ask("tools/call", {"name": "teleport", "arguments": {}})["error"]["code"] == -32602
    assert ask("tools/call", {"name": "check", "arguments": [1]})["error"]["code"] == -32602
    assert ask("resources/list")["error"]["code"] == -32601
    assert mcp.handle({"id": 4, "method": "tools/list"})["error"]["code"] == -32600
    assert mcp.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": [1]})["error"]["code"] == -32602
    assert mcp.handle({"jsonrpc": "2.0", "id": 6, "result": {}}) is None, "an answer to nothing we asked"


def test_the_stream_takes_one_message_a_line_and_survives_a_bad_one():
    lines = [
        "",
        "{not json",
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps([{"jsonrpc": "2.0", "id": 2, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/x"},
                    {"jsonrpc": "2.0", "id": 3, "method": "nope"}]),
        json.dumps([{"jsonrpc": "2.0", "method": "notifications/x"}]),
    ]
    out = io.StringIO()
    mcp.serve(io.StringIO("\n".join(lines) + "\n"), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert len(replies) == 3
    assert replies[0]["error"]["code"] == -32700 and replies[0]["id"] is None
    assert replies[1] == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert [r["id"] for r in replies[2]] == [2, 3] and replies[2][1]["error"]["code"] == -32601


# -------------------------------------------------------------------- tools --
def test_guide_catalog_and_example():
    guide, is_error = call("guide")
    assert not is_error and guide[0]["text"].lstrip().startswith("# ")
    overview = told("catalog")
    assert "box" in overview["objects"][0]["types"] and set(overview["heads"]) >= {"gripper", "welder"}
    assert overview["materials"]["steel"]["magnetic"] is True and "next" in overview
    drawer = told("catalog", name="drawer")
    assert drawer["type"] == "drawer" and any(s["name"] == "travel" for s in drawer["params"])
    assert [g["group"] for g in told("catalog", name="tool")["objects"]] == ["tool"]
    assert told("example") == sdk.example()
    wrong, is_error = call("catalog", name="hamer")
    assert is_error and "Did you mean hammer" in wrong[0]["text"]


def test_validate_takes_the_scenario_itself_or_a_name():
    assert told("validate", scenario=sdk.example())["ok"]
    assert told("validate", scenario=json.dumps(sdk.example()))["ok"], "JSON as text is taken too"
    assert told("validate", name="cube_to_platform")["ok"]
    report = told("validate", scenario={"robotsim": "0.4", "name": "x", "objects": [{"type": "boxx"}], "goals": []})
    assert not report["ok"] and report["errors"][0]["path"] == "objects[0].type" and report["errors"][0]["hint"]
    nothing, is_error = call("validate")
    assert is_error and "Pass `scenario`" in nothing[0]["text"]
    not_one, is_error = call("validate", scenario=[1, 2])
    assert is_error and "JSON object" in not_one[0]["text"]


def test_check_builds_it_and_can_let_the_autopilot_try():
    report = told("check", name="cube_to_platform", solve=True, arm="ur5_like", seed=1)
    assert report["ok"] and report["robot"]["arm"] == "ur5_like" and report["solve"]["success"]
    assert "solve" not in told("check", scenario=sdk.example())
    missing = told("check", name="no_such_scenario")
    assert not missing["ok"] and "There is no scenario called" in missing["errors"][0]["message"]


def test_render_answers_with_a_picture_and_what_it_shows():
    content, is_error = call("render", name="cube_to_platform", view="plan", when="end")
    assert not is_error and [block["type"] for block in content] == ["image", "text"]
    data = base64.b64decode(content[0]["data"])
    assert content[0]["mimeType"] == "image/png" and data[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", data[16:24]) == (800, 600)
    assert "after the autopilot ran" in content[1]["text"] and "+x points up the picture" in content[1]["text"]
    wrong, is_error = call("render", scenario={"robotsim": "0.4", "name": "x", "objects": [{"type": "boxx"}], "goals": []})
    assert is_error and "boxx" in wrong[0]["text"]
    missing, is_error = call("render", name="no_such_scenario")
    assert is_error and "There is no scenario called" in missing[0]["text"]


def test_save_list_and_read_back(own):
    saved = told("save", scenario=sdk.example(), save_as="sort_bolts")
    assert saved["key"] == "my/sort_bolts" and os.path.samefile(saved["file"], own / "sort_bolts.json")
    assert "Your scenarios" in saved["next"]
    rows = told("scenarios")
    mine = next(r for r in rows if r["name"] == "my/sort_bolts")
    assert mine["title"] == sdk.example()["name"] and "has_errors" not in mine
    assert "cube_to_platform" in [r["name"] for r in rows]
    assert told("read", name="my/sort_bolts") == sdk.example()
    assert told("check", name="my/sort_bolts")["ok"]

    refused, is_error = call("save", scenario={"robotsim": "0.4", "name": "x", "objects": [{"type": "boxx"}],
                                               "goals": []}, save_as="broken")
    assert is_error and refused[0]["text"].startswith("Not saved:") and not (own / "broken.json").exists()
    bad_name, is_error = call("save", scenario=sdk.example(), save_as="Sort Bolts!")
    assert is_error and "cannot be a scenario name" in bad_name[0]["text"]
    no_scenario, is_error = call("save", save_as="x")
    assert is_error and "JSON object" in no_scenario[0]["text"]


def test_a_slip_in_an_argument_is_answered_and_never_passed_over(own):
    example = sdk.example()
    # A misspelt argument that was ignored would leave the agent believing its scenario had been solved.
    content, is_error = call("check", scenario=example, sovle=True)
    assert is_error and "no argument called `sovle`" in content[0]["text"]
    assert "Did you mean `solve`?" in content[0]["text"] and "`seed`" in content[0]["text"]
    content, is_error = call("guide", topic="goals")
    assert is_error and "takes no arguments" in content[0]["text"]
    # What a tool needs is asked for by name, with what it looks like.
    content, is_error = call("save", scenario=example, name="sort_bolts")
    assert is_error and "no argument called `name`" in content[0]["text"] and "`save_as`" in content[0]["text"]
    content, is_error = call("save", scenario=example)
    assert is_error and "`save` needs `save_as`: lower-case letters" in content[0]["text"]
    assert not own.exists(), "nothing is written by a call that was turned down"
    content, is_error = call("read")
    assert is_error and "`read` needs `name`: a saved scenario" in content[0]["text"]
    # A value of the wrong kind is not guessed at: "false" in quotes is not false.
    content, is_error = call("check", scenario=example, solve="false")
    assert is_error and "`solve` is true or false" in content[0]["text"] and '"false"' in content[0]["text"]
    content, is_error = call("check", scenario=example, seed="three")
    assert is_error and "`seed` is a whole number" in content[0]["text"]
    content, is_error = call("render", scenario=example, view="isometric")
    assert is_error and "`view` is one of: overview, plan, top, side, wrist." in content[0]["text"]
    content, is_error = call("check", scenario=example, arm="ur5")
    assert is_error and "`arm` is one of: six_axis_arm, ur5_like." in content[0]["text"]
    content, is_error = call("render", scenario=example, view="overveiw")
    assert is_error and "Did you mean overview?" in content[0]["text"]
    content, is_error = call("validate", scenario=7)
    assert is_error and "`scenario` is a JSON object" in content[0]["text"]
    # What is right still goes through: a whole number written 3.0, and the scenario as JSON text.
    assert told("check", scenario=sdk.to_json(example), seed=3.0)["ok"] is True


def test_read_says_why_it_cannot():
    missing, is_error = call("read", name="no_such_scenario")
    assert is_error and "There is no scenario called" in missing[0]["text"]
    code, is_error = call("read", name="reach_cube_v0")
    assert is_error and "written as code" in code[0]["text"]


# ------------------------------------------------------ as a real process --
def test_the_registration_for_claude_code_starts_this_server():
    # docs/mcp.json is what .mcp.json is copied from where a folder has none; the two must not drift apart.
    with open(os.path.join(ROOT, "docs", "mcp.json"), encoding="utf-8") as fh:
        kept = json.load(fh)
    server = kept["mcpServers"]["robotsim"]
    assert server["command"].endswith("/run") and server["args"] == ["mcp"]
    live = os.path.join(ROOT, ".mcp.json")
    if os.path.exists(live):
        with open(live, encoding="utf-8") as fh:
            assert json.load(fh) == kept, "docs/mcp.json and .mcp.json differ"


def test_the_server_as_a_process_speaks_only_protocol_on_stdout():
    """PyBullet prints a banner when it loads, on the first call that needs the simulator."""
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "check", "arguments": {"name": "cube_to_platform"}}},
    ]
    done = subprocess.run([sys.executable, "-m", "robotsim", "mcp"], cwd=ROOT, capture_output=True, text=True,
                          input="".join(json.dumps(r) + "\n" for r in requests), timeout=120)
    assert done.returncode == 0, done.stderr
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3]
    report = json.loads(replies[2]["result"]["content"][0]["text"])
    assert report["ok"] and report["objects"]
    assert "MCP server ready" in done.stderr
