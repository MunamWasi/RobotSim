"""An LLM planner that drives the arm through motion primitives.

The model never emits joint angles. It sees a compact world state and calls a
small set of tools (`pick`, `place_on`, `place_at`, `reach`, `move_to`, `open_gripper`),
each of which is executed by ``robotsim.primitives`` over many sim steps. The
tool result (what happened + the new state) goes back to the model, which then
decides the next step or stops.

Requires the Anthropic SDK (``pip install anthropic``, Python 3.10+) and
credentials: run ``ant auth login`` or set ``ANTHROPIC_API_KEY``.

Environment overrides:
    ROBOTSIM_LLM_MODEL   model id (default: claude-opus-5-5)
    ROBOTSIM_LLM_EFFORT  low | medium | high (default: low; the tasks are short)
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from .primitives import CUBE_SIZE, WORKSPACE, SkillExecutor, describe_state

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"

SYSTEM_PROMPT = f"""You control a 6-axis robot arm in a physics simulator by calling tools.

World: coordinates are meters, z is up. A table top is at z = 0.42. Objects are \
cubes {CUBE_SIZE:.2f} m on a side, so a cube resting on the table has its center at \
z = 0.46 and a cube stacked on another has its center {CUBE_SIZE:.2f} m above the lower \
one. The arm can reach roughly x {WORKSPACE['x'][0]}..{WORKSPACE['x'][1]}, \
y {WORKSPACE['y'][0]}..{WORKSPACE['y'][1]}.

The arm ends in a two-finger gripper that works pointing straight down. Positions \
you give are for the tool centre point, the middle of the grasp between the finger \
pads; it cannot go below z = {WORKSPACE['z'][0]}. The gripper holds one object at a \
time and only by squeezing it: nothing sticks to it, so the state's "holding" field \
is the ground truth about what is in the hand.

Each tool runs to completion in the simulator and returns whether it worked plus \
the new world state, so plan from the state you are given rather than from what you \
expected to happen. If a tool fails, read the message and try a different approach; \
do not repeat an identical failing call more than once.

Complete the task with as few tool calls as you can. When the task is done, or you \
are sure it cannot be done, reply with one short sentence and no tool call."""


def _xyz_schema(description: str) -> Dict[str, Any]:
    return {
        "type": "object",
        "description": description,
        "properties": {
            "x": {"type": "number", "description": "meters"},
            "y": {"type": "number", "description": "meters"},
            "z": {"type": "number", "description": "meters, up"},
        },
        "required": ["x", "y", "z"],
        "additionalProperties": False,
    }


def _object_schema(description: str) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {"object": {"type": "string", "description": description}},
        "required": ["object"],
        "additionalProperties": False,
    }


TOOLS: List[Dict[str, Any]] = [
    {
        "name": "pick",
        "description": "Line the fingers up with the named object, close them on it and lift it "
                       "clear. Fails if the gripper is already holding something, the object is out "
                       "of reach, or the fingers do not get hold of it.",
        "strict": True,
        "input_schema": _object_schema("Name of the object to grasp, as listed in the state."),
    },
    {
        "name": "place_on",
        "description": "Set the held object down centered on top of another named object, then "
                       "release it. Use this for stacking.",
        "strict": True,
        "input_schema": _object_schema("Name of the object to stack onto."),
    },
    {
        "name": "place_at",
        "description": "Set the held object down so its center ends at the given position, then "
                       "release it. For a spot on the table use z = 0.46.",
        "strict": True,
        "input_schema": _xyz_schema("Where the held object's center should end up."),
    },
    {
        "name": "reach",
        "description": "Lower the open gripper around the named object, lined up with its sides, "
                       "without closing it. The tool centre point ends at the object's center.",
        "strict": True,
        "input_schema": _object_schema("Name of the object to reach, as listed in the state."),
    },
    {
        "name": "move_to",
        "description": "Move the tool centre point, gripper pointing straight down, in a straight "
                       "line to a position. Keeps hold of any grasped object. It does not line the "
                       "fingers up with anything; to hover over an object, move to 0.12 m above "
                       "its center.",
        "strict": True,
        "input_schema": _xyz_schema("Target position for the tool centre point."),
    },
    {
        "name": "open_gripper",
        "description": "Open the gripper in place, dropping anything it holds.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {}, "required": [],
                         "additionalProperties": False},
    },
]


def make_client():
    """Create an Anthropic client, with a readable error if the SDK is missing."""
    try:
        import anthropic
    except ImportError as e:  # pragma: no cover - depends on the user's install
        raise RuntimeError(
            "The LLM agent needs the Anthropic SDK: pip install anthropic (Python 3.10+)."
        ) from e
    return anthropic.Anthropic()


class LLMPlanner:
    """Bridges a tool-calling model and the per-tick agent interface.

    Call ``act(obs)`` every control tick. While a primitive is running it just
    advances that primitive; when the queue is empty it sends the results back
    to the model and asks for the next tool calls. That request blocks, so the
    sim simply waits while the model is thinking.
    """

    def __init__(self, ik, task: str, client=None, model: Optional[str] = None,
                 effort: Optional[str] = None, max_turns: int = 12, verbose: bool = True) -> None:
        self.executor = SkillExecutor(ik)
        self.task = task
        self.client = client if client is not None else make_client()
        self.model = model or os.environ.get("ROBOTSIM_LLM_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.environ.get("ROBOTSIM_LLM_EFFORT", DEFAULT_EFFORT)
        self.max_turns = int(max_turns)
        self.verbose = verbose

        self.messages: List[Dict[str, Any]] = []
        self.turns = 0
        self.finished = False
        self.final_text = ""
        self.log: List[Dict[str, Any]] = []   # every tool call and its result

        self._pending: List[Any] = []         # tool_use blocks not yet started
        self._running: Optional[Any] = None   # tool_use block being executed
        self._results: List[Dict[str, Any]] = []

    def _say(self, text: str) -> None:
        if self.verbose:
            print(f"[llm] {text}", flush=True)

    # ---- model I/O ----
    def _request(self):
        # Refusal fallbacks are on by default: if the model declines, the API
        # re-runs the request on a fallback model inside the same call.
        return self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=self.messages,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

    def _ask_model(self, obs: Dict[str, Any]) -> None:
        if not self.messages:
            self.messages.append({"role": "user", "content": (
                f"Task: {self.task}\n\nCurrent state:\n{json.dumps(describe_state(obs))}"
            )})
        elif self._results:
            # All results for the previous assistant turn go back in ONE message.
            self.messages.append({"role": "user", "content": self._results})
            self._results = []

        if self.turns >= self.max_turns:
            self._finish("stopped: reached the planner's turn limit")
            return
        self.turns += 1

        try:
            response = self._request()
        except TypeError as e:
            # The SDK raises a bare TypeError when it finds no credentials.
            if "authentication" in str(e).lower():
                raise RuntimeError(
                    "No Anthropic credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY."
                ) from None
            raise
        if response.stop_reason == "refusal":
            self._finish("stopped: the model declined the request")
            return
        # Keep the full content (thinking blocks included) in the history.
        self.messages.append({"role": "assistant", "content": response.content})

        calls = [b for b in response.content if b.type == "tool_use"]
        text = " ".join(b.text for b in response.content if b.type == "text").strip()
        if text:
            self._say(text)
        if response.stop_reason == "max_tokens":
            self._finish("stopped: the model's reply was cut off")
        elif not calls:
            self._finish(text or "done")
        else:
            self._pending = calls

    def _finish(self, text: str) -> None:
        self.finished = True
        self.final_text = text
        self._say(f"finished: {text}")

    # ---- per-tick ----
    def _collect(self, block, ok: bool, message: str, obs: Dict[str, Any]) -> None:
        payload = {"ok": ok, "message": message, "state": describe_state(obs)}
        self.log.append({"tool": block.name, "input": dict(block.input), "ok": ok, "message": message})
        self._say(f"{block.name}({json.dumps(dict(block.input))}) -> {'ok' if ok else 'FAILED'}: {message}")
        result: Dict[str, Any] = {"type": "tool_result", "tool_use_id": block.id,
                                  "content": json.dumps(payload)}
        if not ok:
            result["is_error"] = True
        self._results.append(result)

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        # A primitive just finished: record its result.
        if self._running is not None and not self.executor.busy:
            res = self.executor.current.result if self.executor.current else {"ok": False, "message": "lost"}
            self._collect(self._running, bool(res["ok"]), str(res["message"]), obs)
            self._running = None

        while not self.finished and self._running is None:
            if not self._pending:
                self._ask_model(obs)
                continue
            block = self._pending.pop(0)
            try:
                prim = self.executor.start(block.name, dict(block.input), obs)
            except (KeyError, TypeError, ValueError) as e:
                self._collect(block, False, f"bad call: {e}", obs)
                continue
            if prim.done:  # rejected up front (e.g. nothing held)
                self._collect(block, bool(prim.result["ok"]), str(prim.result["message"]), obs)
                continue
            self._running = block

        return self.executor.step(obs)
