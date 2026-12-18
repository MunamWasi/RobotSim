# Contributing to RobotSim

## Setup

`./run` sets everything up the first time and starts the simulator and Studio;
`./run test` runs the tests. To set up by hand instead:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
cd studio-ui && npm install
```

If you work with an AI coding agent, `AGENTS.md` tells it how this project is built and
tested, and `./run mcp` gives it the scenario tools.

## Before you open a pull request

```bash
./run test quick                               # while you work: everything but the long runs
./run test                                     # before you send it: the whole suite
.venv/bin/python scripts/build_docs.py --check # the generated docs match the code
cd studio-ui && npm run lint && npm run build  # only if you touched the UI
```

If you changed a controller, the autopilot, a head or the env, also run the benchmark for
the scenarios you touched on both robots and include the numbers:

```bash
./run bench --scenario sort_bolts --episodes 20 --robot six_axis_arm
./run bench --scenario sort_bolts --episodes 20 --robot ur5_like
```

A change that lowers a success rate needs a reason in the PR.

## Where things go

Most additions are data in one place, and the validator, the SDK, the command line, the
MCP server, the docs and Studio pick them up from there.

- **New scenario for the library:** a JSON file in `robotsim/library/` with a `group`.
  It has to validate with no warnings and its autopilot has to complete it on both arms
  (`tests/test_library.py` checks every file in the folder; update the count there and
  in the README). Try at least three seeds before you trust a layout.
- **New object type:** a `ThingType` in `robotsim/catalog.py`: its parameters, with
  units, defaults and ranges, and a builder that returns a `BodyPlan`. Give it grasp
  points if a gripper should take it somewhere other than its middle. Add it to the list
  in `robotsim/guide.py`, then run `python scripts/build_docs.py`.
- **New material:** a `Material` in `robotsim/materials.py` (density, friction, bounce,
  whether a magnet, a suction cup and a torch work on it, and how it looks).
- **New goal type:** a `GoalType` in `robotsim/goals.py` that checks something the
  simulator measures, with its row in the guide's table. If the autopilot should be able
  to reach it, teach `robotsim/autopilot.py` how.
- **New tool head:** a `Head` subclass in `robotsim/heads.py` and its links in
  `robotsim/robotgen.py`. It has one switch, and it reports only what it measures.
  Studio needs its words in `studio-ui/src/tool.ts`.
- **New agent:** one file in `examples/agents/` with a class named `Agent`. Use only `obs`
  and `info["tools"]`; do not reach into the env.
- **New primitive:** a `Primitive` subclass in `robotsim/primitives.py`, an entry in
  `SKILLS`, and a matching tool in `robotsim/llm.py` (`test_tool_definitions_match_skills`
  checks they stay in sync).
- **New arm:** describe it in `robotsim/robotgen.py` and run `python scripts/build_robots.py`,
  which writes `assets/urdf/<name>.urdf` (the URDF files are generated; do not edit them
  by hand). Then add a `RobotSpec` in `robotsim/robots.py` with a home posture, the elbow
  and wrist branch thresholds and a few IK seeds. Every robot follows the frame
  conventions in `docs/ARCHITECTURE.md`. `tests/test_kinematics.py` picks up every
  registered robot; add yours to `tests/test_manual_guard.py` and run the library on it.
- **Studio:** see `studio-ui/README.md` for the source layout and the design rules. Check
  a UI change in a real browser, in both themes and in a narrow window, before you send
  it.
- **New daemon method:** handle it in `robotsim/daemon.py`, document it in
  `docs/PROTOCOL.md`, cover it in `tests/test_daemon_ws.py` or `tests/test_service.py`.
- **New SDK tool:** a function in `robotsim/sdk.py`, its command in `robotsim/cli.py` and
  its tool in `robotsim/mcp.py`, so a person and an agent get the same thing.

## Conventions

- Python code must run on 3.9: keep `from __future__ import annotations`, and no `match`
  statements or `X | Y` types evaluated at runtime. Run the tests on 3.9 as well as a
  current Python before a release; some differences only show up when the code runs.
- What the simulator reports is measured, not intended. `grasped` comes from contact
  forces, a seal or a magnet's pull, and success comes from where the objects are. Do not
  add shortcuts that attach objects to a head or report a state the physics did not
  produce.
- A message is for the person or agent who has to act on it. A validator problem names
  the place in the file, says what is wrong and says what to write instead. One mistake
  gives one message.
- Core dependencies stay at PyBullet, NumPy and websockets. Anything else is an optional
  extra. The MCP server uses the standard library only.
- Tests are headless and deterministic. Do not add tests that need a display, the network
  or an API key; use a scripted stand-in (see `tests/test_primitives_llm.py`). Mark the
  long simulator runs `slow`: `./run test quick` leaves those out.
- A behaviour that has to hold everywhere is not proven by one layout. Before trusting a
  change to contact handling, grasping or manual driving, try it across seeds, both
  robots, several approach angles and speeds; the cases that broke during development
  were never the first one tried.
- Behaviour is driven by sim ticks, never wall-clock time, so runs are reproducible.
- In Python and the protocol, positions are metres, angles are radians, quaternions are
  `(x, y, z, w)`, and the tool command is `1.0` open or off and `0.0` closed or on. In
  scenario files angles are degrees, because people and agents write those.
