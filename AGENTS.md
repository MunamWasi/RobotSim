# Working in RobotSim

RobotSim is a robot arm simulator: PyBullet physics, a scenario SDK, and
Studio, a browser app that shows the simulation and lets a person drive the
arm by keyboard, mouse or game controller.

Requests in this folder are usually one of two kinds:

1. **Build or change a scenario** ("make a cell where the arm sorts bolts into
   a bin"). Read "Building scenarios". No Python is needed for this.
2. **Change RobotSim itself.** Read "Changing RobotSim".

## Building scenarios

A scenario is one JSON file. It says which robot is used, what is on the
table and what has to be true at the end. Yours go in `scenarios/`; Studio
lists them under "Your scenarios" and follows the file while it is open.

### The tools

The same nine tools exist as an MCP server and as commands. Use whichever
you have.

| MCP tool | Command | What it does |
|---|---|---|
| `guide` | `./run guide` | How to write a scenario, start to finish. Read it once first. |
| `catalog` | `./run catalog [name]` | Every object type, material, tool head and goal. With a name: every setting of that one, with ranges, defaults and an example. |
| `example` | `./run example` | A small complete scenario to start from. |
| `validate` | `./run validate FILE` | Checks a scenario without running it. Each problem names the place in the file, what is wrong and what to write instead. |
| `check` | `./run check FILE --solve` | Builds it in the simulator: where everything comes to rest, what fell or was pushed aside, what the arm cannot reach or carry, and whether the autopilot completes it. |
| `render` | `./run render FILE -o out.png` | A picture. `--view overview`, `plan`, `top`, `side` or `wrist`; `--end` shows the scene after the autopilot ran. |
| `save` | `./run new NAME`, then edit the file | Writes `scenarios/NAME.json`. `save` refuses a scenario with errors. |
| `scenarios` | `./run scenarios` | The bundled scenarios and the saved ones. |
| `read` | `./run example`, or open the file | The JSON of any scenario, to learn from or change. |

`FILE` is a path, a bundled scenario (`sort_bolts`) or a saved one
(`my/sort_bolts`). Every command takes `--json`. `check` and `render` take
`--arm six_axis_arm|ur5_like` and `--seed N`.

The MCP server is `./run mcp` (stdio). `.mcp.json` in this folder registers
it for Claude Code under the name `robotsim` (`docs/mcp.json` is the same
file, to copy from where there is none); any other MCP client can start the
same command from this folder. It needs nothing but the Python environment
that `./run` sets up on first use.

### The loop

1. Read the guide once. Look up every object type, head and goal you plan
   to use in the catalog. Do not guess setting names: the validator rejects
   unknown ones.
2. Write the scenario. Start from `example` or from a bundled scenario close
   to what is wanted (`read`).
3. `validate`. Fix every error. Read every warning: a warning means it loads
   but probably will not work.
4. `check` with solve. Physics decides here, not the file. Look at
   `warnings`, at `objects` (where things really ended up), and at `solve`.
5. `render` and look at the picture. Is it what the person asked for?
6. `save`. Tell the person its name: it is in Studio's scenario list under
   "Your scenarios", and `./run` opens Studio.

### What "done" means

- `validate` reports no errors, and no warning you cannot explain.
- `check --solve` succeeds on both arms, and on at least three seeds when
  anything is placed at random. A layout that works for one seed often fails
  for the next.
- You have looked at a render.
- Or: the autopilot has no plan for a goal, `check` says which and why, and
  you tell the person that this scenario is meant to be driven by hand or by
  an agent. That is a valid scenario. Say so plainly instead of calling it
  solved.

Report what `check` reported. Never describe a scenario as working when no
solve run has shown it.

### Things that go wrong most

- Units are metres, kilograms, seconds, newtons and degrees. A 5 cm cube is
  `0.05`.
- Keep what the arm handles within x 0.25 to 0.75 in front of the base. Reach
  is shorter high up: a part on a 30 cm stand far out cannot be picked.
- A head holds only what suits it: the gripper what fits between its fingers,
  suction a flat airtight top, the magnet steel. Plan for 85% of the weight
  `check` says a head or the arm can hold.
- Two objects in one place: `check` lists what was pushed aside.
- A goal that is already true at the start.

## Changing RobotSim

- `./run test quick` runs everything except the long simulator runs.
  `./run test` runs the whole suite; do that before you call a change
  finished. After a failure, re-run only what failed:
  `./run test tests/test_sdk.py -k name`.
- Python 3.9 has to keep working: no `match`, no `X | Y` at run time, every
  module starts with `from __future__ import annotations`.
- `docs/CATALOG.md` and `docs/SCENARIOS.md` are generated from the code. After
  changing the catalog or the guide run `python scripts/build_docs.py`; a
  test fails when they are out of date.
- Studio: `cd studio-ui && npm run lint && npm run build`. Its design rules
  are in `studio-ui/README.md`.
- A new object type, material, head or goal needs: its entry in the catalog,
  a test, and a bundled scenario or example that uses it.
- Where things are: `docs/ARCHITECTURE.md`. The daemon's messages:
  `docs/PROTOCOL.md`. How to test by hand: `docs/TESTING.md`.

Two rules the project holds to:

1. **The screen says only what the simulator measured.** "Holding" means the
   fingers are pressed apart by the object, not that a controller closed
   them. A status never reports an intention.
2. **One seed proves little.** Before trusting a behaviour, try it on both
   arms and several seeds, and look at a picture of the result.
