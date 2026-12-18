# RobotSim

A robot arm simulator you can build things in. PyBullet does the physics. RobotSim adds
two six-axis arms with exact kinematics, five tool heads that hold only what physics lets
them hold, a catalog of 96 kinds of objects in 20 materials, among them 39 fasteners and 15 hand
tools in their real sizes, scenarios written as plain
data, an autopilot that solves them, and Studio: a web app to watch a run or drive the
arm yourself with the mouse, the keyboard or a game controller.

Scenarios are meant to be built by talking to an AI agent. The SDK gives an agent a
catalog to read, a validator that says what to write instead, a check in the real
physics, and a picture of the result.

![RobotSim Studio: the gripper lifts a hammer off the bench, on its way to the tray](docs/images/studio.png)

## Quickstart

Requires Python 3.9+ (3.10+ for the LLM agent) and, for Studio, Node 20.19+.

```bash
./run
```

That one command sets up what is missing (a Python environment in `.venv`, Studio's
packages), starts the simulator and Studio, and opens Studio in your browser. Ctrl+C stops
everything. Click the scenario's name to pick another of the 25 that come with it, press
**Run** to watch the autopilot do it, or choose **Manual** and drive the tool yourself.
Switch to **Build** at the top left to put a scenario of your own together from the parts
catalog.

`./run test` runs the test suite instead, and `./run help-scenarios` lists the scenario
commands.

## Build a scenario in Studio

![Build mode: the parts catalog on the left, an M12 bolt and nut on the table, the bolt's settings on the right](docs/images/build.png)

The switch at the top left of Studio reads **Run | Build**. In Build:

1. **New scenario** makes an empty table and a file for it in `scenarios/`. **Edit a copy**
   does the same from the bundled scenario that is open: the bundled ones are never changed.
2. **Add a part** lists the whole catalog by group, with a search: shapes, containers,
   fixtures, hand tools, and the 39 fasteners in real sizes. Click one and it lands on the
   table, selected. A bolt or a nut offers its size table (`M8`, `1/4`, `#8`), and the next
   fastener you add starts at the size you chose last.
3. Drag a part over the table to move it. The dashed outline is what the arm reaches. With
   a part selected: `[` and `]` turn it, the arrow keys nudge it (with `Shift`, finely),
   `Ctrl`+`D` duplicates it, `Delete` removes it, `Ctrl`+`Z` and `Shift`+`Ctrl`+`Z` undo and redo.
4. The panel on the right edits the selected part: name, every setting of its type, material,
   colour, how many of it there are, and whether it stands on the table, on top of another
   part, inside a container, or is scattered anew in every layout. **Goals** says what has
   to be true for the task to be done, and whether the autopilot has a plan for it.
   **Setup** has the name, the description, the tool head, the arm, gravity and the table.
5. **Try it** goes to Run with what you built.

Every change is checked and saved to the file as you go, and the world on screen is rebuilt
from that file. A change with a mistake in it (a size that does not exist, a goal that names
nothing) is not saved: the panel says what is wrong and where, and the file keeps the last
version that works. Under **Worth a look** the simulator reports what physics makes of the
scene: what falls over, what is out of reach, what the head cannot hold.

The file is the same JSON an agent writes and `./run check` reads, so you can build in
Studio, let an agent continue, and come back: Studio follows the file.

## Build a scenario by talking to an agent

Open this folder in Claude Code, or any coding agent that speaks MCP or can run
commands, and say what you want:

> Make a cell where a magnet sorts steel nuts from aluminium bolts. Bin on the left,
> parts scattered on the right.

The agent gets nine tools from RobotSim (`.mcp.json` registers them for Claude Code;
`AGENTS.md` tells any agent how to use them). If your copy of the folder has no
`.mcp.json`, make it once with `cp docs/mcp.json .mcp.json`.

| Tool | What the agent learns or does |
| --- | --- |
| `guide` | How a scenario is written, start to finish |
| `catalog` | Every object type, material, tool head and goal, with every setting, its range and an example |
| `example`, `read`, `scenarios` | Working scenarios to start from |
| `validate` | What is wrong with a draft, where, and what to write instead |
| `check` | What happens in the simulator: what fell or was pushed aside, what the arm cannot reach or carry, and whether the autopilot completes the task |
| `render` | A picture of the scene, before or after the run |
| `save` | Writes `scenarios/<name>.json` |

Studio lists saved scenarios under **Your scenarios** and follows the file: when the
agent changes it, the world on your screen is rebuilt. A file with a mistake is listed
with its first problem and never replaces a world that works.

Run `./run` once before the first session, so the Python environment the tools need is
already there when the agent starts them.

Without an agent the same tools are commands:

```bash
./run new my_cell              # scenarios/my_cell.json: the example, named "My cell"
./run check my/my_cell --solve # build it in the simulator and let the autopilot try
./run render my/my_cell -o my_cell.png
./run catalog drawer           # every setting of one object type, head, goal or material
./run guide                    # the whole guide
```

`./run check` prints what it found:

```text
My cell
  Make all of this true at the same time: bolt1 is in the bin; bolt2 is in the bin; bolt3 is in
  the bin.
  Robot: six_axis_arm with the magnet. The head holds up to 5.83 kg of steel flat on its face;
  the arm's motors hold 30.7 kg at rest and 14.9 kg at full stretch.
  Objects after the world is let go:
    bin              bin            0.482 kg  at (0.500, -0.220, 0.456)
    bolt1            bolt           0.054 kg  at (0.459, 0.009, 0.444)
    ...
  Autopilot: has a plan
  Solved in 23.94 s of simulated time.
```

## What a scenario looks like

```json
{
  "robotsim": "0.4",
  "name": "Bolts into the bin",
  "description": "Three steel bolts stand on the table. The magnet picks each one up and drops it in the bin.",
  "robot": {"head": "magnet"},
  "world": {"table": "wood"},
  "objects": [
    {"type": "bin", "name": "bin", "at": [0.50, -0.22]},
    {"type": "bolt", "count": 3, "at": {"x": [0.40, 0.62], "y": [0.0, 0.22]}, "yaw": "random"}
  ],
  "goals": [{"type": "inside", "object": "bolt*", "container": "bin"}],
  "time_limit": 60
}
```

Which robot, what is on the table, what has to be true at the end. Everything else has a
default. The guide is [docs/SCENARIOS.md](docs/SCENARIOS.md) and the full reference
[docs/CATALOG.md](docs/CATALOG.md); both are generated from the code, so they cannot fall
behind it.

## What you can build with

![Twelve bundled scenarios, each in the middle of its own autopilot run](docs/images/scenarios.png)

**Objects**, 96 types. Each is made of a material, and its weight, balance and friction
follow from its shape and that material.

| Group | Types |
| --- | --- |
| Basic shapes | `box` (solid, or hollow with a lid and things inside), `ball`, `cylinder`, `capsule`, `wedge`, `cone`, `prism`, `compound` (your own shape from pieces) |
| Containers | `bin`, `crate`, `tray`, `cup`, `tube`, `ring` |
| Surfaces and structures | `platform`, `shelf`, `ramp`, `chute`, `wall`, `mat`, `post`, `hole_plate` |
| Fixtures with moving parts | `drawer`, `door`, `button`, `lever` |
| Hand tools | `hammer`, `mallet`, `wrench`, `screwdriver`, `hex_key`, `combination_wrench`, `adjustable_wrench`, `ratchet`, `drive_socket`, `nut_driver`, `pliers`, `ruler`, `thread_gauge`, `driver_bit`, `drill_bit` |
| Fasteners | Bolts: `hex_bolt`, `carriage_bolt`, `lag_bolt`, `flange_bolt`, `socket_screw`, `shoulder_bolt`, `eye_bolt`, `eye_lag`, `screw_eye`, `u_bolt`, `j_bolt`, `elevator_bolt`, `sex_bolt`, `mating_screw`, `hanger_bolt`, `threaded_rod`. Screws: `machine_screw`, `thread_cutting_screw`, `sheet_metal_screw`, `self_drilling_screw`, `wood_screw`, `set_screw`. Nuts: `hex_nut`, `square_nut`, `wing_nut`, `cap_nut`, `tee_nut`, `coupling_nut`. Washers: `flat_washer`, `lock_washer`, `square_washer`, `finishing_washer`, `dock_washer`, `ogee_washer`, `sealing_washer`. And `spacer`, `dowel_pin`, `s_hook`, `hitch_pin_clip` |
| Parts and everyday objects | `bolt`, `nut`, `washer`, `plate`, `bar`, `bracket`, `brick`, `plank`, `domino`, `can`, `bottle`, `peg`, `puck`, `weight`, `pallet` |
| Markers | `zone` |

**Fasteners and tools come in real sizes.** A size is text, the way the part is sold, and
the head, thread, hole and weight follow from the tables of the standards (US and metric):

```json
{"type": "hex_bolt", "size": "M8", "length": "40 mm"}
{"type": "hex_nut", "size": "1/4-20", "material": "stainless_steel"}
{"type": "wood_screw", "size": "#8", "length": "1-1/2 in", "head": "flat", "drive": "phillips"}
{"type": "combination_wrench", "size": "13 mm"}
```

`./run catalog M8` shows what goes with a thread (wrench, nut, washer, hex key, bit) and
`./run catalog sizes` lists every size. A nut or a washer let go over a bolt of its size
slides down the shank and rests on the head, and the arm can put it there. Threads are
drawn, not simulated: nothing is tightened. Dimensions are the nominal ones of the
standards, good for building scenes and not for inspecting parts.

**Materials**, 20: `steel`, `aluminium`, `copper`, `lead`, `wood`, `plastic`, `rubber`,
`foam`, `cardboard`, `glass`, `concrete`, `ice`, `laminate`, and the ones hardware is made
of: `zinc_plated_steel`, `galvanized_steel`, `black_oxide_steel`, `stainless_steel`,
`brass`, `bronze`, `nylon`. A material sets density,
friction, bounce, and whether a magnet, a suction cup or a torch works on it. Define your
own from an existing one: `{"teflon": {"like": "plastic", "friction": 0.08}}`.

**Tool heads**, 5. Each has one switch, and nothing is ever attached to a head because a
controller asked for it.

| Head | Holds | Fails honestly when |
| --- | --- | --- |
| `gripper` | by the friction of two rubber pads | the thing is wider than it opens, too heavy for the squeeze, or the fingers closed beside it |
| `suction` | once the whole lip has sealed on a flat top | the surface is rough, porous or round, or the load peels the seal |
| `magnet` | steel that lies against its face, several pieces at once | the thing is wood, plastic or aluminium, or heavier than the pull |
| `welder` | nothing: it fuses two steel or two aluminium parts along their seam | the torch moves too fast or strays from the seam: the bead is laid but the parts stay apart |
| `pusher` | nothing: a rod for pushing, pressing buttons, flipping levers and knocking things over | |

**The robot** is part of the scenario too: which arm, which head and how it is set up
(a gripper's opening, force and pads; a magnet's pull), how strong and fast each joint
is, and how far it turns. `"robot": {"head": {"type": "gripper", "opening": 0.2, "force":
60}, "strength": 1.5}` is a robot that carries what the stock one drops.

**The world**: gravity (`earth`, `moon`, `mars`, `jupiter`, `zero`, or a number) and what
the table is made of.

**Goals**, 15 types: `inside`, `on`, `at`, `in_zone`, `stacked`, `lifted`, `held`,
`upright`, `toppled`, `joint`, `pressed`, `welded`, `reached`, `any`, `not`. Every goal
is checked against what the simulator measures. `keep` rules are goals that must stay
true the whole time ("the bottle stays upright").

## The bundled scenarios

Each of these loads without a warning and is completed by the autopilot on both arms.
They are in `robotsim/library/` as the same JSON you would write.

| Group | Scenario | Head | What happens |
| --- | --- | --- | --- |
| Pick and place | `cube_to_platform` | gripper | Take the cube and set it down on the platform |
| | `ball_in_cup` | gripper | A rubber ball has to end up in a cup |
| | `peg_in_hole` | gripper | The hole is only a little wider than the peg |
| | `tidy_the_bench` | gripper | A hammer and a screwdriver go in the tray, each taken where its weight sits |
| | `mind_the_bottle` | gripper | Move the bottle without letting it tip. If it falls, the run is over |
| | `special_delivery` | gripper | A closed box with three steel balls rattling inside |
| Sorting | `sort_bolts` | magnet | Three steel bolts into the bin |
| | `sort_by_metal` | magnet | Steel goes in the bin. The aluminium bolt sorts itself: the magnet cannot feel it |
| | `sort_by_color` | gripper | Red cubes to the red patch, blue to the blue |
| Stacking and building | `tower` | gripper | Three blocks, largest at the bottom |
| | `palletize` | suction | Three cartons onto a pallet, lifted by their tops |
| | `fill_the_crate` | gripper | Four bricks that only fit laid out in a row |
| Hardware | `washer_and_nut` | magnet | A washer, then a nut, set over a standing M12 bolt: each slides down to the head |
| | `zinc_from_stainless` | magnet | Six M8 parts that look alike. The plated ones go in the tray; stainless does not stick |
| | `tools_away` | gripper | A wrench, a socket and a hex key into the crate |
| Fixtures | `put_it_away` | gripper | Pull the drawer open, put the block in, push it shut |
| | `open_the_cupboard` | gripper | The hand follows the arc of the hinge |
| | `control_panel` | pusher | A button to press and a lever to throw |
| Pushing | `dominoes` | pusher | One push brings down six |
| | `shuffleboard` | pusher | Slide the puck onto the patch. It is pushed, never lifted |
| Welding | `butt_weld` | welder | Run the torch along the seam until two plates are one piece |
| Physics | `moon_lift` | gripper | A 4 kg weight slips out of the pads on Earth and comes up easily on the Moon |
| | `on_ice` | pusher | Shuffleboard on a sheet of ice: the strokes have to be gentle |
| Robot design | `heavy_lift` | gripper | A robot that squeezes four times as hard, with stronger joints |
| | `wide_load` | gripper | A gripper that opens to 20 cm for a parcel the stock one cannot span |

The three basic tasks from earlier versions are still there under "Basics":
`reach_cube_v0`, `pick_place_v0` and `stack_v0`.

## The SDK in Python

The command line and the MCP server are thin layers over `robotsim.sdk`:

```python
from robotsim import sdk

s = sdk.Scenario("Bolts into the bin")
s.robot(head="magnet", arm="ur5_like")
s.add("bin", name="bin", at=(0.5, -0.2))
s.add("bolt", count=3, at={"x": (0.40, 0.62), "y": (0.0, 0.22)})
s.goal("inside", object="bolt*", container="bin")

s.validate()             # problems, each with where it is and what to write instead
report = s.check(solve=True)
print(report["solve"]["success"], report["solve"]["time"])
s.render("scene.png")    # a picture of it
s.save("bolts")          # scenarios/bolts.json: Studio lists it under "Your scenarios"

env, obs = s.env()       # or drive it yourself: a RobotEnv with the scenario loaded
```

`sdk.catalog()` and `sdk.describe("drawer")` return what the `catalog` tool prints, and
`sdk.schema()` is a JSON Schema of the file format.

## Drive it by hand

In Studio choose **Manual**. A handle appears on the tool.

| To | Drag | Keys | Controller |
| --- | --- | --- | --- |
| slide over the table | the tool itself | `W` `A` `S` `D` or the arrow keys | left stick |
| raise or lower | the arrow beside it | `Q` `E` | right stick, up and down |
| turn | the ring | `Z` `C` | right stick, left and right |
| switch the tool on or off | the orange button | `Space` | `A` / `✕` |
| move finely | | `Shift` | hold `LB` / `L1`, or the D-pad |
| go above the selected thing | **Above ...** | `F` | `X` / `□` |
| select the next thing | click it | `N` | `Y` / `△` |
| go home | **Home** | `H` | `B` / `○` |

**Game controllers.** Plug in or pair an Xbox, PlayStation or Switch controller and press
any button on it. That press only wakes it up. Studio reads it through the browser, shows
that controller's own button names in the key list, and, where the controller and the
browser can, buzzes it when the tool takes hold of something, harder when the arm stops
against something, and when the task is done.

A first pick by hand, in "Tidy the bench":

1. Choose **Manual**, click the hammer, then **Above hammer**. The gripper goes over the
   handle, where the hammer balances, with its fingers turned to close across it.
2. Hold `Q` until the arm stops by itself ("As low as it goes"). The open fingers are now
   either side of the handle.
3. Press `Space`. The status reads "Holding the hammer".
4. Hold `E` to lift, click the tray, **Above tray**, then hold `Q` again. The arm slows,
   sets the hammer down and stops: "The hammer is resting on the tray".
5. Press `Space` to let go.

The status line always says what the simulator measured, not what was asked for:

- Ask for a pose the arm cannot make and the handle turns amber; the arm stops at the
  closest pose it can.
- Push the tool into the table or down onto something and the arm stops, backs off and
  says what it hit ("Stopped against the bin"). It will not carry on that way until you
  have moved it clear, however long you hold the key.
- Lower something you are carrying and the arm sets it down instead of pressing it.
- Close the gripper on the handle of a drawer or a door and the hand follows the slide or
  the hinge: "Leading the cabinet: 6.0 of 14.0 cm".
- Click any object to see what it is made of, what it weighs and whether this head can
  pick it up, with the reason when it cannot.

## How holding works

Nothing is ever attached to a head. The gripper is two position-controlled fingers with
rubber pads, coupled so they close symmetrically, each pushing with up to 20 N. A thing
comes along only because the pads squeeze it and friction holds it.

`obs["grasped"]` is measured, not assumed. For a gripper it is true only while both
fingers are being pushed apart by the same object with at least 1 N each: fingers that
close beside a cube, above it, or with one finger resting on top of it hold nothing, and
the observation says so. A suction cup holds once its lip has sealed, a magnet while
steel lies against its face, and `obs["tool"]` says what the head is doing and why it
holds nothing when it does not ("it is made of wood, which a magnet does not attract").

How much a head carries follows from the same physics: about 2.4 kg of plastic, 3.1 kg
of steel or 4.3 kg of rubber between the stock pads, about 4 kg under the suction cup,
5.8 kg of steel on the magnet. A load near the limit slips when the arm speeds up, so
`check` warns above 85%, and it knows what the arm's own motors can lift at full stretch.

## Write an agent

An agent is a file with a class named `Agent`. It gets an observation each tick and
returns joint targets and the tool command:

```python
from robotsim.controllers import top_down_quat

class Agent:
    def reset(self, obs, info):
        self.ik = info["tools"]["ik"]     # ik(position, quaternion=None) -> joint targets
        self.task = info["task"]          # the task in plain language
        self.things = info["objects"]     # {"bolt1": {"type": "bolt", "material": "steel", "mass": 0.054, ...}}

    def act(self, obs):
        x, y, z = obs["objects"]["bolt1"]
        joints = self.ik([x, y, z + 0.12], top_down_quat(0.0))   # hover over it, tool pointing down
        return {"joint_positions": joints, "tool": 0.0}          # 1 switches the head on
```

What an agent sees each tick:

| `obs[...]` | Meaning |
| --- | --- |
| `joint_positions`, `joint_velocities` | the six arm joints (rad, rad/s) |
| `ee_position`, `ee_orientation` | pose of the tool centre point |
| `objects`, `object_orientations` | every object by name |
| `joints` | the moving parts of fixtures: how far a drawer is out, a door open |
| `goals` | each goal as a sentence, whether it is true now, and how far off it is |
| `tool` | the head: its type, whether it is on, what it holds, and why not |
| `grasped`, `grasped_object` | whether the head holds something, and what |
| `gripper_opening`, `grip_force` | a gripper's measured gap (m) and squeeze (N) |
| `t`, `time` | step count and simulated seconds |

`info` at reset has `task`, `goals`, `objects`, `robot` (table height, how low the tool
may go, the head) and `tools`: `ik`, `solve_ik` (the same with a verdict), `fk`, and
`autopilot()`, which hands you the built-in controller to compare against. Positions are
metres in the world frame, quaternions are `(x, y, z, w)`.

```bash
./run runner --scenario sort_bolts --agent-path my_agent.py   # watch it in the PyBullet window
./run bench  --scenario sort_bolts --agent-path my_agent.py --episodes 20
```

Leave out `--agent-path` and the autopilot runs. Drop the file into `examples/agents/`
(or pass `--agents-dir` to the daemon) and it shows up in Studio under **Agent file**,
where it is called on every simulator step just as here: what you watch in Studio is
the run the benchmark scores.

Starting points in `examples/agents/`:

- `magnet_sort_agent.py`: a hand-written agent for a library scenario, with the whole
  interface explained at the top.
- `autopilot_agent.py`: hands the controls to the built-in autopilot. The baseline to beat.
- `ik_agent.py`: the shortest useful agent (reach the cube).
- `pick_place_agent.py`: grasp, carry, place; solves `pick_place_v0` and `stack_v0`.
- `llm_agent.py`: Claude plans with primitives (see below).
- `random_agent.py`: a baseline that should score zero.
- `follow_cube_*.py`, `ik_point_at_cube_agent.py`, `ik_aim_tool_z_at_cube.py`: older
  demos that hover near the cube and point the tool at it. They do not solve a task.

## LLM agent

`examples/agents/llm_agent.py` lets Claude solve one of the three basic tasks by calling
motion primitives. The model sees the task and a compact world state, calls tools such as
`pick` and `place_on`, gets back what happened, and continues until done. It never outputs
joint angles.

```bash
.venv/bin/pip install -e ".[llm]"   # Anthropic SDK, needs Python 3.10+
ant auth login                      # or: export ANTHROPIC_API_KEY=...
./run bench --agent-path examples/agents/llm_agent.py --scenario stack_v0 --episodes 3
```

Each episode makes a few API calls, which are billed to your account. Defaults are
`claude-opus-5-5` at low effort; override with `ROBOTSIM_LLM_MODEL` and
`ROBOTSIM_LLM_EFFORT`. The loop runs on your machine against the Messages API, because the
tools are the local simulator.

## Benchmark, record, replay

```bash
./run bench --scenario palletize --episodes 10 --json results.json --record-dir runs/
./run replay runs/palletize_seed0003.jsonl             # watch it in the PyBullet window
./run replay runs/palletize_seed0003.jsonl --headless  # verify only
```

Episode *i* uses seed `--seed + i`. `--min-success 0.9` exits non-zero below that rate.
A recording carries its scenario. Replay applies the recorded actions again and fails if
any object strays more than a millimetre from where the recording has it.

## Cameras

```python
rgb = env.render_camera("overview", width=320, height=240)   # uint8 (H, W, 3)
rgb, depth_m = env.render_camera("wrist", depth=True)        # depth in meters
```

Views: `overview`, `plan`, `top`, `side`, `wrist`. The wrist camera is a real part of the
head: a wide lens on a bracket, looking at the working point. Rendering works without a
display. Studio draws the scene itself with WebGL.

## What is in the box

| Piece | Where | What it does |
| --- | --- | --- |
| Environment | `robotsim/env.py` | `reset` / `step` loop, hold sensing, payload, cameras, scene description |
| Kinematics | `robotsim/kinematics.py` | Forward kinematics and a damped least squares IK solver, read from the URDF |
| Robots | `robotsim/robots.py`, `robotgen.py`, `design.py` | `six_axis_arm` and `ur5_like`, generated models, robot designs |
| Tool heads | `robotsim/heads.py`, `weld.py` | Gripper, suction cup, magnet, welding torch, pusher |
| Things | `robotsim/catalog.py`, `hardware.py`, `fasteners.py`, `materials.py`, `geometry.py`, `things.py` | 96 object types, the size tables of fasteners and tools, 20 materials, mass properties from shape |
| Scenarios | `robotsim/spec.py`, `build.py`, `goals.py`, `library/` | The file format and validator, goals, 25 bundled scenarios |
| Autopilot | `robotsim/autopilot.py` | Solves a scenario from its goals with whatever head is mounted |
| SDK | `robotsim/sdk.py`, `cli.py`, `mcp.py`, `guide.py` | Catalog, validate, check, solve, render, save: as Python, commands and MCP tools |
| Controllers | `robotsim/controllers.py`, `primitives.py`, `llm.py` | Pose servo, the basic tasks' state machines, primitives, the LLM planner |
| Runner | `robotsim/runner.py`, `bench.py`, `recording.py`, `replay.py` | Run, score, record and replay agents |
| Daemon | `robotsim/daemon.py` | WebSocket JSON-RPC server: runs, live manual control, protective stop, scenario files |
| Studio | `studio-ui/` | React UI: real-time 3D view, scenario list, scenario builder, manual control, game controllers |

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Daemon API:
[docs/PROTOCOL.md](docs/PROTOCOL.md).

## Tests

```bash
./run test           # everything
./run test quick     # everything except the long simulator runs
```

See [docs/TESTING.md](docs/TESTING.md) for what to expect and the full checklist
including Studio, and [CONTRIBUTING.md](CONTRIBUTING.md) to add to the project.

## Known limits

- The autopilot works from straight above, one goal at a time, and does not plan around
  tall things that stand in the way of the arm's links. A scenario it cannot do can still
  be right: drive it by hand, or write an agent.
- Manual mode and the bundled controllers keep the tool pointing straight down. The IK
  solver itself takes any orientation.
- Fingers and pads are rigid boxes with a friction coefficient, not deformable rubber.
  The suction cup and the magnet are force models (a seal that carries a limited load, a
  pull that falls off with distance), not air or field simulations.
- Welding fuses parts along straight seams between flat plates: butt joints and lap
  joints. Heat, distortion and filler are not modelled.
- Game controllers were tested with a simulated controller in the browser, not with
  hardware. The mapping is the browser's standard layout, which Xbox, PlayStation and
  Switch Pro controllers report.
- Self-collision is off by default; arm-to-table contact is reported, and manual mode
  stops on it.
- One simulator per daemon connection. With `--gui`, connect one client at a time.
- Agents loaded from files run in the daemon's process with no sandbox. Only run agents
  you trust.

## License

Apache License 2.0. See [LICENSE](LICENSE).
