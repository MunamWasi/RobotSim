# Architecture

```
 an AI agent        a person             your agent file        Studio (browser)
     |  MCP             |  ./run ...            |                      |  WebSocket JSON-RPC
   mcp.py            cli.py               runner / bench           daemon.py  (sim loop at 240 Hz)
     |                  |                       |                      |
     +--------+---------+                       +----------+-----------+
              |                                            |
           sdk.py  (catalog, validate, check, solve, render, save)
              |                                            |
   spec.py -> build.py (SpecScenario)  ------------->   env.py  (RobotEnv: reset, step, ik)
              |                                            |
   catalog.py  things.py  geometry.py  materials.py     heads.py  design.py  robotgen.py
   goals.py    autopilot.py  weld.py                    kinematics.py  PyBullet
```

Two things meet in `env.py`: a scenario (what is on the table and what the task is) and
a robot (an arm with a tool head). Everything above it is a way of making, checking or
driving those two.

## The loop

`RobotEnv.step(action)` advances physics by one tick of 1/240 s. An action is
`{"joint_positions": [...], "gripper": 0.0..1.0}`: joint position targets for
speed-limited motors, plus the head's one command (1 is open or off, 0 is closed or on).
It returns `(obs, reward, done, info)`.

The scenario owns the task: `setup()` places things, `reward_done()` computes reward,
termination and `info["success"]`. The env owns the PyBullet handles.

## Scenarios are data

A scenario is a JSON object (`docs/SCENARIOS.md` is the guide, `docs/CATALOG.md` the
reference). Four steps take it from text to a running task:

1. **`spec.py`** reads and checks it. `validate()` returns a `ScenarioSpec` and a list of
   problems, each with the place in the file, what is wrong and what to write instead.
   One mistake gives one message: an object that failed to load is not also reported as
   missing by every goal that names it.
2. **`catalog.py`** knows every object type: its parameters (units, defaults, ranges)
   and a builder that turns them into a `BodyPlan`. `materials.py` gives each material
   its density, friction, bounce and whether a magnet, a suction cup or a torch works on
   it. `geometry.py` works out volume, centre of mass and inertia from the shapes, so a
   hollow crate and a solid block of the same size weigh and move differently.
3. **`things.py`** spawns a `BodyPlan` in PyBullet as a `Thing`: collision shapes, mass
   properties, moving parts (a drawer's slide, a door's hinge) and what can be done with
   it (where a gripper takes hold, where things go inside it).
4. **`build.py`** wraps the result as a `SpecScenario`, which plugs in wherever a
   scenario is taken: the runner, the benchmark, the daemon and Studio. The 25 bundled
   scenarios in `robotsim/library/` are loaded the same way as a file in `scenarios/`.

**Goals** (`goals.py`) are data too: `{"type": "inside", "object": "bolt*", "container":
"bin"}`. Each is checked against what the simulator measures (where things are, what
touches what, what the head holds), never against what a controller meant to do. A task
is done when every goal has been true at the same time for `hold` seconds. `keep` rules
are goals that must stay true throughout.

**The autopilot** (`autopilot.py`, `TaskController`) solves a scenario from its goals
with whatever head is mounted: pick and place, stack, open and close drawers and doors,
press, flip, push, knock over, weld. It uses only what an agent gets (the observation and
IK) plus the shapes of the things in the scene. It works from straight above, one goal at
a time, checks the measured result of each step and gives up with a reason ("it is out of
reach", "dropped plate on the way") instead of pretending. Its job is to show that a
scenario can be solved and to be read by people writing their own agents.

**The SDK** (`sdk.py`) is the one API over all of this: `catalog`, `describe`,
`validate`, `check` (build it in the simulator and report what physics does), `solve`
(let the autopilot try), `render`, `save`, and a `Scenario` builder class. `cli.py`
(`./run check ...`) and `mcp.py` (`./run mcp`, a Model Context Protocol server over
stdio with no dependencies) are thin layers over it, and `guide.py` holds the guide that
both hand out. `scripts/build_docs.py` writes the two generated docs from the same code.

## Robots and frames

A robot is an arm plus a head. `robotgen.py` holds the models: link sizes, joint limits,
heads and the camera are numbers in it, mass properties are derived from the collision
shapes, and a URDF is its output. `scripts/build_robots.py` writes the two stock models
to `assets/urdf/`; do not edit those by hand. `design.py` (`RobotDesign`) is the part of
a scenario that says what the robot is: which arm, which head and how it is set up, how
strong and fast each joint is and how far it turns. A design that differs from stock
gets its own URDF, built on demand.

Every robot follows the same conventions, which is what lets one controller drive any of
them:

| Frame | Meaning |
| --- | --- |
| `tool0` | the mounting flange, +Z pointing out of the arm |
| `tcp` | the tool centre point: the middle of the grasp between a gripper's pads, the face of a suction cup or a magnet, the end of a torch's wire or a pusher's rod. +Z is the approach direction, +X the axis a gripper's fingers close along. IK and `obs["ee_position"]` refer to it |
| `finger_left_joint`, `finger_right_joint` | gripper only, prismatic; each value is that finger's distance from the centre line, so their sum is the opening |
| `wrist_camera` | an optical frame on the head: +Z forward, +X right, +Y down |

`six_axis_arm` is an industrial layout with a spherical wrist; `ur5_like` has the link
lengths and joint layout of a UR5. A new arm is an entry in `robotgen.py` plus a
`RobotSpec` in `robots.py`.

## Kinematics

`kinematics.py` reads the serial chain from the URDF and does the maths itself: forward
kinematics, the geometric Jacobian, and inverse kinematics by damped least squares on the
full 6-D pose, with joint limits. `tests/test_kinematics.py` holds its forward kinematics
to PyBullet's link poses (they agree to well under a micron) and checks that every robot
reaches the whole task workspace with the tool pointing down.

`env.solve_ik(position, quaternion)` returns an `IKResult`: joint angles that are always
usable as a motor target, `reachable`, and the remaining error. The search starts from
where the arm is, so calling it along a path gives a continuous motion. If the pose is out
of reach it returns the closest pose from the arm's own posture and says so. `env.ik(...)`
is the short form that returns only the joints.

`env.payload()` works out what a design can carry from its joint torques and its head:
the heaviest load the motors hold still where the arm rests and at the far edge of its
reach, and what the head can hang on to. `check` compares every load with those figures.

## Tool heads

`heads.py` has five. Each has one switch, and what it reports is measured.

- **Gripper.** The fingers are real bodies with rubber pads: position-controlled
  prismatic joints with a force limit (20 N by default), geared together so the gripper
  closes symmetrically. Stock, it opens 12.4 cm, on purpose wider than the diagonal of an
  8 cm cube, so the open gripper passes around a cube at any heading. An object is
  carried only by pad friction, and `obs["grasped"]` is a measurement: each finger must
  be pushed outward along its own axis by the same object with at least 1 N, for three
  ticks in a row. A finger resting on top of a cube pushes the wrong way and does not
  count.
- **Suction cup.** Holds once its whole lip has sealed on one surface. The seal carries a
  limited force, less on rough or porous materials, nothing on a ball, and it breaks
  when it is overloaded or peeled.
- **Magnet.** Pulls on steel, harder the closer it is, and holds what lies against its
  face. Wood, plastic and aluminium it ignores.
- **Welding torch.** Strikes an arc when its wire is near something weldable. `weld.py`
  finds the seams from the geometry of the scene; where the arc dwells long enough the
  seam fuses, a few millimetres at a time, and once enough of it is fused the two parts
  are one piece. Too fast or too far to one side and the bead is laid but the parts stay
  apart.
- **Pusher.** A rod with a rubber end, for pushing, pressing and knocking over. No switch.

Nothing is ever attached to a head because a controller asked for it. `tests/test_grasp.py`
and `tests/test_magnet.py` cover the cases that fool a proximity-based hold.

## Layers an agent can use

1. **Raw:** joint targets from your own policy.
2. **IK tool:** `info["tools"]["ik"](position, quaternion)` returns joint targets.
   `top_down_quat(yaw)` makes the usual tool-down orientation turned to `yaw`.
3. **Controllers:** `PoseServo` moves a pose setpoint in a straight line with speed and
   acceleration limits. `ReachController` and `PickPlaceController` are the state
   machines of the three basic tasks; `TaskController` is the general autopilot.
4. **Primitives:** `SkillExecutor` runs named skills (`pick`, `place_on`, ...) across
   ticks and reports `{ok, message}`. This is the layer planners use.
5. **LLM planner:** `LLMPlanner` turns model tool calls into primitives and feeds results
   back.

Everything from layer 2 up uses only `obs` and the IK tool, so it works the same in the
runner, the benchmark and the daemon. A scenario names its scripted solution in
`make_controller()`; Studio calls that the autopilot.

## Daemon and Studio

`daemon.py` creates one `Session` (one env) per WebSocket connection and steps it
continuously. The control mode decides the action each tick: `auto` (the scenario's
controller), `agent` (an agent file from the agents folder) or `manual`. Control runs
every N sim ticks, not on a timer, so a run does not depend on how fast the host is. A
paused run is frozen: nothing is stepped until it is resumed.

The daemon watches the `scenarios/` folder. A file that is added, edited or removed
shows up in the scenario list; an edit to the loaded scenario is reported, and Studio
loads it on its own when nothing is running and asks first when a run or a hand-driven
task is under way. A file with mistakes is listed with its first problem and is never
loaded over a working world.

Manual mode is live. The client sends a pose for the tool (`sim.target.pose`) and the
daemon servos there in a straight line, answering what the arm will really do and why.
Three things keep hand-driven goals physically sensible (`Session._guard_manual`):

- **Protective stop.** `env.contact_load()` measures how hard the world pushes back on
  the arm. Push the tool into the table or down onto an object and the arm stops, backs
  off to where it was just before the contact, and reports what it hit. Until it has been
  moved clear it will not carry on the way it was going, so a held key is one stop, not
  a hammer. The force on a movable object is worked out from what that object passes on
  to its surroundings: a grip passes on only the object's weight, so holding something
  never trips the stop, while an object pressed onto the table through the head counts
  in full.
- **Set-down.** A carried object is not found by pressing it onto things.
  `env.support_below(name)` measures the gap between an object and whatever is under it;
  when a carried object is about to meet its support, the arm stops and places it a tenth
  of a millimetre above it. A rigid object held rigidly against a rigid support would
  otherwise be pressed with whatever force the last hundredth of a millimetre happened to
  produce. The daemon reports the object as resting only once it is there.
- **Handles.** A hand closed on the handle of a drawer or a door goes where the handle
  can go: along the slide, around the hinge. Asking for anything else is answered with
  the nearest place on that path, so a door is opened by dragging and never torn off.

All three are measurements of the simulated world, not of what was asked for, and that
is the rule for everything the daemon reports.

Studio is a thin client. It asks `sim.scene.get` for the bodies and their shapes after
each reset, polls `sim.state.get` with link poses about 30 times a second, and draws the
world itself with three.js (`studio-ui/src/viewport/`), interpolating between samples so
motion stays smooth at the display's frame rate. Fingers, cups, beads of weld and the
wrist camera are drawn from what the daemon reports, so what you see is what the physics
has. A game controller is read in the browser (`useGamepad.ts`) and mixed into the same
jog input as the keyboard. All state lives in the daemon, which also decides when a run
is over.

Build mode keeps to that. The scenario being built is the JSON of a file in `scenarios/`:
Studio changes the JSON, the daemon checks and writes it (`sim.scenario.write`), and the
world on screen is a `sim.reset` from that file, so what is drawn is always what the
simulator built from what is on disk. The forms are generated from the catalog
(`sim.catalog.get` with `full`), which is why a new object type or setting shows up in
the parts panel without a change to Studio. `sim.scenario.check` runs in a simulator of
its own and supplies the physics warnings and the autopilot verdict.

## Determinism

`env.reset(seed)` rebuilds the world and seeds the layout. With the same seed and the same
actions the trajectory repeats exactly, which is what `robotsim.replay` checks. A
recording carries the whole scenario, so it replays after the file has changed.

## Files

| File | Role |
| --- | --- |
| `robotsim/env.py` | `RobotEnv`, `EnvConfig`, grasp sensing, payload, cameras, scene description |
| `robotsim/kinematics.py` | `KinematicChain`: forward kinematics, Jacobian, IK |
| `robotsim/robots.py`, `robotgen.py`, `design.py` | Robot registry, generated models, `RobotDesign` |
| `robotsim/heads.py`, `weld.py` | The five tool heads; seams and arcs |
| `robotsim/materials.py`, `geometry.py`, `things.py` | What things are made of, their shapes and mass, spawning them |
| `robotsim/catalog.py` | Every object type and its settings |
| `robotsim/spec.py`, `build.py`, `goals.py` | The scenario format and validator, `SpecScenario`, goals |
| `robotsim/library/*.json` | The 25 bundled scenarios |
| `robotsim/autopilot.py` | `TaskController`, the general autopilot |
| `robotsim/sdk.py`, `cli.py`, `mcp.py`, `guide.py` | The SDK and its command line, MCP server and guide |
| `robotsim/scenarios.py` | `Scenario` base class, the three basic tasks, registry |
| `robotsim/controllers.py` | `PoseServo`, `ReachController`, `PickPlaceController`, orientation helpers |
| `robotsim/primitives.py`, `llm.py` | Primitives, `SkillExecutor`, `LLMPlanner` |
| `robotsim/runner.py`, `bench.py`, `replay.py`, `recording.py` | Running, scoring, recording and replaying agents |
| `robotsim/daemon.py`, `protocol.py` | WebSocket server and message helpers |
| `robotsim/_false_alarms.py` | Finds out whether NumPy on this machine warns about matrix products that are fine (an Apple M4 with NumPy older than 2.3.1) and hides those warnings only there |
| `scripts/build_robots.py`, `build_docs.py` | Write `assets/urdf/*.urdf`; write the generated docs |
| `studio-ui/src/App.tsx` | Studio screen and its logic |
| `studio-ui/src/ScenarioBrowser.tsx` | The scenario list with search |
| `studio-ui/src/builder/` | Build mode: `draft.ts` and `actions.ts` change a scenario's JSON (pure functions), `useBuilder.ts` saves, reloads and checks it through the daemon and keeps the undo history, `Panels.tsx` and `fields.tsx` are the parts panel and the forms |
| `studio-ui/src/viewport/` | The WebGL view: `SceneRenderer.ts`, the manual handle `ManualGizmo.ts`, and the React wrapper |
| `studio-ui/src/useManualDrive.ts`, `useGamepad.ts` | Keys, the handle and game controllers, sent to the daemon as pose goals |
| `studio-ui/src/tool.ts`, `format.ts` | What the head and the things in the scene are called, in words |
| `studio-ui/src/simClient.ts`, `types.ts` | RPC client and payload types |
