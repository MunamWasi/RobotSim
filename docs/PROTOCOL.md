# Daemon protocol

The daemon (`python -m robotsim.daemon`, default `ws://127.0.0.1:8765`) speaks a small
JSON-RPC dialect over WebSocket. Each connection gets its own simulator, stepped
continuously at 240 Hz. This is protocol version `0.5` (0.5 added what the scenario
builder in Studio uses: `sim.scenario.read`, `sim.scenario.write`, `sim.scenario.check`,
`sim.catalog.sizes` and `full` on `sim.catalog.get`).

Request: `{"id": 1, "method": "sim.reset", "params": {"seed": 0}}`
Reply: `{"id": 1, "result": {...}}` or `{"id": 1, "error": {"code": -32602, "message": "..."}}`

| Method | Params | Result |
| --- | --- | --- |
| `sim.hello` | | `protocol_version`, `engine`, `capabilities` (`modes`, `heads`, `camera_views`, `scenarios`, ...) |
| `sim.robots.list` | | `robots: [{key, display_name}]` |
| `sim.scenarios.list` | | `scenarios: [entry]`, `groups`, `user_group`, `user_dir` (see "Scenarios") |
| `sim.scenario.validate` | `scenario` (an object) or `key` | `ok`, `errors`, `warnings`: each `{path, level, message, hint}` |
| `sim.scenario.read` | `key` | `key`, `scenario` (the JSON as written), `editable` (true for `my/...`), `file`, `outline`, `errors`, `warnings`. By key only, never by path. Errors: -32011 no such scenario, -32010 the file is not JSON |
| `sim.scenario.write` | `name`, `scenario`, `overwrite` (default true) | Checks the scenario and writes `<name>.json` to the scenarios folder: `ok: true`, `key`, `file`, `warnings`, `outline`. With mistakes nothing is written: `ok: false`, `errors`, `warnings`. Errors: -32012 the name is taken and `overwrite` is false, -32013 the file could not be written |
| `sim.scenario.check` | `scenario` (an object) or `key`; `robot_key`, `seed` (optional) | What `./run check` reports: `ok`, `errors`, `warnings` (what falls, tips, is out of reach or cannot be held), `objects`, and `autopilot: {available, reason}`. Built in a simulator of its own: the world of the connection is not touched |
| `sim.catalog.get` | `name` (optional), `full` (optional) | Without a name: `objects`, `materials`, `heads`, `goals`, `arms`, `gravity`, `colors`, `table`, `reach`; with `full: true` also `types`, every object type with all of its settings. With a name: every setting of that object type, head, goal or material |
| `sim.catalog.sizes` | `type` | `type`, `sizes: {setting: [sizes, smallest first]}` for each setting of that type that takes a real size (`M8`, `1/4`, `#8`). Empty for a type without one |
| `sim.agents.list` | | `agents: [file names]`, `agents_dir` |
| `sim.reset` | `seed`, `robot_key`, `scenario`, `spec`, `head` (all optional) | `obs`, `info: {seed, robot_key, scenario, head, head_override}` |
| `sim.robot.info` | | `dof`, `joint_names`, `joint_lower`, `joint_upper`, `joints`, `home_joint_positions`, `tool_floor`, `head`, `heads`, `payload`, `task`, `has_autopilot`, `autopilot_note`, `gravity`, `table_material`, ... |
| `sim.state.get` | `poses: bool` (optional) | `obs`, `reward`, `done`, `info` (latest tick), `control`, `manual`, `result`, `session`, `scene_version`, `welds_version`, `scenarios_version`, `scenario_changed`, and `poses` if asked |
| `sim.scene.get` | | `bodies`, `head`, `ee_link`, `camera_link`, `camera_fov`, `tool_links`, `table_top`, `gripper_max_opening`, `up`, `units`, `scene_version` |
| `sim.welds.get` | | `version`, `seams`, `beads`, `good_speed`, `max_speed` |
| `sim.control.set` | `mode`, `enabled`, `agent`, `control_hz` (all optional) | `ok`, `control` |
| `sim.control.step_once` | | `ok` (move a paused run on by one step) |
| `sim.target.pose` | `position`, and `yaw` or `orientation`; `jog` | `ok`, `reachable`, `clamped`, `limit`, `adjusted`, `guided`, `position`, `yaw`, `joint_positions` |
| `sim.target.above` | `name` | as `sim.target.pose`, plus `spot` and `legs` |
| `sim.approach.get` | `name` | `name`, `position`, `top`, `yaw`, `grip`, `hang` |
| `sim.target.set` | `joint_positions` | `ok`, `clamped`, `joint_positions` |
| `sim.tool.set` | `on: bool` | `ok`, `on`, `switch`, `head` |
| `sim.gripper.set` | `open: bool` or `opening: 0..1` | `ok`, `open`, `opening` |
| `sim.ik` | `target_pos`, and `yaw`, `target_orn` or `aim_at`; `elbow`, `wrist` | `joint_positions`, `reachable`, `position_error`, `orientation_error` |
| `sim.camera.get` | `view`, `width`, `height` | `png_base64`, `view`, `width`, `height` |
| `sim.close` | | `ok`, then the connection ends |

Call `sim.reset` before anything that needs a robot. Methods that need one return error
`-32001` otherwise.

## Scenarios

`sim.reset` loads a scenario. `scenario` is the key of a bundled one (`sort_bolts`), of a
file in the scenarios folder (`my/<name>`), or a path. `spec` is a whole scenario as data,
with no file. `head` mounts another tool head than the scenario's own (`gripper`,
`suction`, `magnet`, `welder`, `pusher`) and `null` goes back to the scenario's; left
out, a head that was chosen stays for as long as the scenario does. A reset with no
`scenario` keeps the loaded one and reads its file again.

A scenario with errors is not loaded: the reply is error `-32010` and `error.data.problems`
lists them, each `{path, level, message, hint}`. The world that was loaded stays as it was.

Each entry of `sim.scenarios.list` has `key`, `display_name`, `group`, `description`,
`instruction`, `head`, `arm`, `goals` and `rules` (sentences), `objects` (a count),
`time_limit`, `max_steps`, `autopilot` (whether the built-in one has a plan), `source`
(`built-in` for the three basic tasks, `library`, or `file` for one in the scenarios
folder), `file`, and `ok` with `problems` for a file that does not load. `user_dir` is the scenarios folder and `user_group` the name its entries are
listed under.

Two fields of `sim.state.get` follow that folder. `scenarios_version` changes whenever a
file in it is added, edited or removed: fetch the list again. `scenario_changed` is true
once the loaded scenario's own file has been edited: a `sim.reset` loads the new version.

`outline` (from `sim.scenario.read` and `sim.scenario.write`) says where each object of the
scenario is written: `[{"name": "nut", "type": "hex_nut", "path": "objects[2]"}]`. An
entry with `count` gives one row for each object it makes, all with the same path, and an
object packed in a container has a path like `objects[1].contents[0]`.

## Modes and runs

`mode` is one of:

- `auto`: the scenario's built-in controller (Studio calls it the autopilot). `pick_place`
  is accepted as an older name for it.
- `agent`: an agent file. Pass `agent` as a file name from `sim.agents.list`; paths are
  rejected.
- `manual`: the client drives the tool. See the next section.
- `follow_cube_aim`: hover over the cube and keep pointing at it (a demo).

In `auto` and `agent` mode, `enabled: true` starts a run and `enabled: false` pauses it;
enabling again resumes the same run. Changing the mode, the agent, or resetting ends it.
Steps are counted only while something is driving the arm: a running controller, or in
manual mode from the first move until the task is done.

**A paused run is frozen.** Nothing moves and no time passes until it is resumed, so a
row of dominoes paused mid-fall stays mid-fall. `sim.control.step_once` moves it on by
exactly one step. Before a run starts and after it ends the world is live: the arm holds
still and loose things settle.

**How often the driver is asked.** An agent file is called on every simulator step
(240 a second) and its action is applied as `env.step` applies it, `"tool"` and
`"gripper"` alike, so a run watched through the daemon is the run `robotsim.bench`
scores. `control_hz` (1 to 240, default 120) is how often the autopilot computes a new
command. Manual mode always runs at 120.

The daemon ends a run itself. When the scenario reports `done`, `result` becomes
`{"success": bool, "steps": int, "message": str}` and control switches off (the autopilot
first backs the tool away from what it put down). `result` is `null` until then and is
cleared by a reset or a new run. A failed run says why in `message`: "could not get above
parcel: it is out of reach", "dropped plate on the way", "Ran out of steps before
finishing".

`control` is `{"enabled", "mode", "agent", "run_active", "phase", "phases", "activity"}`.
`run_active` stays true while a run is paused. `phase` and `phases` name the autopilot's
current step and all of its steps; `activity` says what it is doing right now in words
("Carrying bolt2 to bin").

## Manual mode

Manual mode is always live: there is nothing to start. The arm holds still until one of
these arrives.

- `sim.target.pose {"position": [x, y, z], "yaw": radians}` sends the tool centre point
  to a world position with the tool pointing straight down and turned to `yaw`. Pass
  `orientation` (a quaternion) instead of `yaw` for any other attitude. The tool travels
  there in a straight line at up to 0.45 m/s, so a client can send a new goal on every
  mouse move. `jog: true` marks a request as one of a stream from a held key or stick:
  the goal is then kept a short way ahead of the tool, so the arm stops soon after the
  stream does.
  The reply says what the arm will do:
  - `reachable` is false when the arm cannot make the pose. It then goes to the closest
    pose it can, and `position` / `yaw` give that pose.
  - `clamped` is true when the goal was pulled back inside a limit, and `limit` names it:
    `"floor"` (the lowest the tool may go), `"ceiling"`, `"column"` (the robot's own
    base), `"blocked"` (further into something it is stopped against) or `"resting"`
    (lower than where the thing it carries has been set down).
  - `adjusted` is true when the goal was moved for a reason that is no limit of the arm:
    onto the path of a handle it holds (`guided` is then true as well), onto the seam it
    is welding, no lower than where a thing it has just taken hold of stands, or no
    further ahead than a held key allows.
  Outside manual mode the call fails with `-32003`.
- `sim.target.above {"name": "hammer"}` sends the tool to hover over the place where the
  mounted head takes hold of that thing: the handle of a hammer or a drawer, the start of
  a seam. It goes straight up until clear of everything on the table, across, and down.
  `spot` is the place (as `sim.approach.get` gives it) and `legs` how many straight
  moves the trip has. `sim.approach.get` only answers the question: `position` is where
  the tool centre is when the head takes hold, `top` how high the thing stands, `yaw`
  the heading to turn to (`null` when the head does not care), `grip` the name of the
  place when it is not the middle, and `hang` how far the load now carried reaches below
  the tool.
- `sim.target.set {"joint_positions": [...]}` moves joint by joint instead, at up to
  1.2 rad/s. The reply's `joint_positions` are the angles the arm will go to: the
  request cut to the joint limits and to the same stops (`clamped` says whether anything
  was cut). Outside manual mode the call fails with `-32003`.
- `sim.tool.set {"on": true}` is the head's one switch, whatever is mounted: close the
  gripper, draw a vacuum, power the magnet, strike the arc. The pusher has none
  (`switch` is false). What the head then actually does is in `obs.tool`.
- `sim.gripper.set {"open": false}` is the older form of the same switch; `opening` sets
  a gripper's fingers to any gap from 0 (closed) to 1 (open).

`manual` in `sim.state.get` is `{"engaged", "reachable", "goal_position", "goal_yaw",
"joint_goal", "blocked", "blocked_at_end", "resting", "resting_on", "held_on", "guided",
"at_handle", "gripper", "tool_on"}`.

**Protective stop.** If a hand-driven move presses the arm against the table or an object
with more than 40 N for 25 ms (160 N for 8 ms), the arm stops, returns to where it was
just before the contact, and `manual.blocked` names the body it hit (`"table"`,
`"cube"`, ...). The back-off finishes before any new goal is followed. While blocked,
the arm may leave or slide along the obstacle but will not carry on the way it was
going: pose goals are cut back to where it came to rest, joint goals joint by joint, and
the replies say `clamped`. So the same request repeated sixty times a second, a held key,
is one stop and then stillness. The flag clears once the tool has moved 3 cm away from
where it came to rest. Squeezing an object between the fingers never trips the stop: the
force is worked out from what the object passes on to its surroundings, and a grip passes
on nothing but the object's weight. A push that arrives through a held object (the object
pressed against something) stops the arm at 10 N, and `blocked` then names what the
object is pressed against. `blocked_at_end` is true when the stop is a moving part at the
end of its travel (a button pressed home, a drawer fully open), which is no collision.

**Set-down.** An object counts as carried once the head has lifted it clear of
everything. When a carried object is lowered, the daemon watches the gap between it and
whatever is under it, stops the arm just before they meet and places the object a tenth
of a millimetre above its support, so nothing is pressed. From then on `manual.resting`
is the object's name and `manual.resting_on` what it rests on (`"table"`, another
object's name); both are `null` until the object is actually down. While it rests, goals
that would take the tool lower are cut back (`clamped`, `limit: "resting"`), sideways
moves slide the object along, and the state ends when the object is lifted again or let
go. An object the fingers closed on while it sat on the table is held, not resting,
until it has been lifted. `held_on` names what a thing just taken by a suction cup or a
magnet still stands on.

**Drawers and doors.** When the gripper closes on the handle of a drawer or a door, the
hand follows the handle: along the slide for a drawer, around the hinge for a door.
`manual.guided` is then `{"object", "part", "kind", "value", "lower", "upper"}` (where
it is along its travel, in metres or radians, and the ends of that travel), and pose
goals are answered with where the handle can go. `at_handle` names
the drawer or door whose handle the open fingers have come down to.

A scenario can still complete in manual mode: `result` is set when its goals are met.

## State

- `obs` fields: `t`, `time`, `joint_positions`, `joint_velocities`, `ee_position`,
  `ee_orientation`, `objects` and `object_orientations` (by name), `joints` (the moving
  parts of fixtures, by object name), `goals`, `tool`, `gripper` (the command, 1 open),
  `gripper_opening` (measured gap, metres), `grip_force` (newtons), `grasped`,
  `grasped_object`, and for the three basic tasks `cube_position`, `cube_orientation`,
  `target_position`, `target_yaw`. `ee_*` is the tool centre point: between the finger
  pads of a gripper, the face of a cup or a magnet, the tip of a torch or a rod.
- `goals` is a list of `{type, text, met, detail}`: each goal as a sentence, whether it
  is true now, and how far off it is ("15.5 cm outside").
- `tool` is `{type, on, holding, note, ...}`: what the head measures. `holding` is the
  name of what it holds, or `null`; `note` says why it holds nothing when it is on
  ("it is made of wood, which a magnet does not attract"). A gripper adds `opening` and
  `asked_opening` (the gap between the pads and the gap it was told to make, metres),
  `max_opening`, `force`, and `moving`: `"closing"` or `"opening"` while the fingers
  travel, `""` once they are still or where they were told to be.
- `grasped` is true only while the head really holds something: both fingers pushed
  apart by the same object with at least 1 N each, a cup sealed on it, a magnet carrying
  it. Nothing is ever attached to the hand.
- `info` carries `success`, `goals_met`, `goals_total`, `table_contact`, `phase` in
  `auto` mode, `broken_rule` when a `keep` rule was broken, and `error` if the last tick
  failed (for example an agent that raised). An agent error also ends the run.

## Scene

`sim.scene.get` describes what to draw. Each body has `id`, `name`, `kind` (`robot`,
`table`, `object` or `target`) and `links`; each link has `name` and `shapes`. A shape has
a `type` with its sizes, a `position` and `orientation` (xyzw) relative to its link,
`rgba`, and a `look` (`roughness`, `metalness`, `opacity`) taken from its material:

| type | sizes |
| --- | --- |
| `box` | `extents` (full size) |
| `sphere` | `radius` |
| `cylinder`, `capsule`, `cone` | `radius`, `length` (along local Z) |
| `tube` | `radius`, `inner_radius`, `length` |
| `prism` | `radius`, `length`, `sides` |
| `mesh` | `vertices`, `indices` |

An object also carries what a person would want to know about it: `type` and `title`,
`material`, `mass` (kg), `size`, `static`, and `hold`: whether the mounted head can pick
it up. `hold.ok` is the verdict, `hold.why` the reason when it cannot ("It weighs 5.30 kg
and the pads can hold about 3.14 kg of steel."), `hold.share` the part of the head's
limit the thing uses up, `hold.carry` whether that leaves enough to carry it about (85%
or less), and `hold.doubt` a warning when it does not.

`sim.state.get` with `poses: true` adds `poses`: body id to a list of
`[x, y, z, qx, qy, qz, qw]`, one per link in the same order, base first. The fingers are
real links, so drawing every link at its pose shows the head exactly as the physics has
it. Fetch the scene again whenever `scene_version` changes (every reset).

Other fields: `head` describes the mounted head; `ee_link` is the tool centre point's
link; `tool_links` are the flange and everything mounted on it (Studio lets you take hold
of those); `camera_link` is the wrist camera's optical frame (+Z forward, +X right, +Y
down) and `camera_fov` its vertical field of view in degrees.

`sim.welds.get` describes the seams of a welding scenario: each has `between` (the two
parts), `path`, `length`, `fused_length`, `coverage` (0 to 1) and `cells` with `fused`
(which stretches are done); `beads` are the weld beads laid so far. Fetch it again when
`welds_version` in the state changes. `good_speed` is a comfortable torch speed for a
sound weld and `max_speed` the fastest pass that still fuses (m/s).

`sim.camera.get` renders with PyBullet's software renderer. It is there for agents and
scripts that need pixels; Studio draws the scene itself with WebGL.

## Errors

`-32700` bad JSON, `-32600` bad request, `-32601` unknown method, `-32602` bad params,
`-32000` server error, `-32001` no robot, `-32002` no state yet, `-32003` wrong mode,
`-32010` the scenario has problems (`error.data.problems`).
