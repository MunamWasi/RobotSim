"""The guide to writing scenarios, as text.

One source for three readers: an AI agent (the MCP server hands it out),
a person at the command line (``robotsim guide``), and the docs
(``docs/SCENARIOS.md`` is this text; a test keeps the two the same and
checks that every example in it loads).
"""
from __future__ import annotations

GUIDE = r"""# Writing RobotSim scenarios

A scenario is one JSON object. It says which robot is used, what is on the
table, and what has to be true at the end. Scenario files live in the
`scenarios/` folder of the project; Studio lists them under "Your scenarios"
and reads a file again on every Reset.

## The loop

1. Look up what exists: `catalog`, then `catalog <name>` for the settings of
   one object type, tool head, goal or material.
2. Write the scenario.
3. `validate` it. Every problem names the place (`objects[2].size`), says what
   is wrong and what to write instead. Fix every error and read the warnings.
4. `check` it with `solve`. It is built in the simulator, so you learn what
   only physics shows: what slid or fell when the world was let go, what the
   arm cannot reach, and whether the built-in autopilot completes the task.
5. `render` it and look at the picture.
6. `save` it under a name.

## Units and the world

- Metres, kilograms, seconds, newtons. Angles are in degrees.
- The robot's base is at x = 0, y = 0. x points forward, y to the robot's
  left, z up. The table top is at z = 0.42 and spans x -0.30 to 1.20 and
  y -0.60 to 0.60.
- With the tool pointing down, every arm reaches x 0.25 to 0.75 for |y| up to
  0.25, x 0.20 to 0.70 at |y| = 0.35 and x 0.20 to 0.65 at |y| = 0.45. Keep
  what the robot has to handle inside that.
- The stock gripper opens 12.4 cm and presses with 20 N per finger. What it
  carries depends on how well the object grips its pads: about 2.4 kg of
  plastic, 3.1 kg of steel or 4.3 kg of rubber. The suction cup pulls with
  40 N (about 4 kg on a smooth, airtight top) and the magnet with 60 N
  (about 5.8 kg of steel lying flat against it). Plan for 85% of those
  figures: a load at the limit slips when the arm speeds up. `check` reports
  what a design holds, and the validator warns when a goal needs the head to
  carry something it cannot.

## A complete scenario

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

Top-level keys: `name`, `description`, `instruction` (what an agent is told;
written from the goals when left out), `robot`, `world`, `materials`,
`objects`, `goals`, `keep`, `time_limit` (seconds, default 60), `hold`
(seconds every goal has to stay true, default 0.5), `notes`.

## The robot

```json
{"robot": {
  "arm": "ur5_like",
  "head": {"type": "gripper", "opening": 0.2, "force": 60},
  "strength": 1.5,
  "speed": 0.5,
  "joints": {"2": {"range": [-90, 10], "max_torque": 60, "max_speed": 120}}
}}
```

- `arm`: `six_axis_arm` or `ur5_like`. Leave it out to let the user choose.
- `head`: a name, or an object with the head's own settings.
  - `gripper`: two fingers that hold by friction. `opening`, `finger_length`,
    `force` (N per finger), `pads` (a material).
  - `suction`: a vacuum cup for flat, smooth tops. `cup_radius`, `force`.
    Rough or porous materials seal badly; a ball does not seal at all.
  - `magnet`: lifts steel, several pieces at once. `radius`, `force`, `reach`.
  - `welder`: a torch that fuses two steel or two aluminium parts along the
    seam where they touch.
  - `pusher`: a rod for pushing, pressing buttons, flipping levers and
    knocking things over.
- `strength` and `speed` scale the torque and speed limit of every joint.
- `joints` sets one joint at a time, by number ("1" is the base). A `range`
  can narrow the built range, not widen it.

## The world

```json
{"world": {"gravity": "moon", "table": "steel"}}
```

`gravity` is `earth`, `moon`, `mars`, `jupiter`, `zero`, a number in m/s2, or
a vector. `table` is the material of the table top.

## Materials

Every object is made of a material, which sets its weight (from its volume),
how it slides and bounces, and whether a magnet, a suction cup or a torch
works on it. Built in: `steel`, `aluminium`, `copper`, `lead`, `wood`,
`plastic`, `rubber`, `foam`, `cardboard`, `glass`, `concrete`, `ice`,
`laminate`, and the metals hardware is made of: `zinc_plated_steel`,
`galvanized_steel`, `black_oxide_steel` (a magnet takes these three),
`stainless_steel`, `brass`, `bronze` and `nylon` (a magnet does not).
Friction between two things is the product of their two values.

Define your own from an existing one:

```json
{"materials": {"teflon": {"like": "plastic", "friction": 0.08, "density": 2200}}}
```

Settings: `like`, `density` (kg/m3), `friction`, `restitution` (0 to 1),
`rolling`, `magnetic`, `seal` (0 to 1, how well a suction cup holds),
`weldable`, `color`.

## Objects

Each entry has a `type` from the catalog, a place, and the type's own
settings:

```json
{"type": "box", "name": "parcel", "size": [0.16, 0.12, 0.08], "material": "cardboard", "at": [0.45, -0.1], "yaw": 30}
```

Where it goes (use one):

- `"at": [x, y]` stands it on the table there (or on a mat that lies there).
- `"at": [x, y, z]` puts its centre exactly there. It falls if nothing is
  under it.
- `"at": "random"` or `"at": {"x": [0.40, 0.60], "y": [-0.2, 0.2]}` picks a
  free spot, a different one for every seed.
- `"on": "shelf"` stands it on top of another object; `"offset": [dx, dy]`
  moves it from the middle.
- `"in": "crate"` puts it inside a container. Several things in one container
  are laid out in rows.
- `"contents": [ ... ]` on a container lists objects that start inside it.
- Nothing at all: a random free spot in the middle of the table.

Settings every object takes: `name`, `material`, `color` (a name or
`[r, g, b]`), `mass` (overrides the weight worked out from the material),
`friction`, `restitution`, `fixed` (true bolts it in place), `yaw` (degrees,
or `"random"`), `rotation` (`[roll, pitch, yaw]`, to lay something on its
side), `count` (make several) with `step` (`[dx, dy]` between them), `note`.

Names: lower-case letters, digits and `_`. An object without a name is
called after its type (`bin`), or `bolt1`, `bolt2`, ... when there are
several. A named object with `count` 3 becomes `name1` to `name3`.

Object types, by group (ask the catalog for the settings of each):

- Basic shapes: `box` (solid, or `hollow` with a `lid` and `contents`),
  `ball`, `cylinder`, `capsule`, `wedge`, `cone`, `prism`, `compound`.
- Containers: `bin`, `crate`, `tray`, `cup`, `tube`, `ring`.
- Surfaces and structures: `platform`, `shelf`, `ramp`, `chute`, `wall`,
  `mat`, `post`, `hole_plate`.
- Fixtures with moving parts: `drawer`, `door`, `button`, `lever`.
- Hand tools: `hammer`, `mallet`, `wrench`, `screwdriver`, `hex_key`,
  `combination_wrench`, `adjustable_wrench`, `ratchet`, `drive_socket`,
  `nut_driver`, `pliers`, `ruler`, `thread_gauge`, `driver_bit`, `drill_bit`.
- Fasteners, in real sizes (see below): bolts `hex_bolt`, `carriage_bolt`,
  `lag_bolt`, `flange_bolt`, `socket_screw`, `shoulder_bolt`, `eye_bolt`,
  `eye_lag`, `screw_eye`, `u_bolt`, `j_bolt`, `elevator_bolt`, `sex_bolt`,
  `mating_screw`, `hanger_bolt`, `threaded_rod`; screws `machine_screw`,
  `thread_cutting_screw`, `sheet_metal_screw`, `self_drilling_screw`,
  `wood_screw`, `set_screw`; nuts `hex_nut`, `square_nut`, `wing_nut`,
  `cap_nut`, `tee_nut`, `coupling_nut`; washers `flat_washer`, `lock_washer`,
  `square_washer`, `finishing_washer`, `dock_washer`, `ogee_washer`,
  `sealing_washer`; and `spacer`, `dowel_pin`, `s_hook`, `hitch_pin_clip`.
- Parts and everyday objects: `bolt`, `nut`, `washer`, `plate`, `bar`,
  `bracket`, `brick`, `plank`, `domino`, `can`, `bottle`, `peg`, `puck`,
  `weight`, `pallet`.
- Markers: `zone` (a coloured patch on the table that goals can name).

A `drawer` and a `door` open towards -x, which is towards the robot when
`yaw` is 0. `"yaw": 90` turns the front to face -y, the side Studio's camera
looks from, so a person watching can see the handle and what is inside.

### Fasteners and tools in real sizes

A fastener takes its size as text, the way it is sold, and works out its
head, thread, hole and weight from the standard tables:

```json
{"robotsim": "0.4", "name": "Nut and washer to the tray", "robot": {"head": "magnet"},
 "objects": [
   {"type": "hex_bolt", "size": "M8", "length": "40 mm", "at": [0.50, 0.12]},
   {"type": "hex_nut", "size": "M8", "at": [0.42, 0.0]},
   {"type": "flat_washer", "size": "M8", "at": [0.42, 0.10]},
   {"type": "wood_screw", "size": "#8", "length": "1-1/2 in", "head": "flat", "drive": "phillips", "at": [0.60, 0.12]},
   {"type": "combination_wrench", "size": "13 mm", "at": [0.55, 0.22]},
   {"type": "tray", "at": [0.55, -0.15]}],
 "goals": [{"type": "inside", "object": "hex_nut", "container": "tray"},
           {"type": "inside", "object": "flat_washer", "container": "tray"}]}
```

- Sizes: metric `"M8"` (coarse) or `"M8x1.0"`; inch `"1/4-20"`, `"1/2"`
  (coarse when no pitch is given); screw gauges `"#8"`, `"#10-32"`. A length
  or a wrench opening is metres as a number, or text with a unit: `"40 mm"`,
  `"1-1/2 in"`.
- The catalog answers a size as well as a type: `catalog M8` gives the head,
  nut, washer, wrench, bit and hex key that go with the thread, and
  `catalog sizes` lists every size there is.
- A check reports what each part came out as (`what`, `details`): its
  thread, length, the wrench or bit it takes.
- Parts that belong together fit: a nut or a washer let go over a bolt of
  its size slides down the shank and rests on the head, and the arm can put
  it there (goal `on`, with the bolt as the `support`; `"fixed": true` keeps
  the bolt standing). A tool given the same size is the one for the head.
  Threads are drawn, not simulated: nothing is tightened, and a nut needs
  the aim a real one needs, a sixth of a millimetre for an M8.
- Dimensions are the nominal ones of the standards (ASME inch series, ISO
  metric), good for building scenes and not for inspection.
- Small hardware is hard to hold, as it is on a bench. The gripper takes
  what stands at least about 8 mm above the table where its fingers close,
  and the check warns below that and refuses what the fingers cannot hold
  (flat washers, parts thinner than 2.3 mm). A magnet takes steel hardware
  of any size, down to an M1.6 nut; stainless steel, brass and nylon do not
  stick to it. Small parts have no flat face for the stock suction cup.

A shape of your own is a `compound`: pieces that move as one, each with its
own material.

```json
{"type": "compound", "name": "bracket", "material": "steel", "at": [0.5, 0.1],
 "pieces": [
   {"shape": "box", "size": [0.10, 0.03, 0.01]},
   {"shape": "box", "size": [0.01, 0.03, 0.06], "at": [0.045, 0, 0.035]}
 ]}
```

## Goals

`goals` is a list; the task is done when all of them are true at the same
time and have stayed true for `hold` seconds.

| type | true when | example |
|---|---|---|
| `inside` | an object is in a container and let go | `{"type": "inside", "object": "bolt*", "container": "bin"}` |
| `on` | an object rests on another (or on `table`) and is let go; a nut or a washer is on a bolt that passes through it | `{"type": "on", "object": "cube", "support": "platform"}` |
| `at` | an object lies at a position | `{"type": "at", "object": "puck", "position": [0.6, 0.1], "tolerance": 0.04}` |
| `in_zone` | an object lies on a zone marker | `{"type": "in_zone", "object": "cube", "zone": "goal"}` |
| `stacked` | objects stand on one another, bottom first | `{"type": "stacked", "objects": ["a", "b", "c"]}` |
| `lifted` | the head holds an object clear of the table | `{"type": "lifted", "object": "weight", "height": 0.15}` |
| `held` | the head holds an object | `{"type": "held", "object": "wrench"}` |
| `upright` | an object stands within 20 degrees of straight up | `{"type": "upright", "object": "bottle"}` |
| `toppled` | an object has fallen over | `{"type": "toppled", "object": "domino*"}` |
| `joint` | a fixture's moving part is where you want it | `{"type": "joint", "object": "cabinet", "state": "open"}` |
| `pressed` | a button has been pushed down | `{"type": "pressed", "object": "button"}` |
| `welded` | two parts are fused along their seam | `{"type": "welded", "objects": ["plate_a", "plate_b"], "coverage": 0.9}` |
| `reached` | the tool is at an object or a point | `{"type": "reached", "position": [0.5, 0.2, 0.7]}` |
| `any` | at least one of several goals is true | `{"type": "any", "of": [ ... ]}` |
| `not` | a goal is not true | `{"type": "not", "goal": { ... }}` |

`bolt*` in an object name means every object whose name starts with `bolt`.

A `joint` goal takes `state` (`open` or `closed` for a drawer or a door, `on`
or `off` for a lever), or `value`, `at_least`, `at_most` (metres for a slide,
degrees for a hinge).

## Rules

`keep` is a list of goals that have to stay true the whole time. The episode
ends as failed the moment one is broken.

```json
{"keep": [
  {"type": "upright", "object": "bottle"},
  {"type": "not", "goal": {"type": "inside", "object": "alu", "container": "steel_bin"}}
]}
```

## What the built-in autopilot can do

`check` with `solve` runs it. It works from straight above, one goal at a
time.

- Carrying (`inside`, `on`, `at`, `in_zone`, `stacked`, `lifted`, `held`)
  needs a head that can hold the object: a gripper for things narrower than
  its opening, a suction cup for flat tops, a magnet for steel.
- Opening a drawer or a door takes a gripper. Any head but suction pushes a
  drawer shut, presses a button and flips a lever.
- `toppled` takes a pusher or a gripper; `at` and `in_zone` also work by
  pushing with a pusher; `welded` takes the welder.
- Containers are filled from above, so a box with a lid cannot be filled.

A scenario the autopilot cannot do can still be right: a person can drive it
by hand or with a game controller, and an agent can control the arm itself.
`check` says which goal has no plan and why.

## Reading what `check` says

- `errors` and `warnings`: as from `validate` (`path`, `message`, `hint`),
  plus what only the simulator shows. One mistake gives one message.
- `robot`: the arm and head used and what they hold. `payload_kg` is the
  smaller of what the head holds (`holds`) and what the arm's motors hold
  still where the arm rests (`arm_kg`). `arm_kg_least` is what they hold at
  the far edge of its reach, stretched out and low, where the arm does worst.
- `objects`: every object with its `material`, `mass` and the `position` it
  came to rest at once the world was let go. Extra fields say what went
  wrong: `overlaps` (it was put where something else is), `moved` (it slid,
  fell or tipped over), `problem` (it fell off the table), `reach` false
  (the arm cannot get above it) and `hold` (why the head cannot carry it).
- `goals`: each goal as a sentence, whether it is `met` at the start and how
  far off it is.
- `autopilot`: whether the built-in autopilot has a plan, and the `reason`
  when it has none.
- `solve`, when asked for: `success`, the simulated `time`, the `steps`
  taken, each goal at the end, the final `positions` and, after a failure,
  a `message` such as "dropped plate on the way".

Objects are judged where they come to rest, not where the file put them, and
reach is shorter high up: something on a tall stand far from the base can be
within x 0.25 to 0.75 and still out of reach. `check` says so.

## Common mistakes

- Centimetres or millimetres where metres are meant. The validator says so.
- Two things in the same place. `check` reports what was pushed aside.
- Something the head cannot hold: a ball under a suction cup, plastic under a
  magnet, a box wider than the gripper opens.
- A target out of reach. Stay within x 0.25 to 0.75.
- A goal that is already true at the start.
"""



# ------------------------------------------------------- the catalog as a page --
def _cell(value) -> str:
    import json
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value)
    return text.replace("|", "\\|")


def _settings_table(params) -> list:
    import json
    rows = ["| setting | default | range | what it does |", "|---|---|---|---|"]
    for q in params:
        unit = f" {q['unit']}" if q.get("unit") else ""
        if q.get("min") is not None and q.get("max") is not None:
            span = f"{q['min']:g} to {q['max']:g}{unit}"
        elif q.get("choices"):
            span = ", ".join(f"`{c}`" for c in q["choices"])
        else:
            span = {"boolean": "true or false", "material": "a material", "color": "a colour"}.get(q["kind"], "")
        default = "" if q.get("default") is None else f"`{json.dumps(q['default'])}`"
        rows.append(f"| `{q['name']}` | {default} | {span} | {_cell(q.get('help', ''))} |")
    return rows


def catalog_page() -> str:
    """The whole catalog as one Markdown page. ``docs/CATALOG.md`` is this text, and a test keeps it so."""
    import json

    from . import sdk
    data = sdk.catalog()
    out = [
        "# RobotSim catalog",
        "",
        "Everything a scenario can be made of: object types, materials, tool heads and goals, each with",
        "its settings. This page is written from the code (`python scripts/build_docs.py`), so it is",
        "always what the simulator accepts. `./run catalog <name>` prints one entry, and",
        "[SCENARIOS.md](SCENARIOS.md) explains how to put them together.",
        "",
        f"Units are {data['units']}. The table top is at z = {data['table']['top']:g} and spans",
        f"x {data['table']['x'][0]:g} to {data['table']['x'][1]:g} and y {data['table']['y'][0]:g} to "
        f"{data['table']['y'][1]:g}.",
        "",
        "## Objects",
        "",
        "Every object also takes `name`, `material`, `color`, `mass`, `friction`, `restitution`, `fixed`,",
        "a place (`at`, `on` or `in`, with `offset`), `yaw`, `rotation`, `count` with `step`, `contents`",
        "and `note`. What an object weighs is worked out from its material and its volume unless `mass`",
        "is given.",
        "",
    ]
    for group in data["objects"]:
        out += [f"### {group['title']}", ""]
        for entry in group["types"]:
            item = sdk.describe(entry["type"])
            fixed = "fixed in place" if item["fixed"] else "movable"
            out += [f"#### `{item['type']}`", "", item["summary"], "",
                    f"Made of {item['material']} unless you say otherwise, {fixed}.", ""]
            if item["params"]:
                out += _settings_table(item["params"]) + [""]
            if item.get("notes"):
                out += [item["notes"], ""]
            out += ["```json", json.dumps(item["example"]), "```", ""]
    out += [
        "## Materials",
        "",
        "Friction between two things is the product of their two values, and so is the bounce.",
        "`seal` is how well a suction cup holds on it, from 0 to 1.",
        "",
        "| material | density kg/m3 | friction | bounce | rolling | magnetic | seal | weldable | |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in data["materials"]:
        out.append(f"| `{m['key']}` | {m['density']:g} | {m['friction']:g} | {m['restitution']:g} | "
                   f"{m['rolling']:g} | {'yes' if m['magnetic'] else ''} | {m['seal']:g} | "
                   f"{'yes' if m['weldable'] else ''} | {_cell(m.get('note', ''))} |")
    out += ["", "## Tool heads", ""]
    for head in data["heads"]:
        out += [f"### `{head['type']}`", "", head["summary"], ""]
        if head["params"]:
            out += _settings_table(head["params"]) + [""]
    out += ["## Goals", "", "The same types serve as rules under `keep`.", ""]
    for goal in data["goals"]:
        out += [f"### `{goal['type']}`", "", goal["summary"], "",
                "| field | | what it is |", "|---|---|---|"]
        for f in goal["fields"]:
            need = "required" if f["required"] else (
                f"default `{json.dumps(f['default'])}`" if f.get("default") is not None else "optional")
            out.append(f"| `{f['name']}` | {need} | {_cell(f.get('help', ''))} |")
        out += ["", "```json", json.dumps(goal["example"]), "```", ""]
    out += [
        "## Arms, gravity and colours",
        "",
        "Arms: " + ", ".join(f"`{a['arm']}` ({a['title']})" for a in data["arms"]) + ".",
        "",
        "Gravity by name: " + ", ".join(f"`{g}`" for g in data["gravity"])
        + ". A number (m/s2, pulling down) or a vector works too.",
        "",
        "Colours by name: " + ", ".join(f"`{c}`" for c in data["colors"]) + ". `\"#rrggbb\"` and `[r, g, b]` "
        "from 0 to 1 work too.",
    ]
    return "\n".join(out) + "\n"


__all__ = ("GUIDE", "catalog_page")
