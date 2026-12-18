# RobotSim catalog

Everything a scenario can be made of: object types, materials, tool heads and goals, each with
its settings. This page is written from the code (`python scripts/build_docs.py`), so it is
always what the simulator accepts. `./run catalog <name>` prints one entry, and
[SCENARIOS.md](SCENARIOS.md) explains how to put them together.

Units are metres, kilograms, seconds, newtons; angles in degrees. The table top is at z = 0.42 and spans
x -0.3 to 1.2 and y -0.6 to 0.6.

## Objects

Every object also takes `name`, `material`, `color`, `mass`, `friction`, `restitution`, `fixed`,
a place (`at`, `on` or `in`, with `offset`), `yaw`, `rotation`, `count` with `step`, `contents`
and `note`. What an object weighs is worked out from its material and its volume unless `mass`
is given.

### Basic shapes

#### `box`

A block. Solid by default; hollow makes an open box that holds things, and a lid closes it.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.08, 0.08, 0.08]` | 0.004 to 1.2 m | Edge lengths [x, y, z]. One number makes a cube. |
| `hollow` | `false` | true or false | Make it a shell instead of a solid. |
| `wall` | `0.006` | 0.001 to 0.05 m | Wall thickness when hollow. |
| `lid` | `false` | true or false | Close a hollow box. What is inside stays inside. |

A gripper takes a box across any side narrower than 11.6 cm.

```json
{"type": "box", "size": 0.06, "material": "wood", "at": [0.5, 0.1]}
```

#### `ball`

A sphere. It rolls, and bounces as its material says. A hollow ball is lighter and slower to get rolling.

Made of rubber unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.03` | 0.004 to 0.3 m | Radius. |
| `hollow` | `false` | true or false | Make it a shell instead of a solid. |
| `wall` | `0.006` | 0.001 to 0.05 m | Wall thickness when hollow. |

A hollow ball is a shell for its weight and its roll only: nothing can be put inside it. Use a hollow box or a cup to hold things.

```json
{"type": "ball", "radius": 0.025, "material": "steel", "at": [0.45, -0.1]}
```

#### `cylinder`

A round bar. Standing (axis z) it stays put; lying (axis x or y) it rolls. Hollow makes a cup or a tube.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.03` | 0.003 to 0.3 m | Radius. |
| `height` | `0.08` | 0.004 to 1 m | Length along its axis. |
| `axis` | `"z"` | `z`, `x`, `y` | Which way its axis points. |
| `hollow` | `false` | true or false | Make it a shell instead of a solid. |
| `wall` | `0.006` | 0.001 to 0.05 m | Wall thickness when hollow. |
| `open_ends` | `false` | true or false | Hollow only: leave both ends open (a tube) instead of adding a floor (a cup). |

```json
{"type": "cylinder"}
```

#### `capsule`

A bar with round ends, like a pill. It rolls when it lies down.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.015` | 0.003 to 0.2 m | Radius. |
| `length` | `0.06` | 0 to 1 m | Length of the straight part, without the round ends. |
| `axis` | `"x"` | `x`, `y`, `z` | Which way its axis points. |

```json
{"type": "capsule"}
```

#### `wedge`

A loose ramp-shaped block that rises along +X. Things slide or roll down it.

Made of wood unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.12, 0.08, 0.05]` | 0.01 to 1.2 m | [length, width, height]. The slope is height over length. |

For a slope that stays where it is put, use `ramp`.

```json
{"type": "wedge"}
```

#### `cone`

A cone standing on its base. With 3 to 8 sides it is a pyramid.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.04` | 0.005 to 0.3 m | Radius of the base. |
| `height` | `0.08` | 0.005 to 0.6 m | Height. |
| `sides` | `0` | 0 to 8 | 0 for a round cone, 3 to 8 for a pyramid. |

Its sides slope, so a gripper cannot hold it.

```json
{"type": "cone"}
```

#### `prism`

A bar with a regular polygon as its cross-section, standing on end: a triangle, a hexagon and so on.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.03` | 0.004 to 0.3 m | From the middle to a corner. |
| `height` | `0.06` | 0.004 to 0.6 m | Height. |
| `sides` | `6` | 3 to 12 | Number of sides. |

```json
{"type": "prism"}
```

#### `compound`

Your own rigid thing, put together from boxes, balls, cylinders and capsules, each with its own material.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `pieces` | `[{"shape": "box", "size": [0.08, 0.02, 0.02]}, {"shape": "box", "size": [0.02, 0.02, 0.06], "at": [0.03, 0, 0.04]}]` |  | The shapes it is made of. Each: shape (box \| ball \| cylinder \| capsule), its size (size, or radius with height or length), at [x, y, z], rotation [roll, pitch, yaw] in degrees, material, color. |

Pieces may overlap; they move as one. Different materials give each piece its own weight, grip and bounce.

```json
{"type": "compound", "name": "tee", "at": [0.5, 0.0], "pieces": [{"shape": "box", "size": [0.1, 0.02, 0.02], "material": "steel"}, {"shape": "box", "size": [0.02, 0.02, 0.06], "at": [0, 0, 0.04], "material": "wood"}]}
```

### Containers

#### `bin`

A fixed open box to drop things into.

Made of plastic unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.2, 0.16, 0.07]` | 0.03 to 1 m | Outside [x, y, z]. |
| `wall` | `0.006` | 0.002 to 0.05 m | Wall thickness. |

```json
{"type": "bin", "name": "bin", "at": [0.5, -0.24]}
```

#### `crate`

An open wooden box that can be moved, with or without what is in it.

Made of wood unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.18, 0.11, 0.08]` | 0.03 to 1 m | Outside [x, y, z]. |
| `wall` | `0.008` | 0.002 to 0.05 m | Wall thickness. |

Narrower than 11.6 cm on one side, a gripper can lift the whole crate; otherwise it takes it by the rim.

```json
{"type": "crate"}
```

#### `tray`

A shallow open tray that can be moved.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.24, 0.11, 0.025]` | 0.03 to 1 m | Outside [x, y, z]. |
| `wall` | `0.005` | 0.002 to 0.05 m | Wall thickness. |

```json
{"type": "tray"}
```

#### `cup`

A round cup, open at the top.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.04` | 0.01 to 0.3 m | Outside radius. |
| `height` | `0.09` | 0.01 to 0.6 m | Height. |
| `wall` | `0.004` | 0.001 to 0.05 m | Wall thickness. |

```json
{"type": "cup"}
```

#### `tube`

A pipe, open at both ends. Lying down it rolls; standing up, things drop through it.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.025` | 0.006 to 0.3 m | Outside radius. |
| `length` | `0.12` | 0.01 to 1 m | Length. |
| `wall` | `0.003` | 0.001 to 0.05 m | Wall thickness. |
| `axis` | `"x"` | `x`, `y`, `z` | Which way it points. |

```json
{"type": "tube"}
```

#### `ring`

A flat ring with a hole through it, to drop over a post.

Made of rubber unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.04` | 0.01 to 0.2 m | Outside radius. |
| `hole` | `0.022` | 0.004 to 0.19 m | Radius of the hole. |
| `height` | `0.016` | 0.004 to 0.1 m | Thickness. |

```json
{"type": "ring"}
```

### Surfaces and structures

#### `platform`

A fixed block to put things on.

Made of wood unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.16, 0.16, 0.06]` | 0.01 to 1.2 m | [x, y, z]. |

```json
{"type": "platform"}
```

#### `shelf`

A fixed board on two sides. Things go on top of it or underneath it.

Made of wood unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.16, 0.26, 0.12]` | 0.04 to 1 m | [depth x, width y, height z]. |
| `board` | `0.012` | 0.004 to 0.05 m | Board thickness. |

```json
{"type": "shelf"}
```

#### `ramp`

A fixed slope that rises along +X.

Made of wood unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.24, 0.16, 0.07]` | 0.01 to 1.2 m | [length, width, height]. The slope is height over length. |

Turn it with `yaw`: at yaw 180 it rises toward the robot, so what is let go at the top comes down away from it.

```json
{"type": "ramp"}
```

#### `chute`

A fixed slope with a rail on each side, so what rolls down it stays on.

Made of wood unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.26, 0.1, 0.08]` | 0.02 to 1.2 m | [length, width, height]. |
| `rail` | `0.015` | 0.004 to 0.08 m | Height of the side rails. |

```json
{"type": "chute"}
```

#### `wall`

A fixed upright board: a barrier to work around or a stop to push things against.

Made of wood unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.012, 0.3, 0.1]` | 0.004 to 1.2 m | [x, y, z]. |

```json
{"type": "wall"}
```

#### `mat`

A fixed thin sheet that changes what the table is like where it lies: rubber grips, ice slides.

Made of rubber unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.3, 0.3]` | 0.02 to 1.4 m | [x, y]. |
| `thickness` | `0.004` | 0.001 to 0.03 m | Thickness. |

```json
{"type": "mat"}
```

#### `post`

A fixed upright rod on a round base, to drop rings over.

Made of steel unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.008` | 0.003 to 0.05 m | Radius of the rod. |
| `height` | `0.1` | 0.02 to 0.5 m | Height of the rod. |
| `base` | `0.045` | 0.01 to 0.3 m | Radius of the base. |

```json
{"type": "post"}
```

#### `hole_plate`

A fixed block with a hole through it, for fitting a peg.

Made of aluminium unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.12, 0.12, 0.03]` | 0.02 to 0.6 m | [x, y, z]. Its height is how deep the hole is. |
| `hole` | `0.044` | 0.006 to 0.5 m | Width of the hole (its diameter if round). |
| `shape` | `"square"` | `square`, `round` | Shape of the hole. |

A 4 cm peg in a 4.4 cm hole has 2 mm to spare on each side.

```json
{"type": "hole_plate"}
```

### Fixtures with moving parts

#### `drawer`

A fixed cabinet with one drawer that slides out toward -X and a bar handle to pull it by.

Made of wood unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.22, 0.2, 0.1]` | 0.08 to 0.8 m | Cabinet [depth x, width y, height z]. |
| `travel` | `0.14` | 0.02 to 0.6 m | How far the drawer comes out. |
| `resistance` | `2.0` | 0 to 50 | Force needed to slide it (N). |

Joint `slide`: 0 is closed, `travel` is open. Things can be put in the drawer.

```json
{"type": "drawer", "name": "cabinet", "at": [0.62, 0.0]}
```

#### `door`

A fixed cupboard with a hinged door that opens toward -X.

Made of wood unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.16, 0.2, 0.16]` | 0.08 to 0.8 m | [depth x, width y, height z]. |
| `swing` | `100.0` | 10 to 170 deg | How far the door opens. |
| `resistance` | `0.05` | 0 to 5 | Torque needed to swing it (N m). |

Joint `hinge`: 0 is closed, `swing` degrees is open.

```json
{"type": "door"}
```

#### `button`

A fixed push button that springs back. Any tool can press it.

Made of plastic unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.022` | 0.008 to 0.1 m | Radius of the cap. |
| `travel` | `0.008` | 0.002 to 0.03 m | How far it goes down. |
| `force` | `4.0` | 0.5 to 60 | Force of the spring (N). |
| `cap_color` | `"red"` | a colour | Colour of the cap. |

Joint `press`: 0 is released, `travel` is fully down.

```json
{"type": "button"}
```

#### `lever`

A fixed lever that tips between off (leaning toward -X) and on (leaning toward +X).

Made of plastic unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `0.09` | 0.03 to 0.4 m | Length of the lever. |
| `throw` | `30.0` | 5 to 80 deg | How far it leans each way. |
| `resistance` | `0.15` | 0 to 5 | Torque needed to move it (N m). |
| `knob_color` | `"red"` | a colour | Colour of the knob. |

Joint `tilt`: minus `throw` degrees is off, plus `throw` is on.

```json
{"type": "lever"}
```

### Hand tools

#### `hammer`

A claw-less hammer: a wooden handle with a steel head. Most of its weight is in the head.

Made of wood unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `0.22` | 0.08 to 0.5 m | Length of the handle. |

Held by the far end of the handle, the head droops in the fingers. It is taken close to the head.

```json
{"type": "hammer"}
```

#### `mallet`

A wooden handle with a rubber head. Lighter than a hammer.

Made of wood unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `0.2` | 0.08 to 0.5 m | Length of the handle. |

```json
{"type": "mallet"}
```

#### `wrench`

A flat steel spanner. A gripper takes it across the shaft, a magnet by its face.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `0.16` | 0.06 to 0.5 m | Overall length. |

```json
{"type": "wrench"}
```

#### `screwdriver`

A plastic handle on a steel shaft.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `0.1` | 0.03 to 0.4 m | Length of the shaft. |
| `handle_color` | `"red"` | a colour | Colour of the handle. |
| `drive` | `"plain"` | `plain`, `phillips`, `slotted`, `square`, `star`, `hex` | What its tip fits. plain is a bare round shaft. |
| `tip` | `"auto"` |  | The size of the tip: "#2" for phillips and square, "T25" for star, a width such as "6 mm" for slotted and hex. auto is the usual one (#2, T25, 6 mm, 5 mm). |

```json
{"type": "screwdriver"}
```

#### `hex_key`

A steel L-shaped key. Small, thin and magnetic.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `0.09` | 0.03 to 0.3 m | Length of the long arm. |
| `thickness` | `0.005` | 0.002 to 0.02 m | Thickness. |
| `size` |  |  | Across the flats, as on the key: "5 mm", "3/16". It sets the thickness, and the length of the long arm unless that is given. |

With a size it is the key a socket screw of that key size takes (see the size's card).

```json
{"type": "hex_key"}
```

#### `combination_wrench`

A wrench of one size with an open end and a box end. The jaws are real: they fit over a hex of that size.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"13 mm"` |  | What it fits across the flats, with its unit: "13 mm", "1/2 in". |
| `style` | `"combination"` | `combination`, `open_end`, `box_end` | combination has one open and one box end. |
| `length` | `"auto"` | 0.001 to 0.8 m, or text with a unit ("40 mm", "1-1/2 in") | Overall length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

auto length is ten times the size plus 5 cm. It lies flat; a gripper takes it across the shaft, a magnet by its face.

```json
{"type": "combination_wrench", "size": "13 mm"}
```

#### `adjustable_wrench`

A wrench with a moving jaw, set to an opening.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `"8 in"` | 0.09 to 0.62 m, or text with a unit ("40 mm", "1-1/2 in") | Overall length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `opening` | `"auto"` | 0 to 0.08 m, or text with a unit ("40 mm", "1-1/2 in") | How far the jaws are open. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

The jaw is fixed where the scenario sets it; it does not turn.

```json
{"type": "adjustable_wrench", "length": "10 in", "opening": "19 mm"}
```

#### `ratchet`

A socket wrench handle with a square drive.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `drive` | `"3/8"` | `1/4`, `3/8`, `1/2`, `3/4` | Square drive size in inches. |

It lies on its back with the square drive pointing up.

```json
{"type": "ratchet", "drive": "3/8"}
```

#### `drive_socket`

A socket for a ratchet: hollow at the bottom, where it fits over a hex.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"13 mm"` |  | What it fits across the flats, with its unit: "13 mm", "1/2 in". |
| `drive` | `"auto"` | `auto`, `1/4`, `3/8`, `1/2`, `3/4` | Square drive size in inches. auto picks the usual one for the size. |
| `deep` | `false` | true or false | A deep socket, for a nut on a long bolt. |

It stands on its open end. A gripper takes it around the middle.

```json
{"type": "drive_socket", "size": "13 mm"}
```

#### `nut_driver`

A screwdriver handle with a socket on the end.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"8 mm"` |  | What it fits across the flats, with its unit: "13 mm", "1/2 in". |
| `handle_color` | `"blue"` | a colour | Colour of the handle. |

```json
{"type": "nut_driver", "size": "5/16 in"}
```

#### `pliers`

Two steel jaws on a pivot with rubber grips. Rigid: they lie closed.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `style` | `"slip_joint"` | `slip_joint`, `needle_nose`, `linesman` | The shape of the jaws. |
| `length` | `"auto"` | 0.1 to 0.35 m, or text with a unit ("40 mm", "1-1/2 in") | Overall length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `handle_color` | `"red"` | a colour | Colour of the grips. |

```json
{"type": "pliers", "style": "needle_nose"}
```

#### `ruler`

A thin steel rule with graduations, as on the printable ruler.

Made of stainless_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `"12 in"` | 0.05 to 2 m, or text with a unit ("40 mm", "1-1/2 in") | Length: an inch rule when given in inches, a millimetre rule otherwise. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

A millimetre thick and not magnetic: the fingers close over it and a magnet does not attract it. A suction cup narrower than the rule lifts it by its flat face ("cup_radius": 0.01); the stock 3 cm cup is too wide.

```json
{"type": "ruler", "length": "150 mm"}
```

#### `thread_gauge`

A screw pitch gauge: a steel case of toothed leaves, one swung out.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `system` | `"metric"` | `metric`, `inch` | Metric pitches or threads per inch. |

```json
{"type": "thread_gauge", "system": "inch"}
```

#### `driver_bit`

A quarter inch hex insert bit for a drill or a bit holder.

Made of black_oxide_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `drive` | `"phillips"` | `phillips`, `slotted`, `square`, `star`, `hex` | The kind of tip. |
| `tip` | `"auto"` |  | Tip size: "#2" (phillips, square), "T25" (star), "6 mm" (slotted, hex). |
| `length` | `"auto"` | 0.02 to 0.15 m, or text with a unit ("40 mm", "1-1/2 in") | Overall length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

```json
{"type": "driver_bit", "drive": "star", "tip": "T25"}
```

#### `drill_bit`

A twist drill.

Made of black_oxide_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `diameter` | `"6 mm"` | 0.001 to 0.026 m, or text with a unit ("40 mm", "1-1/2 in") | Diameter. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `length` | `"auto"` | 0.001 to 0.4 m, or text with a unit ("40 mm", "1-1/2 in") | Overall length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

```json
{"type": "drill_bit", "diameter": "1/4 in"}
```

### Fasteners and hardware

#### `hex_bolt`

A bolt with a six-sided head, in real thread sizes. Long ones are threaded at the end only.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"M8"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `full_thread` | `false` | true or false | Thread it all the way to the head (a tap bolt). |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

Threads are drawn, not simulated: a nut of the same size slides along it. Lying down, a gripper takes it across the shank; a magnet takes it if it is steel. Under about M6 the fingers sometimes miss it, and the check says so. The wrench it takes is in its details.

```json
{"type": "hex_bolt", "size": "M8", "length": "40 mm", "at": [0.5, 0.1]}
```

#### `carriage_bolt`

A smooth domed head over a square neck that keeps it from turning in wood.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4-20"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head, square neck included. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

It cannot stand on its domed head, so it lies down. Threads are drawn, not simulated: a nut of the same size slides along it. Lying down, a gripper takes it across the shank; a magnet takes it if it is steel. Under about M6 the fingers sometimes miss it, and the check says so.

```json
{"type": "carriage_bolt", "size": "3/8-16", "length": "2 in"}
```

#### `lag_bolt`

A heavy wood screw with a hex head and a pointed coarse thread.

Made of galvanized_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"3/8"` |  | Diameter in inches: "1/4", "5/16", "3/8", "1/2", "5/8", "3/4". |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "lag_bolt", "size": "3/8", "length": "3 in"}
```

#### `flange_bolt`

A hex bolt with a washer-like flange under its head that spreads the load.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"M8"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "flange_bolt", "size": "M8", "length": "25 mm"}
```

#### `socket_screw`

A screw driven by a hex key: a tall cap head, a low button head or a countersunk flat head.

Made of black_oxide_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"M6"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head (overall for a flat head). Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `head` | `"cap"` | `cap`, `button`, `flat` | Head style. |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

Threads are drawn, not simulated: a nut of the same size slides along it. Lying down, a gripper takes it across the shank; a magnet takes it if it is steel. Under about M6 the fingers sometimes miss it, and the check says so. The hex key it takes is in its details.

```json
{"type": "socket_screw", "size": "M6", "length": "20 mm", "head": "cap"}
```

#### `shoulder_bolt`

A socket screw with a smooth, precise shoulder between head and thread: an axle for something that turns.

Made of black_oxide_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"3/8"` |  | Diameter of the shoulder: "1/4", "3/8", "1/2" (inches) or "6 mm", "10 mm". |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Length of the shoulder. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "shoulder_bolt", "size": "10 mm", "length": "30 mm"}
```

#### `eye_bolt`

A threaded shank that ends in a closed ring.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4-20"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Length of the shank. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `eye` | `"auto"` | 0.002 to 0.2 m, or text with a unit ("40 mm", "1-1/2 in") | Inside diameter of the eye. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

It lies flat on the table. A gripper takes it across the shank.

```json
{"type": "eye_bolt", "size": "3/8-16", "length": "4 in"}
```

#### `eye_lag`

A ring on a pointed wood thread, for screwing into timber.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4"` |  | Diameter in inches: "1/4", "5/16", "3/8", "1/2". |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Length of the shank. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `eye` | `"auto"` | 0.002 to 0.2 m, or text with a unit ("40 mm", "1-1/2 in") | Inside diameter of the eye. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

```json
{"type": "eye_lag", "size": "3/8", "length": "4 in"}
```

#### `screw_eye`

A small wire eye with a wood screw point, by its trade size.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"112"` |  | Trade size as on the chart: "212", "112", "8". A smaller number is a larger eye. |

```json
{"type": "screw_eye", "size": "210"}
```

#### `u_bolt`

A rod bent into a U with both ends threaded, for clamping a pipe.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4-20"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `width` | `"auto"` | 0.004 to 0.4 m, or text with a unit ("40 mm", "1-1/2 in") | Inside width, between the legs. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Inside length, from the bend to the ends. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

It lies flat on the table.

```json
{"type": "u_bolt", "size": "3/8-16", "width": "2 in", "length": "3 in"}
```

#### `j_bolt`

A threaded rod with a hook bent into one end.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4-20"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `width` | `"auto"` | 0.004 to 0.4 m, or text with a unit ("40 mm", "1-1/2 in") | Inside width of the hook. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Length, from the bend to the threaded end. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

It lies flat on the table.

```json
{"type": "j_bolt", "size": "1/4-20", "length": "3 in"}
```

#### `elevator_bolt`

A wide, thin flat head over a square neck, for conveyor belts.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4-20"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head, square neck included. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "elevator_bolt", "size": "1/4-20", "length": "1 in"}
```

#### `sex_bolt`

A barrel with a head and a thread inside (a barrel nut, a binding post). A mating screw goes into it.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"#8-32"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.002 to 0.15 m, or text with a unit ("40 mm", "1-1/2 in") | Length of the barrel. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `drive` | `"combination"` | `phillips`, `slotted`, `combination`, `square`, `star`, `hex_socket`, `frearson`, `one_way`, `none` | The recess a driver fits. |

The barrel is hollow: a mating screw of the same size slides in. It lies on its side.

```json
{"type": "sex_bolt", "size": "#8-32", "length": "1/2 in"}
```

#### `mating_screw`

The screw that goes into a sex bolt: a machine screw with a wide low head.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"#8-32"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.3 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `drive` | `"combination"` | `phillips`, `slotted`, `combination`, `square`, `star`, `hex_socket`, `frearson`, `one_way`, `none` | The recess a driver fits. |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "mating_screw", "size": "#8-32", "length": "1/2 in"}
```

#### `hanger_bolt`

No head: a wood screw thread on one half and a machine thread on the other.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4-20"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.6 m, or text with a unit ("40 mm", "1-1/2 in") | Overall length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "hanger_bolt", "size": "1/4-20", "length": "2 in"}
```

#### `threaded_rod`

A rod threaded from end to end (all-thread, a stud).

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"M8"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 1 m, or text with a unit ("40 mm", "1-1/2 in") | Overall length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "threaded_rod", "size": "M8", "length": "150 mm"}
```

#### `machine_screw`

A fully threaded screw for a nut or a tapped hole, in eight head styles and nine drives.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"#8-32"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.3 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head (overall for flat and oval heads). Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `head` | `"pan"` | `pan`, `flat`, `oval`, `round`, `truss`, `hex`, `hex_washer`, `slotted_hex_washer` | Head style. |
| `drive` | `"phillips"` | `phillips`, `slotted`, `combination`, `square`, `star`, `hex_socket`, `frearson`, `one_way`, `none` | The recess a driver fits. |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

Threads are drawn, not simulated: a nut of the same size slides along it. Lying down, a gripper takes it across the shank; a magnet takes it if it is steel. Under about M6 the fingers sometimes miss it, and the check says so. The bit it takes is in its details.

```json
{"type": "machine_screw", "size": "#10-32", "length": "3/4 in", "head": "pan", "drive": "phillips"}
```

#### `thread_cutting_screw`

A machine screw with a fluted tip that cuts its own thread in metal or plastic.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"#8-32"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.3 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head (overall for flat and oval heads). Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `head` | `"pan"` | `pan`, `flat`, `oval`, `round`, `truss`, `hex`, `hex_washer`, `slotted_hex_washer` | Head style. |
| `drive` | `"phillips"` | `phillips`, `slotted`, `combination`, `square`, `star`, `hex_socket`, `frearson`, `one_way`, `none` | The recess a driver fits. |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "thread_cutting_screw", "size": "#8-32", "length": "1/2 in"}
```

#### `sheet_metal_screw`

A fully threaded screw with a sharp point and a coarse thread, for sheet metal, plastic and wood.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"#8"` |  | Gauge number: "#6", "#8", "#10" (a bigger number is a thicker screw). |
| `length` | `"auto"` | 0.001 to 0.3 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head (overall for flat and oval heads). Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `head` | `"pan"` | `pan`, `flat`, `oval`, `round`, `truss`, `hex`, `hex_washer`, `slotted_hex_washer` | Head style. |
| `drive` | `"phillips"` | `phillips`, `slotted`, `combination`, `square`, `star`, `hex_socket`, `frearson`, `one_way`, `none` | The recess a driver fits. |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "sheet_metal_screw", "size": "#8", "length": "3/4 in", "head": "pan"}
```

#### `self_drilling_screw`

A sheet metal screw with a drill point: it makes its own hole.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"#10"` |  | Gauge number: "#6", "#8", "#10" (a bigger number is a thicker screw). |
| `length` | `"auto"` | 0.001 to 0.3 m, or text with a unit ("40 mm", "1-1/2 in") | Length under the head (overall for flat and oval heads). Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `head` | `"hex_washer"` | `pan`, `flat`, `oval`, `round`, `truss`, `hex`, `hex_washer`, `slotted_hex_washer` | Head style. |
| `drive` | `"phillips"` | `phillips`, `slotted`, `combination`, `square`, `star`, `hex_socket`, `frearson`, `one_way`, `none` | The recess a driver fits. |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "self_drilling_screw", "size": "#10", "length": "1 in"}
```

#### `wood_screw`

A tapered point, a coarse thread on two thirds of its length and a smooth shank under the head.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"#8"` |  | Gauge number: "#6", "#8", "#10" (a bigger number is a thicker screw). |
| `length` | `"auto"` | 0.001 to 0.3 m, or text with a unit ("40 mm", "1-1/2 in") | Overall length for flat and oval heads, under the head for the others. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `head` | `"flat"` | `pan`, `flat`, `oval`, `round`, `truss`, `hex`, `hex_washer`, `slotted_hex_washer` | Head style. |
| `drive` | `"phillips"` | `phillips`, `slotted`, `combination`, `square`, `star`, `hex_socket`, `frearson`, `one_way`, `none` | The recess a driver fits. |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "wood_screw", "size": "#8", "length": "1-1/2 in", "head": "flat", "drive": "square"}
```

#### `set_screw`

A headless screw driven by a hex key, for locking a collar or a pulley on a shaft.

Made of black_oxide_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"M6"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `length` | `"auto"` | 0.001 to 0.2 m, or text with a unit ("40 mm", "1-1/2 in") | Overall length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `point` | `"cup"` | `cup`, `flat`, `cone`, `dog` | The end that bites. |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "set_screw", "size": "M6", "length": "8 mm"}
```

#### `hex_nut`

A six-sided nut in real thread sizes, with a hole a bolt of its size passes through. Eleven styles.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"M8"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `style` | `"hex"` | `hex`, `jam`, `heavy`, `nylon_lock`, `nylon_jam_lock`, `flange`, `prevailing_torque`, `two_way_lock`, `k_lock`, `slotted`, `castle` | hex is the plain nut; jam is thin; nylon_lock has a nylon collar; flange has a washer face; castle and slotted take a cotter pin. |

The thread is not simulated: let go over a bolt of its size the nut slides down to the head, or to what is on the bolt already (the `on` goal, with the bolt as the support). A gripper takes it across the flats, a magnet from above.

```json
{"type": "hex_nut", "size": "M8", "style": "nylon_lock"}
```

#### `square_nut`

A four-sided nut: more wrench surface, and it will not turn in a slot.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4-20"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |

```json
{"type": "square_nut", "size": "1/4-20"}
```

#### `wing_nut`

A nut with two wings, tightened by hand.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4-20"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |

```json
{"type": "wing_nut", "size": "1/4-20"}
```

#### `cap_nut`

A nut with a closed dome that covers the end of the bolt. Acorn is the tall dome.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4-20"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |
| `style` | `"acorn"` | `acorn`, `cap` | acorn has a tall dome, cap a low one. |

The hole is open underneath only.

```json
{"type": "cap_nut", "size": "M8", "style": "acorn"}
```

#### `tee_nut`

A barrel on a flange with four prongs, hammered into wood from behind.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/4-20"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |

```json
{"type": "tee_nut", "size": "1/4-20"}
```

#### `coupling_nut`

A long hex nut that joins two threaded rods end to end.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"M8"` |  | Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch is given). |

```json
{"type": "coupling_nut", "size": "3/8-16"}
```

#### `flat_washer`

A flat ring with a real hole, in the standard sizes: USS, SAE, metric and wide fender washers.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"M8"` |  | The bolt it is for: "M8", "1/4", "#10", "1/2". |
| `standard` | `"auto"` | `auto`, `uss`, `sae`, `metric`, `fender` | auto is the metric washer for metric sizes, SAE under 1/4 inch and USS from there. USS is wider than SAE; fender is much wider with the same hole. |

A bolt of its size passes through the hole. Most sizes are too thin for a gripper to pick off a table, and the check says which: a magnet takes the steel ones.

```json
{"type": "flat_washer", "size": "1/4", "standard": "uss"}
```

#### `lock_washer`

A split ring or a toothed ring that keeps a nut from working loose.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"M8"` |  | The bolt it is for: "M8", "1/4", "#10", "1/2". |
| `style` | `"split"` | `split`, `external_tooth`, `internal_tooth` | split is the helical spring washer; the others have teeth outside or inside. |

```json
{"type": "lock_washer", "size": "1/4", "style": "split"}
```

#### `square_washer`

A square plate with a hole, for timber and for slotted channel.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/2"` |  | The bolt it is for: "M8", "1/4", "#10", "1/2". |

```json
{"type": "square_washer", "size": "1/2"}
```

#### `finishing_washer`

A raised cup that a countersunk screw head sits in.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"#8"` |  | The screw it is for: "#6", "#8", "#10", "1/4". |

```json
{"type": "finishing_washer", "size": "#8"}
```

#### `dock_washer`

A thick, heavy, wide washer for docks and timber framing.

Made of galvanized_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/2"` |  | The bolt it is for, in inches: "3/8", "1/2", "5/8", "3/4". |

```json
{"type": "dock_washer", "size": "1/2"}
```

#### `ogee_washer`

A thick cast washer with a curved face, for timber bolts.

Made of galvanized_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"1/2"` |  | The bolt it is for, in inches: "1/2", "5/8", "3/4". |

```json
{"type": "ogee_washer", "size": "5/8"}
```

#### `sealing_washer`

A steel washer bonded to a rubber one, for a watertight roofing screw.

Made of stainless_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"#10"` |  | The screw it is for: "#10", "#12", "1/4". |

Steel on top, rubber underneath: two materials in one part.

```json
{"type": "sealing_washer", "size": "#10"}
```

#### `spacer`

A plain sleeve that holds two parts a set distance apart on a bolt.

Made of aluminium unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `"M5"` |  | The bolt it slides on: "M5", "#10", "1/4". |
| `length` | `"auto"` | 0.001 to 0.3 m, or text with a unit ("40 mm", "1-1/2 in") | Length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `outside` | `"auto"` | 0.002 to 0.2 m, or text with a unit ("40 mm", "1-1/2 in") | Outside diameter. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

```json
{"type": "spacer", "size": "M5", "length": "10 mm"}
```

#### `dowel_pin`

A plain precise steel pin that locates one part on another.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `diameter` | `"6 mm"` | 0.001 to 0.05 m, or text with a unit ("40 mm", "1-1/2 in") | Diameter. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `length` | `"auto"` | 0.001 to 0.5 m, or text with a unit ("40 mm", "1-1/2 in") | Length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `pose` | `"auto"` | `auto`, `standing`, `lying` | How it is put down. auto stands it on its head when the head is flat and wide enough for its length, and lays it down otherwise. |

```json
{"type": "dowel_pin", "diameter": "6 mm", "length": "30 mm"}
```

#### `s_hook`

A wire bent into an S, in the chart's wire sizes and lengths.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `style` | `"medium_open"` | `light_closed`, `light_open`, `medium_open`, `heavy_open` | How heavy the wire is, and whether the ends close up. |
| `length` | `"auto"` | 0.01 to 0.12 m, or text with a unit ("40 mm", "1-1/2 in") | Overall length. The nearest one on the chart is made. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `wire` |  | 0.001 to 0.01 m, or text with a unit ("40 mm", "1-1/2 in") | Wire diameter, to choose between hooks of one length. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

It lies flat. A hook is one rigid piece: it does not spring open.

```json
{"type": "s_hook", "style": "medium_open", "length": "2-1/8 in"}
```

#### `hitch_pin_clip`

A spring wire clip (an R-clip) that keeps a pin in its hole.

Made of zinc_plated_steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `wire` | `"0.093 in"` | 0.001 to 0.006 m, or text with a unit ("40 mm", "1-1/2 in") | Wire diameter. The nearest one on the chart is made. Metres, or text with a unit ("40 mm", "1-1/2 in"). |
| `shaft` |  | 0.004 to 0.04 m, or text with a unit ("40 mm", "1-1/2 in") | Diameter of the shaft it goes on, to choose between clips of one wire. Metres, or text with a unit ("40 mm", "1-1/2 in"). |

It lies flat. It is one rigid piece: it does not spring.

```json
{"type": "hitch_pin_clip", "wire": "0.125 in", "shaft": "5/8 in"}
```

### Parts and everyday objects

#### `bolt`

A steel bolt standing on its hex head.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `0.012` | 0.004 to 0.06 m | Diameter of the shank (0.012 is an M12). |
| `length` | `0.04` | 0.008 to 0.3 m | Length of the shank. |

```json
{"type": "bolt"}
```

#### `nut`

A steel hex nut.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `0.012` | 0.004 to 0.06 m | Thread size (0.012 is an M12). |

```json
{"type": "nut"}
```

#### `washer`

A thin steel disc. Only a magnet picks it up off a table.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.014` | 0.004 to 0.1 m | Outside radius. |
| `thickness` | `0.003` | 0.001 to 0.02 m | Thickness. |

```json
{"type": "washer"}
```

#### `plate`

A flat metal plate: a workpiece for welding, and something for a suction cup or a magnet to lift.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.12, 0.08]` | 0.01 to 1 m | [x, y]. |
| `thickness` | `0.006` | 0.001 to 0.08 m | Thickness. |

```json
{"type": "plate"}
```

#### `bar`

A square metal bar lying along X.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `0.16` | 0.02 to 1 m | Length. |
| `width` | `0.02` | 0.004 to 0.2 m | Width and height. |

```json
{"type": "bar"}
```

#### `bracket`

An L-shaped length of metal angle: a foot lying flat and an upright along one edge.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `0.1` | 0.02 to 1 m | Length. |
| `leg` | `0.04` | 0.01 to 0.3 m | Width of each leg. |
| `thickness` | `0.005` | 0.002 to 0.03 m | Thickness of the metal. |

```json
{"type": "bracket"}
```

#### `brick`

A clay-sized brick. Heavy: it shows what a grip and an arm can carry.

Made of concrete unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.19, 0.09, 0.057]` | 0.02 to 0.6 m | [x, y, z]. |

```json
{"type": "brick"}
```

#### `plank`

A wooden board, for bridges and lids.

Made of wood unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.24, 0.06, 0.012]` | 0.004 to 1.2 m | [x, y, z]. |

```json
{"type": "plank"}
```

#### `domino`

A tile standing on its end. Set up a row along X and knock the first one over.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.01, 0.03, 0.06]` | 0.003 to 0.4 m | [thickness x, width y, height z]. |

Spaced at about half their height, each one knocks over the next.

```json
{"type": "domino", "count": 8, "at": [0.4, 0.0], "step": [0.032, 0.0]}
```

#### `can`

A drinks can: a thin aluminium shell. Set `contents` to what is in it.

Made of aluminium unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.033` | 0.01 to 0.2 m | Radius. |
| `height` | `0.115` | 0.02 to 0.5 m | Height. |
| `fill` | `0.0` | 0 to 20 kg | Weight of what is inside (0.33 for a full can). |

```json
{"type": "can"}
```

#### `bottle`

A plastic bottle with a neck. Tall and light: easy to knock over.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.03` | 0.01 to 0.2 m | Radius of the body. |
| `height` | `0.18` | 0.04 to 0.6 m | Overall height. |
| `fill` | `0.0` | 0 to 20 kg | Weight of what is inside (0.5 for a full half-litre). |
| `cap_color` | `"blue"` | a colour | Colour of the cap. |

```json
{"type": "bottle"}
```

#### `peg`

A peg to fit into a plate with a hole.

Made of wood unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `0.04` | 0.005 to 0.11 m | Width (diameter if round). |
| `height` | `0.07` | 0.01 to 0.4 m | Height. |
| `shape` | `"square"` | `square`, `round` | Cross-section. |

```json
{"type": "peg"}
```

#### `puck`

A flat disc for sliding across a surface.

Made of plastic unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.035` | 0.008 to 0.2 m | Radius. |
| `height` | `0.02` | 0.004 to 0.1 m | Thickness. |

```json
{"type": "puck"}
```

#### `weight`

A calibration weight with a knob on top: exactly as heavy as you say.

Made of steel unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `mass_kg` | `1.0` | 0.01 to 50 kg | How heavy it is. |

Use it to find out what a design can lift. Its size follows from its weight and its material.

```json
{"type": "weight", "mass_kg": 2.0, "at": [0.5, 0.0]}
```

#### `pallet`

A small wooden pallet to stack things on. It can be moved.

Made of wood unless you say otherwise, movable.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.2, 0.16, 0.03]` | 0.03 to 1 m | [x, y, z]. |

```json
{"type": "pallet"}
```

### Markers

#### `zone`

A flat marker on a surface that shows where something should go. Nothing can bump into it.

Made of plastic unless you say otherwise, fixed in place.

| setting | default | range | what it does |
|---|---|---|---|
| `size` | `[0.14, 0.14]` | 0.02 to 1.2 m | [x, y] (the diameter twice, if round). |
| `shape` | `"square"` | `square`, `round` | Outline. |

```json
{"type": "zone", "name": "goal", "at": [0.55, 0.15]}
```

## Materials

Friction between two things is the product of their two values, and so is the bounce.
`seal` is how well a suction cup holds on it, from 0 to 1.

| material | density kg/m3 | friction | bounce | rolling | magnetic | seal | weldable | |
|---|---|---|---|---|---|---|---|---|
| `steel` | 7850 | 0.77 | 0.6 | 0.002 | yes | 1 | yes | Heavy, hard and magnetic. Steel on steel slides at 0.6. |
| `aluminium` | 2700 | 0.8 | 0.55 | 0.003 |  | 1 | yes | A third of the weight of steel. A magnet does not pick it up. |
| `copper` | 8960 | 0.69 | 0.5 | 0.003 |  | 1 |  | Heavier than steel and not magnetic. |
| `lead` | 11340 | 1 | 0.15 | 0.01 |  | 1 |  | Very heavy and dead: it hardly bounces. Good for testing what an arm can lift. |
| `wood` | 600 | 0.63 | 0.55 | 0.008 |  | 0.8 |  | Light, with a medium grip. Wood on wood slides at 0.4. |
| `plastic` | 1050 | 0.59 | 0.65 | 0.006 |  | 1 |  | ABS: light, smooth and fairly slippery. |
| `rubber` | 1100 | 1.05 | 0.92 | 0.02 |  | 1 |  | Grips almost anything and bounces well. |
| `foam` | 60 | 0.95 | 0.3 | 0.06 |  | 0.15 |  | Almost weightless, grippy and dead. Too porous for a suction cup. |
| `cardboard` | 200 | 0.72 | 0.3 | 0.03 |  | 0.5 |  | Corrugated board: light, and a suction cup only half seals on it. |
| `glass` | 2500 | 0.8 | 0.75 | 0.002 |  | 1 |  | Smooth, heavy for its size, and lively when it bounces. |
| `concrete` | 2400 | 0.85 | 0.6 | 0.01 |  | 0.4 |  | Rough and heavy. Things do not slide on it. |
| `ice` | 917 | 0.17 | 0.5 | 0.002 |  | 0.9 |  | Nearly frictionless: ice on ice slides at 0.03. |
| `zinc_plated_steel` | 7850 | 0.74 | 0.6 | 0.002 | yes | 1 | yes | Steel with a bright zinc finish: the everyday bolt. Magnetic. |
| `galvanized_steel` | 7850 | 0.8 | 0.55 | 0.003 | yes | 1 | yes | Steel dipped in zinc for outdoors: dull grey and a little rough. Magnetic. |
| `black_oxide_steel` | 7850 | 0.72 | 0.6 | 0.002 | yes | 1 | yes | Hardened alloy steel with a black finish: socket screws and hex keys. Magnetic. |
| `stainless_steel` | 8000 | 0.75 | 0.6 | 0.002 |  | 1 | yes | 18-8 stainless: as heavy as steel, and a magnet does not pick it up. |
| `brass` | 8500 | 0.59 | 0.5 | 0.003 |  | 1 |  | Yellow, a little heavier than steel and not magnetic. |
| `bronze` | 8530 | 0.6 | 0.5 | 0.003 |  | 1 |  | Silicon bronze: brown, heavy and not magnetic. Used on boats. |
| `nylon` | 1150 | 0.5 | 0.55 | 0.005 |  | 1 |  | A light, slippery plastic: nylon screws, washers and the collar of a lock nut. |
| `laminate` | 700 | 0.6 | 0.9 | 0.004 |  | 1 |  | The table top. A hard, medium-grip surface. |

## Tool heads

### `gripper`

Two parallel fingers with rubber pads. It holds by friction alone, so what it can carry depends on how hard it squeezes and on what the pads and the object are made of.

| setting | default | range | what it does |
|---|---|---|---|
| `opening` | `0.124` | 0.03 to 0.22 m | Distance between the pads when fully open. |
| `finger_length` | `0.08` | 0.05 to 0.14 m | Length of the fingers. |
| `force` | `20.0` | 1 to 300 | How hard each finger squeezes (N). |
| `speed` | `0.1` | 0.01 to 0.5 | How fast each finger travels (m/s). |
| `pads` |  | a material | What the finger pads are made of. Default: a grippy rubber. |

### `suction`

A vacuum cup on a sprung stem. It lifts flat, smooth things from above, also ones too thin or too wide for a gripper. The whole lip has to sit on one surface to seal.

| setting | default | range | what it does |
|---|---|---|---|
| `cup_radius` | `0.015` | 0.006 to 0.05 m | Radius of the cup. |
| `force` | `40.0` | 1 to 600 | What a perfect seal carries (N). Rough or porous materials carry less. |

### `magnet`

An electromagnet with a flat face. It picks up steel, including things too thin or awkward to grip, and several at once. Other materials do not notice it.

| setting | default | range | what it does |
|---|---|---|---|
| `radius` | `0.028` | 0.012 to 0.06 m | Radius of the face. |
| `force` | `60.0` | 2 to 1500 | Pull on steel that covers the whole face and touches it (N). |
| `reach` | `0.03` | 0.004 to 0.1 m | Beyond this gap the pull is not worth counting. |

### `welder`

A wire-feed torch. With the arc on and the wire a centimetre above steel or aluminium it lays a bead, and fuses two parts where it dwells on the seam between them.

| setting | default | range | what it does |
|---|---|---|---|
| `stickout` | `0.012` | 0.006 to 0.02 m | Distance from the end of the wire to where the arc lands. |

### `pusher`

A rod with a rubber end and no moving parts. It pushes things along, presses buttons, flips levers and knocks things over.

| setting | default | range | what it does |
|---|---|---|---|
| `length` | `0.08` | 0.03 to 0.2 m | Length of the rod. |
| `tip_radius` | `0.016` | 0.006 to 0.04 m | Radius of the rubber end. |

## Goals

The same types serve as rules under `keep`.

### `inside`

An object has been put into a container (a bin, crate, cup, drawer, or the hole of a plate) and let go.

| field | | what it is |
|---|---|---|
| `object` | required | What to put in. `bolt*` means every object whose name starts with bolt. |
| `container` | required | What it goes into. |

```json
{"type": "inside", "object": "bolt*", "container": "bin"}
```

### `on`

An object rests on top of another one (or on the table) and has been let go. A part with a hole, such as a nut or a washer, is also on a bolt or a pin that passes through it.

| field | | what it is |
|---|---|---|
| `object` | required | What has to rest there. `name*` means every object whose name starts that way. |
| `support` | required | What it rests on: an object's name, or `table`. |

```json
{"type": "on", "object": "cube", "support": "platform"}
```

### `at`

An object lies at a position on the table and has been let go.

| field | | what it is |
|---|---|---|
| `object` | required | What has to lie there. |
| `position` | required | [x, y] in metres (or [x, y, z] for its centre). |
| `tolerance` | default `0.03` | How far off it may be (m). |

```json
{"type": "at", "object": "puck", "position": [0.6, 0.1], "tolerance": 0.04}
```

### `in_zone`

An object lies inside a zone marker and has been let go.

| field | | what it is |
|---|---|---|
| `object` | required | What has to lie on the zone. `name*` means every object whose name starts that way. |
| `zone` | required | The name of a `zone` object. |

```json
{"type": "in_zone", "object": "cube", "zone": "goal"}
```

### `stacked`

Objects are stacked on one another, listed from the bottom up.

| field | | what it is |
|---|---|---|
| `objects` | required | Two or more names, bottom first. |

```json
{"type": "stacked", "objects": ["base", "middle", "top"]}
```

### `lifted`

The head is holding an object clear of the table.

| field | | what it is |
|---|---|---|
| `object` | required | What the head has to be holding up. |
| `height` | default `0.1` | How far its underside must be off the table (m). |

```json
{"type": "lifted", "object": "weight", "height": 0.15}
```

### `upright`

An object is standing (within 20 degrees of straight up).

| field | | what it is |
|---|---|---|
| `object` | required | What has to be standing. `name*` means every object whose name starts that way. |

```json
{"type": "upright", "object": "bottle"}
```

### `toppled`

An object has fallen over and come to rest.

| field | | what it is |
|---|---|---|
| `object` | required | What has to be lying down. `name*` means every object whose name starts that way. |

```json
{"type": "toppled", "object": "domino*"}
```

### `joint`

A moving part of a fixture is where you want it: a drawer open, a door closed, a lever on.

| field | | what it is |
|---|---|---|
| `object` | required | The fixture (a drawer, door, lever or button). |
| `joint` | optional | Which joint, if it has more than one. |
| `state` | optional | A named position: open \| closed (drawer, door), on \| off (lever). |
| `value` | optional | An exact position: metres for a slide, degrees for a hinge. |
| `at_least` | optional | At least this far. |
| `at_most` | optional | At most this far. |
| `tolerance` | optional | How close to `value` it must be. |

```json
{"type": "joint", "object": "cabinet", "state": "open"}
```

### `pressed`

A button has been pushed down (it counts once, even after it springs back).

| field | | what it is |
|---|---|---|
| `object` | required | The button. |
| `joint` | optional | Which joint, if not the first. |

```json
{"type": "pressed", "object": "button"}
```

### `welded`

Two parts are joined along the seam between them.

| field | | what it is |
|---|---|---|
| `objects` | required | The two parts. |
| `coverage` | default `0.9` | The share of the seam that must be fused, 0 to 1. |
| `length` | optional | Or: this many metres of it. |

```json
{"type": "welded", "objects": ["plate_a", "plate_b"], "coverage": 0.9}
```

### `reached`

The tool centre point is at an object's centre, or at a point in space.

| field | | what it is |
|---|---|---|
| `object` | optional | Reach this object, |
| `position` | optional | or this point [x, y, z]. |
| `distance` | default `0.02` | How close (m). |

```json
{"type": "reached", "object": "cube", "distance": 0.02}
```

### `held`

The head is holding an object (a pinch, a vacuum seal, or steel on the magnet).

| field | | what it is |
|---|---|---|
| `object` | required | What the head has to be holding. |

```json
{"type": "held", "object": "wrench"}
```

### `any`

At least one of several goals is true.

| field | | what it is |
|---|---|---|
| `of` | required | A list of goals. |

```json
{"type": "any", "of": [{"type": "inside", "object": "ball", "container": "cup"}, {"type": "inside", "object": "ball", "container": "bin"}]}
```

### `not`

A goal is not true. Under `keep` it is a rule: something that must never happen.

| field | | what it is |
|---|---|---|
| `goal` | required | The goal that must stay false. |

```json
{"type": "not", "goal": {"type": "toppled", "object": "bottle"}}
```

## Arms, gravity and colours

Arms: `six_axis_arm` (Six-axis arm), `ur5_like` (UR5-like arm).

Gravity by name: `earth`, `jupiter`, `mars`, `moon`, `none`, `zero`. A number (m/s2, pulling down) or a vector works too.

Colours by name: `orange`, `red`, `yellow`, `green`, `blue`, `purple`, `pink`, `white`, `gray`, `dark`, `black`. `"#rrggbb"` and `[r, g, b]` from 0 to 1 work too.
