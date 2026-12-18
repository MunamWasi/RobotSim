"""The catalog: every kind of thing a scene can be built from.

Each entry is a :class:`ThingType`: a name, the parameters it takes (with
units, defaults and ranges) and a builder that turns them into a
:class:`~robotsim.things.BodyPlan`. Scenario files, the Python SDK, the command
line and Studio all read the same catalog, so a type added here (or with
:func:`register_type`) is available everywhere at once.

Conventions every type follows:

* Lengths are metres, masses kilograms, angles degrees.
* The origin of a thing is the middle of its bounding box. With no rotation it
  stands the way you would expect to find it on a table.
* What it weighs follows from its shape and its material; ``mass`` overrides it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .geometry import Element, cone_mesh, prism_mesh, quat_from_axis_angle, quat_from_rpy, wedge_mesh
from .materials import get_material, parse_color
from .things import BodyPlan, Cavity, Grasp, Joint, Part

Args = Dict[str, Any]

# How wide the stock gripper opens, and how much room a grasp needs to spare.
GRIPPER_OPENING = 0.124
GRASP_ROOM = 0.008
# A plan lists every grip that the widest gripper anyone can design could take
# (see GripperHead.PARAMS). Whoever uses a grip checks its width against the
# gripper that is actually mounted: width <= opening - GRASP_ROOM.
WIDEST_GRASP = 0.22 - GRASP_ROOM
_AXES = {
    "z": (0.0, 0.0, 0.0, 1.0),
    "x": quat_from_rpy(0.0, math.pi / 2, 0.0),
    "y": quat_from_rpy(-math.pi / 2, 0.0, 0.0),
}


@dataclass(frozen=True)
class Param:
    """One setting of a thing type."""

    name: str
    # length | size3 | size2 | number | integer | boolean | choice | mass | angle | color | material | pieces
    # | size (a designation as text: "M8", "1/4-20", "13 mm") | measure (metres, or text with a unit: "40 mm")
    kind: str
    default: Any
    help: str = ""
    low: Optional[float] = None
    high: Optional[float] = None
    choices: Tuple[str, ...] = ()
    # For "size" and "measure": reads the value and raises a BuildError when it cannot. A measure comes back in metres.
    check: Optional[Callable[[Any], Any]] = field(default=None, compare=False, repr=False)
    examples: Tuple[str, ...] = ()        # for "size": a few sizes it comes in

    def describe(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"name": self.name, "kind": self.kind, "default": self.default, "help": self.help}
        if self.low is not None:
            out["min"] = self.low
        if self.high is not None:
            out["max"] = self.high
        if self.choices:
            out["choices"] = list(self.choices)
        unit = {"length": "m", "size3": "m", "size2": "m", "mass": "kg", "angle": "deg"}.get(self.kind)
        if unit:
            out["unit"] = unit
        if self.kind == "measure":
            out["unit"] = 'm, or text with a unit ("40 mm", "1-1/2 in")'
        if self.examples:
            out["examples"] = list(self.examples)
        return out


class BuildError(ValueError):
    """A setting a builder cannot make a thing from. ``param`` names the setting and ``hint`` what to write instead."""

    def __init__(self, message: str, hint: str = "", param: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.param = param


@dataclass
class ThingType:
    key: str
    title: str
    group: str                # shape | container | surface | fixture | tool | fastener | part | zone
    summary: str
    build: Callable[[Args], BodyPlan]
    params: Tuple[Param, ...] = ()
    material: str = "plastic"
    color: Optional[str] = None       # palette name; None = the colour of the material
    static: bool = False              # fixed in the world unless the scene says otherwise
    notes: str = ""
    example: Dict[str, Any] = field(default_factory=dict)

    def defaults(self) -> Args:
        return {p.name: p.default for p in self.params}

    def describe(self) -> Dict[str, Any]:
        return {
            "type": self.key,
            "title": self.title,
            "group": self.group,
            "summary": self.summary,
            "material": self.material,
            "color": self.color,
            "fixed": self.static,
            "params": [p.describe() for p in self.params],
            "notes": self.notes,
            "example": self.example or {"type": self.key},
        }


_TYPES: Dict[str, ThingType] = {}
_ALIASES: Dict[str, str] = {
    "cube": "box", "block": "box", "sphere": "ball", "pill": "capsule", "ramp_block": "wedge",
    "pyramid": "cone", "container": "bin", "basket": "bin", "pipe": "tube", "spanner": "wrench",
    "allen_key": "hex_key", "pedestal": "platform", "table_mat": "mat", "goal": "zone", "target": "zone",
    "pad": "zone", "socket": "hole_plate", "cabinet": "drawer", "switch": "lever", "stand": "post",
    "barrier": "wall", "slide": "chute", "soda_can": "can", "tile": "domino", "sheet": "plate",
    "rod": "bar", "beam": "bar",
}
GROUPS: Tuple[Tuple[str, str], ...] = (
    ("shape", "Basic shapes"),
    ("container", "Containers"),
    ("surface", "Surfaces and structures"),
    ("fixture", "Fixtures with moving parts"),
    ("tool", "Hand tools"),
    ("fastener", "Fasteners and hardware"),
    ("part", "Parts and everyday objects"),
    ("zone", "Markers"),
)


def register_type(thing_type: ThingType, replace: bool = False) -> ThingType:
    """Add a kind of thing so scenario files, the SDK and Studio can use it by name."""
    if thing_type.key in _TYPES and not replace:
        raise ValueError(f"Thing type '{thing_type.key}' is already registered (pass replace=True)")
    _TYPES[thing_type.key] = thing_type
    return thing_type


def type_key(name: Any) -> str:
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    return _ALIASES.get(key, key)


def has_type(name: Any) -> bool:
    return isinstance(name, str) and type_key(name) in _TYPES


def get_type(name: str) -> ThingType:
    key = type_key(name)
    if key not in _TYPES:
        raise KeyError(f"Unknown thing type '{name}'. Known: {', '.join(sorted(_TYPES))}")
    return _TYPES[key]


def list_types() -> List[ThingType]:
    order = {g: i for i, (g, _title) in enumerate(GROUPS)}
    return sorted(_TYPES.values(), key=lambda t: (order.get(t.group, 99), list(_TYPES).index(t.key)))


def make_plan(type_name: str, args: Optional[Args] = None, material: Optional[str] = None,
              color: Any = None, static: Optional[bool] = None, mass: Optional[float] = None,
              friction: Optional[float] = None, restitution: Optional[float] = None) -> BodyPlan:
    """Build the plan for one thing. ``args`` are the type's own parameters; missing ones take their defaults."""
    thing_type = get_type(type_name)
    full = thing_type.defaults()
    full.update(args or {})
    full["_given"] = tuple(args or {})            # so a builder can tell a setting from its default
    full["material"] = get_material(material or thing_type.material).key
    plan = thing_type.build(full)
    plan.type = thing_type.key
    plan.material = full["material"]
    if not plan.title:
        made_of = get_material(plan.material).title
        plan.title = f"{made_of} {thing_type.title.lower()}" if material else thing_type.title
    if color is not None:
        plan.color = parse_color(color)
    elif plan.color is None and thing_type.color is not None and not material:
        plan.color = parse_color(thing_type.color)
    plan.static = thing_type.static if static is None else bool(static)
    if mass is not None:
        plan.mass = float(mass)
    if friction is not None:
        plan.friction = float(friction)
    if restitution is not None:
        plan.restitution = float(restitution)
    if not plan.summary:
        plan.summary = thing_type.summary
    return plan.recentre()


# ----------------------------------------------------------- shape helpers --
def _box(size: Sequence[float], at: Sequence[float] = (0.0, 0.0, 0.0), **kw: Any) -> Element:
    return Element("box", tuple(size), position=tuple(at), **kw)


def _cyl(radius: float, length: float, at: Sequence[float] = (0.0, 0.0, 0.0), axis: str = "z",
         **kw: Any) -> Element:
    return Element("cylinder", (radius, length), position=tuple(at), rotation=_AXES[axis], **kw)


def _size3(value: Any) -> Tuple[float, float, float]:
    if isinstance(value, (int, float)):
        return (float(value), float(value), float(value))
    x, y, z = value
    return (float(x), float(y), float(z))


def _open_box(length: float, width: float, height: float, wall: float, lid: bool = False,
              **kw: Any) -> List[Element]:
    """A floor and four walls (and a lid). Origin at the middle of the underside."""
    inner = height - wall - (wall if lid else 0.0)
    mid = wall + inner / 2
    out = [
        _box((length, width, wall), (0, 0, wall / 2), role="floor", **kw),
        _box((wall, width, inner), (-(length - wall) / 2, 0, mid), role="wall", **kw),
        _box((wall, width, inner), ((length - wall) / 2, 0, mid), role="wall", **kw),
        _box((length - 2 * wall, wall, inner), (0, -(width - wall) / 2, mid), role="wall", **kw),
        _box((length - 2 * wall, wall, inner), (0, (width - wall) / 2, mid), role="wall", **kw),
    ]
    if lid:
        out.append(_box((length, width, wall), (0, 0, height - wall / 2), role="lid", **kw))
    return out


def _ring(outer: float, inner: float, height: float, at: Sequence[float] = (0.0, 0.0, 0.0),
          sides: int = 12, axis: str = "z", **kw: Any) -> List[Element]:
    """A round wall: flat segments that collide, and one smooth tube that is drawn in their place."""
    thick = outer - inner
    mid = (outer + inner) / 2
    width = 2 * mid * math.tan(math.pi / sides)
    turn = _AXES[axis]
    out: List[Element] = []
    for i in range(sides):
        angle = 2 * math.pi * i / sides
        segment = Element(
            "box", (thick, width, height),
            position=(mid * math.cos(angle), mid * math.sin(angle), 0.0),
            rotation=quat_from_axis_angle((0, 0, 1), angle), draw=False, role="wall", **kw)
        out.append(segment.moved(at, turn))
    out.append(Element("tube", (outer, inner, height), role="wall", **kw).moved(at, turn))
    return out


def _grip_height(height: float) -> float:
    """Where along a thing's height (from its middle) a gripper takes it: the middle, or near the top if it is tall."""
    return 0.0 if height <= 0.09 else height / 2 - 0.04


def _side_grasps(size: Sequence[float], z: float = 0.0, limit: float = WIDEST_GRASP,
                 label: str = "") -> List[Grasp]:
    """Grips across X and across Y for something box-like, where it is narrow enough."""
    out = []
    if size[0] <= limit:
        out.append(Grasp((0.0, 0.0, z), (1.0, 0.0, 0.0), float(size[0]), label=label))
    if size[1] <= limit:
        out.append(Grasp((0.0, 0.0, z), (0.0, 1.0, 0.0), float(size[1]), label=label))
    return out


# ------------------------------------------------------------ basic shapes --
def _build_box(a: Args) -> BodyPlan:
    x, y, z = _size3(a["size"])
    if not a["hollow"]:
        plan = BodyPlan(elements=[_box((x, y, z), (0, 0, z / 2))], top=z, top_radius=min(x, y) / 2)
        plan.grasps = _side_grasps((x, y, z), z / 2 + _grip_height(z))
        return plan
    wall = min(float(a["wall"]), min(x, y) / 4, z / 3)
    lid = bool(a["lid"])
    plan = BodyPlan(elements=_open_box(x, y, z, wall, lid=lid), kind="object" if lid else "container")
    plan.cavity = Cavity((-(x / 2 - wall), -(y / 2 - wall), wall),
                         (x / 2 - wall, y / 2 - wall, z - (wall if lid else 0.0)), open_top=not lid)
    plan.grasps = _side_grasps((x, y, z), z / 2 + _grip_height(z))
    if not lid:
        plan.grasps += _rim_grasps(x, y, z, wall)
    else:
        plan.top, plan.top_radius = z, min(x, y) / 2
    plan.title = "Closed hollow box" if lid else "Open box"
    return plan


def _rim_grasps(x: float, y: float, z: float, wall: float) -> List[Grasp]:
    """Pinching one wall of an open container, from above."""
    grip_z = z - 0.02
    return [
        Grasp((-(x - wall) / 2, 0, grip_z), (1, 0, 0), wall, symmetry=2 * math.pi, label="rim"),
        Grasp(((x - wall) / 2, 0, grip_z), (1, 0, 0), wall, symmetry=2 * math.pi, label="rim"),
        Grasp((0, -(y - wall) / 2, grip_z), (0, 1, 0), wall, symmetry=2 * math.pi, label="rim"),
        Grasp((0, (y - wall) / 2, grip_z), (0, 1, 0), wall, symmetry=2 * math.pi, label="rim"),
    ]


def _build_ball(a: Args) -> BodyPlan:
    r = float(a["radius"])
    shell = min(float(a["wall"]), r * 0.9) if a["hollow"] else 0.0
    plan = BodyPlan(elements=[Element("sphere", (r,), shell=shell)])
    plan.grasps = [Grasp((0, 0, 0), (1, 0, 0), 2 * r, symmetry=0.0)] if 2 * r <= WIDEST_GRASP else []
    plan.features["round"] = True
    plan.features["radius"] = r
    plan.title = "Hollow ball" if a["hollow"] else ""
    return plan


def _build_cylinder(a: Args) -> BodyPlan:
    r, h, axis = float(a["radius"]), float(a["height"]), str(a["axis"])
    plan = BodyPlan()
    if a["hollow"]:
        wall = min(float(a["wall"]), r / 2)
        if axis == "z":
            plan.elements = _ring(r, r - wall, h, (0, 0, h / 2))
            if not a["open_ends"]:
                plan.elements.append(_cyl(r, wall, (0, 0, wall / 2), role="floor"))
                plan.kind = "container"
                plan.cavity = Cavity((-(r - wall), -(r - wall), wall), (r - wall, r - wall, h))
                plan.features["cavity_radius"] = r - wall
            plan.grasps = _round_grasps(r, h / 2 + _grip_height(h))
        else:
            plan.elements = _ring(r, r - wall, h, (0, 0, r), axis=axis)
            plan.grasps = _lying_grasps(r, axis, r)
        plan.title = "Tube" if a["open_ends"] or axis != "z" else "Cup"
        return plan
    if axis == "z":
        plan.elements = [_cyl(r, h, (0, 0, h / 2))]
        plan.top, plan.top_radius = h, r
        plan.grasps = _round_grasps(r, h / 2 + _grip_height(h))
    else:
        plan.elements = [_cyl(r, h, (0, 0, r), axis=axis)]
        plan.grasps = _lying_grasps(r, axis, r)
        plan.features["rolls"] = True
    return plan


def _round_grasps(radius: float, z: float) -> List[Grasp]:
    if 2 * radius > WIDEST_GRASP:
        return []
    return [Grasp((0, 0, z), (1, 0, 0), 2 * radius, symmetry=0.0)]


def _lying_grasps(radius: float, axis: str, z: float) -> List[Grasp]:
    """Across something round that lies along ``axis``."""
    if 2 * radius > WIDEST_GRASP:
        return []
    across = (0.0, 1.0, 0.0) if axis == "x" else (1.0, 0.0, 0.0)
    return [Grasp((0, 0, z), across, 2 * radius)]


def _build_capsule(a: Args) -> BodyPlan:
    r, length, axis = float(a["radius"]), float(a["length"]), str(a["axis"])
    if axis == "z":
        plan = BodyPlan(elements=[Element("capsule", (r, length), position=(0, 0, r + length / 2))])
        plan.grasps = _round_grasps(r, r + length / 2)
    else:
        plan = BodyPlan(elements=[Element("capsule", (r, length), position=(0, 0, r), rotation=_AXES[axis])])
        plan.grasps = _lying_grasps(r, axis, r)
        plan.features["rolls"] = True
    return plan


def _build_wedge(a: Args) -> BodyPlan:
    length, width, height = _size3(a["size"])
    v, f = wedge_mesh(length, width, height)
    plan = BodyPlan(elements=[Element("mesh", vertices=v, faces=f)], kind="object")
    plan.features["slope_deg"] = round(math.degrees(math.atan2(height, length)), 2)
    plan.features["rises_along"] = "+x"
    if width <= WIDEST_GRASP:
        plan.grasps = [Grasp((length / 4, 0, height / 2), (0, 1, 0), width)]
    return plan


def _build_cone(a: Args) -> BodyPlan:
    r, h, sides = float(a["radius"]), float(a["height"]), int(a["sides"])
    smooth = sides == 0
    v, f = cone_mesh(r, h, 28 if smooth else sides)
    render = {"type": "cone", "radius": r, "length": h, "sides": 0 if smooth else sides}
    plan = BodyPlan(elements=[Element("mesh", vertices=v, faces=f, position=(0, 0, h / 2), render=render)])
    plan.title = "Cone" if smooth else "Pyramid"
    return plan


def _build_prism(a: Args) -> BodyPlan:
    r, h, sides = float(a["radius"]), float(a["height"]), int(a["sides"])
    v, f = prism_mesh(r, h, sides)
    render = {"type": "prism", "radius": r, "length": h, "sides": sides}
    plan = BodyPlan(elements=[Element("mesh", vertices=v, faces=f, position=(0, 0, h / 2), render=render)])
    plan.top, plan.top_radius = h, r * math.cos(math.pi / sides)
    flats = 2 * r * math.cos(math.pi / sides)
    if sides % 2 == 0 and flats <= WIDEST_GRASP:
        # Even prisms have opposite flats; the mesh is turned so one pair faces along X.
        plan.grasps = [Grasp((0, 0, h / 2 + _grip_height(h)), (1, 0, 0), flats, symmetry=2 * math.pi / sides)]
    return plan


def _build_compound(a: Args) -> BodyPlan:
    elements: List[Element] = []
    for piece in a["pieces"]:
        shape = piece["shape"]
        at = tuple(piece.get("at", (0.0, 0.0, 0.0)))
        rot = piece.get("rotation", (0.0, 0.0, 0.0))
        quat = quat_from_rpy(*(math.radians(float(v)) for v in rot))
        common = {"material": piece.get("material"), "color": parse_color(piece.get("color"))}
        if shape == "box":
            e = Element("box", _size3(piece.get("size", 0.05)), **common)
        elif shape == "ball":
            e = Element("sphere", (float(piece.get("radius", 0.02)),), **common)
        elif shape == "cylinder":
            e = Element("cylinder", (float(piece.get("radius", 0.02)), float(piece.get("height", 0.05))), **common)
        else:
            e = Element("capsule", (float(piece.get("radius", 0.02)), float(piece.get("length", 0.05))), **common)
        elements.append(e.moved(at, quat))
    plan = BodyPlan(elements=elements)
    low, high = plan.bounds()
    size = high - low
    centre = (low + high) / 2
    z = float(centre[2] + _grip_height(float(size[2])))
    plan.grasps = [Grasp((float(centre[0]), float(centre[1]), z), g.axis, g.width)
                   for g in _side_grasps(size, 0.0)]
    return plan


# --------------------------------------------------------------- containers --
def _container(size: Sequence[float], wall: float, rim_grasps: bool = True) -> BodyPlan:
    x, y, z = size
    wall = min(wall, min(x, y) / 4, z / 2)
    plan = BodyPlan(elements=_open_box(x, y, z, wall), kind="container")
    plan.cavity = Cavity((-(x / 2 - wall), -(y / 2 - wall), wall), (x / 2 - wall, y / 2 - wall, z))
    plan.grasps = _side_grasps((x, y, z), z / 2 + _grip_height(z))
    if rim_grasps and z >= 0.03:
        plan.grasps += _rim_grasps(x, y, z, wall)
    return plan


def _build_bin(a: Args) -> BodyPlan:
    return _container(_size3(a["size"]), float(a["wall"]))


def _build_tray(a: Args) -> BodyPlan:
    return _container(_size3(a["size"]), float(a["wall"]), rim_grasps=False)


def _build_cup(a: Args) -> BodyPlan:
    return _build_cylinder({"radius": a["radius"], "height": a["height"], "axis": "z", "hollow": True,
                            "wall": a["wall"], "open_ends": False})


def _build_tube(a: Args) -> BodyPlan:
    return _build_cylinder({"radius": a["radius"], "height": a["length"], "axis": a["axis"], "hollow": True,
                            "wall": a["wall"], "open_ends": True})


def _build_ring(a: Args) -> BodyPlan:
    outer, hole, h = float(a["radius"]), float(a["hole"]), float(a["height"])
    hole = min(hole, outer - 0.003)
    plan = BodyPlan(elements=_ring(outer, hole, h, (0, 0, h / 2)))
    plan.features["hole_radius"] = hole
    # A ring is taken by one side of its band, so the hole stays free for what it goes over.
    band = outer - hole
    plan.grasps = [Grasp(((outer + hole) / 2, 0, h / 2), (1, 0, 0), band, symmetry=2 * math.pi, label="band"),
                   Grasp((-(outer + hole) / 2, 0, h / 2), (1, 0, 0), band, symmetry=2 * math.pi, label="band")]
    if 2 * outer <= WIDEST_GRASP:
        plan.grasps.append(Grasp((0, 0, h / 2), (1, 0, 0), 2 * outer, symmetry=0.0))
    return plan


# ----------------------------------------------------------------- surfaces --
def _build_platform(a: Args) -> BodyPlan:
    x, y, z = _size3(a["size"])
    return BodyPlan(elements=[_box((x, y, z), (0, 0, z / 2))], kind="surface", top=z, top_radius=min(x, y) / 2)


def _build_shelf(a: Args) -> BodyPlan:
    depth, width, height = _size3(a["size"])
    board = float(a["board"])
    elements = [
        _box((depth, width, board), (0, 0, height - board / 2), role="top"),
        _box((depth, board, height - board), (0, -(width - board) / 2, (height - board) / 2), role="side"),
        _box((depth, board, height - board), (0, (width - board) / 2, (height - board) / 2), role="side"),
    ]
    plan = BodyPlan(elements=elements, kind="surface", top=height, top_radius=min(depth, width) / 2)
    plan.features["clearance_under"] = round(height - board, 4)
    return plan


def _build_ramp(a: Args) -> BodyPlan:
    plan = _build_wedge(a)
    plan.kind = "surface"
    plan.grasps = []
    return plan


def _build_chute(a: Args) -> BodyPlan:
    length, width, height = _size3(a["size"])
    rail, lip = float(a["rail"]), 0.008
    v, f = wedge_mesh(length, width, height)
    elements = [Element("mesh", vertices=v, faces=f)]
    slope = math.atan2(height, length)
    run = math.hypot(length, height)
    for side in (-1, 1):
        # A rail along each edge of the slope, lying on it.
        centre = (0.0, side * (width - lip) / 2, height / 2 + (rail / 2) * math.cos(slope))
        elements.append(Element("box", (run, lip, rail), position=centre,
                                rotation=quat_from_rpy(0.0, -slope, 0.0), role="rail"))
    plan = BodyPlan(elements=elements, kind="surface")
    plan.features["slope_deg"] = round(math.degrees(slope), 2)
    plan.features["rises_along"] = "+x"
    plan.features["inner_width"] = round(width - 2 * lip, 4)
    return plan


def _build_wall(a: Args) -> BodyPlan:
    x, y, z = _size3(a["size"])
    return BodyPlan(elements=[_box((x, y, z), (0, 0, z / 2))], kind="surface")


def _build_mat(a: Args) -> BodyPlan:
    x, y = (float(v) for v in a["size"])
    t = float(a["thickness"])
    return BodyPlan(elements=[_box((x, y, t), (0, 0, t / 2))], kind="surface", top=t, top_radius=min(x, y) / 2)


def _build_post(a: Args) -> BodyPlan:
    r, h, base = float(a["radius"]), float(a["height"]), float(a["base"])
    elements = [_cyl(base, 0.008, (0, 0, 0.004), role="base"), _cyl(r, h, (0, 0, 0.008 + h / 2), role="post")]
    plan = BodyPlan(elements=elements, kind="surface")
    plan.features.update(post_radius=r, post_height=h, base_radius=base, base_height=0.008)
    return plan


def _build_hole_plate(a: Args) -> BodyPlan:
    x, y, z = _size3(a["size"])
    hole, shape = float(a["hole"]), str(a["shape"])
    hole = min(hole, min(x, y) - 0.02)
    elements: List[Element] = []
    if shape == "square":
        edge_x, edge_y = (x - hole) / 2, (y - hole) / 2
        elements += [
            _box((edge_x, y, z), (-(hole + edge_x) / 2, 0, z / 2)), _box((edge_x, y, z), ((hole + edge_x) / 2, 0, z / 2)),
            _box((hole, edge_y, z), (0, -(hole + edge_y) / 2, z / 2)), _box((hole, edge_y, z), (0, (hole + edge_y) / 2, z / 2)),
        ]
    else:
        # A round hole: a ring of segments, squared off to the plate's outline by four corner blocks.
        sides = 12
        outer = min(x, y) / 2
        elements += _ring(outer, hole / 2, z, (0, 0, z / 2), sides=sides)
        for element in elements:
            if element.kind == "box":
                element.draw = True
        elements = [e for e in elements if e.kind != "tube"]
        corner = outer * (1 - math.cos(math.pi / 4))
        for sx in (-1, 1):
            for sy in (-1, 1):
                elements.append(_box((corner, corner, z), (sx * (x / 2 - corner / 2), sy * (y / 2 - corner / 2), z / 2)))
    plan = BodyPlan(elements=elements, kind="container")
    plan.cavity = Cavity((-hole / 2, -hole / 2, 0.0), (hole / 2, hole / 2, z))
    plan.features.update(hole=hole, hole_shape=shape, depth=z)
    return plan


def _build_zone(a: Args) -> BodyPlan:
    size = a["size"]
    if a["shape"] == "round":
        r = float(size[0]) / 2
        elements = [_cyl(r, 0.002, (0, 0, 0.001), collide=False)]
    else:
        elements = [_box((float(size[0]), float(size[1]), 0.002), (0, 0, 0.001), collide=False)]
    plan = BodyPlan(elements=elements, kind="zone")
    plan.features.update(shape=a["shape"], size=[float(size[0]), float(size[1])])
    return plan


# ----------------------------------------------------------------- fixtures --
def _build_drawer(a: Args) -> BodyPlan:
    depth, width, height = _size3(a["size"])
    travel = min(float(a["travel"]), depth - 0.04)
    t = 0.008
    # The cabinet: a sleeve that is open at the front (towards -X).
    body = [
        _box((depth, width, t), (0, 0, t / 2), role="floor"),
        _box((depth, width, t), (0, 0, height - t / 2), role="top"),
        _box((depth, t, height - 2 * t), (0, -(width - t) / 2, height / 2), role="side"),
        _box((depth, t, height - 2 * t), (0, (width - t) / 2, height / 2), role="side"),
        _box((t, width - 2 * t, height - 2 * t), ((depth - t) / 2, 0, height / 2), role="back"),
    ]
    gap = 0.002
    d_len, d_wid, d_hgt = depth - t - 0.004, width - 2 * t - 2 * gap, height - 2 * t - 2 * gap
    wall = 0.006
    # The drawer, in its own frame: origin at the middle of its underside.
    tray = _open_box(d_len, d_wid, d_hgt * 0.8, wall, material=None)
    front = _box((wall, width - 0.004, height - 0.004), (-(d_len / 2 + wall / 2), 0, d_hgt / 2 - gap), role="front")
    stand = 0.036                                   # the bar stands this far off the front
    bar_x = -(d_len / 2 + wall + stand)
    bar_z = d_hgt / 2
    bar_len = min(0.07, (height - 0.004) * 0.8)
    # An upright bar: a gripper coming from above takes it from both sides, with
    # nothing to squeeze between the bar and the drawer front.
    handle = [
        _cyl(0.006, bar_len, (bar_x, 0, bar_z), axis="z", material="steel", role="handle"),
        _cyl(0.004, stand, (bar_x + stand / 2, 0, bar_z + bar_len / 2 - 0.008), axis="x", material="steel", role="handle"),
        _cyl(0.004, stand, (bar_x + stand / 2, 0, bar_z - bar_len / 2 + 0.008), axis="x", material="steel", role="handle"),
    ]
    joint = Joint("slide", "prismatic", origin=(0.002 - t / 2, 0, t + gap), axis=(-1, 0, 0), lower=0.0,
                  upper=travel, friction=float(a["resistance"]), title="drawer",
                  states={"closed": 0.0, "open": travel})
    part = Part("drawer", tray + [front] + handle, joint)
    plan = BodyPlan(elements=body, parts=[part], kind="fixture")
    plan.cavity = Cavity((-(d_len / 2 - wall), -(d_wid / 2 - wall), wall),
                         (d_len / 2 - wall, d_wid / 2 - wall, d_hgt * 0.8), part="drawer")
    plan.grasps = [Grasp((bar_x, 0, bar_z), (0, 1, 0), 0.012, symmetry=2 * math.pi, part="drawer", label="handle")]
    plan.top, plan.top_radius = height, min(depth, width) / 2
    plan.features.update(opens_along="-x", travel=travel, handle_standoff=stand,
                         front=[-(d_len / 2 + wall), 0.0, d_hgt / 2 - gap])
    return plan


def _build_button(a: Args) -> BodyPlan:
    r, travel = float(a["radius"]), float(a["travel"])
    base_r, base_h, cap_h = r + 0.012, 0.016, 0.012
    body = [_cyl(base_r, base_h, (0, 0, base_h / 2), role="base")]
    cap = [_cyl(r, cap_h + travel, (0, 0, -(cap_h + travel) / 2), color=parse_color(a["cap_color"]), role="cap")]
    # The cap's frame is its top face; it travels down into the base.
    joint = Joint("press", "prismatic", origin=(0, 0, base_h + cap_h), axis=(0, 0, -1), lower=0.0, upper=travel,
                  spring=float(a["force"]), rest=0.0, title="button",
                  states={"released": 0.0, "pressed": travel})
    # The base is hollow where the cap goes; a ring keeps the look and leaves room.
    body = [_cyl(base_r, 0.004, (0, 0, 0.002), role="base")] + _ring(base_r, r + 0.0015, base_h - 0.004,
                                                                     (0, 0, 0.004 + (base_h - 0.004) / 2))
    plan = BodyPlan(elements=body, parts=[Part("cap", cap, joint)], kind="fixture")
    plan.features.update(press_point=[0.0, 0.0, base_h + cap_h], cap_radius=r, travel=travel,
                         press_force=float(a["force"]))
    return plan


def _build_lever(a: Args) -> BodyPlan:
    length, throw = float(a["length"]), math.radians(float(a["throw"]))
    base = [_box((0.07, 0.05, 0.02), (0, 0, 0.01), role="base")]
    arm = [
        _cyl(0.007, length, (0, 0, length / 2), material="steel", role="lever"),
        Element("sphere", (0.014,), position=(0, 0, length), color=parse_color(a["knob_color"]), role="knob"),
    ]
    joint = Joint("tilt", "revolute", origin=(0, 0, 0.02), axis=(0, 1, 0), lower=-throw, upper=throw,
                  friction=float(a["resistance"]), rest=-throw, title="lever",
                  states={"off": -throw, "on": throw})
    plan = BodyPlan(elements=base, parts=[Part("lever", arm, joint)], kind="fixture")
    plan.features.update(length=length, throw_deg=float(a["throw"]), flips_along="+x")
    return plan


def _build_door(a: Args) -> BodyPlan:
    depth, width, height = _size3(a["size"])
    t = 0.008
    # A cupboard open at the front (-X), with a door hinged on its -Y edge.
    body = [
        _box((depth, width, t), (0, 0, t / 2), role="floor"),
        _box((depth, width, t), (0, 0, height - t / 2), role="top"),
        _box((depth, t, height - 2 * t), (0, -(width - t) / 2, height / 2), role="side"),
        _box((depth, t, height - 2 * t), (0, (width - t) / 2, height / 2), role="side"),
        _box((t, width - 2 * t, height - 2 * t), ((depth - t) / 2, 0, height / 2), role="back"),
    ]
    door_w, door_h = width - 0.004, height - 0.004
    stand = 0.036
    # The door's frame sits on the hinge line; the door reaches along +Y from it.
    panel = _box((t, door_w, door_h), (-t / 2, door_w / 2, 0), role="door")
    bar_y = door_w - 0.03
    handle = [
        _cyl(0.006, 0.08, (-t - stand, bar_y, 0), axis="z", material="steel", role="handle"),
        _cyl(0.004, stand, (-t - stand / 2, bar_y, 0.03), axis="x", material="steel", role="handle"),
        _cyl(0.004, stand, (-t - stand / 2, bar_y, -0.03), axis="x", material="steel", role="handle"),
    ]
    swing = math.radians(float(a["swing"]))
    joint = Joint("hinge", "revolute", origin=(-depth / 2 - 0.001, -door_w / 2, height / 2), axis=(0, 0, 1),
                  lower=0.0, upper=swing, friction=float(a["resistance"]), title="door",
                  states={"closed": 0.0, "open": swing})
    plan = BodyPlan(elements=body, parts=[Part("door", [panel] + handle, joint)], kind="fixture")
    plan.cavity = Cavity((-(depth / 2 - t), -(width / 2 - t), t), (depth / 2 - t, width / 2 - t, height - t),
                         open_top=False)
    plan.grasps = [Grasp((-t - stand, bar_y, 0), (0, 1, 0), 0.012, symmetry=2 * math.pi, part="door", label="handle")]
    plan.top, plan.top_radius = height, min(depth, width) / 2
    plan.features.update(opens_along="-x", swing_deg=float(a["swing"]), handle_standoff=stand)
    return plan


# -------------------------------------------------------------------- tools --
def _build_hammer(a: Args) -> BodyPlan:
    length = float(a["length"])
    head = (0.028, 0.076, 0.028)
    handle_r = 0.011
    z = head[2] / 2
    elements = [
        _cyl(handle_r, length, (length / 2, 0, z), axis="x", role="handle"),
        _box(head, (length + head[0] / 2 - 0.004, 0, z), material="steel", role="head"),
    ]
    plan = BodyPlan(elements=elements, kind="tool")
    # Take it as close to the head as a finger fits, where the weight is: two centimetres
    # further along the handle and the head turns in the pads. The middle is second best.
    plan.grasps = [Grasp((length - 0.022, 0, z), (0, 1, 0), 2 * handle_r, label="handle, by the head"),
                   Grasp((length / 2, 0, z), (0, 1, 0), 2 * handle_r, label="handle")]
    return plan


def _build_mallet(a: Args) -> BodyPlan:
    length = float(a["length"])
    head_r, head_len, handle_r = 0.024, 0.07, 0.010
    elements = [
        _cyl(handle_r, length, (length / 2, 0, head_r), axis="x", role="handle"),
        _cyl(head_r, head_len, (length + head_r - 0.006, 0, head_r), axis="y", material="rubber", role="head"),
    ]
    plan = BodyPlan(elements=elements, kind="tool")
    plan.grasps = [Grasp((length - 0.024, 0, head_r), (0, 1, 0), 2 * handle_r, label="handle, by the head"),
                   Grasp((length / 2, 0, head_r), (0, 1, 0), 2 * handle_r, label="handle")]
    return plan


def _build_wrench(a: Args) -> BodyPlan:
    length = float(a["length"])
    thick, shaft_w, end_r = 0.006, 0.016, 0.015
    elements = [
        _box((length - 2 * end_r, shaft_w, thick), (0, 0, thick / 2), role="shaft"),
        _cyl(end_r, thick + 0.001, (-(length / 2 - end_r), 0, (thick + 0.001) / 2), role="ring end"),
        _cyl(end_r, thick + 0.001, ((length / 2 - end_r), 0, (thick + 0.001) / 2), role="open end"),
        _cyl(end_r * 0.55, 0.0005, (-(length / 2 - end_r), 0, thick + 0.0012), collide=False,
             color=(0.12, 0.12, 0.13), role="hole"),
    ]
    plan = BodyPlan(elements=elements, kind="tool", top=thick, top_radius=shaft_w / 2)
    plan.grasps = [Grasp((0, 0, thick / 2), (0, 1, 0), shaft_w, label="shaft")]
    plan.features["flat"] = True
    return plan


def _build_screwdriver(a: Args) -> BodyPlan:
    length = float(a["length"])
    handle_r, handle_len, shaft_r = 0.014, 0.09, float(a.get("_shaft_radius", 0.003))
    elements = [
        _cyl(handle_r, handle_len, (handle_len / 2, 0, handle_r), axis="x",
             color=parse_color(a["handle_color"]), role="handle"),
        _cyl(shaft_r, length, (handle_len + length / 2, 0, handle_r), axis="x", material="steel", role="shaft"),
    ]
    plan = BodyPlan(elements=elements, kind="tool")
    plan.grasps = [Grasp((handle_len / 2 + 0.01, 0, handle_r), (0, 1, 0), 2 * handle_r, label="handle")]
    return plan


def _build_hex_key(a: Args) -> BodyPlan:
    long_arm, short_arm, thick = float(a["length"]), float(a["length"]) * 0.35, float(a["thickness"])
    elements = [
        _box((long_arm, thick, thick), (long_arm / 2, 0, thick / 2), role="long arm"),
        _box((thick, short_arm, thick), (thick / 2, short_arm / 2, thick / 2), role="short arm"),
    ]
    plan = BodyPlan(elements=elements, kind="tool", top=thick, top_radius=thick / 2)
    plan.grasps = [Grasp((long_arm * 0.6, 0, thick / 2), (0, 1, 0), thick, label="long arm")]
    plan.features["flat"] = True
    return plan


# -------------------------------------------------------------------- parts --
def _build_bolt(a: Args) -> BodyPlan:
    size, length = float(a["size"]), float(a["length"])
    head_r, head_h = size * 0.9, size * 0.65
    v, f = prism_mesh(head_r, head_h, 6)
    elements = [
        Element("mesh", vertices=v, faces=f, position=(0, 0, head_h / 2),
                render={"type": "prism", "radius": head_r, "length": head_h, "sides": 6}, role="head"),
        _cyl(size / 2, length, (0, 0, head_h + length / 2), role="shank"),
    ]
    plan = BodyPlan(elements=elements, kind="object")
    plan.grasps = [Grasp((0, 0, head_h + length * 0.6), (1, 0, 0), size, symmetry=0.0, label="shank")]
    plan.features["stands_on"] = "head"
    return plan


def _build_nut(a: Args) -> BodyPlan:
    size = float(a["size"])
    r, h = size * 0.9, size * 0.8
    v, f = prism_mesh(r, h, 6)
    elements = [
        Element("mesh", vertices=v, faces=f, position=(0, 0, h / 2),
                render={"type": "prism", "radius": r, "length": h, "sides": 6}),
        _cyl(size / 2, 0.0006, (0, 0, h + 0.0003), collide=False, color=(0.10, 0.10, 0.11), role="hole"),
    ]
    plan = BodyPlan(elements=elements, kind="object", top=h, top_radius=r * 0.5)
    flats = 2 * r * math.cos(math.pi / 6)
    plan.grasps = [Grasp((0, 0, h / 2), (1, 0, 0), flats, symmetry=math.pi / 3)]
    plan.features["flat"] = h < 0.014
    return plan


def _build_washer(a: Args) -> BodyPlan:
    r, t = float(a["radius"]), float(a["thickness"])
    elements = [
        _cyl(r, t, (0, 0, t / 2)),
        _cyl(r * 0.45, 0.0005, (0, 0, t + 0.0003), collide=False, color=(0.10, 0.10, 0.11), role="hole"),
    ]
    plan = BodyPlan(elements=elements, kind="object", top=t, top_radius=r)
    plan.features["flat"] = True
    return plan


def _build_plate(a: Args) -> BodyPlan:
    x, y = (float(v) for v in a["size"])
    t = float(a["thickness"])
    plan = BodyPlan(elements=[_box((x, y, t), (0, 0, t / 2))], kind="object", top=t, top_radius=min(x, y) / 2)
    plan.grasps = _side_grasps((x, y, t), t / 2)
    plan.features["flat"] = t < 0.02
    return plan


def _build_bar(a: Args) -> BodyPlan:
    length, w = float(a["length"]), float(a["width"])
    plan = BodyPlan(elements=[_box((length, w, w), (0, 0, w / 2))], kind="object", top=w, top_radius=w / 2)
    plan.grasps = [Grasp((0, 0, w / 2), (0, 1, 0), w)]
    return plan


def _build_bracket(a: Args) -> BodyPlan:
    length, leg, t = float(a["length"]), float(a["leg"]), float(a["thickness"])
    elements = [
        _box((length, leg, t), (0, 0, t / 2), role="foot"),
        _box((length, t, leg - t), (0, -(leg - t) / 2, t + (leg - t) / 2), role="upright"),
    ]
    plan = BodyPlan(elements=elements, kind="object")
    plan.grasps = [Grasp((0, -(leg - t) / 2, leg - 0.015), (0, 1, 0), t, symmetry=2 * math.pi, label="upright")]
    return plan


def _build_brick(a: Args) -> BodyPlan:
    x, y, z = _size3(a["size"])
    plan = BodyPlan(elements=[_box((x, y, z), (0, 0, z / 2))], top=z, top_radius=min(x, y) / 2)
    plan.grasps = _side_grasps((x, y, z), z / 2)
    return plan


def _build_plank(a: Args) -> BodyPlan:
    x, y, z = _size3(a["size"])
    plan = BodyPlan(elements=[_box((x, y, z), (0, 0, z / 2))], top=z, top_radius=min(x, y) / 2)
    plan.grasps = _side_grasps((x, y, z), z / 2)
    plan.features["flat"] = z < 0.02
    return plan


def _build_domino(a: Args) -> BodyPlan:
    x, y, z = _size3(a["size"])
    plan = BodyPlan(elements=[_box((x, y, z), (0, 0, z / 2))])
    plan.grasps = [Grasp((0, 0, z - 0.012), (1, 0, 0), x)]
    plan.features.update(falls_along="x", thickness=x, tall=z)
    return plan


def _build_can(a: Args) -> BodyPlan:
    r, h = float(a["radius"]), float(a["height"])
    plan = BodyPlan(elements=[_cyl(r, h, (0, 0, h / 2))], top=h, top_radius=r)
    plan.grasps = _round_grasps(r, h / 2 + _grip_height(h))
    # A thin shell, not a solid slug: about a tenth of the metal.
    wall = 0.0006
    shell = (2 * math.pi * r * h + 2 * math.pi * r * r) * wall
    plan.mass = shell * get_material(a["material"]).density + float(a["fill"])
    plan.features["hollow"] = True
    return plan


def _build_bottle(a: Args) -> BodyPlan:
    r, h = float(a["radius"]), float(a["height"])
    body_h, neck_r = h * 0.72, r * 0.38
    elements = [
        _cyl(r, body_h, (0, 0, body_h / 2), role="body"),
        _cyl(neck_r, h - body_h, (0, 0, body_h + (h - body_h) / 2), role="neck"),
        _cyl(neck_r * 1.15, 0.012, (0, 0, h - 0.006), color=parse_color(a["cap_color"]), role="cap"),
    ]
    plan = BodyPlan(elements=elements)
    plan.grasps = _round_grasps(r, body_h - 0.03)
    wall = 0.001
    shell = (2 * math.pi * r * body_h + 2 * math.pi * r * r) * wall
    plan.mass = shell * get_material(a["material"]).density + float(a["fill"])
    plan.features.update(hollow=True, tall=h)
    return plan


def _build_peg(a: Args) -> BodyPlan:
    size, h, shape = float(a["size"]), float(a["height"]), str(a["shape"])
    if shape == "square":
        plan = BodyPlan(elements=[_box((size, size, h), (0, 0, h / 2))], top=h, top_radius=size / 2)
        plan.grasps = _side_grasps((size, size, h), h - 0.025)
    else:
        plan = BodyPlan(elements=[_cyl(size / 2, h, (0, 0, h / 2))], top=h, top_radius=size / 2)
        plan.grasps = _round_grasps(size / 2, h - 0.025)
    plan.features.update(peg=size, peg_shape=shape)
    return plan


def _build_puck(a: Args) -> BodyPlan:
    r, h = float(a["radius"]), float(a["height"])
    plan = BodyPlan(elements=[_cyl(r, h, (0, 0, h / 2))], top=h, top_radius=r)
    plan.grasps = _round_grasps(r, h / 2)
    plan.features["flat"] = h < 0.02
    return plan


def _build_weight(a: Args) -> BodyPlan:
    mass = float(a["mass_kg"])
    density = get_material(a["material"]).density
    # A squat cylinder as tall as its radius, with a knob to take it by.
    knob_r, knob_h, stem_r, stem_h = 0.014, 0.014, 0.008, 0.012
    extra = math.pi * (knob_r ** 2 * knob_h + stem_r ** 2 * stem_h)
    volume = max(mass / density - extra, 1e-7)
    r = (volume / math.pi) ** (1.0 / 3.0)
    elements = [
        _cyl(r, r, (0, 0, r / 2), role="body"),
        _cyl(stem_r, stem_h, (0, 0, r + stem_h / 2), role="stem"),
        _cyl(knob_r, knob_h, (0, 0, r + stem_h + knob_h / 2), role="knob"),
    ]
    plan = BodyPlan(elements=elements, mass=mass, top=r + stem_h + knob_h, top_radius=knob_r)
    plan.grasps = [Grasp((0, 0, r + stem_h + knob_h / 2), (1, 0, 0), 2 * knob_r, symmetry=0.0, label="knob")]
    plan.title = f"{mass:g} kg weight"
    return plan


def _build_pallet(a: Args) -> BodyPlan:
    x, y, z = _size3(a["size"])
    deck = z * 0.3
    runner = z - deck
    elements = [_box((x, y, deck), (0, 0, runner + deck / 2), role="deck")]
    for sy in (-1, 0, 1):
        elements.append(_box((x, y * 0.12, runner), (0, sy * (y / 2 - y * 0.06), runner / 2), role="runner"))
    return BodyPlan(elements=elements, kind="surface", top=z, top_radius=min(x, y) / 2)


# ----------------------------------------------------------------- registry --
P = Param
_HOLLOW = (
    P("hollow", "boolean", False, "Make it a shell instead of a solid."),
    P("wall", "length", 0.006, "Wall thickness when hollow.", 0.001, 0.05),
)


def _register_builtin() -> None:
    reg = register_type

    # ---- basic shapes ----
    reg(ThingType(
        "box", "Box", "shape",
        "A block. Solid by default; hollow makes an open box that holds things, and a lid closes it.",
        _build_box,
        (P("size", "size3", [0.08, 0.08, 0.08], "Edge lengths [x, y, z]. One number makes a cube.", 0.004, 1.2),
         *_HOLLOW,
         P("lid", "boolean", False, "Close a hollow box. What is inside stays inside.")),
        material="plastic", color="orange",
        notes="A gripper takes a box across any side narrower than 11.6 cm.",
        example={"type": "box", "size": 0.06, "material": "wood", "at": [0.5, 0.1]},
    ))
    reg(ThingType(
        "ball", "Ball", "shape",
        "A sphere. It rolls, and bounces as its material says. A hollow ball is lighter and slower to get rolling.",
        _build_ball,
        (P("radius", "length", 0.03, "Radius.", 0.004, 0.3), *_HOLLOW),
        material="rubber", color="red",
        notes="A hollow ball is a shell for its weight and its roll only: nothing can be put inside it. "
              "Use a hollow box or a cup to hold things.",
        example={"type": "ball", "radius": 0.025, "material": "steel", "at": [0.45, -0.1]},
    ))
    reg(ThingType(
        "cylinder", "Cylinder", "shape",
        "A round bar. Standing (axis z) it stays put; lying (axis x or y) it rolls. Hollow makes a cup or a tube.",
        _build_cylinder,
        (P("radius", "length", 0.03, "Radius.", 0.003, 0.3),
         P("height", "length", 0.08, "Length along its axis.", 0.004, 1.0),
         P("axis", "choice", "z", "Which way its axis points.", choices=("z", "x", "y")),
         *_HOLLOW,
         P("open_ends", "boolean", False, "Hollow only: leave both ends open (a tube) instead of adding a floor (a cup).")),
        material="plastic", color="blue",
    ))
    reg(ThingType(
        "capsule", "Capsule", "shape",
        "A bar with round ends, like a pill. It rolls when it lies down.",
        _build_capsule,
        (P("radius", "length", 0.015, "Radius.", 0.003, 0.2),
         P("length", "length", 0.06, "Length of the straight part, without the round ends.", 0.0, 1.0),
         P("axis", "choice", "x", "Which way its axis points.", choices=("x", "y", "z"))),
        material="plastic", color="yellow",
    ))
    reg(ThingType(
        "wedge", "Wedge", "shape",
        "A loose ramp-shaped block that rises along +X. Things slide or roll down it.",
        _build_wedge,
        (P("size", "size3", [0.12, 0.08, 0.05], "[length, width, height]. The slope is height over length.", 0.01, 1.2),),
        material="wood",
        notes="For a slope that stays where it is put, use `ramp`.",
    ))
    reg(ThingType(
        "cone", "Cone", "shape",
        "A cone standing on its base. With 3 to 8 sides it is a pyramid.",
        _build_cone,
        (P("radius", "length", 0.04, "Radius of the base.", 0.005, 0.3),
         P("height", "length", 0.08, "Height.", 0.005, 0.6),
         P("sides", "integer", 0, "0 for a round cone, 3 to 8 for a pyramid.", 0, 8)),
        material="plastic", color="orange",
        notes="Its sides slope, so a gripper cannot hold it.",
    ))
    reg(ThingType(
        "prism", "Prism", "shape",
        "A bar with a regular polygon as its cross-section, standing on end: a triangle, a hexagon and so on.",
        _build_prism,
        (P("radius", "length", 0.03, "From the middle to a corner.", 0.004, 0.3),
         P("height", "length", 0.06, "Height.", 0.004, 0.6),
         P("sides", "integer", 6, "Number of sides.", 3, 12)),
        material="plastic", color="green",
    ))
    reg(ThingType(
        "compound", "Compound", "shape",
        "Your own rigid thing, put together from boxes, balls, cylinders and capsules, each with its own material.",
        _build_compound,
        (P("pieces", "pieces", [{"shape": "box", "size": [0.08, 0.02, 0.02]},
                                {"shape": "box", "size": [0.02, 0.02, 0.06], "at": [0.03, 0, 0.04]}],
           "The shapes it is made of. Each: shape (box | ball | cylinder | capsule), its size (size, or radius "
           "with height or length), at [x, y, z], rotation [roll, pitch, yaw] in degrees, material, color."),),
        material="plastic",
        notes="Pieces may overlap; they move as one. Different materials give each piece its own weight, grip and bounce.",
        example={"type": "compound", "name": "tee", "at": [0.5, 0.0], "pieces": [
            {"shape": "box", "size": [0.10, 0.02, 0.02], "material": "steel"},
            {"shape": "box", "size": [0.02, 0.02, 0.06], "at": [0, 0, 0.04], "material": "wood"}]},
    ))

    # ---- containers ----
    reg(ThingType(
        "bin", "Bin", "container",
        "A fixed open box to drop things into.",
        _build_bin,
        (P("size", "size3", [0.20, 0.16, 0.07], "Outside [x, y, z].", 0.03, 1.0),
         P("wall", "length", 0.006, "Wall thickness.", 0.002, 0.05)),
        material="plastic", color="blue", static=True,
        example={"type": "bin", "name": "bin", "at": [0.5, -0.24]},
    ))
    reg(ThingType(
        "crate", "Crate", "container",
        "An open wooden box that can be moved, with or without what is in it.",
        _build_bin,
        (P("size", "size3", [0.18, 0.11, 0.08], "Outside [x, y, z].", 0.03, 1.0),
         P("wall", "length", 0.008, "Wall thickness.", 0.002, 0.05)),
        material="wood",
        notes="Narrower than 11.6 cm on one side, a gripper can lift the whole crate; otherwise it takes it by the rim.",
    ))
    reg(ThingType(
        "tray", "Tray", "container",
        "A shallow open tray that can be moved.",
        _build_tray,
        (P("size", "size3", [0.24, 0.11, 0.025], "Outside [x, y, z].", 0.03, 1.0),
         P("wall", "length", 0.005, "Wall thickness.", 0.002, 0.05)),
        material="plastic", color="gray",
    ))
    reg(ThingType(
        "cup", "Cup", "container",
        "A round cup, open at the top.",
        _build_cup,
        (P("radius", "length", 0.04, "Outside radius.", 0.01, 0.3),
         P("height", "length", 0.09, "Height.", 0.01, 0.6),
         P("wall", "length", 0.004, "Wall thickness.", 0.001, 0.05)),
        material="plastic", color="white",
    ))
    reg(ThingType(
        "tube", "Tube", "container",
        "A pipe, open at both ends. Lying down it rolls; standing up, things drop through it.",
        _build_tube,
        (P("radius", "length", 0.025, "Outside radius.", 0.006, 0.3),
         P("length", "length", 0.12, "Length.", 0.01, 1.0),
         P("wall", "length", 0.003, "Wall thickness.", 0.001, 0.05),
         P("axis", "choice", "x", "Which way it points.", choices=("x", "y", "z"))),
        material="steel",
    ))
    reg(ThingType(
        "ring", "Ring", "container",
        "A flat ring with a hole through it, to drop over a post.",
        _build_ring,
        (P("radius", "length", 0.04, "Outside radius.", 0.01, 0.2),
         P("hole", "length", 0.022, "Radius of the hole.", 0.004, 0.19),
         P("height", "length", 0.016, "Thickness.", 0.004, 0.1)),
        material="rubber", color="yellow",
    ))

    # ---- surfaces and structures ----
    reg(ThingType(
        "platform", "Platform", "surface",
        "A fixed block to put things on.",
        _build_platform,
        (P("size", "size3", [0.16, 0.16, 0.06], "[x, y, z].", 0.01, 1.2),),
        material="wood", static=True,
    ))
    reg(ThingType(
        "shelf", "Shelf", "surface",
        "A fixed board on two sides. Things go on top of it or underneath it.",
        _build_shelf,
        (P("size", "size3", [0.16, 0.26, 0.12], "[depth x, width y, height z].", 0.04, 1.0),
         P("board", "length", 0.012, "Board thickness.", 0.004, 0.05)),
        material="wood", static=True,
    ))
    reg(ThingType(
        "ramp", "Ramp", "surface",
        "A fixed slope that rises along +X.",
        _build_ramp,
        (P("size", "size3", [0.24, 0.16, 0.07], "[length, width, height]. The slope is height over length.", 0.01, 1.2),),
        material="wood", static=True,
        notes="Turn it with `yaw`: at yaw 180 it rises toward the robot, so what is let go at the top comes down away from it.",
    ))
    reg(ThingType(
        "chute", "Chute", "surface",
        "A fixed slope with a rail on each side, so what rolls down it stays on.",
        _build_chute,
        (P("size", "size3", [0.26, 0.10, 0.08], "[length, width, height].", 0.02, 1.2),
         P("rail", "length", 0.015, "Height of the side rails.", 0.004, 0.08)),
        material="wood", static=True,
    ))
    reg(ThingType(
        "wall", "Wall", "surface",
        "A fixed upright board: a barrier to work around or a stop to push things against.",
        _build_wall,
        (P("size", "size3", [0.012, 0.30, 0.10], "[x, y, z].", 0.004, 1.2),),
        material="wood", static=True,
    ))
    reg(ThingType(
        "mat", "Mat", "surface",
        "A fixed thin sheet that changes what the table is like where it lies: rubber grips, ice slides.",
        _build_mat,
        (P("size", "size2", [0.30, 0.30], "[x, y].", 0.02, 1.4),
         P("thickness", "length", 0.004, "Thickness.", 0.001, 0.03)),
        material="rubber", static=True,
    ))
    reg(ThingType(
        "post", "Post", "surface",
        "A fixed upright rod on a round base, to drop rings over.",
        _build_post,
        (P("radius", "length", 0.008, "Radius of the rod.", 0.003, 0.05),
         P("height", "length", 0.10, "Height of the rod.", 0.02, 0.5),
         P("base", "length", 0.045, "Radius of the base.", 0.01, 0.3)),
        material="steel", static=True,
    ))
    reg(ThingType(
        "hole_plate", "Plate with a hole", "surface",
        "A fixed block with a hole through it, for fitting a peg.",
        _build_hole_plate,
        (P("size", "size3", [0.12, 0.12, 0.03], "[x, y, z]. Its height is how deep the hole is.", 0.02, 0.6),
         P("hole", "length", 0.044, "Width of the hole (its diameter if round).", 0.006, 0.5),
         P("shape", "choice", "square", "Shape of the hole.", choices=("square", "round"))),
        material="aluminium", static=True,
        notes="A 4 cm peg in a 4.4 cm hole has 2 mm to spare on each side.",
    ))

    # ---- fixtures ----
    reg(ThingType(
        "drawer", "Drawer", "fixture",
        "A fixed cabinet with one drawer that slides out toward -X and a bar handle to pull it by.",
        _build_drawer,
        (P("size", "size3", [0.22, 0.20, 0.10], "Cabinet [depth x, width y, height z].", 0.08, 0.8),
         P("travel", "length", 0.14, "How far the drawer comes out.", 0.02, 0.6),
         P("resistance", "number", 2.0, "Force needed to slide it (N).", 0.0, 50.0)),
        material="wood", static=True,
        notes="Joint `slide`: 0 is closed, `travel` is open. Things can be put in the drawer.",
        example={"type": "drawer", "name": "cabinet", "at": [0.62, 0.0]},
    ))
    reg(ThingType(
        "door", "Cupboard", "fixture",
        "A fixed cupboard with a hinged door that opens toward -X.",
        _build_door,
        (P("size", "size3", [0.16, 0.20, 0.16], "[depth x, width y, height z].", 0.08, 0.8),
         P("swing", "angle", 100.0, "How far the door opens.", 10.0, 170.0),
         P("resistance", "number", 0.05, "Torque needed to swing it (N m).", 0.0, 5.0)),
        material="wood", static=True,
        notes="Joint `hinge`: 0 is closed, `swing` degrees is open.",
    ))
    reg(ThingType(
        "button", "Button", "fixture",
        "A fixed push button that springs back. Any tool can press it.",
        _build_button,
        (P("radius", "length", 0.022, "Radius of the cap.", 0.008, 0.1),
         P("travel", "length", 0.008, "How far it goes down.", 0.002, 0.03),
         P("force", "number", 4.0, "Force of the spring (N).", 0.5, 60.0),
         P("cap_color", "color", "red", "Colour of the cap.")),
        material="plastic", color="dark", static=True,
        notes="Joint `press`: 0 is released, `travel` is fully down.",
    ))
    reg(ThingType(
        "lever", "Lever", "fixture",
        "A fixed lever that tips between off (leaning toward -X) and on (leaning toward +X).",
        _build_lever,
        (P("length", "length", 0.09, "Length of the lever.", 0.03, 0.4),
         P("throw", "angle", 30.0, "How far it leans each way.", 5.0, 80.0),
         P("resistance", "number", 0.15, "Torque needed to move it (N m).", 0.0, 5.0),
         P("knob_color", "color", "red", "Colour of the knob.")),
        material="plastic", color="dark", static=True,
        notes="Joint `tilt`: minus `throw` degrees is off, plus `throw` is on.",
    ))

    # ---- hand tools ----
    reg(ThingType(
        "hammer", "Hammer", "tool",
        "A claw-less hammer: a wooden handle with a steel head. Most of its weight is in the head.",
        _build_hammer,
        (P("length", "length", 0.22, "Length of the handle.", 0.08, 0.5),),
        material="wood",
        notes="Held by the far end of the handle, the head droops in the fingers. It is taken close to the head.",
    ))
    reg(ThingType(
        "mallet", "Mallet", "tool",
        "A wooden handle with a rubber head. Lighter than a hammer.",
        _build_mallet,
        (P("length", "length", 0.20, "Length of the handle.", 0.08, 0.5),),
        material="wood",
    ))
    reg(ThingType(
        "wrench", "Wrench", "tool",
        "A flat steel spanner. A gripper takes it across the shaft, a magnet by its face.",
        _build_wrench,
        (P("length", "length", 0.16, "Overall length.", 0.06, 0.5),),
        material="steel",
    ))
    reg(ThingType(
        "screwdriver", "Screwdriver", "tool",
        "A plastic handle on a steel shaft.",
        _build_screwdriver,
        (P("length", "length", 0.10, "Length of the shaft.", 0.03, 0.4),
         P("handle_color", "color", "red", "Colour of the handle.")),
        material="plastic",
    ))
    reg(ThingType(
        "hex_key", "Hex key", "tool",
        "A steel L-shaped key. Small, thin and magnetic.",
        _build_hex_key,
        (P("length", "length", 0.09, "Length of the long arm.", 0.03, 0.3),
         P("thickness", "length", 0.005, "Thickness.", 0.002, 0.02)),
        material="steel",
    ))

    # ---- parts and everyday objects ----
    reg(ThingType(
        "bolt", "Bolt", "part",
        "A steel bolt standing on its hex head.",
        _build_bolt,
        (P("size", "length", 0.012, "Diameter of the shank (0.012 is an M12).", 0.004, 0.06),
         P("length", "length", 0.04, "Length of the shank.", 0.008, 0.3)),
        material="steel",
    ))
    reg(ThingType(
        "nut", "Nut", "part",
        "A steel hex nut.",
        _build_nut,
        (P("size", "length", 0.012, "Thread size (0.012 is an M12).", 0.004, 0.06),),
        material="steel",
    ))
    reg(ThingType(
        "washer", "Washer", "part",
        "A thin steel disc. Only a magnet picks it up off a table.",
        _build_washer,
        (P("radius", "length", 0.014, "Outside radius.", 0.004, 0.1),
         P("thickness", "length", 0.003, "Thickness.", 0.001, 0.02)),
        material="steel",
    ))
    reg(ThingType(
        "plate", "Plate", "part",
        "A flat metal plate: a workpiece for welding, and something for a suction cup or a magnet to lift.",
        _build_plate,
        (P("size", "size2", [0.12, 0.08], "[x, y].", 0.01, 1.0),
         P("thickness", "length", 0.006, "Thickness.", 0.001, 0.08)),
        material="steel",
    ))
    reg(ThingType(
        "bar", "Bar", "part",
        "A square metal bar lying along X.",
        _build_bar,
        (P("length", "length", 0.16, "Length.", 0.02, 1.0),
         P("width", "length", 0.02, "Width and height.", 0.004, 0.2)),
        material="steel",
    ))
    reg(ThingType(
        "bracket", "Angle bracket", "part",
        "An L-shaped length of metal angle: a foot lying flat and an upright along one edge.",
        _build_bracket,
        (P("length", "length", 0.10, "Length.", 0.02, 1.0),
         P("leg", "length", 0.04, "Width of each leg.", 0.01, 0.3),
         P("thickness", "length", 0.005, "Thickness of the metal.", 0.002, 0.03)),
        material="steel",
    ))
    reg(ThingType(
        "brick", "Brick", "part",
        "A clay-sized brick. Heavy: it shows what a grip and an arm can carry.",
        _build_brick,
        (P("size", "size3", [0.19, 0.09, 0.057], "[x, y, z].", 0.02, 0.6),),
        material="concrete", color="red",
    ))
    reg(ThingType(
        "plank", "Plank", "part",
        "A wooden board, for bridges and lids.",
        _build_plank,
        (P("size", "size3", [0.24, 0.06, 0.012], "[x, y, z].", 0.004, 1.2),),
        material="wood",
    ))
    reg(ThingType(
        "domino", "Domino", "part",
        "A tile standing on its end. Set up a row along X and knock the first one over.",
        _build_domino,
        (P("size", "size3", [0.010, 0.030, 0.060], "[thickness x, width y, height z].", 0.003, 0.4),),
        material="plastic", color="white",
        notes="Spaced at about half their height, each one knocks over the next.",
        example={"type": "domino", "count": 8, "at": [0.40, 0.0], "step": [0.032, 0.0]},
    ))
    reg(ThingType(
        "can", "Can", "part",
        "A drinks can: a thin aluminium shell. Set `contents` to what is in it.",
        _build_can,
        (P("radius", "length", 0.033, "Radius.", 0.01, 0.2),
         P("height", "length", 0.115, "Height.", 0.02, 0.5),
         P("fill", "mass", 0.0, "Weight of what is inside (0.33 for a full can).", 0.0, 20.0)),
        material="aluminium",
    ))
    reg(ThingType(
        "bottle", "Bottle", "part",
        "A plastic bottle with a neck. Tall and light: easy to knock over.",
        _build_bottle,
        (P("radius", "length", 0.03, "Radius of the body.", 0.01, 0.2),
         P("height", "length", 0.18, "Overall height.", 0.04, 0.6),
         P("fill", "mass", 0.0, "Weight of what is inside (0.5 for a full half-litre).", 0.0, 20.0),
         P("cap_color", "color", "blue", "Colour of the cap.")),
        material="plastic", color="white",
    ))
    reg(ThingType(
        "peg", "Peg", "part",
        "A peg to fit into a plate with a hole.",
        _build_peg,
        (P("size", "length", 0.04, "Width (diameter if round).", 0.005, 0.11),
         P("height", "length", 0.07, "Height.", 0.01, 0.4),
         P("shape", "choice", "square", "Cross-section.", choices=("square", "round"))),
        material="wood", color="yellow",
    ))
    reg(ThingType(
        "puck", "Puck", "part",
        "A flat disc for sliding across a surface.",
        _build_puck,
        (P("radius", "length", 0.035, "Radius.", 0.008, 0.2),
         P("height", "length", 0.02, "Thickness.", 0.004, 0.1)),
        material="plastic", color="dark",
    ))
    reg(ThingType(
        "weight", "Weight", "part",
        "A calibration weight with a knob on top: exactly as heavy as you say.",
        _build_weight,
        (P("mass_kg", "mass", 1.0, "How heavy it is.", 0.01, 50.0),),
        material="steel",
        notes="Use it to find out what a design can lift. Its size follows from its weight and its material.",
        example={"type": "weight", "mass_kg": 2.0, "at": [0.5, 0.0]},
    ))
    reg(ThingType(
        "pallet", "Pallet", "part",
        "A small wooden pallet to stack things on. It can be moved.",
        _build_pallet,
        (P("size", "size3", [0.20, 0.16, 0.03], "[x, y, z].", 0.03, 1.0),),
        material="wood",
    ))

    # ---- markers ----
    reg(ThingType(
        "zone", "Zone", "zone",
        "A flat marker on a surface that shows where something should go. Nothing can bump into it.",
        _build_zone,
        (P("size", "size2", [0.14, 0.14], "[x, y] (the diameter twice, if round).", 0.02, 1.2),
         P("shape", "choice", "square", "Outline.", choices=("square", "round"))),
        material="plastic", color="white", static=True,
        example={"type": "zone", "name": "goal", "at": [0.55, 0.15]},
    ))


_register_builtin()

from . import hardware as _hardware  # noqa: E402,F401  (registers the fasteners and the sized tools)


def catalog_types() -> List[Dict[str, Any]]:
    return [t.describe() for t in list_types()]


__all__: Sequence[str] = (
    "Param", "ThingType", "register_type", "get_type", "has_type", "list_types", "make_plan", "type_key",
    "catalog_types", "GROUPS", "GRIPPER_OPENING", "GRASP_ROOM", "WIDEST_GRASP", "BuildError",
)
