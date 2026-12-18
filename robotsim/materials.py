"""Materials: what things are made of, and what that means for the physics.

A material gives an object its weight (through density), how it slides, how it
bounces, how it rolls, whether a magnet picks it up, how well a suction cup
seals on it, whether it can be welded, and how it looks.

How two bodies meet is decided by both of them, the way the physics engine
does it:

* **Friction.** The coefficient between two bodies is the *product* of their
  ``friction`` factors. The factors here are the square root of the textbook
  coefficient of a material against itself, so steel on steel comes out at
  0.6 and steel on wood at the geometric mean of the two.
* **Bounce.** The coefficient of restitution of an impact is the product of
  the two ``restitution`` factors. The table top is close to 1, so what is
  dropped on it decides the result: a rubber ball comes back to two thirds of
  the height it fell from, a steel part to less than a third, lead to almost
  nothing. Impacts slower than 0.2 m/s do not bounce at all.
* **Rolling.** ``rolling`` is a rolling resistance coefficient. It is what
  finally stops a ball on a level table.

The numbers are engineering values for dry, clean contact at room
temperature. They are meant to make things behave believably and differently
from one another, not to stand in for a measurement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

Color = Tuple[float, float, float]


@dataclass(frozen=True)
class Material:
    key: str
    title: str
    density: float               # kg/m^3
    friction: float              # factor: mu between two bodies = product of their factors
    restitution: float           # factor: bounce of an impact = product of the two factors
    rolling: float               # rolling resistance coefficient
    color: Color                 # default colour, sRGB 0..1
    roughness: float = 0.6       # how matte it looks, 0 mirror .. 1 chalk
    metalness: float = 0.0
    opacity: float = 1.0
    magnetic: bool = False       # does a magnet head attract it?
    seal: float = 1.0            # how well a suction cup seals on it, 0..1
    weldable: bool = False
    note: str = ""

    def describe(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "title": self.title,
            "density": self.density,
            "friction": self.friction,
            "restitution": self.restitution,
            "rolling": self.rolling,
            "magnetic": self.magnetic,
            "seal": self.seal,
            "weldable": self.weldable,
            "color": list(self.color),
            "look": self.look(),
            "note": self.note,
        }

    def look(self) -> Dict[str, float]:
        return {"roughness": self.roughness, "metalness": self.metalness, "opacity": self.opacity}


def _m(key: str, title: str, density: float, friction: float, restitution: float, rolling: float,
       color: Color, **kw: Any) -> Material:
    return Material(key, title, density, friction, restitution, rolling, color, **kw)


_BUILTIN: Tuple[Material, ...] = (
    _m("steel", "Steel", 7850, 0.77, 0.60, 0.002, (0.62, 0.64, 0.66), roughness=0.38, metalness=1.0,
       magnetic=True, weldable=True, note="Heavy, hard and magnetic. Steel on steel slides at 0.6."),
    _m("aluminium", "Aluminium", 2700, 0.80, 0.55, 0.003, (0.80, 0.81, 0.82), roughness=0.45, metalness=1.0,
       weldable=True, note="A third of the weight of steel. A magnet does not pick it up."),
    _m("copper", "Copper", 8960, 0.69, 0.50, 0.003, (0.78, 0.47, 0.32), roughness=0.4, metalness=1.0,
       note="Heavier than steel and not magnetic."),
    _m("lead", "Lead", 11340, 1.00, 0.15, 0.010, (0.36, 0.37, 0.40), roughness=0.7, metalness=0.9,
       note="Very heavy and dead: it hardly bounces. Good for testing what an arm can lift."),
    _m("wood", "Wood", 600, 0.63, 0.55, 0.008, (0.72, 0.56, 0.38), roughness=0.8,
       seal=0.8, note="Light, with a medium grip. Wood on wood slides at 0.4."),
    _m("plastic", "Plastic", 1050, 0.59, 0.65, 0.006, (0.86, 0.86, 0.84), roughness=0.5,
       note="ABS: light, smooth and fairly slippery."),
    _m("rubber", "Rubber", 1100, 1.05, 0.92, 0.020, (0.13, 0.13, 0.14), roughness=0.9,
       note="Grips almost anything and bounces well."),
    _m("foam", "Foam", 60, 0.95, 0.30, 0.060, (0.88, 0.80, 0.62), roughness=1.0,
       seal=0.15, note="Almost weightless, grippy and dead. Too porous for a suction cup."),
    _m("cardboard", "Cardboard", 200, 0.72, 0.30, 0.030, (0.71, 0.58, 0.42), roughness=0.95,
       seal=0.5, note="Corrugated board: light, and a suction cup only half seals on it."),
    _m("glass", "Glass", 2500, 0.80, 0.75, 0.002, (0.80, 0.90, 0.92), roughness=0.05, opacity=0.35,
       note="Smooth, heavy for its size, and lively when it bounces."),
    _m("concrete", "Concrete", 2400, 0.85, 0.60, 0.010, (0.58, 0.58, 0.56), roughness=1.0,
       seal=0.4, note="Rough and heavy. Things do not slide on it."),
    _m("ice", "Ice", 917, 0.17, 0.50, 0.002, (0.80, 0.90, 0.96), roughness=0.1, opacity=0.6,
       seal=0.9, note="Nearly frictionless: ice on ice slides at 0.03."),
    # ---- what fasteners are made of and finished with ----
    _m("zinc_plated_steel", "Zinc plated steel", 7850, 0.74, 0.60, 0.002, (0.70, 0.74, 0.80), roughness=0.3,
       metalness=1.0, magnetic=True, weldable=True,
       note="Steel with a bright zinc finish: the everyday bolt. Magnetic."),
    _m("galvanized_steel", "Galvanized steel", 7850, 0.80, 0.55, 0.003, (0.60, 0.62, 0.63), roughness=0.75,
       metalness=0.9, magnetic=True, weldable=True,
       note="Steel dipped in zinc for outdoors: dull grey and a little rough. Magnetic."),
    _m("black_oxide_steel", "Black oxide steel", 7850, 0.72, 0.60, 0.002, (0.09, 0.09, 0.10), roughness=0.5,
       metalness=0.9, magnetic=True, weldable=True,
       note="Hardened alloy steel with a black finish: socket screws and hex keys. Magnetic."),
    _m("stainless_steel", "Stainless steel", 8000, 0.75, 0.60, 0.002, (0.74, 0.75, 0.76), roughness=0.28,
       metalness=1.0, weldable=True,
       note="18-8 stainless: as heavy as steel, and a magnet does not pick it up."),
    _m("brass", "Brass", 8500, 0.59, 0.50, 0.003, (0.80, 0.64, 0.30), roughness=0.35, metalness=1.0,
       note="Yellow, a little heavier than steel and not magnetic."),
    _m("bronze", "Bronze", 8530, 0.60, 0.50, 0.003, (0.62, 0.42, 0.24), roughness=0.4, metalness=1.0,
       note="Silicon bronze: brown, heavy and not magnetic. Used on boats."),
    _m("nylon", "Nylon", 1150, 0.50, 0.55, 0.005, (0.93, 0.92, 0.87), roughness=0.6,
       note="A light, slippery plastic: nylon screws, washers and the collar of a lock nut."),
    _m("laminate", "Laminate", 700, 0.60, 0.90, 0.004, (0.50, 0.50, 0.49), roughness=0.7,
       note="The table top. A hard, medium-grip surface."),
)

_REGISTRY: Dict[str, Material] = {m.key: m for m in _BUILTIN}
# Materials that one scenario defined for itself. They can be looked up while that scenario is in
# use, but they are not part of the catalog: no other scenario may count on them.
_FROM_SCENARIO: set = set()

# Spellings people and language models reach for.
_ALIASES = {
    "aluminum": "aluminium", "metal": "steel", "iron": "steel", "abs": "plastic", "pvc": "plastic",
    "timber": "wood", "pine": "wood", "oak": "wood", "stone": "concrete", "paper": "cardboard",
    "sponge": "foam", "table": "laminate",
    "stainless": "stainless_steel", "18-8": "stainless_steel", "18_8": "stainless_steel", "ss": "stainless_steel",
    "a2": "stainless_steel", "316": "stainless_steel", "zinc": "zinc_plated_steel",
    "zinc_plated": "zinc_plated_steel", "zinc-plated": "zinc_plated_steel", "plated_steel": "zinc_plated_steel",
    "galvanized": "galvanized_steel", "galvanised": "galvanized_steel", "galvanised_steel": "galvanized_steel",
    "hot_dip_galvanized": "galvanized_steel", "black_oxide": "black_oxide_steel", "alloy_steel": "black_oxide_steel",
    "black_steel": "black_oxide_steel", "silicon_bronze": "bronze",
}


def material_key(name: str) -> str:
    """The registry key for a material name, following the common aliases."""
    key = str(name).strip().lower().replace(" ", "_")
    return _ALIASES.get(key, key)


def get_material(name: str) -> Material:
    key = material_key(name)
    if key not in _REGISTRY:
        raise KeyError(f"Unknown material '{name}'. Known: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[key]


def has_material(name: Any) -> bool:
    """Can this name be looked up right now? (True for the materials of the scenario in use as well.)"""
    return isinstance(name, str) and material_key(name) in _REGISTRY


def in_catalog(name: Any) -> bool:
    """Is this a material every scenario can use: built in, or added with :func:`register_material`?"""
    return has_material(name) and material_key(name) not in _FROM_SCENARIO


def list_materials() -> List[Material]:
    """The materials every scenario can use, built-in ones first."""
    return [m for key, m in _REGISTRY.items() if key not in _FROM_SCENARIO]


def register_material(material: Material, replace: bool = False, scenario: bool = False) -> Material:
    """Add a material so every object, scenario file and tool can use it by name.

    ``scenario=True`` is how a scenario file's own materials are put in
    place while it is in use: they can be looked up, but they stay out of
    the catalog and never replace one that is in it.
    """
    if scenario and in_catalog(material.key):
        raise ValueError(f"'{material.key}' is a material in the catalog and cannot be redefined by a scenario")
    if material.key in _REGISTRY and not replace:
        raise ValueError(f"Material '{material.key}' is already registered (pass replace=True)")
    for label, value, low, high in (
        ("density", material.density, 1.0, 25000.0),
        ("friction", material.friction, 0.0, 1.5),
        ("restitution", material.restitution, 0.0, 0.98),
        ("rolling", material.rolling, 0.0, 0.5),
        ("seal", material.seal, 0.0, 1.0),
    ):
        if not (low <= float(value) <= high):
            raise ValueError(f"Material '{material.key}': {label} {value} is outside {low} to {high}")
    _REGISTRY[material.key] = material
    if scenario:
        _FROM_SCENARIO.add(material.key)
    else:
        _FROM_SCENARIO.discard(material.key)
    return material


def pair_friction(a: str, b: str) -> float:
    """The coefficient of friction between two materials."""
    return get_material(a).friction * get_material(b).friction


def pair_restitution(a: str, b: str) -> float:
    """The coefficient of restitution of an impact between two materials."""
    return get_material(a).restitution * get_material(b).restitution


# ---------------------------------------------------------------- colours --
# One small palette for things in the scene, tuned to sit together.
PALETTE: Dict[str, Color] = {
    "orange": (0.96, 0.42, 0.12),
    "red": (0.80, 0.25, 0.22),
    "yellow": (0.93, 0.74, 0.25),
    "green": (0.36, 0.62, 0.42),
    "blue": (0.27, 0.47, 0.72),
    "purple": (0.52, 0.40, 0.68),
    "pink": (0.86, 0.52, 0.60),
    "white": (0.93, 0.93, 0.91),
    "gray": (0.50, 0.50, 0.49),
    "dark": (0.30, 0.31, 0.33),
    "black": (0.10, 0.10, 0.11),
}
_COLOR_ALIASES = {"grey": "gray", "charcoal": "dark", "violet": "purple", "amber": "yellow"}


def parse_color(value: Any) -> Optional[Color]:
    """A colour from a palette name, ``"#rrggbb"`` or three numbers 0..1. None if it is not one."""
    if isinstance(value, str):
        key = value.strip().lower()
        key = _COLOR_ALIASES.get(key, key)
        if key in PALETTE:
            return PALETTE[key]
        if len(key) == 7 and key.startswith("#"):
            try:
                return tuple(int(key[i:i + 2], 16) / 255.0 for i in (1, 3, 5))  # type: ignore[return-value]
            except ValueError:
                return None
        return None
    if isinstance(value, (list, tuple)) and len(value) in (3, 4):
        try:
            rgb = [float(v) for v in value[:3]]
        except (TypeError, ValueError):
            return None
        if all(0.0 <= v <= 1.0 for v in rgb):
            return (rgb[0], rgb[1], rgb[2])
    return None


def color_names() -> List[str]:
    return list(PALETTE)


def resolve_color(value: Any, material: Material) -> Color:
    color = parse_color(value) if value is not None else None
    return color if color is not None else material.color


__all__: Sequence[str] = (
    "Material", "get_material", "has_material", "in_catalog", "list_materials", "register_material", "material_key",
    "pair_friction", "pair_restitution", "PALETTE", "parse_color", "color_names", "resolve_color",
)
