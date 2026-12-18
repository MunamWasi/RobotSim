"""Fasteners and sized tools: the catalog types built on the standards in :mod:`robotsim.fasteners`.

A scenario asks for hardware the way a parts bin is labelled::

    {"type": "hex_bolt", "size": "M8", "length": "40 mm"}
    {"type": "machine_screw", "size": "#10-32", "length": "3/4 in", "head": "pan", "drive": "phillips"}
    {"type": "hex_nut", "size": "1/4-20", "style": "nylon_lock"}
    {"type": "flat_washer", "size": "M8"}
    {"type": "combination_wrench", "size": "13 mm"}

and gets a part with the head, the hole and the weight that size has.

How the parts are made:

* **They collide as what they are, simplified.** A hex head is an exact hexagon, a nut and a washer
  have a real hole that a bolt of their size passes through, a shank is a cylinder of the thread's
  major diameter. A countersunk or domed head collides as a disc of its diameter and height. Threads
  are drawn, not simulated: a nut slides along its bolt, it does not screw on.
* **They weigh what the real part weighs**, to about a tenth: the volume is worked out from the
  true shape (a threaded length counts at its pitch diameter) and the density of the material.
* **They are drawn with their detail** in Studio (thread, head profile, drive recess); the physics
  engine's own camera shows the plain shapes they collide as.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import fasteners as F
from . import robotgen
from .catalog import (_ALIASES, Args, BuildError, Param, ThingType, _box, _cyl, _ring, register_type)
from .geometry import IDENTITY, Element, mass_properties, quat_from_axis_angle, quat_multiply, quat_rotate
from .materials import get_material, parse_color
from .things import BodyPlan, Grasp

ROOT3 = math.sqrt(3.0)
DARK = (0.05, 0.05, 0.06)
_DECAL = 0.00006            # how thick a drawn-on mark is (m)
PAD_WIDTH = float(robotgen.GRIPPER["finger_width"])   # how wide a stock finger pad is (m)
P = Param


# ------------------------------------------------------------------ reading --
def _wrap(key: str, fn: Callable[..., Any], *args: Any, **kw: Any) -> Any:
    """Call a table look-up; a size it does not have becomes an error that names the setting."""
    try:
        return fn(*args, **kw)
    except F.SizeError as exc:
        raise BuildError(exc.message, exc.hint, key) from None


def _check_thread(value: Any) -> Any:
    F.thread(value)
    return value


def _check_gauge(value: Any) -> Any:
    F.gauge(value)
    return value


def _check_screw(value: Any) -> Any:
    """A screw gauge ("#8") or a thread ("1/4", "M5"): what a cup or sealing washer is made for."""
    try:
        F.gauge(value)
    except F.SizeError:
        F.thread(value)
    return value


def _check_lag(value: Any) -> Any:
    F.lag(value)
    return value


def _check_washer(value: Any) -> Any:
    F.washer_size(value)
    return value


def _check_opening(value: Any) -> Any:
    F.opening(value)
    return value


def _check_shoulder(value: Any) -> Any:
    F.shoulder_bolt(value)
    return value


def _check_eye(value: Any) -> Any:
    F.screw_eye(value)
    return value


def _check_measure(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() == "auto":
        return None
    return F.length(value)


def _measure(a: Args, key: str, auto: Optional[float] = None, low: float = 0.0, high: float = 10.0) -> float:
    """A length setting in metres. ``auto`` is what it is when the scenario leaves it out."""
    value = a.get(key)
    if value is None or (isinstance(value, str) and value.strip().lower() == "auto"):
        if auto is None:
            raise BuildError(f"This needs a {key}.", 'Give metres as a number, or text with a unit: "40 mm".', key)
        return float(auto)
    v = float(_wrap(key, F.length, value, f"The {key}"))
    if not low - 1e-9 <= v <= high + 1e-9:
        raise BuildError(f"A {key} of {F.length_text(v, True)} is out of range: it has to be between "
                         f"{F.length_text(low, True)} and {F.length_text(high, True)}.", "", key)
    return v


_STOCK_MM = (3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200)
_STOCK_IN = ("1/8", "3/16", "1/4", "3/8", "1/2", "5/8", "3/4", "1", "1-1/4", "1-1/2", "1-3/4", "2", "2-1/2", "3",
             "3-1/2", "4", "5", "6", "8")


def _stock(want: float, metric: bool) -> float:
    """The length it is sold in that is nearest to ``want`` (m)."""
    options = [v * F.MM for v in _STOCK_MM] if metric else [F._f(v) * F.INCH for v in _STOCK_IN]
    return min(options, key=lambda v: abs(v - want))


def _aim(direction: Sequence[float]) -> Tuple[float, float, float, float]:
    """The rotation that turns local Z along ``direction``."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / (np.linalg.norm(d) or 1.0)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, d)
    s = float(np.linalg.norm(axis))
    if s < 1e-12:
        return IDENTITY if d[2] > 0 else quat_from_axis_angle((1.0, 0.0, 0.0), math.pi)
    return quat_from_axis_angle(axis / s, math.atan2(s, float(z @ d)))


def _dome(radius: float, height: float, steps: int = 7) -> List[List[float]]:
    """The outline of a domed head for turning: the crown at the bottom (the outside of the head), flat above."""
    pts = [[radius * math.sin(math.pi / 2 * i / steps), height / 2 - height * math.cos(math.pi / 2 * i / steps)]
           for i in range(steps + 1)]
    return pts + [[0.0, height / 2]]


# ---------------------------------------------------------------------- kit --
class _Kit:
    """Collects the pieces of one part, built along +Z from z = 0, and what they really weigh."""

    def __init__(self, a: Args) -> None:
        self.material = str(a["material"])
        self.density = get_material(self.material).density
        self.solid: List[Element] = []
        self.look: List[Element] = []
        self.volume = 0.0                    # true volume of the pieces made of the part's own material (m^3)
        self.other = 0.0                     # kilograms made of something else
        self.stations: List[Tuple[float, float]] = []    # (z, radius): the outline it lies on when laid down

    # ---- pieces ----
    def _add_volume(self, volume: float, material: Optional[str]) -> None:
        if material is None or get_material(material).key == get_material(self.material).key:
            self.volume += volume
        else:
            self.other += volume * get_material(material).density

    def hexagon(self, flats: float, height: float, z: float, hole: float = 0.0, role: str = "head",
                bore: float = 0.0) -> None:
        """A hexagonal prism with its flats facing +-X, solid or with a round hole of radius ``hole``.

        ``bore`` is the radius the hole is weighed with: a nut's thread fills part of the hole a bolt slides in.
        """
        side = flats / ROOT3
        mid = z + height / 2
        if hole <= 0.0:
            for k in range(3):
                self.solid.append(Element("box", (flats, side, height), position=(0, 0, mid),
                                          rotation=quat_from_axis_angle((0, 0, 1), k * math.pi / 3), draw=False,
                                          role=role))
        else:
            thick = flats / 2 - hole
            reach = flats / 2 - thick / 2
            for k in range(6):
                angle = k * math.pi / 3
                self.solid.append(Element("box", (thick, side, height),
                                          position=(reach * math.cos(angle), reach * math.sin(angle), mid),
                                          rotation=quat_from_axis_angle((0, 0, 1), angle), draw=False, role=role))
        render: Dict[str, Any] = {"type": "prism", "radius": side, "length": height, "sides": 6}
        if hole > 0.0:
            render["hole"] = hole
        self.look.append(Element("drawn", (side, height), position=(0, 0, mid), render=render, role=role))
        weigh = bore if bore > 0.0 else hole
        # 0.95: the corners of a head or a nut are chamfered off.
        self.volume += (0.95 * ROOT3 / 2 * flats * flats - math.pi * weigh * weigh) * height
        self.stations += [(z, flats / 2), (z + height, flats / 2)]

    def square(self, side: float, height: float, z: float, hole: float = 0.0, role: str = "head") -> None:
        mid = z + height / 2
        if hole <= 0.0:
            self.solid.append(_box((side, side, height), (0, 0, mid), role=role))
        else:
            thick = side / 2 - hole
            reach = side / 2 - thick / 2
            for sx in (-1, 1):
                self.solid.append(_box((thick, side, height), (sx * reach, 0, mid), draw=False, role=role))
                self.solid.append(_box((side - 2 * thick, thick, height), (0, sx * reach, mid), draw=False, role=role))
            self.look.append(Element("drawn", (side / math.sqrt(2), height), position=(0, 0, mid), role=role,
                                     render={"type": "prism", "radius": side / math.sqrt(2), "length": height,
                                             "sides": 4, "hole": hole}))
        self.volume += (side * side - math.pi * hole * hole) * height
        self.stations += [(z, side / 2), (z + height, side / 2)]

    def disc(self, radius: float, height: float, z: float, role: str = "head",
             profile: Optional[Sequence[Sequence[float]]] = None, fill: float = 1.0,
             material: Optional[str] = None, color: Optional[Tuple[float, float, float]] = None,
             foot: bool = False) -> None:
        """A round piece. It collides as a cylinder; ``profile`` is the outline [[r, z], ...] it is drawn with."""
        mid = z + height / 2
        self.solid.append(Element("cylinder", (radius, height), position=(0, 0, mid), role=role,
                                  draw=profile is None, material=material, color=color))
        if foot:
            # A part that stands on a round face wobbles: the engine finds one point of contact under a
            # cylinder. A block inside it, flush with the face, gives it four.
            side = radius * math.sqrt(2.0) * 0.98
            self.solid.append(Element("box", (side, side, height), position=(0, 0, mid), role=role, draw=False,
                                      visible=False, material=material))
        if profile is not None:
            self.look.append(Element("drawn", (radius, height), position=(0, 0, mid), role=role, material=material,
                                     color=color, render={"type": "lathe",
                                                          "profile": [[round(float(r), 6), round(float(h), 6)]
                                                                      for r, h in profile]}))
        self._add_volume(math.pi * radius * radius * height * fill, material)
        self.stations += [(z, radius), (z + height, radius)]

    def rod(self, diameter: float, length: float, z: float, role: str = "shank", pitch: float = 0.0,
            minor: float = 0.0, point: str = "flat", tip: float = 0.0, at: Tuple[float, float] = (0.0, 0.0),
            starts: int = 1) -> None:
        """A shank along Z. With a ``pitch`` it is drawn threaded; ``tip`` is how long its point is."""
        if length <= 0.0:
            return
        r = diameter / 2
        tip = min(max(tip, 0.0), length * 0.6) if point != "flat" else 0.0
        body = length - tip
        threaded = pitch > 0.0
        self.solid.append(Element("cylinder", (r, body), position=(at[0], at[1], z + body / 2), role=role,
                                  draw=not threaded))
        end_r = r
        if tip > 0.0:
            end_r = r * (0.8 if point in ("drill", "cutting", "dog") else 0.45)
            self.solid.append(Element("cylinder", (end_r, tip), position=(at[0], at[1], z + body + tip / 2),
                                      role="point", draw=False))
        if threaded:
            minor_r = minor / 2 if minor > 0.0 else r - 0.6134 * pitch
            self.look.append(Element("drawn", (r, length), position=(at[0], at[1], z + length / 2), role="thread",
                                     render={"type": "thread", "radius": r, "minor": max(minor_r, r * 0.5),
                                             "pitch": pitch, "length": length, "tip": tip, "point": point,
                                             "starts": int(starts)}))
            weigh = (r + max(minor_r, r * 0.5)) / 2
        else:
            weigh = r
            if tip > 0.0:
                self.look.append(Element("drawn", (r, tip), position=(at[0], at[1], z + body + tip / 2), role="point",
                                         render={"type": "lathe", "profile": [[0.0, -tip / 2], [r, -tip / 2],
                                                                              [end_r * 0.3, tip / 2], [0.0, tip / 2]]}))
        self.volume += math.pi * weigh * weigh * (body + (tip / 3 if point in ("gimlet", "cone") else tip * 0.7))
        if at == (0.0, 0.0):
            self.stations += [(z, r), (z + body, r), (z + length, end_r)]

    def _fuse_rods(self) -> None:
        """Round pieces of one radius that meet end to end on one axis collide as a single cylinder.

        A plain shank and its threaded end are two pieces to draw, but two
        cylinders stacked have a seam between them, and the edge of a nut or
        a washer sliding along the bolt catches in it (measured: an M8 washer
        hung there at 15 degrees). So they collide as one cylinder and are
        drawn as they were.
        """
        rods: Dict[Tuple[float, float, float], List[Element]] = {}
        for e in self.solid:
            if e.kind == "cylinder" and e.collide and tuple(e.rotation) == (0.0, 0.0, 0.0, 1.0) and e.material is None \
                    and e.color is None:
                rods.setdefault((round(e.position[0], 7), round(e.position[1], 7), round(e.size[0], 7)), []).append(e)
        for pieces in rods.values():
            pieces.sort(key=lambda e: e.position[2])
            run = [pieces[0]]
            for e in pieces[1:] + [None]:                       # type: ignore[list-item]
                last = run[-1]
                if e is not None and abs((last.position[2] + last.size[1] / 2) - (e.position[2] - e.size[1] / 2)) < 1e-7:
                    run.append(e)
                    continue
                if len(run) > 1:
                    low = run[0].position[2] - run[0].size[1] / 2
                    high = last.position[2] + last.size[1] / 2
                    at = self.solid.index(run[0])
                    for piece in run:
                        self.solid.remove(piece)
                        if piece.draw:                           # a plain length: drawn as it was, without substance
                            self.look.append(replace(piece, collide=False, visible=False))
                    self.solid.insert(at, replace(run[0], size=(run[0].size[0], high - low),
                                                  position=(run[0].position[0], run[0].position[1], (low + high) / 2),
                                                  draw=False, visible=True))
                run = [e] if e is not None else []

    def ring(self, outer: float, inner: float, height: float, z: float, role: str = "ring", sides: int = 8,
             material: Optional[str] = None, color: Optional[Tuple[float, float, float]] = None,
             render: Optional[Dict[str, Any]] = None) -> None:
        """A round wall with a real hole: ``outer`` and ``inner`` are radii."""
        kw: Dict[str, Any] = {}
        if material is not None:
            kw["material"] = material
        if color is not None:
            kw["color"] = color
        pieces = _ring(outer, inner, height, (0, 0, z + height / 2), sides=sides, **kw)
        for e in pieces:
            e.role = role
            if e.kind == "tube":
                if render is not None:
                    self.look.append(Element("drawn", (outer, height), position=e.position, role=role,
                                             material=material, color=color,
                                             render={"radius": outer, "inner_radius": inner, "length": height,
                                                     **render}))
                else:
                    self.look.append(e)
            else:
                self.solid.append(e)
        self._add_volume(math.pi * (outer * outer - inner * inner) * height, material)
        self.stations += [(z, outer), (z + height, outer)]

    def wire(self, points: Sequence[Sequence[float]], radius: float, role: str = "wire",
             closed: bool = False) -> None:
        """A bent wire through ``points``: capsules that collide, one smooth wire that is drawn."""
        pts = [np.asarray(q, dtype=np.float64) for q in points]
        pairs = list(zip(pts, pts[1:])) + ([(pts[-1], pts[0])] if closed else [])
        for a, b in pairs:
            span = float(np.linalg.norm(b - a))
            if span < 1e-9:
                continue
            self.solid.append(Element("capsule", (radius, span), position=tuple((a + b) / 2), rotation=_aim(b - a),
                                      draw=False, role=role))
            self.volume += math.pi * radius * radius * span
        arr = np.array(pts)
        low, high = arr.min(axis=0), arr.max(axis=0)
        centre = (float((low[0] + high[0]) / 2), float((low[1] + high[1]) / 2), float((low[2] + high[2]) / 2))
        reach = float(np.max(np.hypot(arr[:, 0] - centre[0], arr[:, 1] - centre[1]))) + radius
        self.look.append(Element("drawn", (reach, float(high[2] - low[2]) + 2 * radius), position=centre, role=role,
                                 render={"type": "wire", "wire": radius, "closed": bool(closed),
                                         "points": [[round(float(v - c), 6) for v, c in zip(q, centre)]
                                                    for q in pts]}))

    def mark(self, size: Sequence[float], z: float, yaw: float = 0.0, at: Tuple[float, float] = (0.0, 0.0),
             color: Tuple[float, float, float] = DARK, role: str = "mark") -> None:
        """A flat mark drawn on a face at height ``z``. Nothing bumps into it."""
        self.look.append(Element("box", (size[0], size[1], _DECAL), position=(at[0], at[1], z),
                                 rotation=quat_from_axis_angle((0, 0, 1), yaw), collide=False, color=color,
                                 role=role))

    def recess(self, drive: str, t: F.Thread, z: float, across: float, key: float = 0.0) -> str:
        """Draw the recess a driver fits, on the face at ``z`` of a head ``across`` wide. Returns what drives it."""
        if drive in ("", "none"):
            return ""
        if drive == "hex_socket":
            w = key or t.diameter * 0.8
            for k in range(3):
                self.mark((w, w / ROOT3), z, k * math.pi / 3, role="drive")
            return f"hex key {F._key_label(w, t.metric)}"
        slot = (0.92 * across, max(0.16 * t.diameter, 0.0003))
        if drive in ("slotted", "one_way"):
            self.mark(slot, z, role="drive")
            return "slotted" if drive == "slotted" else "one-way slotted"
        name, w = F.bit(t, "phillips" if drive in ("frearson", "combination") else drive)
        w = min(w, 0.8 * across)
        if drive in ("phillips", "frearson", "combination"):
            self.mark((w, w * 0.22), z, role="drive")
            self.mark((w * 0.22, w), z, role="drive")
            if drive == "combination":
                self.mark((slot[0], slot[1] * 0.8), z, role="drive")
                return f"phillips {name} or slotted"
            return f"{drive} {name}"
        if drive == "square":
            self.mark((w, w), z, role="drive")
            return f"square {name}"
        if drive == "star":
            for k in range(3):
                self.mark((w, w * 0.36), z, k * math.pi / 3, role="drive")
            return f"star {name}"
        return ""

    # ---- the finished part ----
    def _tilt(self) -> float:
        """The angle the axis makes with the table when the part lies down on its outline."""
        if len(self.stations) < 2:
            return 0.0
        solid = [e for e in self.solid]
        balance = float(mass_properties(solid, [1.0] * len(solid)).com[2])
        pts = sorted({(round(z, 7), -max(r for zz, r in self.stations if abs(zz - z) < 1e-7))
                      for z, _r in self.stations})
        hull: List[Tuple[float, float]] = []              # lower hull, left to right
        for q in pts:
            while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (q[1] - hull[-2][1])
                                      - (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0])) <= 0:
                hull.pop()
            hull.append(q)
        for (z0, h0), (z1, h1) in zip(hull, hull[1:]):
            if z0 - 1e-9 <= balance <= z1 + 1e-9:
                return math.atan2(h1 - h0, z1 - z0)
        return 0.0

    def _beside_head(self, z: float, width: float) -> float:
        """Where along a laid-down part two fingers close on its shank, as near to ``z`` as they can.

        A finger pad is wider than a short screw is long. Closed over the middle
        of one, the pads would meet its head first and pinch that by two points
        of its rim (measured: an M4 x 20 button head screw taken that way is
        not held). So the pads go beside the head, and reach past the tip if
        they must.
        """
        fat = [q for q, r in self.stations if r > 0.575 * width]
        below = max((q for q in fat if q <= z), default=None)
        above = min((q for q in fat if q >= z), default=None)
        half = PAD_WIDTH / 2 + 0.001
        if below is not None and above is not None:
            return min(max(z, below + half), above - half) if above - below >= 2 * half else z
        if below is not None:
            return max(z, below + half)
        if above is not None:
            return min(z, above - half)
        return z

    def plan(self, title: str, features: Optional[Dict[str, Any]] = None, grasps: Sequence[Grasp] = (),
             lying: bool = False, turn: float = 0.0, lying_grasp: Optional[Tuple[float, float]] = None,
             kind: str = "object", top: Optional[float] = None, top_radius: float = 0.0,
             weigh: bool = True) -> BodyPlan:
        """Put the pieces together. ``lying`` lays the Z axis down along +X, resting on its outline."""
        self._fuse_rods()
        elements = self.solid + self.look                 # what collides first: decoration never starts a link
        grasps = list(grasps)
        if lying:
            q = quat_multiply(quat_from_axis_angle((0, 1, 0), self._tilt()),
                              quat_multiply(quat_from_axis_angle((0, 1, 0), math.pi / 2),
                                            quat_from_axis_angle((0, 0, 1), turn)))
            elements = [e.moved((0.0, 0.0, 0.0), q) for e in elements]
            grasps = []
            if lying_grasp is not None:
                z, width = lying_grasp
                z = self._beside_head(float(z), float(width))
                grasps = [Grasp(tuple(float(v) for v in quat_rotate(q, (0.0, 0.0, z))), (0.0, 1.0, 0.0), float(width),
                                label="shank")]
            top = None
        plan = BodyPlan(elements=elements, kind=kind, title=title, top=top, top_radius=top_radius)
        plan.fine = _thinnest(self.solid)
        plan.grasps = grasps
        if weigh:
            plan.mass = self.volume * self.density + self.other
        plan.features.update(features or {})
        if lying:
            plan.features["lying"] = True
        return plan


def _lying(a: Args, can_stand: bool, height: float = 0.0, foot: float = 0.0) -> bool:
    """Is it laid down? ``auto`` stands a part on its head when that is flat and wide enough for how tall it is."""
    pose = str(a.get("pose", "auto"))
    if pose == "standing":
        return False
    if pose == "lying":
        return True
    return not (can_stand and (foot <= 0.0 or height <= 4.0 * foot))


def _named(a: Args, default: str, text: str) -> str:
    """'M8 x 1.25 x 40 mm hex bolt', with what it is made of in front when that is not the usual."""
    material = get_material(a["material"])
    if material.key == default:
        return text
    return f"{material.title} {text}"


FINE_BELOW = 0.006      # m: a part with a piece thinner than this is a small part (see BodyPlan.fine)


def _thinnest(solid: Sequence[Element]) -> float:
    """The thickness of the thinnest piece that collides, if the part counts as a small one."""
    thin = math.inf
    for e in solid:
        if e.kind == "box":
            thin = min(thin, min(e.size))
        elif e.kind in ("cylinder", "capsule"):
            thin = min(thin, 2 * e.size[0], e.size[1] if e.kind == "cylinder" else math.inf)
        elif e.kind == "sphere":
            thin = min(thin, 2 * e.size[0])
    return float(thin) if thin < FINE_BELOW else 0.0


def _dims(t: F.Thread, length: float) -> str:
    return f"{t.label} x {F.length_text(length, t.metric)}"


# -------------------------------------------------------------------- bolts --
def _shank(kit: _Kit, t: F.Thread, length: float, z: float, threaded: Optional[float] = None,
           point: str = "flat", tip: float = 0.0, minor: float = 0.0) -> float:
    """A shank with its far end threaded. Returns the threaded length."""
    tl = min(length, threaded if threaded is not None else F.thread_length(t, length))
    plain = length - tl
    if plain > 1e-6:
        kit.rod(t.diameter, plain, z)
    kit.rod(t.diameter, tl, z + plain, role="thread", pitch=t.pitch, point=point, tip=tip, minor=minor)
    return tl


def _auto_length(t: F.Thread, factor: float = 5.0) -> float:
    return _stock(factor * t.diameter, t.metric)


def _build_hex_bolt(a: Args) -> BodyPlan:
    lag = a.get("_type") in ("lag_bolt",)
    t = _wrap("size", F.lag, a["size"]) if lag else _wrap("size", F.thread, a["size"])
    head = _wrap("size", F.hex_head, t)
    length = _measure(a, "length", _auto_length(t, 6.0 if lag else 5.0), 2 * t.pitch, 0.6)
    kit = _Kit(a)
    k = head.height
    flange = a.get("_type") == "flange_bolt"
    if flange:
        rim = 0.18 * t.diameter
        kit.hexagon(head.flats, k, 0.0)
        kit.disc(1.1 * t.diameter, rim, k, role="flange",
                 profile=[[0, -rim / 2], [head.flats / 2, -rim / 2], [1.1 * t.diameter, rim / 4],
                          [1.1 * t.diameter, rim / 2], [0, rim / 2]], fill=0.8)
        k += rim
    else:
        kit.hexagon(head.flats, k, 0.0)
    if lag:
        tl = _shank(kit, t, length, k, threaded=max(length * 0.6, min(length, 4 * t.diameter)), point="gimlet",
                    tip=t.diameter, minor=0.72 * t.diameter)
    else:
        tl = _shank(kit, t, length, k, threaded=length if a.get("full_thread") else None)
    lying = _lying(a, True, k + length, head.flats)
    what = "lag bolt" if lag else ("flange bolt" if flange else "hex bolt")
    features = {"size": t.size, "thread": t.name if not lag else f"{t.size} lag", "wrench": head.wrench,
                "length": F.length_text(length, t.metric), "thread_length": F.length_text(F.about(tl, t.metric), t.metric)}
    return kit.plan(
        _named(a, "zinc_plated_steel", f"{_dims(t, length) if not lag else F.length_text(t.diameter, False) + ' x ' + F.length_text(length, False)} {what}"),
        features, [Grasp((0, 0, k + length * 0.6), (1, 0, 0), t.diameter, symmetry=0.0, label="shank")],
        lying=lying, turn=math.pi / 2, lying_grasp=(k + length * 0.5, t.diameter))


def _build_carriage_bolt(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    elevator = a.get("_type") == "elevator_bolt"
    if elevator:
        if t.diameter < 0.0045 or t.diameter > 0.0135:
            raise BuildError(f"There is no elevator bolt in size {t.size}.",
                             "It comes in 1/4, 5/16, 3/8 and 1/2 inch and in M6, M8, M10 and M12.", "size")
        across, h, neck = 4.0 * t.diameter, 0.25 * t.diameter, 0.6 * t.diameter
    else:
        across, h, neck = _wrap("size", F.carriage_head, t)
    length = _measure(a, "length", _auto_length(t, 6.0), neck + 2 * t.pitch, 0.6)
    kit = _Kit(a)
    if elevator:
        kit.disc(across / 2, h, 0.0, profile=[[0, -h / 2], [across / 2 - h / 2, -h / 2], [across / 2, 0],
                                             [across / 2, h / 2], [0, h / 2]], fill=0.97, foot=True)
    else:
        kit.disc(across / 2, h, 0.0, profile=_dome(across / 2, h), fill=0.62)
    kit.square(t.diameter, neck, h, role="square neck")
    tl = _shank(kit, t, length - neck, h + neck)
    what = "elevator bolt" if elevator else "carriage bolt"
    lying = _lying(a, elevator, h + length, across)
    features = {"size": t.size, "thread": t.name, "length": F.length_text(length, t.metric),
                "thread_length": F.length_text(F.about(tl, t.metric), t.metric), "head": F.length_text(across, t.metric)}
    return kit.plan(_named(a, "zinc_plated_steel", f"{_dims(t, length)} {what}"), features,
                    [Grasp((0, 0, h + length * 0.6), (1, 0, 0), t.diameter, symmetry=0.0, label="shank")],
                    lying=lying, lying_grasp=(h + neck + (length - neck) * 0.5, t.diameter))


# ------------------------------------------------------------------- screws --
_STANDS = ("pan", "flat", "hex", "hex_washer", "slotted_hex_washer", "cap")


def _head(kit: _Kit, t: F.Thread, style: str, head: Any, drive: str, key: float = 0.0) -> Tuple[float, float, str]:
    """Add a screw head with its outside face on z = 0. Returns (its height, how wide it is, what drives it)."""
    R, h, d = head.diameter / 2, head.height, t.diameter
    if style in ("hex", "hex_washer", "slotted_hex_washer"):
        kit.hexagon(head.diameter, h, 0.0)
        across = head.diameter
        if head.washer > 0.0:
            rim = max(0.15 * h, 0.0002)
            kit.disc(head.washer / 2, rim, h, role="washer face")
            h += rim
        if style == "slotted_hex_washer" and drive in ("", "none"):
            drive = "slotted"
        drives = kit.recess(drive, t, 0.0, across * 0.95) if drive not in ("", "none") else ""
        wrench = F._wrench_label(head.diameter, t.metric)
        return h, max(across, head.washer), (f"{wrench} wrench" + (f" or {drives}" if drives else ""))
    if style == "pan":
        profile = [[0, -h / 2], [0.72 * R, -h / 2], [0.93 * R, -h / 2 + 0.22 * h], [R, -h / 2 + 0.55 * h],
                   [R, h / 2], [0, h / 2]]
        kit.disc(R, h, 0.0, profile=profile, fill=0.9, foot=True)
    elif style in ("round", "truss", "button"):
        kit.disc(R, h, 0.0, profile=_dome(R, h), fill=0.6)
    elif style in ("flat", "oval"):
        crown = 0.35 * h if style == "oval" else 0.0
        fill = (R * R + R * d / 2 + d * d / 4) / (3 * R * R)
        profile = [[0, -h / 2], [R, -h / 2], [R, -h / 2 + 0.06 * h], [d / 2, h / 2], [0, h / 2]]
        if crown > 0.0:
            # The crown stands out of the countersink: it is the outside of the head.
            kit.disc(R, crown, 0.0, profile=_dome(R, crown), fill=0.55)
            kit.disc((R + d / 2) / 2, h, crown, profile=profile, fill=fill * (2 * R / (R + d / 2)) ** 2)
            return h + crown, 2 * R, kit.recess(drive, t, 0.0, 1.5 * R, key)
        kit.disc(R, h * 0.45, 0.0, profile=[[0, -h * 0.225], [R, -h * 0.225], [R, -h * 0.195],
                                            [d / 2 + (R - d / 2) * 0.55, h * 0.225], [0, h * 0.225]],
                 fill=0.85, foot=True)
        mid = d / 2 + (R - d / 2) * 0.55
        kit.disc(mid, h * 0.55, h * 0.45, role="countersink",
                 profile=[[0, -h * 0.275], [mid, -h * 0.275], [d / 2, h * 0.275], [0, h * 0.275]], fill=0.75)
    elif style == "cap":
        edge = 0.06 * h
        kit.disc(R, h, 0.0, profile=[[0, -h / 2], [R - edge, -h / 2], [R, -h / 2 + edge], [R, h / 2], [0, h / 2]],
                 foot=True)
    else:
        raise BuildError(f'"{style}" is not a head style.', f"Head styles: {', '.join(F.SCREW_HEADS)}.", "head")
    wide = 2 * R * (0.7 if style in ("round", "truss", "button") else 0.9)
    return h, 2 * R, kit.recess(drive, t, 0.0, wide, key)


def _build_screw(a: Args) -> BodyPlan:
    """Machine, thread cutting, sheet metal, self drilling and wood screws."""
    kind = str(a.get("_type", "machine_screw"))
    style, drive = str(a.get("head", "pan")), str(a.get("drive", "phillips"))
    if kind in ("machine_screw", "thread_cutting_screw", "mating_screw"):
        t = _wrap("size", F.thread, a["size"])
    else:
        t = _wrap("size", F.gauge, a["size"], kind == "wood_screw")
    if style not in F.SCREW_HEADS:
        raise BuildError(f'"{style}" is not a head style.', f"Head styles: {', '.join(F.SCREW_HEADS)}.", "head")
    if kind == "mating_screw":
        head: Any = F.Head("truss", 2.7 * t.diameter, 0.32 * t.diameter)
        style = "truss"
    else:
        head = _wrap("size", F.screw_head, t, style)
    countersunk = style in ("flat", "oval")
    length = _measure(a, "length", _auto_length(t, 4.0 if kind in ("machine_screw", "thread_cutting_screw",
                                                                    "mating_screw") else 6.0),
                      (head.height if countersunk else 0.0) + 2 * t.pitch, 0.3)
    kit = _Kit(a)
    if style in ("hex", "hex_washer", "slotted_hex_washer") and "drive" not in a.get("_given", ()):
        drive = "slotted" if style == "slotted_hex_washer" else "none"
    k, across, drives = _head(kit, t, style, head, drive)
    under = length - head.height if countersunk else length          # a countersunk screw is measured over its head
    d = t.diameter
    if kind == "wood_screw":
        tl = _shank(kit, t, under, k, threaded=under * 2 / 3, point="gimlet", tip=1.5 * d, minor=0.62 * d)
    elif kind == "sheet_metal_screw":
        tl = _shank(kit, t, under, k, threaded=under, point="gimlet", tip=1.2 * d, minor=0.72 * d)
    elif kind == "self_drilling_screw":
        tl = _shank(kit, t, under, k, threaded=under, point="drill", tip=1.4 * d, minor=0.72 * d)
    elif kind == "thread_cutting_screw":
        tl = _shank(kit, t, under, k, threaded=under, point="cutting", tip=min(0.9 * d, under / 3))
    else:
        tl = _shank(kit, t, under, k, threaded=under if under <= 0.05 else None)
    names = {"machine_screw": "machine screw", "thread_cutting_screw": "thread cutting screw",
             "sheet_metal_screw": "sheet metal screw", "self_drilling_screw": "self drilling screw",
             "wood_screw": "wood screw", "mating_screw": "mating screw"}
    label = _dims(t, length) if kind in ("machine_screw", "thread_cutting_screw", "mating_screw") \
        else f"{t.size} x {F.length_text(length, False)}"
    lying = _lying(a, style in _STANDS, k + under, across)
    features = {"size": t.size, "thread": t.name, "head": style, "length": F.length_text(length, t.metric),
                "thread_length": F.length_text(F.about(tl, t.metric), t.metric), "head_diameter": F.length_text(across, t.metric)}
    if drives:
        features["driver"] = drives
    return kit.plan(_named(a, "zinc_plated_steel", f"{label} {style.replace('_', ' ')} head {names[kind]}"), features,
                    [Grasp((0, 0, k + under * 0.6), (1, 0, 0), d, symmetry=0.0, label="shank")],
                    lying=lying, turn=math.pi / 2 if "hex" in style else 0.0, lying_grasp=(k + under * 0.5, d))


def _build_socket_screw(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    style = str(a.get("head", "cap"))
    head = _wrap("size", F.socket_head, t, style)
    length = _measure(a, "length", _auto_length(t, 4.0), (head.height if style == "flat" else 0.0) + 2 * t.pitch, 0.4)
    kit = _Kit(a)
    k, across, drives = _head(kit, t, style, head, "hex_socket", head.key)
    under = length - head.height if style == "flat" else length
    tl = _shank(kit, t, under, k)
    lying = _lying(a, style in ("cap", "flat"), k + under, across)
    names = {"cap": "socket head cap screw", "button": "button head socket screw", "flat": "flat head socket screw"}
    features = {"size": t.size, "thread": t.name, "head": style, "hex_key": head.key_label, "driver": drives,
                "length": F.length_text(length, t.metric), "thread_length": F.length_text(F.about(tl, t.metric), t.metric),
                "head_diameter": F.length_text(across, t.metric)}
    return kit.plan(_named(a, "black_oxide_steel", f"{_dims(t, length)} {names[style]}"), features,
                    [Grasp((0, 0, k + under * 0.6), (1, 0, 0), t.diameter, symmetry=0.0, label="shank")],
                    lying=lying, lying_grasp=(k + under * 0.5, t.diameter))


_SET_POINTS = ("cup", "flat", "cone", "dog")


def _build_set_screw(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    key, label = _wrap("size", F.set_screw_key, t)
    length = _measure(a, "length", _stock(1.5 * t.diameter, t.metric), 2 * t.pitch, 0.2)
    point = str(a.get("point", "cup"))
    kit = _Kit(a)
    tip = {"cup": 0.0, "flat": 0.0, "cone": 0.45 * t.diameter, "dog": 0.5 * t.diameter}[point]
    # The point is at the bottom when it stands, the socket on top.
    kit.rod(t.diameter, length, 0.0, role="thread", pitch=t.pitch, point="flat" if tip == 0.0 else point, tip=tip)
    for e in kit.solid + kit.look:                         # built point up: turn it over
        e.position = (e.position[0], e.position[1], length - e.position[2])
        e.rotation = quat_multiply(quat_from_axis_angle((1, 0, 0), math.pi), e.rotation)
    kit.stations = [(length - z, r) for z, r in kit.stations]
    kit.recess("hex_socket", t, length, t.diameter, key)
    lying = _lying(a, True, length, t.diameter / 2.2)
    features = {"size": t.size, "thread": t.name, "hex_key": label, "driver": f"hex key {label}", "point": point,
                "length": F.length_text(length, t.metric)}
    return kit.plan(_named(a, "black_oxide_steel", f"{_dims(t, length)} {point} point set screw"), features,
                    [Grasp((0, 0, length * 0.5), (1, 0, 0), t.diameter, symmetry=0.0)],
                    lying=lying, lying_grasp=(length * 0.5, t.diameter))


def _build_shoulder_bolt(a: Args) -> BodyPlan:
    s = _wrap("size", F.shoulder_bolt, a["size"])
    t = s.thread
    length = _measure(a, "length", _stock(2.5 * s.diameter, s.metric), 0.5 * s.diameter, 0.3)
    thread_len = _stock(1.5 * t.diameter, s.metric)
    kit = _Kit(a)
    head = F.Socket("cap", s.head_diameter, s.head_height, s.key, s.key_label)
    k, across, drives = _head(kit, t, "cap", head, "hex_socket", s.key)
    kit.rod(s.diameter, length, k, role="shoulder")
    kit.rod(t.diameter, thread_len, k + length, role="thread", pitch=t.pitch)
    lying = _lying(a, True, k + length + thread_len, across)
    features = {"size": s.name, "shoulder": s.name, "thread": t.name, "hex_key": s.key_label, "driver": drives,
                "length": F.length_text(length, s.metric), "thread_length": F.length_text(F.about(thread_len, s.metric), s.metric)}
    return kit.plan(_named(a, "black_oxide_steel",
                           f"{s.name} x {F.length_text(length, s.metric)} shoulder bolt ({t.label} thread)"),
                    features, [Grasp((0, 0, k + length * 0.6), (1, 0, 0), s.diameter, symmetry=0.0, label="shoulder")],
                    lying=lying, lying_grasp=(k + length * 0.5, s.diameter))


def _build_rod(a: Args) -> BodyPlan:
    """Threaded rod, hanger bolts and dowel pins: no head."""
    kind = str(a.get("_type", "threaded_rod"))
    kit = _Kit(a)
    if kind == "dowel_pin":
        d = _measure(a, "diameter", None, 0.001, 0.05)
        length = _measure(a, "length", _stock(4 * d, True), d, 0.5)
        kit.rod(d, length, 0.0, role="pin")
        metric = not isinstance(a.get("diameter"), str) or "mm" in str(a.get("diameter"))
        title = f"{F.length_text(d, metric)} x {F.length_text(length, metric)} dowel pin"
        features: Dict[str, Any] = {"diameter": F.length_text(d, metric), "length": F.length_text(length, metric)}
        default = "steel"
    else:
        t = _wrap("size", F.thread, a["size"])
        d = t.diameter
        if kind == "hanger_bolt":
            length = _measure(a, "length", _stock(8 * d, t.metric), 4 * d, 0.5)
            wood = length / 2
            kit.rod(d, length - wood, 0.0, role="thread", pitch=t.pitch)
            kit.rod(d, wood, length - wood, role="wood thread", pitch=2.6 * t.pitch, minor=0.68 * d,
                    point="gimlet", tip=d)
            title = f"{_dims(t, length)} hanger bolt"
        else:
            length = _measure(a, "length", _stock(12 * d, t.metric), 2 * t.pitch, 1.0)
            kit.rod(d, length, 0.0, role="thread", pitch=t.pitch)
            title = f"{_dims(t, length)} threaded rod"
        features = {"size": t.size, "thread": t.name, "length": F.length_text(length, t.metric)}
        default = "zinc_plated_steel"
    lying = _lying(a, True, length, d / 2.5)
    return kit.plan(_named(a, default, title), features, [Grasp((0, 0, length * 0.5), (1, 0, 0), d, symmetry=0.0)],
                    lying=lying, lying_grasp=(length * 0.5, d))


# -------------------------------------------------------------- bent hardware --
def _arc(centre: Sequence[float], radius: float, start: float, stop: float, steps: int, plane: str = "yz"
         ) -> List[Tuple[float, float, float]]:
    out = []
    for i in range(steps + 1):
        phi = start + (stop - start) * i / steps
        u, v = radius * math.cos(phi), radius * math.sin(phi)
        if plane == "yz":
            out.append((centre[0], centre[1] + u, centre[2] + v))
        else:
            out.append((centre[0] + u, centre[1] + v, centre[2]))
    return out


def _build_eye(a: Args) -> BodyPlan:
    """Eye bolts, eye lags and screw eyes: a shank that ends in a ring. They lie flat."""
    kind = str(a.get("_type", "eye_bolt"))
    kit = _Kit(a)
    if kind == "screw_eye":
        name, wire, inside, total = _wrap("size", F.screw_eye, a["size"])
        shank = total - inside - 2 * wire
        kit.rod(wire, shank, 0.0, role="thread", pitch=wire * 0.55, minor=0.62 * wire, point="gimlet",
                tip=min(1.5 * wire, shank / 3))
        title = f"No. {name} screw eye"
        features: Dict[str, Any] = {"size": name, "wire": F.length_text(wire, False),
                                    "eye": F.length_text(inside, False), "length": F.length_text(total, False)}
    else:
        t = _wrap("size", F.lag, a["size"]) if kind == "eye_lag" else _wrap("size", F.thread, a["size"])
        wire = t.diameter
        shank = _measure(a, "length", _auto_length(t, 8.0), 2 * wire, 0.5)
        inside = _measure(a, "eye", _stock(2.0 * wire, t.metric), wire, 0.2)
        if kind == "eye_lag":
            kit.rod(wire, shank * 0.4, 0.0)
            kit.rod(wire, shank * 0.6, shank * 0.4, role="thread", pitch=t.pitch, minor=0.72 * wire,
                    point="gimlet", tip=wire)
            title = f"{F.length_text(wire, False)} x {F.length_text(shank, False)} eye lag"
        else:
            _shank(kit, t, shank, 0.0)
            title = f"{_dims(t, shank)} eye bolt"
        features = {"size": t.size, "thread": t.name if kind == "eye_bolt" else f"{t.size} lag",
                    "eye": F.length_text(inside, t.metric), "length": F.length_text(shank, t.metric)}
    mid = inside / 2 + wire / 2
    kit.wire(_arc((0, 0, -mid), mid, 0.0, 2 * math.pi, 10)[:-1], wire / 2, role="eye", closed=True)
    kit.stations = [(-2 * mid, wire / 2), (shank, wire / 2)]
    features["eye_outside"] = F.length_text(2 * mid + wire, not title.startswith("No") and "mm" in title)
    return kit.plan(_named(a, "zinc_plated_steel", title), features, lying=True,
                    lying_grasp=(shank * 0.5, wire))


def _build_u_bolt(a: Args) -> BodyPlan:
    """U-bolts and J-bolts, lying flat."""
    hook = a.get("_type") == "j_bolt"
    t = _wrap("size", F.thread, a["size"])
    d = t.diameter
    width = _measure(a, "width", _stock(4 * d, t.metric), 1.5 * d, 0.4)            # inside, between the legs
    length = _measure(a, "length", _stock((10 if hook else 7) * d, t.metric), width / 2 + 2 * d, 0.6)
    mid = (width + d) / 2
    legs = length - width / 2                                                      # straight part of a leg
    tl = min(legs, 2.5 * d + 0.006)
    kit = _Kit(a)
    bend = _arc((0, 0, mid), mid, math.pi, 2 * math.pi, 6)                         # from the -Y leg round to +Y
    if hook:
        kit.wire(bend + [(0, mid, mid + 0.8 * d)], d / 2, role="hook")
    else:
        kit.wire(bend, d / 2, role="bend")
    for side in ((-1,) if hook else (-1, 1)):
        if legs - tl > 1e-6:
            kit.rod(d, legs - tl, mid, at=(0.0, side * mid))
        kit.rod(d, tl, mid + legs - tl, role="thread", pitch=t.pitch, at=(0.0, side * mid))
    kit.stations = [(-d / 2, d / 2), (mid + legs, d / 2)]
    what = "J-bolt" if hook else "U-bolt"
    features = {"size": t.size, "thread": t.name, "inside_width": F.length_text(width, t.metric),
                "inside_length": F.length_text(length, t.metric), "thread_length": F.length_text(F.about(tl, t.metric), t.metric)}
    plan = kit.plan(_named(a, "zinc_plated_steel",
                           f"{t.label} {what}, {F.length_text(width, t.metric)} wide x {F.length_text(length, t.metric)}"),
                    features, lying=True)
    # Lying flat it is taken across one leg.
    q = quat_from_axis_angle((0, 1, 0), math.pi / 2)
    plan.grasps = [Grasp(tuple(float(v) for v in quat_rotate(q, (0.0, -mid, mid + legs * 0.6))), (0.0, 1.0, 0.0), d,
                         label="leg")]
    return plan


def _build_s_hook(a: Args) -> BodyPlan:
    style = str(a.get("style", "medium_open"))
    wire, total = _wrap("length", F.s_hook, style, a.get("length", "auto") if a.get("length") not in (None, "auto")
                        else F.s_hooks(style)[len(F.s_hooks(style)) // 2][1], a.get("wire"))
    r = wire / 2
    loop = (total - wire) / 4                               # two loops end to end make the length
    sweep = math.radians(330 if "closed" in style else 250)
    first = [(-loop + loop * math.cos(p), loop * math.sin(p), r) for p in np.linspace(sweep, 0.0, 7)]
    second = [(loop + loop * math.cos(p), loop * math.sin(p), r) for p in np.linspace(math.pi, math.pi + sweep, 7)]
    kit = _Kit(a)
    kit.wire(first + second[1:], r, role="hook")
    features = {"style": style, "wire": F.length_text(wire, False), "length": F.length_text(total, False)}
    plan = kit.plan(_named(a, "zinc_plated_steel", f"{F.length_text(total, False)} S-hook ({style.replace('_', ' ')})"),
                    features)
    plan.grasps = [Grasp((0, 0, r), (1, 0, 0), wire, label="middle")]
    return plan


def _build_hitch_pin(a: Args) -> BodyPlan:
    wire, low, high, total = _wrap("wire", F.hitch_pin, a.get("wire", "0.093 in"), a.get("shaft"))
    r = wire / 2
    loop = max(2.2 * wire, 0.12 * total)
    gap = wire * 1.1
    hump = 0.32 * (low + high) / 2
    pts = [(total, -gap, r), (2 * loop, -gap, r)]
    pts += [(loop + loop * math.cos(p), loop * math.sin(p), r) for p in np.linspace(-math.pi / 3, -5 * math.pi / 3, 6)]
    pts += [(2 * loop, gap, r), (0.42 * total, gap, r), (0.56 * total, gap + hump, r), (0.72 * total, gap, r),
            (0.86 * total, gap + 0.5 * hump, r)]
    kit = _Kit(a)
    kit.wire(pts, r, role="clip")
    features = {"wire": F.length_text(wire, False), "length": F.length_text(total, False),
                "fits_shaft": f"{F.length_text(low, False)} to {F.length_text(high, False)}"}
    plan = kit.plan(_named(a, "zinc_plated_steel",
                           f"{F.length_text(wire, False)} hitch pin clip for {F.inch_text(low)} to {F.inch_text(high)} "
                           "inch shafts"), features)
    plan.grasps = [Grasp((0.75 * total, -gap, r), (0, 1, 0), wire, label="straight leg")]
    return plan


def _build_sex_bolt(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    d = t.diameter
    if d > 0.0105:
        raise BuildError(f"There is no sex bolt in size {t.size}.", "It comes in #6 to 3/8 inch and M4 to M10.", "size")
    length = _measure(a, "length", _stock(4 * d, t.metric), d, 0.15)
    head = F.Head("truss", 2.7 * d, 0.32 * d)
    kit = _Kit(a)
    k, across, drives = _head(kit, t, "truss", head, str(a.get("drive", "combination")))
    kit.ring(0.68 * d, 0.5 * d + 0.00012, length, k, role="barrel", sides=8)
    features = {"size": t.size, "thread": f"{t.name} inside", "barrel": F.length_text(1.36 * d, t.metric),
                "length": F.length_text(length, t.metric), "driver": drives, "takes": "a mating screw of the same thread"}
    return kit.plan(_named(a, "zinc_plated_steel", f"{_dims(t, length)} sex bolt"), features, lying=True,
                    lying_grasp=(k + length * 0.5, 1.36 * d))


# --------------------------------------------------------------------- nuts --
def _bore(t: F.Thread) -> float:
    """The radius of the hole a part has for that thread: the thread and a little room to slide."""
    return t.diameter / 2 + max(0.0001, 0.02 * t.diameter)


def _build_hex_nut(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    style = str(a.get("style", "hex"))
    coupling = a.get("_type") == "coupling_nut"
    nut = _wrap("size", F.hex_nut, t, "hex" if coupling else style)
    height = 3.0 * t.diameter if coupling else nut.height
    kit = _Kit(a)
    hole = _bore(t)
    base = 0.0
    if style == "flange" and not coupling:
        rim = 0.18 * height
        kit.ring(1.08 * t.diameter + 0.0005, hole, rim, 0.0, role="flange", sides=8)
        base = rim
    if style == "k_lock" and not coupling:
        rim = max(0.07 * t.diameter, 0.0003)
        kit.ring(0.62 * nut.flats, hole, rim, 0.0, role="lock washer", sides=8,
                 render={"type": "washer", "teeth": 12, "teeth_on": "outside"})
        base = rim
    kit.hexagon(nut.flats, height - base if style == "flange" else height, base, hole=hole, role="nut",
                bore=t.pitch_diameter / 2)
    top = base + (height - base if style == "flange" else height)
    if style in ("nylon_lock", "nylon_jam_lock") and not coupling:
        kit.look.append(Element("tube", (hole + 0.22 * (nut.flats / 2 - hole), hole * 0.92, 2 * _DECAL),
                                position=(0, 0, top), color=(0.16, 0.33, 0.78), role="nylon collar"))
    if style in ("slotted", "castle") and not coupling:
        for k in range(3):
            for side in (-1, 1):
                reach = (nut.flats / 2 + hole) / 2
                angle = k * math.pi / 3
                kit.mark((nut.flats / 2 - hole, 0.22 * t.diameter), top, angle,
                         at=(side * reach * math.cos(angle), side * reach * math.sin(angle)), role="slot")
    names = {"hex": "hex nut", "jam": "jam nut", "heavy": "heavy hex nut", "nylon_lock": "nylon insert lock nut",
             "nylon_jam_lock": "nylon insert jam lock nut", "flange": "flange nut",
             "prevailing_torque": "prevailing torque lock nut", "two_way_lock": "two-way lock nut",
             "k_lock": "K-lock nut", "slotted": "slotted nut", "castle": "castle nut"}
    what = "coupling nut" if coupling else names[style]
    features = {"size": t.size, "thread": t.name, "wrench": nut.wrench, "height": F.length_text(top, t.metric),
                "fits": f"a {t.size} bolt slides through it"}
    plan = kit.plan(_named(a, "zinc_plated_steel", f"{t.label} {what}"), features,
                    [Grasp((0, 0, top / 2), (1, 0, 0), nut.flats, symmetry=math.pi / 3, label="flats")])
    plan.features["hole"] = round(2 * hole, 6)
    return plan


def _build_square_nut(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    nut = _wrap("size", F.square_nut, t)
    kit = _Kit(a)
    kit.square(nut.flats, nut.height, 0.0, hole=_bore(t), role="nut")
    features = {"size": t.size, "thread": t.name, "wrench": nut.wrench, "height": F.length_text(nut.height, t.metric),
                "hole": round(2 * _bore(t), 6)}
    return kit.plan(_named(a, "zinc_plated_steel", f"{t.label} square nut"), features,
                    [Grasp((0, 0, nut.height / 2), (1, 0, 0), nut.flats, symmetry=math.pi / 2, label="flats")])


def _build_wing_nut(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    d = t.diameter
    if d > 0.0195:
        raise BuildError(f"There is no wing nut in size {t.size}.", "It comes up to 3/4 inch and M16.", "size")
    hub_r, hub_h, spread, tall, thick = 0.95 * d, 1.0 * d, 4.4 * d, 2.1 * d, 0.28 * d
    kit = _Kit(a)
    kit.ring(hub_r, _bore(t), hub_h, 0.0, role="hub", sides=8)
    wing = spread / 2 - hub_r * 0.8
    for side in (-1, 1):
        kit.solid.append(_box((wing, thick, tall * 0.8), (side * (hub_r * 0.8 + wing / 2), 0, tall * 0.2 + tall * 0.4),
                              role="wing"))
        kit.volume += wing * thick * tall * 0.8 * 0.7
    features = {"size": t.size, "thread": t.name, "wing_spread": F.length_text(spread, t.metric),
                "hole": round(2 * _bore(t), 6)}
    return kit.plan(_named(a, "zinc_plated_steel", f"{t.label} wing nut"), features,
                    [Grasp((0, 0, tall * 0.6), (0, 1, 0), thick, label="wings"),
                     Grasp((0, 0, hub_h / 2), (0, 1, 0), 2 * hub_r, label="hub")])


def _build_cap_nut(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    style = str(a.get("style", "acorn"))
    nut = _wrap("size", F.hex_nut, t)
    body = nut.height * 0.85
    crown = nut.flats * (0.62 if style == "acorn" else 0.32)
    kit = _Kit(a)
    kit.hexagon(nut.flats, body, 0.0, hole=_bore(t), role="nut", bore=t.pitch_diameter / 2)
    R = nut.flats * 0.46
    if style == "acorn":
        profile = [[R, -crown / 2], [R * 0.96, -crown * 0.2], [R * 0.8, crown * 0.12], [R * 0.52, crown * 0.36],
                   [R * 0.2, crown * 0.48], [0, crown / 2], [0, -crown / 2]]
    else:
        profile = [[R, -crown / 2], [R * 0.9, 0.0], [R * 0.6, crown * 0.38], [0, crown / 2], [0, -crown / 2]]
    kit.disc(R * 0.8, crown, body, role="cap", profile=profile, fill=0.45)
    for e in kit.look[-1:]:
        e.size = (R, crown)
    features = {"size": t.size, "thread": t.name, "wrench": nut.wrench,
                "height": F.length_text(body + crown, t.metric), "hole": round(2 * _bore(t), 6),
                "closed": "the hole is open underneath only"}
    return kit.plan(_named(a, "zinc_plated_steel", f"{t.label} {'acorn' if style == 'acorn' else 'cap'} nut"), features,
                    [Grasp((0, 0, body / 2), (1, 0, 0), nut.flats, symmetry=math.pi / 3, label="flats")])


def _build_tee_nut(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    d = t.diameter
    if d > 0.0135:
        raise BuildError(f"There is no tee nut in size {t.size}.", "It comes in #6 to 1/2 inch and M4 to M12.", "size")
    flange_r, sheet, barrel_r, barrel = 1.5 * d, max(0.18 * d, 0.0008), 0.64 * d, 1.5 * d
    kit = _Kit(a)
    kit.ring(flange_r, _bore(t), sheet, 0.0, role="flange", sides=8)
    kit.ring(barrel_r, _bore(t), barrel, sheet, role="barrel", sides=6)
    prong = (0.9 * sheet, 0.42 * d, 0.75 * barrel)
    for k in range(4):
        angle = k * math.pi / 2 + math.pi / 4
        kit.solid.append(Element("box", prong, position=((flange_r - prong[0] / 2) * math.cos(angle),
                                                         (flange_r - prong[0] / 2) * math.sin(angle),
                                                         sheet + prong[2] / 2),
                                 rotation=quat_from_axis_angle((0, 0, 1), angle), role="prong"))
        kit.volume += prong[0] * prong[1] * prong[2] / 2
    features = {"size": t.size, "thread": t.name, "flange": F.length_text(2 * flange_r, t.metric),
                "barrel": F.length_text(2 * barrel_r, t.metric), "hole": round(2 * _bore(t), 6), "prongs": 4}
    return kit.plan(_named(a, "zinc_plated_steel", f"{t.label} tee nut"), features,
                    [Grasp((0, 0, sheet + barrel * 0.6), (1, 0, 0), 2 * barrel_r, symmetry=0.0, label="barrel")])


# ------------------------------------------------------------------ washers --
def _washer_plan(a: Args, kit: _Kit, title: str, features: Dict[str, Any], outer: float, thick: float,
                 default: str = "zinc_plated_steel") -> BodyPlan:
    plan = kit.plan(_named(a, default, title), features,
                    [Grasp((0, 0, thick / 2), (1, 0, 0), 2 * outer, symmetry=0.0, label="rim")])
    plan.features["flat"] = True
    return plan


def _washer_features(t: F.Thread, w: F.Washer) -> Dict[str, Any]:
    big = t.size in ("1-5/8", "1-3/4", "2")
    return {"size": t.size, "for": f"{t.size} bolts" if not big else f"{t.size} inch bolts",
            "inside": F.length_text(w.inner, t.metric), "outside": F.length_text(w.outer, t.metric),
            "thickness": F.length_text(w.thickness, True), "hole": round(w.inner, 6)}


def _build_flat_washer(a: Args) -> BodyPlan:
    t = _wrap("size", F.washer_size, a["size"])
    kind = str(a.get("_type", "flat_washer"))
    standard = str(a.get("standard", "auto"))
    d = t.diameter
    kit = _Kit(a)
    if kind == "dock_washer":
        if t.metric or d < 0.009:
            raise BuildError(f"There is no dock washer in size {t.size}.", "It comes in 3/8 to 1 inch.", "size")
        w = F.Washer(d + F.INCH / 16, 4 * d, min(0.5 * d, 0.375 * F.INCH))
        name = "dock washer"
    elif kind == "ogee_washer":
        if t.metric or d < 0.009:
            raise BuildError(f"There is no ogee washer in size {t.size}.", "It comes in 3/8 to 1 inch.", "size")
        w = F.Washer(d + F.INCH / 8, 5 * d, d)
        name = "ogee washer"
    elif kind == "square_washer":
        w = F.Washer(d * 1.08 + 0.0005, 4 * d, min(max(0.3 * d, 0.0015), 0.25 * F.INCH))
        name = "square washer"
    else:
        w = _wrap("standard" if standard not in ("auto",) else "size", F.flat_washer, t, standard)
        used = standard if standard != "auto" else ("metric" if t.metric else
                                                    ("uss" if not t.size.startswith("#") else "sae"))
        name = {"uss": "USS flat washer", "sae": "SAE flat washer", "metric": "flat washer",
                "fender": "fender washer"}[used]
    features = _washer_features(t, w)
    if kind == "square_washer":
        kit.square(w.outer, w.thickness, 0.0, hole=w.inner / 2, role="washer")
        features["outside"] = f"{F.length_text(w.outer, t.metric)} square"
        plan = kit.plan(_named(a, "zinc_plated_steel", f"{t.size} {name}"), features,
                        [Grasp((0, 0, w.thickness / 2), (1, 0, 0), w.outer, symmetry=math.pi / 2, label="edge")])
        plan.features["flat"] = True
        return plan
    if kind == "ogee_washer":
        R, r, h = w.outer / 2, w.inner / 2, w.thickness
        kit.ring(R, r, h, 0.0, role="washer", sides=12,
                 render={"type": "lathe", "profile": [[r, -h / 2], [R, -h / 2], [R, -h / 2 + 0.22 * h],
                                                      [0.72 * R, -h / 2 + 0.38 * h], [0.5 * R, 0.3 * h],
                                                      [0.42 * R, h / 2], [r, h / 2], [r, -h / 2]]})
        kit.volume *= 0.62
        return _washer_plan(a, kit, f"{t.size} inch {name}", features, R, h, default="galvanized_steel")
    kit.ring(w.outer / 2, w.inner / 2, w.thickness, 0.0, role="washer", sides=12)
    label = f"{t.size} inch" if kind == "dock_washer" else t.size
    return _washer_plan(a, kit, f"{label} {name}", features, w.outer / 2, w.thickness,
                        default="galvanized_steel" if kind == "dock_washer" else "zinc_plated_steel")


def _build_lock_washer(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    style = str(a.get("style", "split"))
    d = t.diameter
    kit = _Kit(a)
    if style == "split":
        w = F.split_washer(t)
        kit.ring(w.outer / 2, w.inner / 2, w.thickness, 0.0, role="washer", sides=12,
                 render={"type": "washer", "split": True})
        name = "split lock washer"
    else:
        outside = style == "external_tooth"
        w = F.Washer(1.06 * d + 0.0001, (1.95 if outside else 1.85) * d + 0.0005, max(0.1 * d, 0.0004))
        kit.ring(w.outer / 2, w.inner / 2, w.thickness, 0.0, role="washer", sides=12,
                 render={"type": "washer", "teeth": 12 if d < 0.008 else 16,
                         "teeth_on": "outside" if outside else "inside"})
        kit.volume *= 0.8
        name = f"{'external' if outside else 'internal'} tooth lock washer"
    return _washer_plan(a, kit, f"{t.size} {name}", _washer_features(t, w), w.outer / 2, w.thickness)


def _build_cup_washer(a: Args) -> BodyPlan:
    """Finishing washers (a cup for a countersunk head) and sealing washers (steel bonded to rubber)."""
    sealing = a.get("_type") == "sealing_washer"
    try:
        t = F.gauge(a["size"])
    except F.SizeError:
        t = _wrap("size", F.thread, a["size"])
    d = t.diameter
    if d > 0.0128 or d < 0.0025:
        raise BuildError(f"There is no {'sealing' if sealing else 'finishing'} washer in size {t.size}.",
                         "It comes for #4 to #14 screws and 1/4 to 1/2 inch.", "size")
    kit = _Kit(a)
    if sealing:
        outer, steel, rubber = 1.25 * d + 0.002, max(0.12 * d, 0.0006), max(0.3 * d, 0.0015)
        kit.ring(outer * 0.92, d / 2 * 0.96, rubber, 0.0, role="seal", sides=8, material="rubber")
        kit.ring(outer, d / 2 + 0.0003, steel, rubber, role="washer", sides=8)
        w = F.Washer(d, 2 * outer, steel + rubber)
        title = f"{t.size} sealing washer"
    else:
        outer, h, inner = 1.45 * d, 0.55 * d, d / 2 + 0.0002
        kit.ring(outer, inner, h, 0.0, role="washer", sides=12,
                 render={"type": "lathe", "profile": [[outer, -h / 2], [outer * 0.94, -h / 2], [inner, h * 0.3],
                                                      [inner, h / 2], [inner + 0.25 * d, h / 2],
                                                      [outer, -h / 2 + 0.12 * h], [outer, -h / 2]]})
        kit.volume *= 0.3
        w = F.Washer(2 * inner, 2 * outer, h)
        title = f"{t.size} finishing washer"
    return _washer_plan(a, kit, title, _washer_features(t, w), w.outer / 2, w.thickness,
                        default="stainless_steel" if sealing else "zinc_plated_steel")


def _build_spacer(a: Args) -> BodyPlan:
    t = _wrap("size", F.thread, a["size"])
    d = t.diameter
    length = _measure(a, "length", _stock(2 * d, t.metric), 0.0005, 0.3)
    outer = _measure(a, "outside", 2 * d if d > 0.004 else d + 0.003, d * 1.15, 0.2)
    kit = _Kit(a)
    hole = d / 2 * 1.06 + 0.0001
    kit.ring(outer / 2, hole, length, 0.0, role="spacer", sides=12)
    features = {"size": t.size, "for": f"{t.size} bolts", "inside": F.length_text(2 * hole, True),
                "outside": F.length_text(outer, t.metric), "length": F.length_text(length, t.metric),
                "hole": round(2 * hole, 6)}
    return kit.plan(_named(a, "aluminium", f"{t.size} x {F.length_text(length, t.metric)} spacer"), features,
                    [Grasp((0, 0, length / 2), (1, 0, 0), outer, symmetry=0.0)])


# -------------------------------------------------------------------- tools --
def _opening(a: Args, key: str = "size") -> Tuple[float, str]:
    return _wrap(key, F.opening, a[key])


def _open_end(length: float, af: float, thick: float, x: float, sign: int) -> List[Element]:
    """The open jaw of a wrench at ``x``, opening away from the handle (``sign`` is +1 or -1)."""
    prong = (1.05 * af, 0.48 * af, thick)
    gap = af * 1.03
    out = [_box((0.5 * af, gap + 2 * prong[1], thick), (x - sign * 0.25 * af, 0, thick / 2), role="open end")]
    for side in (-1, 1):
        out.append(_box(prong, (x + sign * prong[0] / 2, side * (gap / 2 + prong[1] / 2), thick / 2), role="jaw"))
    return out


def _build_sized_wrench(a: Args) -> BodyPlan:
    af, label = _opening(a)
    if not 0.003 <= af <= 0.06:
        raise BuildError(f"A {label} wrench is not made.", "Wrenches run from 4 mm (5/32 in) to 60 mm (2-1/4 in).",
                         "size")
    style = str(a.get("style", "combination"))
    length = _measure(a, "length", round(10.0 * af + 0.05, 3), 4 * af, 0.8)
    thick, shaft_w = 0.35 * af + 0.0015, 0.85 * af + 0.001
    ring_r, ring_in = 0.8 * af + 0.001, af / ROOT3 * 1.02
    elements: List[Element] = []
    left = "box" if style in ("combination", "box_end") else "open"
    right = "open" if style in ("combination", "open_end") else "box"
    x0, x1 = -length / 2, length / 2
    a0 = x0 + (2 * ring_r if left == "box" else 1.55 * af)
    a1 = x1 - (2 * ring_r if right == "box" else 1.55 * af)
    elements.append(_box((a1 - a0 + 0.004, shaft_w, thick), ((a0 + a1) / 2, 0, thick / 2), role="shaft"))
    for end, x, sign in ((left, x0, -1), (right, x1, 1)):
        if end == "box":
            cx = x - sign * ring_r
            ring = _ring(ring_r, ring_in, thick, (cx, 0, thick / 2), sides=8)
            for e in ring:
                e.role = "box end"
            elements += ring
        else:
            elements += _open_end(length, af, thick, x - sign * 1.05 * af, sign)
    elements.sort(key=lambda e: not e.collide)
    name = {"combination": "combination wrench", "open_end": "open end wrench", "box_end": "box end wrench"}[style]
    plan = BodyPlan(elements=elements, kind="tool", title=_named(a, "steel", f"{label} {name}"), top=thick,
                    top_radius=shaft_w / 2)
    plan.grasps = [Grasp((0, 0, thick / 2), (0, 1, 0), shaft_w, label="shaft")]
    plan.features.update({"size": label, "fits": f"hex heads and nuts {label} across the flats", "flat": True,
                          "opening": round(af * 1.03, 6), "length": F.length_text(length, "mm" in label)})
    return plan


def _build_adjustable_wrench(a: Args) -> BodyPlan:
    length = _measure(a, "length", 0.2, 0.09, 0.62)
    capacity = 0.118 * length + 0.003
    opening = _measure(a, "opening", round(capacity * 0.5, 4), 0.0, capacity)
    thick, handle_w, head_w = 0.033 * length + 0.002, 0.095 * length, 0.25 * length
    head_len = 0.2 * length
    jaw = (0.13 * length, 0.07 * length, thick)
    slide = (0.85 * jaw[0], 0.8 * jaw[1], 0.8 * thick)
    x1 = length / 2
    elements = [
        _box((length - head_len - jaw[0], handle_w, thick * 0.55), (-(head_len + jaw[0]) / 2, 0, thick / 2),
             role="handle"),
        # A round head with a flat front that the jaws stand on, as on a crescent wrench.
        _cyl(head_w / 2, thick, (x1 - jaw[0] - head_len / 2, 0, thick / 2), role="head"),
        _box((head_len / 2, head_w, thick), (x1 - jaw[0] - head_len / 4, 0, thick / 2), role="head"),
        _box(jaw, (x1 - jaw[0] / 2, head_w / 2 - jaw[1] / 2, thick / 2), role="fixed jaw"),
        # The moving jaw is the smaller of the two: shorter, narrower and a little thinner than the head.
        _box(slide, (x1 - jaw[0] + slide[0] / 2, head_w / 2 - jaw[1] - opening - slide[1] / 2, thick / 2),
             role="moving jaw"),
        # The knurled worm in its window, standing a little proud of both faces (drawn only: nothing catches on it).
        _cyl(thick * 0.6, 0.07 * length, (x1 - jaw[0] - head_len * 0.55, -head_w * 0.18, thick / 2), axis="y",
             color=DARK, collide=False, role="worm"),
        _box((thick * 1.5, 0.085 * length, _DECAL), (x1 - jaw[0] - head_len * 0.55, -head_w * 0.18, thick + _DECAL / 2),
             color=DARK, collide=False, role="window"),
        _cyl(handle_w * 0.22, _DECAL, (-length / 2 + handle_w * 0.6, 0, thick * 0.775 + _DECAL), color=DARK,
             collide=False, role="hanging hole"),
    ]
    inch = isinstance(a.get("length"), str) and "mm" not in str(a.get("length"))
    plan = BodyPlan(elements=elements, kind="tool",
                    title=_named(a, "steel", f"{F.length_text(length, not inch)} adjustable wrench"), top=thick,
                    top_radius=handle_w / 2)
    plan.grasps = [Grasp((-length * 0.15, 0, thick / 2), (0, 1, 0), handle_w, label="handle")]
    # Weighed as the handle, the round head and the two jaws: the flat front of the head lies inside the round.
    steel = (length - head_len - jaw[0]) * handle_w * thick * 0.55 + math.pi * (head_w / 2) ** 2 * thick \
        + jaw[0] * jaw[1] * jaw[2] + slide[0] * slide[1] * slide[2]
    plan.mass = steel * get_material(a["material"]).density
    plan.features.update({"length": F.length_text(length, not inch), "opening": round(opening, 6),
                          "opens_to": F.length_text(capacity, True), "flat": True})
    return plan


_DRIVES = {"1/4": (0.14, 0.024, 0.010), "3/8": (0.20, 0.032, 0.013), "1/2": (0.26, 0.042, 0.017),
           "3/4": (0.50, 0.062, 0.025)}


def _drive(a: Args, key: str = "drive", auto: str = "3/8") -> Tuple[str, float]:
    raw = str(a.get(key, "auto")).strip().lower().replace('"', "").replace("inch", "").replace(" in", "").strip()
    if raw == "auto":
        raw = auto
    if raw not in _DRIVES:
        raise BuildError(f'"{a.get(key)}" is not a square drive size.', "Square drives: 1/4, 3/8, 1/2 and 3/4 inch.", key)
    return raw, F._f(raw) * F.INCH


def _build_ratchet(a: Args) -> BodyPlan:
    name, square = _drive(a)
    length, head_d, thick = _DRIVES[name]
    handle_len = length - head_d
    elements = [
        _cyl(head_d / 2, thick, (0, 0, thick / 2), role="head"),
        _box((handle_len * 0.45, head_d * 0.42, thick * 0.8), (head_d / 2 + handle_len * 0.2, 0, thick / 2), role="neck"),
        _cyl(thick / 2, handle_len * 0.6, (head_d / 2 + handle_len * 0.7, 0, thick / 2), axis="x",
             color=(0.10, 0.10, 0.11), role="grip"),
        _box((square, square, square * 1.1), (0, 0, thick + square * 0.55), role="square drive"),
    ]
    plan = BodyPlan(elements=elements, kind="tool", title=_named(a, "steel", f"{name} inch drive ratchet"))
    # The neck is taken where the ratchet balances (its head is most of its weight), if that is on the
    # neck: a big one held by the far end of its handle hangs down and is not carried level.
    balance = float(mass_properties(elements, [1.0] * len(elements)).com[0])
    start, end = head_d / 2 + PAD_WIDTH / 2, head_d / 2 + handle_len * 0.425 - PAD_WIDTH / 2
    neck = min(max(balance, start), max(start, end))
    plan.grasps = [Grasp((neck, 0, thick / 2), (0, 1, 0), head_d * 0.42, label="neck"),
                   Grasp((head_d / 2 + handle_len * 0.7, 0, thick / 2), (0, 1, 0), thick, label="grip")]
    plan.features.update({"drive": f"{name} inch square", "length": F.length_text(length, True)})
    return plan


def _build_drive_socket(a: Args) -> BodyPlan:
    af, label = _opening(a)
    if not 0.003 <= af <= 0.05:
        raise BuildError(f"A {label} socket is not made.", "Sockets run from 4 mm (5/32 in) to 50 mm (2 in).", "size")
    auto = "1/4" if af <= 0.0105 else ("3/8" if af <= 0.0195 else ("1/2" if af <= 0.033 else "3/4"))
    name, square = _drive(a, auto=auto)
    deep = bool(a.get("deep", False))
    length = {"1/4": 0.022, "3/8": 0.028, "1/2": 0.038, "3/4": 0.05}[name] * (2.3 if deep else 1.0)
    outer = max(1.25 * af + 0.0016, 1.75 * square) / 2
    inner = af / ROOT3 * 1.02
    if outer - inner < 0.0008:
        outer = inner + 0.0012
    well = length * (0.72 if deep else 0.55)
    kit = _Kit(a)
    kit.ring(outer, inner, well, 0.0, role="socket", sides=8)
    kit.disc(outer, length - well, well, role="drive end")
    kit.mark((square * 1.02, square * 1.02), length, role="square hole")
    plan = kit.plan(_named(a, "steel", f"{label} {'deep ' if deep else ''}socket, {name} inch drive"),
                    {"size": label, "drive": f"{name} inch square", "fits": f"hex heads and nuts {label} across the flats",
                     "depth": F.length_text(well, True), "opening": round(2 * inner, 6)},
                    [Grasp((0, 0, length * 0.6), (1, 0, 0), 2 * outer, symmetry=0.0)], kind="tool")
    return plan


def _handle(length: float, radius: float, color: Any, x: float, z: float) -> Element:
    return _cyl(radius, length, (x + length / 2, 0, z), axis="x", material="plastic", color=parse_color(color),
                role="handle")


def _build_nut_driver(a: Args) -> BodyPlan:
    af, label = _opening(a)
    if not 0.003 <= af <= 0.02:
        raise BuildError(f"A {label} nut driver is not made.", "Nut drivers run from 4 mm (5/32 in) to 19 mm (3/4 in).",
                         "size")
    handle_r, handle_len, shaft_len = 0.014, 0.095, 0.075
    outer, inner, well = 0.62 * af + 0.001, af / ROOT3 * 1.02, max(1.2 * af, 0.008)
    z = max(handle_r, outer)
    elements: List[Element] = [
        _handle(handle_len, handle_r, a.get("handle_color", "blue"), 0.0, z),
        _cyl(min(outer, 0.0045), shaft_len - well, (handle_len + (shaft_len - well) / 2, 0, z), axis="x",
             material="steel", role="shaft"),
    ]
    ring = _ring(outer, inner, well, (handle_len + shaft_len - well / 2, 0, z), sides=8, axis="x", material="steel")
    for e in ring:
        e.role = "socket"
    elements += ring
    elements.sort(key=lambda e: not e.collide)
    plan = BodyPlan(elements=elements, kind="tool", title=f"{label} nut driver")
    plan.grasps = [Grasp((handle_len / 2 + 0.01, 0, z), (0, 1, 0), 2 * handle_r, label="handle")]
    plan.features.update({"size": label, "fits": f"hex heads and nuts {label} across the flats",
                          "opening": round(2 * inner, 6)})
    return plan


def _build_pliers(a: Args) -> BodyPlan:
    style = str(a.get("style", "slip_joint"))
    length = _measure(a, "length", 0.2 if style == "needle_nose" else 0.18, 0.1, 0.35)
    thick = 0.05 * length + 0.002
    nose = length * (0.38 if style == "needle_nose" else 0.24)
    jaw_w = length * (0.035 if style == "needle_nose" else 0.075)
    handle = length - nose
    spread = math.radians(7.0)
    elements: List[Element] = []
    for side in (-1, 1):
        elements.append(_box((nose, jaw_w, thick), (nose / 2, side * (jaw_w / 2 + 0.0004), thick / 2), material="steel",
                             role="jaw"))
        q = quat_from_axis_angle((0, 0, 1), -side * spread)
        grip = Element("box", (handle, 0.075 * length, thick * 1.25),
                       position=(-handle / 2 * math.cos(spread), side * (0.04 * length + handle / 2 * math.sin(spread)),
                                 thick * 0.625),
                       rotation=q, material="rubber", color=parse_color(a.get("handle_color", "red")), role="handle")
        elements.append(grip)
    elements.append(_cyl(0.06 * length, thick * 1.05, (0, 0, thick * 0.525), material="steel", role="pivot"))
    names = {"slip_joint": "slip joint pliers", "needle_nose": "needle nose pliers", "linesman": "linesman pliers"}
    plan = BodyPlan(elements=elements, kind="tool", material="steel",
                    title=f"{F.length_text(length, True)} {names.get(style, 'pliers')}")
    plan.grasps = [Grasp((nose * 0.5, 0, thick / 2), (0, 1, 0), 2 * jaw_w + 0.0008, label="jaws"),
                   Grasp((-handle * 0.6, 0, thick * 0.625), (0, 1, 0),
                         2 * (0.04 * length + 0.6 * handle * math.sin(spread)) + 0.075 * length, label="handles")]
    plan.features.update({"style": style, "length": F.length_text(length, True)})
    return plan


def _build_ruler(a: Args) -> BodyPlan:
    raw = a.get("length", "12 in")
    length = _measure(a, "length", 0.3048, 0.05, 2.0)
    inch = isinstance(raw, str) and "mm" not in raw and "cm" not in raw
    width, thick = (0.0254 if length > 0.2 else 0.019), 0.001
    kit = _Kit(a)
    kit.solid.append(_box((length, width, thick), (0, 0, thick / 2), role="rule"))
    step = F.INCH if inch else 0.01
    count = int(round(length / step))
    stride = max(1, int(math.ceil(count / 13)))
    for i in range(0, count + 1, stride):
        x = -length / 2 + min(i * step, length - 0.0004) + (0.0002 if i == 0 else 0.0)
        kit.mark((0.0005, width * 0.45), thick + _DECAL / 2, at=(x, width * 0.275), role="graduation")
    plan = kit.plan(_named(a, "stainless_steel", f"{F.length_text(length, not inch)} steel rule"),
                    {"length": F.length_text(length, not inch), "graduations": "inches" if inch else "millimetres",
                     "flat": True}, [Grasp((0, 0, thick / 2), (0, 1, 0), width, label="across")],
                    kind="tool", top=thick, top_radius=width / 2, weigh=False)
    return plan


def _build_thread_gauge(a: Args) -> BodyPlan:
    """A screw pitch gauge: a steel case with one leaf swung out."""
    system = str(a.get("system", "metric"))
    case, leaf = (0.062, 0.017, 0.008), (0.05, 0.012, 0.0007)
    q = quat_from_axis_angle((0, 0, 1), math.radians(28))
    elements = [
        _box(case, (0, 0, case[2] / 2), role="case"),
        Element("box", leaf, position=(case[0] / 2 + leaf[0] * 0.3, leaf[0] * 0.2, case[2] / 2), rotation=q,
                role="leaf"),
        # The pivot screw, proud of the top face only: drawn below the case it would sink into the table.
        _cyl(0.003, 0.0003, (case[0] / 2 - 0.006, 0, case[2] + 0.00015), color=DARK, collide=False, role="pivot"),
    ]
    pitches = "0.5 to 2.5 mm" if system == "metric" else "7 to 40 threads per inch"
    plan = BodyPlan(elements=elements, kind="tool", title=f"Thread pitch gauge ({pitches})", top=case[2],
                    top_radius=case[1] / 2)
    plan.grasps = [Grasp((0, 0, case[2] / 2), (0, 1, 0), case[1], label="case")]
    plan.features.update({"system": system, "pitches": pitches, "leaves": 24 if system == "metric" else 30})
    return plan


def _build_driver_bit(a: Args) -> BodyPlan:
    drive = str(a.get("drive", "phillips"))
    tip = str(a.get("tip", "auto")).strip()
    tables = {"phillips": F.PHILLIPS_MM, "square": F.SQUARE_MM, "star": F.STAR_MM}
    auto = {"phillips": "#2", "square": "#2", "star": "T25", "slotted": "6 mm", "hex": "5 mm"}
    if tip.lower() == "auto":
        tip = auto[drive]
    if drive in tables:
        key = tip.upper() if drive == "star" else (tip if tip.startswith("#") else f"#{tip}")
        if key not in tables[drive]:
            raise BuildError(f'There is no {drive} bit "{tip}".', f"{drive.capitalize()} bits: {', '.join(tables[drive])}.",
                             "tip")
        width, label = tables[drive][key] * F.MM, f"{drive} {key}"
    else:
        width, text = _wrap("tip", F.opening, tip, "bit")
        label = f"{drive} {text}"
    length = _measure(a, "length", 0.025, 0.02, 0.15)
    hexagon, nose = 0.00635, min(0.008, length * 0.35)
    kit = _Kit(a)
    kit.hexagon(hexagon, length - nose, 0.0, role="shank")
    kit.disc(min(width, hexagon) / 2 + 0.0006, nose, length - nose, role="tip",
             profile=[[0, -nose / 2], [hexagon / 2, -nose / 2], [min(width, hexagon) / 2, nose * 0.1],
                      [min(width, hexagon) / 2 * 0.35, nose / 2], [0, nose / 2]], fill=0.5)
    return kit.plan(_named(a, "black_oxide_steel", f"{label} driver bit"),
                    {"drive": label, "shank": "1/4 inch hex", "length": F.length_text(length, True)},
                    lying=True, turn=math.pi / 2, lying_grasp=((length - nose) * 0.5, hexagon), kind="tool")


def _build_drill_bit(a: Args) -> BodyPlan:
    d = _measure(a, "diameter", 0.006, 0.001, 0.026)
    length = _measure(a, "length", round(9.5 * d + 0.04, 3), 4 * d, 0.4)
    flute = length * 0.62
    kit = _Kit(a)
    kit.rod(d, length - flute, 0.0, role="shank")
    kit.rod(d, flute, length - flute, role="flutes", pitch=6.0 * d, minor=0.62 * d, point="cone", tip=0.3 * d,
            starts=2)
    raw = a.get("diameter")
    metric = not isinstance(raw, str) or "mm" in raw
    return kit.plan(_named(a, "black_oxide_steel", f"{F.length_text(d, metric)} twist drill bit"),
                    {"diameter": F.length_text(d, metric), "length": F.length_text(length, True)},
                    lying=True, lying_grasp=(length * 0.4, d), kind="tool")


# ----------------------------------------------- the sized hand tools of old --
_HEX_KEY_ARM = ((0.0015, 0.045), (0.002, 0.05), (0.0025, 0.056), (0.003, 0.063), (0.004, 0.07), (0.005, 0.08),
                (0.006, 0.09), (0.008, 0.1), (0.010, 0.112), (0.012, 0.125), (0.014, 0.14), (0.017, 0.16),
                (0.019, 0.18), (0.0254, 0.2))


def sized_hex_key(a: Args) -> Optional[Tuple[float, float, str]]:
    """(thickness, long arm, label) for a hex key given by ``size``; None when it has none."""
    if not a.get("size"):
        return None
    af, label = _opening(a)
    if not 0.0007 <= af <= 0.026:
        raise BuildError(f"A {label} hex key is not made.", "Hex keys run from 0.7 mm to 19 mm, and to 1 inch.", "size")
    arm = min(_HEX_KEY_ARM, key=lambda row: abs(row[0] - af))[1]
    return af, arm, label


def sized_screwdriver(a: Args) -> Optional[Tuple[float, str]]:
    """(shaft radius, label) for a screwdriver given by ``drive`` and ``tip``; None when it has none."""
    drive = str(a.get("drive") or "plain")
    if drive == "plain":
        return None
    tip = str(a.get("tip") or "auto").strip()
    tables = {"phillips": F.PHILLIPS_MM, "square": F.SQUARE_MM, "star": F.STAR_MM}
    auto = {"phillips": "#2", "square": "#2", "star": "T25", "slotted": "6 mm", "hex": "5 mm"}
    if tip.lower() == "auto":
        tip = auto[drive]
    if drive in tables:
        key = tip.upper() if drive == "star" else (tip if tip.startswith("#") else f"#{tip}")
        if key not in tables[drive]:
            raise BuildError(f'There is no {drive} screwdriver "{tip}".',
                             f"{drive.capitalize()} tips: {', '.join(tables[drive])}.", "tip")
        return max(tables[drive][key] * F.MM / 2, 0.0015), f"{drive} {key}"
    width, text = _wrap("tip", F.opening, tip, "screwdriver")
    return max(width / 2, 0.001), f"{drive} {text}"


def _resize_old_tools() -> None:
    """Give the plain hex key and screwdriver real sizes too, and leave every scenario that has none as it was."""
    from .catalog import get_type
    key, driver = get_type("hex_key"), get_type("screwdriver")
    plain_key, plain_driver = key.build, driver.build

    def build_hex_key(a: Args) -> BodyPlan:
        sized = sized_hex_key(a)
        if sized is None:
            return plain_key(a)
        af, arm, label = sized
        b = {**a, "thickness": af}
        if "length" not in a.get("_given", ()):
            b["length"] = arm
        plan = plain_key(b)
        plan.title = _named(a, "steel", f"{label} hex key")
        plan.features["size"] = label
        return plan

    def build_screwdriver(a: Args) -> BodyPlan:
        sized = sized_screwdriver(a)
        if sized is None:
            return plain_driver(a)
        radius, label = sized
        plan = plain_driver({**a, "_shaft_radius": radius})
        plan.title = f"{label} screwdriver"
        plan.features["drive"] = label
        return plan

    key.build, driver.build = build_hex_key, build_screwdriver
    key.params = key.params + (
        P("size", "size", None, 'Across the flats, as on the key: "5 mm", "3/16". It sets the thickness, and the '
          "length of the long arm unless that is given.", check=_check_opening,
          examples=("2 mm", "3 mm", "4 mm", "5 mm", "6 mm", "1/8", "5/32", "3/16")),)
    driver.params = driver.params + (
        P("drive", "choice", "plain", "What its tip fits. plain is a bare round shaft.",
          choices=("plain", "phillips", "slotted", "square", "star", "hex")),
        P("tip", "size", "auto", 'The size of the tip: "#2" for phillips and square, "T25" for star, a width such '
          'as "6 mm" for slotted and hex. auto is the usual one (#2, T25, 6 mm, 5 mm).', check=_check_tip,
          examples=("#1", "#2", "#3", "T20", "T25", "6 mm")),)
    key.notes = ((key.notes + " ") if key.notes else "") + \
        "With a size it is the key a socket screw of that key size takes (see the size's card)."


def _check_tip(value: Any) -> Any:
    if isinstance(value, str) and value.strip():
        return value
    raise F.SizeError("A tip is written as text.", 'For example "#2", "T25" or "6 mm".')


# ----------------------------------------------------------------- registry --
_POSE = P("pose", "choice", "auto",
          "How it is put down. auto stands it on its head when the head is flat and wide enough for its length, "
          "and lays it down otherwise.", choices=("auto", "standing", "lying"))
_THREADS_EX = ("M3", "M5", "M8", "M12", "#8-32", "#10-24", "1/4-20", "3/8-16", "1/2-13")


def _size(help: str, default: str, check: Callable[[Any], Any] = _check_thread,
          examples: Tuple[str, ...] = _THREADS_EX) -> Param:
    return P("size", "size", default, help, check=check, examples=examples)


def _length(help: str, default: Any = "auto", low: float = 0.001, high: float = 0.6, name: str = "length") -> Param:
    return P(name, "measure", default, help + ' Metres, or text with a unit ("40 mm", "1-1/2 in").', low, high,
             check=_check_measure)


_THREAD_HELP = ('Thread size: "M8", "M8x1.0" for a fine pitch, "1/4-20", "#10-32", "1/2" (coarse when no pitch '
                "is given).")


def _typed(key: str, build: Callable[[Args], BodyPlan]) -> Callable[[Args], BodyPlan]:
    """Tell a builder that several types share which one it is making."""
    def made(a: Args) -> BodyPlan:
        return build({**a, "_type": key})
    made.__name__ = f"build_{key}"
    return made


def _reg(key: str, title: str, summary: str, build: Callable[[Args], BodyPlan], params: Sequence[Param],
         material: str = "zinc_plated_steel", notes: str = "", example: Optional[Dict[str, Any]] = None,
         group: str = "fastener", aliases: Sequence[str] = ()) -> None:
    register_type(ThingType(key, title, group, summary, _typed(key, build), tuple(params), material=material,
                            notes=notes, example=example or {}))
    for alias in aliases:
        _ALIASES.setdefault(alias, key)


_SCREW_NOTE = ("Threads are drawn, not simulated: a nut of the same size slides along it. "
               "Lying down, a gripper takes it across the shank; a magnet takes it if it is steel. "
               "Under about M6 the fingers sometimes miss it, and the check says so.")
_HEADS = F.SCREW_HEADS
_DRIVE = P("drive", "choice", "phillips", "The recess a driver fits.", choices=F.DRIVES)


def _register() -> None:
    # ---- bolts ----
    _reg("hex_bolt", "Hex bolt",
         "A bolt with a six-sided head, in real thread sizes. Long ones are threaded at the end only.",
         _build_hex_bolt,
         (_size(_THREAD_HELP, "M8"), _length("Length under the head."),
          P("full_thread", "boolean", False, "Thread it all the way to the head (a tap bolt)."), _POSE),
         notes=_SCREW_NOTE + " The wrench it takes is in its details.",
         example={"type": "hex_bolt", "size": "M8", "length": "40 mm", "at": [0.5, 0.1]},
         aliases=("hex_cap_screw", "cap_screw", "tap_bolt", "machine_bolt"))
    _reg("carriage_bolt", "Carriage bolt",
         "A smooth domed head over a square neck that keeps it from turning in wood.",
         _build_carriage_bolt,
         (_size(_THREAD_HELP, "1/4-20", examples=("#10-24", "1/4-20", "5/16-18", "3/8-16", "1/2-13", "M6", "M8", "M10")),
          _length("Length under the head, square neck included."), _POSE),
         notes="It cannot stand on its domed head, so it lies down. " + _SCREW_NOTE,
         example={"type": "carriage_bolt", "size": "3/8-16", "length": "2 in"}, aliases=("coach_bolt",))
    _reg("lag_bolt", "Lag bolt",
         "A heavy wood screw with a hex head and a pointed coarse thread.",
         _build_hex_bolt,
         (_size('Diameter in inches: "1/4", "5/16", "3/8", "1/2", "5/8", "3/4".', "3/8", _check_lag,
                ("1/4", "5/16", "3/8", "1/2", "5/8", "3/4")),
          _length("Length under the head."), _POSE),
         material="galvanized_steel", example={"type": "lag_bolt", "size": "3/8", "length": "3 in"},
         aliases=("lag_screw", "coach_screw"))
    _reg("flange_bolt", "Flange bolt",
         "A hex bolt with a washer-like flange under its head that spreads the load.",
         _build_hex_bolt, (_size(_THREAD_HELP, "M8"), _length("Length under the head."), _POSE),
         example={"type": "flange_bolt", "size": "M8", "length": "25 mm"}, aliases=("frame_bolt",))
    _reg("socket_screw", "Socket screw",
         "A screw driven by a hex key: a tall cap head, a low button head or a countersunk flat head.",
         _build_socket_screw,
         (_size(_THREAD_HELP, "M6"), _length("Length under the head (overall for a flat head)."),
          P("head", "choice", "cap", "Head style.", choices=("cap", "button", "flat")), _POSE),
         material="black_oxide_steel", notes=_SCREW_NOTE + " The hex key it takes is in its details.",
         example={"type": "socket_screw", "size": "M6", "length": "20 mm", "head": "cap"},
         aliases=("socket_cap_screw", "socket_head_cap_screw", "shcs", "cap_head_screw", "button_head_screw",
                  "allen_bolt", "allen_screw"))
    _reg("shoulder_bolt", "Shoulder bolt",
         "A socket screw with a smooth, precise shoulder between head and thread: an axle for something that turns.",
         _build_shoulder_bolt,
         (_size('Diameter of the shoulder: "1/4", "3/8", "1/2" (inches) or "6 mm", "10 mm".', "3/8", _check_shoulder,
                ("1/4", "5/16", "3/8", "1/2", "5/8", "6 mm", "8 mm", "10 mm", "12 mm")),
          _length("Length of the shoulder."), _POSE),
         material="black_oxide_steel", example={"type": "shoulder_bolt", "size": "10 mm", "length": "30 mm"},
         aliases=("shoulder_screw", "stripper_bolt"))
    _reg("eye_bolt", "Eye bolt", "A threaded shank that ends in a closed ring.", _build_eye,
         (_size(_THREAD_HELP, "1/4-20"), _length("Length of the shank."),
          _length("Inside diameter of the eye.", name="eye", low=0.002, high=0.2)),
         notes="It lies flat on the table. A gripper takes it across the shank.",
         example={"type": "eye_bolt", "size": "3/8-16", "length": "4 in"})
    _reg("eye_lag", "Eye lag", "A ring on a pointed wood thread, for screwing into timber.", _build_eye,
         (_size('Diameter in inches: "1/4", "5/16", "3/8", "1/2".', "1/4", _check_lag, ("1/4", "5/16", "3/8", "1/2")),
          _length("Length of the shank."), _length("Inside diameter of the eye.", name="eye", low=0.002, high=0.2)),
         example={"type": "eye_lag", "size": "3/8", "length": "4 in"}, aliases=("lag_eye", "eye_screw"))
    _reg("screw_eye", "Screw eye", "A small wire eye with a wood screw point, by its trade size.", _build_eye,
         (_size('Trade size as on the chart: "212", "112", "8". A smaller number is a larger eye.', "112", _check_eye,
                ("216-1/2", "214", "212", "210", "112", "110", "108", "10", "8", "4")),),
         example={"type": "screw_eye", "size": "210"})
    _reg("u_bolt", "U-bolt", "A rod bent into a U with both ends threaded, for clamping a pipe.", _build_u_bolt,
         (_size(_THREAD_HELP, "1/4-20"), _length("Inside width, between the legs.", name="width", low=0.004, high=0.4),
          _length("Inside length, from the bend to the ends.")),
         notes="It lies flat on the table.", example={"type": "u_bolt", "size": "3/8-16", "width": "2 in", "length": "3 in"})
    _reg("j_bolt", "J-bolt", "A threaded rod with a hook bent into one end.", _build_u_bolt,
         (_size(_THREAD_HELP, "1/4-20"), _length("Inside width of the hook.", name="width", low=0.004, high=0.4),
          _length("Length, from the bend to the threaded end.")),
         notes="It lies flat on the table.", example={"type": "j_bolt", "size": "1/4-20", "length": "3 in"},
         aliases=("hook_bolt",))
    _reg("elevator_bolt", "Elevator bolt", "A wide, thin flat head over a square neck, for conveyor belts.",
         _build_carriage_bolt,
         (_size(_THREAD_HELP, "1/4-20", examples=("1/4-20", "5/16-18", "3/8-16", "M6", "M8", "M10")),
          _length("Length under the head, square neck included."), _POSE),
         example={"type": "elevator_bolt", "size": "1/4-20", "length": "1 in"})
    _reg("sex_bolt", "Sex bolt",
         "A barrel with a head and a thread inside (a barrel nut, a binding post). A mating screw goes into it.",
         _build_sex_bolt,
         (_size(_THREAD_HELP, "#8-32", examples=("#6-32", "#8-32", "#10-24", "1/4-20", "M4", "M5", "M6")),
          _length("Length of the barrel.", low=0.002, high=0.15),
          P("drive", "choice", "combination", "The recess a driver fits.", choices=F.DRIVES)),
         notes="The barrel is hollow: a mating screw of the same size slides in. It lies on its side.",
         example={"type": "sex_bolt", "size": "#8-32", "length": "1/2 in"},
         aliases=("barrel_nut", "binding_post", "chicago_screw", "barrel_bolt"))
    _reg("mating_screw", "Mating screw", "The screw that goes into a sex bolt: a machine screw with a wide low head.",
         _build_screw,
         (_size(_THREAD_HELP, "#8-32", examples=("#6-32", "#8-32", "#10-24", "1/4-20", "M4", "M5", "M6")),
          _length("Length under the head.", high=0.3),
          P("drive", "choice", "combination", "The recess a driver fits.", choices=F.DRIVES), _POSE),
         example={"type": "mating_screw", "size": "#8-32", "length": "1/2 in"})
    _reg("hanger_bolt", "Hanger bolt",
         "No head: a wood screw thread on one half and a machine thread on the other.", _build_rod,
         (_size(_THREAD_HELP, "1/4-20", examples=("#10-24", "1/4-20", "5/16-18", "3/8-16", "M6", "M8")),
          _length("Overall length."), _POSE),
         example={"type": "hanger_bolt", "size": "1/4-20", "length": "2 in"})
    _reg("threaded_rod", "Threaded rod", "A rod threaded from end to end (all-thread, a stud).", _build_rod,
         (_size(_THREAD_HELP, "M8"), _length("Overall length.", high=1.0), _POSE),
         example={"type": "threaded_rod", "size": "M8", "length": "150 mm"}, aliases=("all_thread", "stud", "studding"))

    # ---- screws ----
    head = P("head", "choice", "pan", "Head style.", choices=_HEADS)
    _reg("machine_screw", "Machine screw",
         "A fully threaded screw for a nut or a tapped hole, in eight head styles and nine drives.", _build_screw,
         (_size(_THREAD_HELP, "#8-32", examples=("#4-40", "#6-32", "#8-32", "#10-24", "#10-32", "1/4-20", "M3", "M4",
                                                "M5", "M6")),
          _length("Length under the head (overall for flat and oval heads).", high=0.3), head, _DRIVE, _POSE),
         notes=_SCREW_NOTE + " The bit it takes is in its details.",
         example={"type": "machine_screw", "size": "#10-32", "length": "3/4 in", "head": "pan", "drive": "phillips"},
         aliases=("stove_bolt",))
    _reg("thread_cutting_screw", "Thread cutting screw",
         "A machine screw with a fluted tip that cuts its own thread in metal or plastic.", _build_screw,
         (_size(_THREAD_HELP, "#8-32", examples=("#6-32", "#8-32", "#10-24", "1/4-20", "M4", "M5")),
          _length("Length under the head (overall for flat and oval heads).", high=0.3), head, _DRIVE, _POSE),
         example={"type": "thread_cutting_screw", "size": "#8-32", "length": "1/2 in"},
         aliases=("thread_forming_screw", "self_tapping_machine_screw"))
    gauges = ("#4", "#6", "#8", "#10", "#12", "#14")
    gauge_help = 'Gauge number: "#6", "#8", "#10" (a bigger number is a thicker screw).'
    _reg("sheet_metal_screw", "Sheet metal screw",
         "A fully threaded screw with a sharp point and a coarse thread, for sheet metal, plastic and wood.",
         _build_screw,
         (_size(gauge_help, "#8", _check_gauge, gauges),
          _length("Length under the head (overall for flat and oval heads).", high=0.3), head, _DRIVE, _POSE),
         example={"type": "sheet_metal_screw", "size": "#8", "length": "3/4 in", "head": "pan"},
         aliases=("self_tapping_screw", "sms"))
    _reg("self_drilling_screw", "Self drilling screw",
         "A sheet metal screw with a drill point: it makes its own hole.", _build_screw,
         (_size(gauge_help, "#10", _check_gauge, gauges),
          _length("Length under the head (overall for flat and oval heads).", high=0.3),
          P("head", "choice", "hex_washer", "Head style.", choices=_HEADS), _DRIVE, _POSE),
         example={"type": "self_drilling_screw", "size": "#10", "length": "1 in"}, aliases=("tek_screw", "self_driller"))
    _reg("wood_screw", "Wood screw",
         "A tapered point, a coarse thread on two thirds of its length and a smooth shank under the head.",
         _build_screw,
         (_size(gauge_help, "#8", _check_gauge, gauges),
          _length("Overall length for flat and oval heads, under the head for the others.", high=0.3),
          P("head", "choice", "flat", "Head style.", choices=_HEADS), _DRIVE, _POSE),
         example={"type": "wood_screw", "size": "#8", "length": "1-1/2 in", "head": "flat", "drive": "square"},
         aliases=("deck_screw", "drywall_screw"))
    _reg("set_screw", "Set screw",
         "A headless screw driven by a hex key, for locking a collar or a pulley on a shaft.", _build_set_screw,
         (_size(_THREAD_HELP, "M6", examples=("#8-32", "#10-32", "1/4-20", "M4", "M5", "M6", "M8")),
          _length("Overall length.", high=0.2),
          P("point", "choice", "cup", "The end that bites.", choices=_SET_POINTS), _POSE),
         material="black_oxide_steel", example={"type": "set_screw", "size": "M6", "length": "8 mm"},
         aliases=("grub_screw",))

    # ---- nuts ----
    _reg("hex_nut", "Hex nut",
         "A six-sided nut in real thread sizes, with a hole a bolt of its size passes through. Eleven styles.",
         _build_hex_nut,
         (_size(_THREAD_HELP, "M8"),
          P("style", "choice", "hex", "hex is the plain nut; jam is thin; nylon_lock has a nylon collar; flange has "
            "a washer face; castle and slotted take a cotter pin.", choices=F.NUT_STYLES)),
         notes="The thread is not simulated: let go over a bolt of its size the nut slides down to the head, or "
               "to what is on the bolt already (the `on` goal, with the bolt as the support). A gripper takes it "
               "across the flats, a magnet from above.",
         example={"type": "hex_nut", "size": "M8", "style": "nylon_lock"},
         aliases=("lock_nut", "nylock_nut", "nyloc_nut", "jam_nut", "flange_nut", "castle_nut", "kep_nut", "keps_nut"))
    _reg("square_nut", "Square nut", "A four-sided nut: more wrench surface, and it will not turn in a slot.",
         _build_square_nut, (_size(_THREAD_HELP, "1/4-20", examples=("#8-32", "#10-24", "1/4-20", "3/8-16", "M6", "M8")),),
         example={"type": "square_nut", "size": "1/4-20"})
    _reg("wing_nut", "Wing nut", "A nut with two wings, tightened by hand.", _build_wing_nut,
         (_size(_THREAD_HELP, "1/4-20"),), example={"type": "wing_nut", "size": "1/4-20"}, aliases=("butterfly_nut",))
    _reg("cap_nut", "Cap nut", "A nut with a closed dome that covers the end of the bolt. Acorn is the tall dome.",
         _build_cap_nut,
         (_size(_THREAD_HELP, "1/4-20"),
          P("style", "choice", "acorn", "acorn has a tall dome, cap a low one.", choices=("acorn", "cap"))),
         notes="The hole is open underneath only.", example={"type": "cap_nut", "size": "M8", "style": "acorn"},
         aliases=("acorn_nut", "dome_nut"))
    _reg("tee_nut", "Tee nut", "A barrel on a flange with four prongs, hammered into wood from behind.",
         _build_tee_nut, (_size(_THREAD_HELP, "1/4-20", examples=("#8-32", "#10-24", "1/4-20", "5/16-18", "3/8-16", "M6")),),
         example={"type": "tee_nut", "size": "1/4-20"}, aliases=("t_nut", "tnut"))
    _reg("coupling_nut", "Coupling nut", "A long hex nut that joins two threaded rods end to end.", _build_hex_nut,
         (_size(_THREAD_HELP, "M8"),), example={"type": "coupling_nut", "size": "3/8-16"},
         aliases=("rod_coupling", "extension_nut"))

    # ---- washers ----
    washers = ("M3", "M5", "M8", "M12", "#8", "#10", "1/4", "3/8", "1/2", "3/4", "1")
    washer_help = 'The bolt it is for: "M8", "1/4", "#10", "1/2".'
    _reg("flat_washer", "Flat washer",
         "A flat ring with a real hole, in the standard sizes: USS, SAE, metric and wide fender washers.",
         _build_flat_washer,
         (_size(washer_help, "M8", _check_washer, washers),
          P("standard", "choice", "auto", "auto is the metric washer for metric sizes, SAE under 1/4 inch and USS "
            "from there. USS is wider than SAE; fender is much wider with the same hole.", choices=F.WASHER_STANDARDS)),
         notes="A bolt of its size passes through the hole. Most sizes are too thin for a gripper to pick off "
               "a table, and the check says which: a magnet takes the steel ones.",
         example={"type": "flat_washer", "size": "1/4", "standard": "uss"}, aliases=("fender_washer", "plain_washer"))
    _reg("lock_washer", "Lock washer", "A split ring or a toothed ring that keeps a nut from working loose.",
         _build_lock_washer,
         (_size(washer_help, "M8", examples=washers),
          P("style", "choice", "split", "split is the helical spring washer; the others have teeth outside or inside.",
            choices=("split", "external_tooth", "internal_tooth"))),
         example={"type": "lock_washer", "size": "1/4", "style": "split"},
         aliases=("split_washer", "spring_washer", "star_washer", "tooth_washer"))
    _reg("square_washer", "Square washer", "A square plate with a hole, for timber and for slotted channel.",
         _build_flat_washer, (_size(washer_help, "1/2", examples=("1/4", "3/8", "1/2", "5/8", "M8", "M12")),),
         example={"type": "square_washer", "size": "1/2"})
    _reg("finishing_washer", "Finishing washer", "A raised cup that a countersunk screw head sits in.",
         _build_cup_washer, (_size('The screw it is for: "#6", "#8", "#10", "1/4".', "#8", _check_screw, gauges),),
         example={"type": "finishing_washer", "size": "#8"}, aliases=("cup_washer", "countersunk_washer"))
    _reg("dock_washer", "Dock washer", "A thick, heavy, wide washer for docks and timber framing.",
         _build_flat_washer, (_size('The bolt it is for, in inches: "3/8", "1/2", "5/8", "3/4".', "1/2", _check_washer,
                                    ("3/8", "1/2", "5/8", "3/4", "1")),),
         material="galvanized_steel", example={"type": "dock_washer", "size": "1/2"})
    _reg("ogee_washer", "Ogee washer", "A thick cast washer with a curved face, for timber bolts.",
         _build_flat_washer, (_size('The bolt it is for, in inches: "1/2", "5/8", "3/4".', "1/2", _check_washer,
                                    ("3/8", "1/2", "5/8", "3/4", "1")),),
         material="galvanized_steel", example={"type": "ogee_washer", "size": "5/8"})
    _reg("sealing_washer", "Sealing washer", "A steel washer bonded to a rubber one, for a watertight roofing screw.",
         _build_cup_washer, (_size('The screw it is for: "#10", "#12", "1/4".', "#10", _check_screw, gauges),),
         material="stainless_steel", notes="Steel on top, rubber underneath: two materials in one part.",
         example={"type": "sealing_washer", "size": "#10"}, aliases=("bonded_washer", "neoprene_washer"))
    _reg("spacer", "Spacer", "A plain sleeve that holds two parts a set distance apart on a bolt.", _build_spacer,
         (_size('The bolt it slides on: "M5", "#10", "1/4".', "M5"), _length("Length.", high=0.3),
          _length("Outside diameter.", name="outside", low=0.002, high=0.2)),
         material="aluminium", example={"type": "spacer", "size": "M5", "length": "10 mm"},
         aliases=("standoff", "sleeve", "bushing"))
    _reg("dowel_pin", "Dowel pin", "A plain precise steel pin that locates one part on another.", _build_rod,
         (_length("Diameter.", "6 mm", 0.001, 0.05, name="diameter"), _length("Length.", high=0.5), _POSE),
         material="steel", example={"type": "dowel_pin", "diameter": "6 mm", "length": "30 mm"}, aliases=("pin",))

    # ---- wire hardware ----
    _reg("s_hook", "S-hook", "A wire bent into an S, in the chart's wire sizes and lengths.", _build_s_hook,
         (P("style", "choice", "medium_open", "How heavy the wire is, and whether the ends close up.",
            choices=F.S_HOOK_STYLES),
          _length("Overall length. The nearest one on the chart is made.", low=0.01, high=0.12),
          _length("Wire diameter, to choose between hooks of one length.", None, 0.001, 0.01, name="wire")),
         notes="It lies flat. A hook is one rigid piece: it does not spring open.",
         example={"type": "s_hook", "style": "medium_open", "length": "2-1/8 in"})
    _reg("hitch_pin_clip", "Hitch pin clip", "A spring wire clip (an R-clip) that keeps a pin in its hole.",
         _build_hitch_pin,
         (_length("Wire diameter. The nearest one on the chart is made.", "0.093 in", 0.001, 0.006, name="wire"),
          _length("Diameter of the shaft it goes on, to choose between clips of one wire.", None, 0.004, 0.04,
                  name="shaft")),
         notes="It lies flat. It is one rigid piece: it does not spring.",
         example={"type": "hitch_pin_clip", "wire": "0.125 in", "shaft": "5/8 in"},
         aliases=("r_clip", "hairpin_clip", "hitch_pin", "r_pin"))

    # ---- tools ----
    wrenches = ("8 mm", "10 mm", "13 mm", "17 mm", "19 mm", "3/8 in", "7/16 in", "1/2 in", "9/16 in", "3/4 in")
    opening_help = 'What it fits across the flats, with its unit: "13 mm", "1/2 in".'
    _reg("combination_wrench", "Combination wrench",
         "A wrench of one size with an open end and a box end. The jaws are real: they fit over a hex of that size.",
         _build_sized_wrench,
         (_size(opening_help, "13 mm", _check_opening, wrenches),
          P("style", "choice", "combination", "combination has one open and one box end.",
            choices=("combination", "open_end", "box_end")),
          _length("Overall length.", high=0.8)),
         material="steel", group="tool", notes="auto length is ten times the size plus 5 cm. It lies flat; a gripper "
         "takes it across the shaft, a magnet by its face.",
         example={"type": "combination_wrench", "size": "13 mm"},
         aliases=("open_end_wrench", "box_end_wrench", "box_wrench", "ring_spanner", "combination_spanner"))
    _reg("adjustable_wrench", "Adjustable wrench", "A wrench with a moving jaw, set to an opening.",
         _build_adjustable_wrench,
         (_length("Overall length.", "8 in", 0.09, 0.62),
          _length("How far the jaws are open.", low=0.0, high=0.08, name="opening")),
         material="steel", group="tool", notes="The jaw is fixed where the scenario sets it; it does not turn.",
         example={"type": "adjustable_wrench", "length": "10 in", "opening": "19 mm"},
         aliases=("crescent_wrench", "adjustable_spanner", "shifter"))
    _reg("ratchet", "Ratchet", "A socket wrench handle with a square drive.", _build_ratchet,
         (P("drive", "choice", "3/8", "Square drive size in inches.", choices=tuple(_DRIVES)),),
         material="steel", group="tool", notes="It lies on its back with the square drive pointing up.",
         example={"type": "ratchet", "drive": "3/8"}, aliases=("socket_wrench", "ratchet_wrench", "ratchet_handle"))
    _reg("drive_socket", "Socket", "A socket for a ratchet: hollow at the bottom, where it fits over a hex.",
         _build_drive_socket,
         (_size(opening_help, "13 mm", _check_opening, wrenches),
          P("drive", "choice", "auto", "Square drive size in inches. auto picks the usual one for the size.",
            choices=("auto",) + tuple(_DRIVES)),
          P("deep", "boolean", False, "A deep socket, for a nut on a long bolt.")),
         material="steel", group="tool", notes="It stands on its open end. A gripper takes it around the middle.",
         example={"type": "drive_socket", "size": "13 mm"}, aliases=("wrench_socket", "ratchet_socket", "hex_socket"))
    _reg("nut_driver", "Nut driver", "A screwdriver handle with a socket on the end.", _build_nut_driver,
         (_size(opening_help, "8 mm", _check_opening, ("5.5 mm", "7 mm", "8 mm", "10 mm", "1/4 in", "5/16 in", "3/8 in")),
          P("handle_color", "color", "blue", "Colour of the handle.")),
         material="plastic", group="tool", example={"type": "nut_driver", "size": "5/16 in"})
    _reg("pliers", "Pliers", "Two steel jaws on a pivot with rubber grips. Rigid: they lie closed.", _build_pliers,
         (P("style", "choice", "slip_joint", "The shape of the jaws.", choices=("slip_joint", "needle_nose", "linesman")),
          _length("Overall length.", low=0.1, high=0.35), P("handle_color", "color", "red", "Colour of the grips.")),
         material="steel", group="tool", example={"type": "pliers", "style": "needle_nose"})
    _reg("ruler", "Steel rule", "A thin steel rule with graduations, as on the printable ruler.", _build_ruler,
         (_length("Length: an inch rule when given in inches, a millimetre rule otherwise.", "12 in", 0.05, 2.0),),
         material="stainless_steel", group="tool", notes="A millimetre thick and not magnetic: the fingers "
         "close over it and a magnet does not attract it. A suction cup narrower than the rule lifts it by its flat "
         "face (\"cup_radius\": 0.01); the stock 3 cm cup is too wide.", example={"type": "ruler", "length": "150 mm"},
         aliases=("steel_rule", "rule", "scale"))
    _reg("thread_gauge", "Thread gauge", "A screw pitch gauge: a steel case of toothed leaves, one swung out.",
         _build_thread_gauge,
         (P("system", "choice", "metric", "Metric pitches or threads per inch.", choices=("metric", "inch")),),
         material="steel", group="tool", example={"type": "thread_gauge", "system": "inch"},
         aliases=("pitch_gauge", "thread_pitch_gauge", "screw_pitch_gauge"))
    _reg("driver_bit", "Driver bit", "A quarter inch hex insert bit for a drill or a bit holder.", _build_driver_bit,
         (P("drive", "choice", "phillips", "The kind of tip.", choices=("phillips", "slotted", "square", "star", "hex")),
          P("tip", "size", "auto", 'Tip size: "#2" (phillips, square), "T25" (star), "6 mm" (slotted, hex).',
            examples=("#1", "#2", "#3", "T20", "T25", "5 mm")),
          _length("Overall length.", low=0.02, high=0.15)),
         material="black_oxide_steel", group="tool", example={"type": "driver_bit", "drive": "star", "tip": "T25"},
         aliases=("screwdriver_bit", "insert_bit", "bit"))
    _reg("drill_bit", "Drill bit", "A twist drill.", _build_drill_bit,
         (_length("Diameter.", "6 mm", 0.001, 0.026, name="diameter"), _length("Overall length.", high=0.4)),
         material="black_oxide_steel", group="tool", example={"type": "drill_bit", "diameter": "1/4 in"},
         aliases=("twist_drill",))


_register()
_resize_old_tools()

__all__: Sequence[str] = ("sized_hex_key", "sized_screwdriver")
