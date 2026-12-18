"""Solid geometry: the shapes things are built from, and their mass properties.

Every object in a scene is a handful of :class:`Element` shapes (boxes,
spheres, cylinders, capsules and convex meshes) placed in the object's own
frame. Volume, centre of mass and the inertia tensor are worked out from the
shapes and the density of what they are made of, so a hollow crate, a solid
ball and a hammer with a steel head each move the way their shape says they
should.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import _false_alarms  # noqa: F401  (hides NumPy's false warnings on the machines that give them)

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]

IDENTITY: Quat = (0.0, 0.0, 0.0, 1.0)


# ------------------------------------------------------------- rotations --
def quat_from_rpy(roll: float, pitch: float, yaw: float) -> Quat:
    """Quaternion (x, y, z, w) for R = Rz(yaw) Ry(pitch) Rx(roll), angles in radians."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(R: np.ndarray) -> Quat:
    m = np.asarray(R, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def quat_from_axis_angle(axis: Sequence[float], angle: float) -> Quat:
    a = np.asarray(axis, dtype=np.float64)
    a = a / (np.linalg.norm(a) or 1.0)
    s = math.sin(angle / 2)
    return (float(a[0] * s), float(a[1] * s), float(a[2] * s), math.cos(angle / 2))


def quat_rotate(q: Sequence[float], v: Sequence[float]) -> np.ndarray:
    return quat_to_matrix(q) @ np.asarray(v, dtype=np.float64)


def quat_conjugate(q: Sequence[float]) -> Quat:
    return (-float(q[0]), -float(q[1]), -float(q[2]), float(q[3]))


def quat_multiply(a: Sequence[float], b: Sequence[float]) -> Quat:
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


# -------------------------------------------------------------- elements --
@dataclass
class Element:
    """One primitive shape in an object's frame.

    ``size`` is ``(x, y, z)`` full extents for a box, ``(radius,)`` for a
    sphere and ``(radius, length)`` for a cylinder or capsule, which run along
    their local Z (a capsule's length is the straight part, without the round
    ends). A mesh carries ``vertices`` and triangular ``faces`` and must be
    convex.

    A ``tube`` is for drawing only: ``(outer radius, inner radius, length)``
    along local Z. Round walls are built from flat segments that collide, and
    a tube is the smooth wall a renderer shows in their place.

    A ``drawn`` element is for drawing only as well: ``render`` says what a
    renderer shows (a turned profile, a screw thread, a bent wire), and
    ``size`` is the ``(radius, length)`` of the cylinder along local Z that it
    fits in. A screw collides as a few cylinders and is drawn with its thread.
    """

    kind: str
    size: Tuple[float, ...] = ()
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Quat = IDENTITY
    material: Optional[str] = None      # None: the material of the object it belongs to
    color: Optional[Tuple[float, float, float]] = None
    collide: bool = True
    visible: bool = True                # drawn by the physics engine's own cameras
    draw: Optional[bool] = None         # drawn in scene descriptions (Studio); None = same as ``visible``
    shell: float = 0.0                  # sphere only: wall thickness of a hollow ball (mass and inertia)
    vertices: Optional[np.ndarray] = None
    faces: Optional[np.ndarray] = None
    # A nicer way to draw a mesh, for renderers that have one: {"type": "cone", ...}.
    render: Optional[Dict[str, Any]] = None
    role: str = ""                      # what this piece is: "wall", "floor", "handle", "head", ...

    def __post_init__(self) -> None:
        self.size = tuple(float(v) for v in self.size)
        self.position = tuple(float(v) for v in self.position)  # type: ignore[assignment]
        self.rotation = tuple(float(v) for v in self.rotation)  # type: ignore[assignment]
        if self.kind == "mesh":
            self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
            self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        elif self.kind == "tube":
            self.collide = False
            self.visible = False
            if self.draw is None:
                self.draw = True
        elif self.kind == "drawn":
            if not isinstance(self.render, dict) or "type" not in self.render or len(self.size) != 2:
                raise ValueError("A drawn element needs a render description and the (radius, length) it fits in")
            self.collide = False
            self.visible = False
            if self.draw is None:
                self.draw = True
        elif self.kind not in ("box", "sphere", "cylinder", "capsule"):
            raise ValueError(f"Unknown element kind '{self.kind}'")
        if self.draw is None:
            self.draw = self.visible

    # ---- mass properties, in the element's own axes about its own origin ----
    def volume(self) -> float:
        if self.kind == "box":
            x, y, z = self.size
            return x * y * z
        if self.kind == "sphere":
            r = self.size[0]
            inner = max(0.0, r - self.shell) if self.shell > 0 else 0.0
            return 4.0 / 3.0 * math.pi * (r ** 3 - inner ** 3)
        if self.kind == "cylinder":
            r, h = self.size
            return math.pi * r * r * h
        if self.kind == "capsule":
            r, h = self.size
            return math.pi * r * r * h + 4.0 / 3.0 * math.pi * r ** 3
        if self.kind in ("tube", "drawn"):
            return 0.0
        return _mesh_properties(self.vertices, self.faces)[0]

    def centroid(self) -> np.ndarray:
        """Centre of mass in the element's own frame (the origin, except for a mesh)."""
        if self.kind == "mesh":
            return _mesh_properties(self.vertices, self.faces)[1]
        return np.zeros(3)

    def unit_inertia(self) -> np.ndarray:
        """Inertia tensor for unit mass, about the element's centre of mass, in its own axes."""
        if self.kind == "box":
            x, y, z = self.size
            return np.diag([(y * y + z * z) / 12, (x * x + z * z) / 12, (x * x + y * y) / 12])
        if self.kind == "sphere":
            r = self.size[0]
            if self.shell > 0 and self.shell < r:
                inner = r - self.shell
                k = 0.4 * (r ** 5 - inner ** 5) / (r ** 3 - inner ** 3)
            else:
                k = 0.4 * r * r
            return np.diag([k, k, k])
        if self.kind == "cylinder":
            r, h = self.size
            across = (3 * r * r + h * h) / 12
            return np.diag([across, across, r * r / 2])
        if self.kind == "capsule":
            r, h = self.size
            cyl = math.pi * r * r * h
            half = 2.0 / 3.0 * math.pi * r ** 3          # one round end
            total = cyl + 2 * half
            along = (cyl * r * r / 2 + 2 * half * 0.4 * r * r) / total
            # A hemisphere about its own centre of mass, then moved out to the end of the rod.
            end = half * (83.0 / 320.0 * r * r + (h / 2 + 3.0 * r / 8.0) ** 2)
            across = (cyl * (3 * r * r + h * h) / 12 + 2 * end) / total
            return np.diag([across, across, along])
        volume, _com, inertia = _mesh_properties(self.vertices, self.faces)
        return inertia / volume

    # ---- extent ----
    def support(self, direction: Sequence[float]) -> float:
        """How far the element reaches from the object's origin along a direction (object frame)."""
        d = np.asarray(direction, dtype=np.float64)
        d = d / (np.linalg.norm(d) or 1.0)
        R = quat_to_matrix(self.rotation)
        local = R.T @ d
        centre = float(np.dot(np.asarray(self.position), d))
        if self.kind == "box":
            return centre + float(np.dot(np.abs(local), np.asarray(self.size) / 2))
        if self.kind == "sphere":
            return centre + self.size[0]
        if self.kind == "drawn":
            return -math.inf                 # it redraws pieces that are there: they say how far the thing reaches
        if self.kind in ("cylinder", "tube"):
            r, h = self.size[0], self.size[-1]
            return centre + abs(local[2]) * h / 2 + r * math.sqrt(max(0.0, 1.0 - local[2] ** 2))
        if self.kind == "capsule":
            r, h = self.size
            return centre + abs(local[2]) * h / 2 + r
        return centre + float(np.max(self.vertices @ local))

    def moved(self, offset: Sequence[float], rotation: Sequence[float] = IDENTITY) -> "Element":
        """A copy carried by a rigid transform: turned by ``rotation`` about the origin, then shifted."""
        R = quat_to_matrix(rotation)
        position = R @ np.asarray(self.position) + np.asarray(offset, dtype=np.float64)
        return replace(self, position=tuple(float(v) for v in position),
                       rotation=quat_multiply(rotation, self.rotation))

    def describe(self) -> Dict[str, Any]:
        """The element as plain data, the way scene descriptions carry shapes."""
        out: Dict[str, Any]
        if self.kind == "box":
            out = {"type": "box", "extents": list(self.size)}
        elif self.kind == "sphere":
            out = {"type": "sphere", "radius": self.size[0]}
        elif self.kind in ("cylinder", "capsule"):
            out = {"type": self.kind, "radius": self.size[0], "length": self.size[1]}
        elif self.kind == "tube":
            out = {"type": "tube", "radius": self.size[0], "inner_radius": self.size[1], "length": self.size[2]}
        elif self.render is not None:
            out = dict(self.render)
            if self.kind == "drawn":
                out.setdefault("radius", self.size[0])
                out.setdefault("length", self.size[1])
        else:
            out = {
                "type": "mesh",
                "vertices": [round(float(v), 5) for v in self.vertices.reshape(-1)],
                "indices": [int(i) for i in self.faces.reshape(-1)],
            }
        out["position"] = [float(v) for v in self.position]
        out["orientation"] = [float(v) for v in self.rotation]
        return out


def _mesh_properties(vertices: np.ndarray, faces: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Volume, centre of mass and inertia (about it, for unit density) of a closed triangle mesh.

    Each face makes a tetrahedron with the origin; their signed sum is the solid.
    """
    canonical = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 120.0
    volume = 0.0
    first = np.zeros(3)
    covariance = np.zeros((3, 3))
    for a, b, c in faces:
        A = np.column_stack([vertices[a], vertices[b], vertices[c]])
        det = float(np.linalg.det(A))
        volume += det / 6.0
        first += det / 24.0 * (vertices[a] + vertices[b] + vertices[c])
        covariance += det * (A @ canonical @ A.T)
    if volume <= 0.0:
        raise ValueError("Mesh faces must wind outward around a solid with some volume")
    com = first / volume
    covariance -= volume * np.outer(com, com)
    inertia = np.trace(covariance) * np.eye(3) - covariance
    return volume, com, inertia


@dataclass
class MassProperties:
    mass: float
    com: np.ndarray                  # in the object frame
    inertia: np.ndarray              # 3x3 about the centre of mass, object axes
    volume: float = 0.0

    def principal(self) -> Tuple[np.ndarray, Quat]:
        """Principal moments and the rotation (object frame) of the principal axes."""
        I = (self.inertia + self.inertia.T) / 2
        off = abs(I[0, 1]) + abs(I[0, 2]) + abs(I[1, 2])
        if off <= 1e-9 * max(1e-12, float(np.trace(I))):
            return np.array([I[0, 0], I[1, 1], I[2, 2]]), IDENTITY
        moments, axes = np.linalg.eigh(I)
        if np.linalg.det(axes) < 0:
            axes[:, 2] = -axes[:, 2]
        return moments, matrix_to_quat(axes)


def mass_properties(elements: Sequence[Element], densities: Sequence[float]) -> MassProperties:
    """Combine elements, each with its own density, into one rigid body."""
    total = 0.0
    volume = 0.0
    first = np.zeros(3)
    parts: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for element, density in zip(elements, densities):
        v = element.volume()
        m = float(density) * v
        R = quat_to_matrix(element.rotation)
        centre = np.asarray(element.position) + R @ element.centroid()
        inertia = R @ (m * element.unit_inertia()) @ R.T
        parts.append((m, centre, inertia))
        total += m
        volume += v
        first += m * centre
    if total <= 0.0:
        return MassProperties(0.0, np.zeros(3), np.zeros((3, 3)), volume)
    com = first / total
    inertia = np.zeros((3, 3))
    for m, centre, part in parts:
        d = centre - com
        inertia += part + m * (float(np.dot(d, d)) * np.eye(3) - np.outer(d, d))
    return MassProperties(total, com, inertia, volume)


def lowest_point(elements: Sequence[Element], rotation: Sequence[float] = IDENTITY) -> float:
    """Height of the lowest point of an object turned by ``rotation``, relative to its origin."""
    down = quat_to_matrix(rotation).T @ np.array([0.0, 0.0, -1.0])
    return -max(e.support(down) for e in elements)


def bounds(elements: Sequence[Element]) -> Tuple[np.ndarray, np.ndarray]:
    """Axis-aligned box around the elements, in the object frame: (low corner, high corner)."""
    axes = np.eye(3)
    high = np.array([max(e.support(axes[i]) for e in elements) for i in range(3)])
    low = np.array([-max(e.support(-axes[i]) for e in elements) for i in range(3)])
    return low, high


# ------------------------------------------------------- the top of a thing --
def _span(e: Element, origins: np.ndarray, direction: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the lines ``origins + s * direction`` run inside one element.

    Returns, per line, the ``s`` at which it enters and at which it leaves,
    and the way the surface faces where it leaves (unit normals, in the frame
    the element is in). Every element is convex, so a line is inside it over
    one stretch. Where it misses, it "enters" after it "leaves".
    """
    n = len(origins)
    R = quat_to_matrix(e.rotation)
    o = (origins - np.asarray(e.position)) @ R          # the lines, written in the element's own axes
    d = R.T @ direction
    flat = np.zeros((n, 3))

    def slab(axis: int, half: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if abs(d[axis]) < 1e-12:                    # the line runs along the two faces
            inside = np.abs(o[:, axis]) <= half
            return np.where(inside, -np.inf, np.inf), np.where(inside, np.inf, -np.inf), flat
        a, b = (-half - o[:, axis]) / d[axis], (half - o[:, axis]) / d[axis]
        normal = np.zeros((n, 3))
        normal[:, axis] = 1.0 if d[axis] > 0 else -1.0
        return np.minimum(a, b), np.maximum(a, b), normal

    def ball(z: float, r: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = o - np.array([0.0, 0.0, z])
        b = c @ d
        root = b * b - (np.sum(c * c, axis=1) - r * r)
        hit = root >= 0.0
        root = np.sqrt(np.maximum(root, 0.0))
        leave = -b + root
        return np.where(hit, -b - root, np.inf), np.where(hit, leave, -np.inf), (c + leave[:, None] * d) / r

    def rod(r: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = float(d[0] * d[0] + d[1] * d[1])
        c = o[:, 0] ** 2 + o[:, 1] ** 2 - r * r
        if a < 1e-12:                               # the line runs along the rod
            inside = c <= 0.0
            return np.where(inside, -np.inf, np.inf), np.where(inside, np.inf, -np.inf), flat
        b = o[:, 0] * d[0] + o[:, 1] * d[1]
        root = b * b - a * c
        hit = root >= 0.0
        root = np.sqrt(np.maximum(root, 0.0))
        leave = (-b + root) / a
        at = o + leave[:, None] * d
        normal = np.column_stack([at[:, 0], at[:, 1], np.zeros(n)]) / r
        return np.where(hit, (-b - root) / a, np.inf), np.where(hit, leave, -np.inf), normal

    Span = Tuple[np.ndarray, np.ndarray, np.ndarray]

    def both(first: Span, second: Span) -> Span:
        """Inside the two at once: it leaves through whichever it leaves first."""
        sooner = second[1] < first[1]
        return (np.maximum(first[0], second[0]), np.where(sooner, second[1], first[1]),
                np.where(sooner[:, None], second[2], first[2]))

    def either(first: Span, second: Span) -> Span:
        """Inside one or the other, where they overlap: it leaves through whichever it leaves last."""
        a, b = first[0] <= first[1], second[0] <= second[1]
        later = b & (~a | (second[1] > first[1]))
        lo = np.where(a & b, np.minimum(first[0], second[0]), np.where(b, second[0], first[0]))
        return lo, np.where(later, second[1], first[1]), np.where(later[:, None], second[2], first[2])

    if e.kind == "box":
        lo, hi, normal = both(both(slab(0, e.size[0] / 2), slab(1, e.size[1] / 2)), slab(2, e.size[2] / 2))
    elif e.kind == "sphere":
        lo, hi, normal = ball(0.0, e.size[0])
    elif e.kind in ("cylinder", "capsule"):
        r, h = e.size[0], e.size[1]
        lo, hi, normal = both(rod(r), slab(2, h / 2))
        if e.kind == "capsule":
            lo, hi, normal = either(either((lo, hi, normal), ball(h / 2, r)), ball(-h / 2, r))
    elif e.kind == "mesh":
        faces, corners = _mesh_faces(e)
        # How far outside each face every line is at s = 0, and how fast it moves out of it.
        side = np.einsum("nfk,fk->nf", o[:, None, :] - corners[None, :, :], faces)
        slope = faces @ d
        along = np.abs(slope) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            meet = -side / np.where(along, 1.0, slope)[None, :]
        out = np.any(along[None, :] & (side > 0.0), axis=1)        # beside a face it runs along: a miss
        leaving = np.where((slope > 0.0)[None, :] & ~along[None, :], meet, np.inf)
        entering = np.where((slope < 0.0)[None, :] & ~along[None, :], meet, -np.inf)
        first = np.argmin(leaving, axis=1)
        hi = leaving[np.arange(n), first]
        lo = np.max(entering, axis=1)
        lo, hi = np.where(out, np.inf, lo), np.where(out, -np.inf, hi)
        normal = faces[first]
    else:
        return np.full(n, np.inf), np.full(n, -np.inf), flat
    return lo, hi, normal @ R.T


def _mesh_faces(e: Element) -> Tuple[np.ndarray, np.ndarray]:
    """Outward unit normal and one corner of every face of a mesh that has some area."""
    cached = getattr(e, "_faces", None)
    if cached is None:
        a, b, c = (e.vertices[e.faces[:, i]] for i in range(3))
        normals = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normals, axis=1)
        keep = lengths > 1e-15
        cached = (normals[keep] / lengths[keep][:, None], a[keep])
        object.__setattr__(e, "_faces", cached)
    return cached


def surface_along(elements: Sequence[Element], origins: Sequence[Sequence[float]], direction: Sequence[float]
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The surface that faces along ``direction``, on each of the lines ``origins + s * direction``.

    Returns, per line, the largest ``s`` at which it is still inside one of
    the elements (``-inf`` if it meets none), the index of that element
    (``-1`` for none) and the unit normal of the surface there (``direction``
    itself where there is nothing). Looking at a thing from where
    ``direction`` points to, this is what is seen.
    """
    origins = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / (np.linalg.norm(direction) or 1.0)
    reach = np.full(len(origins), -np.inf)
    which = np.full(len(origins), -1, dtype=np.int64)
    facing = np.tile(direction, (len(origins), 1))
    for i, e in enumerate(elements):
        if not e.collide or e.kind == "tube":
            continue
        lo, hi, normal = _span(e, origins, direction)
        better = (lo <= hi) & (hi > reach)
        reach = np.where(better, hi, reach)
        which = np.where(better, i, which)
        facing = np.where(better[:, None], normal, facing)
    return reach, which, facing


def top_surface(elements: Sequence[Element], points: Sequence[Sequence[float]]
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What comes first under each point, looking straight down on a thing.

    ``points`` are (x, y) in the frame the elements are in. Returns, for each
    one, the height of the highest solid surface under it (``-inf`` where
    there is nothing), the index of the element that surface belongs to
    (``-1`` for none) and the way the surface faces there (a unit normal;
    straight up where there is nothing). This is what a flat magnet or a
    suction cup coming down from above meets.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return surface_along(elements, np.column_stack([points, np.zeros(len(points))]), (0.0, 0.0, 1.0))


# ---------------------------------------------------------- convex meshes --
def wedge_mesh(length: float, width: float, height: float) -> Tuple[np.ndarray, np.ndarray]:
    """A ramp: a right triangle (rising along +X) pushed out along Y. Origin at the centre of its footprint, on the ground."""
    x0, x1, y0, y1 = -length / 2, length / 2, -width / 2, width / 2
    v = np.array([
        [x0, y0, 0.0], [x1, y0, 0.0], [x1, y0, height],
        [x0, y1, 0.0], [x1, y1, 0.0], [x1, y1, height],
    ])
    f = np.array([
        [0, 1, 2], [3, 5, 4],            # the two triangular sides
        [0, 3, 4], [0, 4, 1],            # bottom
        [1, 4, 5], [1, 5, 2],            # the tall back
        [0, 2, 5], [0, 5, 3],            # the slope
    ])
    return v, f


def prism_mesh(radius: float, height: float, sides: int) -> Tuple[np.ndarray, np.ndarray]:
    """A regular prism along Z, centred on the origin. ``radius`` reaches the corners."""
    n = int(sides)
    angles = [2 * math.pi * i / n + (math.pi / n if n % 2 == 0 else math.pi / 2) for i in range(n)]
    ring = [(radius * math.cos(a), radius * math.sin(a)) for a in angles]
    v = [[x, y, -height / 2] for x, y in ring] + [[x, y, height / 2] for x, y in ring]
    v += [[0.0, 0.0, -height / 2], [0.0, 0.0, height / 2]]
    bottom, top = 2 * n, 2 * n + 1
    f = []
    for i in range(n):
        j = (i + 1) % n
        f.append([bottom, j, i])
        f.append([top, n + i, n + j])
        f.append([i, j, n + j])
        f.append([i, n + j, n + i])
    return np.array(v), np.array(f)


def cone_mesh(radius: float, height: float, sides: int = 28) -> Tuple[np.ndarray, np.ndarray]:
    """A cone along Z with its base on z = -height/2 and its tip on z = +height/2."""
    n = int(sides)
    v = [[radius * math.cos(2 * math.pi * i / n), radius * math.sin(2 * math.pi * i / n), -height / 2]
         for i in range(n)]
    v += [[0.0, 0.0, -height / 2], [0.0, 0.0, height / 2]]
    bottom, tip = n, n + 1
    f = []
    for i in range(n):
        j = (i + 1) % n
        f.append([bottom, j, i])
        f.append([i, j, tip])
    return np.array(v), np.array(f)


__all__: Sequence[str] = (
    "Element", "MassProperties", "mass_properties", "lowest_point", "bounds", "top_surface", "surface_along",
    "wedge_mesh", "prism_mesh", "cone_mesh",
    "quat_from_rpy", "quat_to_matrix", "matrix_to_quat", "quat_multiply", "quat_from_axis_angle",
    "quat_rotate", "quat_conjugate", "IDENTITY",
)
