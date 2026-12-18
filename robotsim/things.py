"""Things: turning a plan for an object into a body in the physics world.

A :class:`BodyPlan` says what an object is made of: its shapes, their
materials, any moving parts, and what can be done with it (where a gripper
takes hold, where things go inside it, what its joints are). :func:`spawn`
builds it in PyBullet with the mass, inertia, friction and bounce that follow
from the plan, and returns a :class:`Thing` that the rest of RobotSim uses to
talk about it.

Plans come from the catalog (``robotsim.catalog``); nothing here knows what a
"crate" or a "hammer" is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p

from .geometry import (
    IDENTITY, Element, MassProperties, Quat, Vec3, bounds, lowest_point, mass_properties,
    quat_from_axis_angle, quat_to_matrix,
)
from .materials import Material, get_material

_ROUND = ("sphere", "cylinder", "capsule")
_MAX_SHAPES = 16
# Features that are points in the body frame (the rest are sizes, or lie in a part's own frame).
POINT_FEATURES = ("press_point",)


@dataclass
class Grasp:
    """Where and how a two-finger gripper takes hold of a thing from above."""

    position: Vec3 = (0.0, 0.0, 0.0)    # the middle of the grip, in the frame of the body (or of ``part``)
    axis: Vec3 = (1.0, 0.0, 0.0)        # the line the fingers close along
    width: float = 0.0                  # how thick the thing is there (m)
    symmetry: float = math.pi           # the grip repeats every this many radians of yaw; 0 = any yaw
    part: str = ""                      # the moving part it is on; "" = the body itself
    label: str = ""                     # "handle", "shaft", "rim"


@dataclass
class Cavity:
    """The space inside a container, as a box in the frame of the body (or of ``part``)."""

    low: Vec3
    high: Vec3
    open_top: bool = True
    part: str = ""

    def contains(self, point: Sequence[float], margin: float = 0.0) -> bool:
        return all(self.low[i] - margin <= float(point[i]) <= self.high[i] + margin for i in range(3))

    @property
    def size(self) -> Tuple[float, float, float]:
        return (self.high[0] - self.low[0], self.high[1] - self.low[1], self.high[2] - self.low[2])


@dataclass
class Joint:
    """How a moving part hangs off the rest of a thing."""

    name: str
    kind: str                           # "prismatic" | "revolute"
    origin: Vec3 = (0.0, 0.0, 0.0)      # joint frame in the body frame
    axis: Vec3 = (0.0, 0.0, 1.0)
    lower: float = 0.0
    upper: float = 0.0
    friction: float = 0.0               # N (prismatic) or N m (revolute) needed to move it
    spring: float = 0.0                 # N or N m pulling it back to ``rest``; 0 = none
    rest: float = 0.0
    title: str = ""                     # "drawer", "door", "button"
    # Named positions for goals and status lines: {"open": 0.16, "closed": 0.0}.
    states: Dict[str, float] = field(default_factory=dict)


@dataclass
class Part:
    """A piece that moves relative to the body: a drawer, a door, a button cap."""

    name: str
    elements: List[Element]
    joint: Joint
    material: Optional[str] = None

    def placed(self, value: Optional[float] = None) -> List[Element]:
        """The part's shapes in the body frame, with its joint at ``value`` (default: at rest)."""
        q = self.joint.rest if value is None else float(value)
        origin = np.asarray(self.joint.origin, dtype=np.float64)
        if self.joint.kind == "prismatic":
            return [e.moved(origin + q * np.asarray(self.joint.axis, dtype=np.float64)) for e in self.elements]
        return [e.moved(origin, quat_from_axis_angle(self.joint.axis, q)) for e in self.elements]


@dataclass
class BodyPlan:
    type: str = "box"                   # the catalog type it was made from
    title: str = ""                     # "Steel ball"
    material: str = "plastic"
    elements: List[Element] = field(default_factory=list)
    parts: List[Part] = field(default_factory=list)
    static: bool = False                # fixed in the world
    mass: Optional[float] = None        # total mass override (kg); None = from the materials
    friction: Optional[float] = None    # contact overrides for the whole thing
    restitution: Optional[float] = None
    color: Optional[Tuple[float, float, float]] = None
    grasps: List[Grasp] = field(default_factory=list)
    cavity: Optional[Cavity] = None
    top: Optional[float] = None         # height of a flat top above the origin, if it has one
    top_radius: float = 0.0             # how much flat room there is around the middle of that top
    fine: float = 0.0                   # m: thickness of the thinnest piece of a small part (0: not a small part).
    #                                     The simulator takes finer steps while such a part moves fast (env._advance).
    kind: str = "object"                # object | container | surface | fixture | tool | zone
    features: Dict[str, Any] = field(default_factory=dict)
    summary: str = ""

    # ---- derived ----
    def material_of(self, element: Element) -> Material:
        return get_material(element.material or self.material)

    def all_elements(self) -> List[Element]:
        """Every shape in the body frame, with the moving parts where they rest."""
        out = list(self.elements)
        for part in self.parts:
            out.extend(part.placed())
        return out

    def solid(self) -> List[Element]:
        """The elements that have substance (the rest are decoration)."""
        return [e for e in self.elements if e.collide]

    def mass_properties(self) -> MassProperties:
        solid = self.solid()
        props = mass_properties(solid, [self.material_of(e).density for e in solid])
        if self.mass is not None and props.mass > 0:
            scale = float(self.mass) / props.mass
            props = MassProperties(float(self.mass), props.com, props.inertia * scale, props.volume)
        return props

    def part_mass(self, part: Part) -> float:
        solid = [e for e in part.elements if e.collide]
        material = get_material(part.material or self.material)
        return mass_properties(
            solid, [get_material(e.material).density if e.material else material.density for e in solid]).mass

    def total_mass(self) -> float:
        """Mass of the whole thing, moving parts included (kg)."""
        return self.mass_properties().mass + sum(self.part_mass(part) for part in self.parts)

    def lowest(self, rotation: Quat = IDENTITY) -> float:
        return lowest_point(self.all_elements(), rotation)

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        return bounds(self.all_elements())

    def footprint(self) -> float:
        """Radius of the circle it takes up on the table, around its origin."""
        low, high = self.bounds()
        return float(math.hypot(max(abs(low[0]), abs(high[0])), max(abs(low[1]), abs(high[1]))))

    def height(self) -> float:
        low, high = self.bounds()
        return float(high[2] - low[2])

    def size(self) -> Tuple[float, float, float]:
        low, high = self.bounds()
        return (float(high[0] - low[0]), float(high[1] - low[1]), float(high[2] - low[2]))

    def part(self, name: str) -> Optional[Part]:
        return next((part for part in self.parts if part.name == name), None)

    def joint(self, name: str) -> Optional[Joint]:
        return next((part.joint for part in self.parts if part.joint.name == name), None)

    def recentre(self) -> "BodyPlan":
        """Move the origin to the middle of the bounding box (parts at rest).

        Every thing has its origin there, so "where is it" means the same for
        a ball, a crate and a cabinet, and a thing stands on a surface when
        its origin is half its height above it.
        """
        low, high = self.bounds()
        shift = -(low + high) / 2.0
        if float(np.max(np.abs(shift))) < 1e-12:
            return self

        def move(v: Sequence[float]) -> Vec3:
            return (float(v[0] + shift[0]), float(v[1] + shift[1]), float(v[2] + shift[2]))

        self.elements = [e.moved(shift) for e in self.elements]
        for part in self.parts:
            part.joint.origin = move(part.joint.origin)
        for grasp in self.grasps:
            if not grasp.part:
                grasp.position = move(grasp.position)
        if self.cavity is not None and not self.cavity.part:
            self.cavity.low, self.cavity.high = move(self.cavity.low), move(self.cavity.high)
        if self.top is not None:
            self.top = float(self.top + shift[2])
        for key in POINT_FEATURES:                   # points given in the body frame move with it
            if key in self.features:
                self.features[key] = [round(v, 6) for v in move(self.features[key])]
        return self


@dataclass
class Thing:
    """A plan that has been built: one body in the world."""

    name: str
    body: int
    plan: BodyPlan
    links: Dict[str, int] = field(default_factory=dict)       # link name -> index (-1 is the base)
    joints: Dict[str, int] = field(default_factory=dict)      # joint name -> index
    link_groups: List[Tuple[str, List[Element], str]] = field(default_factory=list)   # (name, elements, material)
    link_materials: Dict[int, str] = field(default_factory=dict)                      # link index -> material key
    mass: float = 0.0
    # The base is reported at its centre of mass; this takes that back to the origin frame.
    origin_from_com: Tuple[Tuple[float, float, float], Tuple[float, float, float, float]] = (
        (0.0, 0.0, 0.0), IDENTITY)
    group: str = ""                     # set by whoever spawned it ("contents of crate", ...)

    @property
    def static(self) -> bool:
        return self.plan.static

    @property
    def kind(self) -> str:
        return self.plan.kind

    @property
    def movable(self) -> bool:
        return not self.plan.static


# ------------------------------------------------------------- building --
def _groups(plan: BodyPlan) -> List[Tuple[str, List[Element], str]]:
    """Split the rigid elements into links: one per material, and one per mesh.

    The physics engine gives each link a single friction and bounce, and takes
    one convex mesh per link, so a hammer becomes a wooden handle link and a
    steel head link that are welded together.
    """
    order: List[str] = []
    by_material: Dict[str, List[Element]] = {}
    meshes: List[Element] = []
    for e in plan.elements:
        if e.kind == "mesh":
            meshes.append(e)
            continue
        key = get_material(e.material or plan.material).key
        if key not in by_material:
            by_material[key] = []
            order.append(key)
        by_material[key].append(e)
    main = get_material(plan.material).key
    if main in order:                       # the thing's own material makes the base link
        order.remove(main)
        order.insert(0, main)
    # Decoration alone cannot be a link of its own: it rides on the base.
    solid_keys = [key for key in order if any(e.collide for e in by_material[key])]
    if solid_keys and len(solid_keys) < len(order):
        home = solid_keys[0]
        for key in [k for k in order if k not in solid_keys]:
            by_material[home].extend(by_material.pop(key))
        order = solid_keys
    riders: List[Element] = []
    if not solid_keys and meshes:
        # Nothing solid but meshes: the decoration rides on the first mesh. (A body
        # whose first link weighed nothing would be fixed in the world.)
        for key in order:
            riders.extend(by_material.pop(key))
        order = []
    groups = []
    for key in order:
        # The engine takes at most 16 shapes in one link: more are split over links that are fixed together.
        pieces = by_material[key]
        chunks = [pieces[i:i + _MAX_SHAPES] for i in range(0, len(pieces), _MAX_SHAPES)]
        if len(chunks) > 1 and not any(e.collide for e in chunks[-1]):
            chunks[-2:] = [chunks[-2] + chunks[-1]] if len(chunks[-2]) + len(chunks[-1]) <= _MAX_SHAPES else chunks[-2:]
        for n, chunk in enumerate(chunks):
            groups.append((key if n == 0 else f"{key}_{n + 1}", chunk, key))
    for i, e in enumerate(meshes):
        groups.append((f"mesh{i}", [e] + (riders if i == 0 else []), get_material(e.material or plan.material).key))
    if not groups:
        raise ValueError(f"A {plan.type} needs at least one shape")
    groups[0] = ("base", groups[0][1], groups[0][2])
    return groups


def _shape_args(elements: Sequence[Element]) -> Dict[str, Any]:
    kinds = {"box": p.GEOM_BOX, "sphere": p.GEOM_SPHERE, "cylinder": p.GEOM_CYLINDER, "capsule": p.GEOM_CAPSULE}
    return {
        "shapeTypes": [kinds[e.kind] for e in elements],
        "radii": [e.size[0] if e.kind != "box" else 0.0 for e in elements],
        "halfExtents": [[v / 2 for v in e.size] if e.kind == "box" else [0.0, 0.0, 0.0] for e in elements],
        "lengths": [e.size[1] if e.kind in ("cylinder", "capsule") else 0.0 for e in elements],
    }


# The physics engine pads a convex mesh: it collides as if it were this much bigger all round
# (boxes, balls and cylinders are exact). So a mesh is handed over this much smaller, and a nut
# lies on the table, not a millimetre above it.
MESH_MARGIN = 0.001
# A cylinder lying on its side is nudged along by the engine's contact maths: with less rolling
# resistance than this (m) a steel pin sets off across the table by itself and keeps going.
# Measured for radii from 3 to 30 mm: 0.00005 holds them all still. A ball is not affected.
ROD_ROLLING = 0.0001
# The engine also pads a cylinder by a millimetre, and takes that out of its size where it can. A
# disc thinner than two millimetres has nothing to take it out of: measured, a washer 1 mm thick
# floats half a millimetre above the table, and a pin under 2 mm across sinks into it. A link with
# such a cylinder in it is given this padding (m) in its place, which leaves it its true size.
THIN_CYLINDER = 0.0015
THIN_MARGIN = 0.0001


def _mesh_margin(e: Element) -> float:
    """The padding one mesh is given: the engine's usual millimetre, less for a thin one."""
    extent = e.vertices.max(axis=0) - e.vertices.min(axis=0)
    return float(min(MESH_MARGIN, 0.2 * float(np.min(extent))))


def _mesh_vertices(e: Element) -> List[List[float]]:
    """The corners of a mesh in the frame of its link, as it is drawn."""
    R = quat_to_matrix(e.rotation)
    return (e.vertices @ R.T + np.asarray(e.position)).tolist()


def _mesh_core(e: Element) -> List[List[float]]:
    """The corners of a mesh as it collides: drawn in by its margin, so that every face moves in by that much."""
    margin = _mesh_margin(e)
    normals = np.cross(e.vertices[e.faces[:, 1]] - e.vertices[e.faces[:, 0]],
                       e.vertices[e.faces[:, 2]] - e.vertices[e.faces[:, 0]])
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 1e-15
    normals, faces = normals[keep] / lengths[keep][:, None], e.faces[keep]
    corners = e.vertices.copy()
    for i in range(len(corners)):
        meeting: List[np.ndarray] = []
        for normal in normals[np.any(faces == i, axis=1)]:
            if not any(float(normal @ other) > 1.0 - 1e-9 for other in meeting):
                meeting.append(normal)
        if meeting:
            shift, *_rest = np.linalg.lstsq(np.array(meeting), np.full(len(meeting), -margin), rcond=None)
            corners[i] = corners[i] + shift
    R = quat_to_matrix(e.rotation)
    return (corners @ R.T + np.asarray(e.position)).tolist()


def _collision(elements: Sequence[Element], cid: int) -> int:
    solid = [e for e in elements if e.collide]
    if not solid:
        return -1
    if solid[0].kind == "mesh":
        return p.createCollisionShape(p.GEOM_MESH, vertices=_mesh_core(solid[0]), physicsClientId=cid)
    return p.createCollisionShapeArray(
        collisionFramePositions=[list(e.position) for e in solid],
        collisionFrameOrientations=[list(e.rotation) for e in solid],
        physicsClientId=cid, **_shape_args(solid),
    )


def _rgba(plan: BodyPlan, element: Element) -> List[float]:
    material = plan.material_of(element)
    if element.color is not None:
        color = element.color
    elif plan.color is not None and (element.material is None or get_material(element.material).key
                                    == get_material(plan.material).key):
        color = plan.color
    else:
        color = material.color
    return [float(color[0]), float(color[1]), float(color[2]), float(material.opacity)]


def _visual(plan: BodyPlan, elements: Sequence[Element], cid: int) -> int:
    seen = [e for e in elements if e.visible]
    if not seen:
        return -1
    if seen[0].kind == "mesh":
        e = seen[0]
        return p.createVisualShape(
            p.GEOM_MESH, vertices=_mesh_vertices(e), indices=[int(i) for i in e.faces.reshape(-1)],
            rgbaColor=_rgba(plan, e), physicsClientId=cid,
        )
    return p.createVisualShapeArray(
        rgbaColors=[_rgba(plan, e) for e in seen],
        visualFramePositions=[list(e.position) for e in seen],
        visualFrameOrientations=[list(e.rotation) for e in seen],
        physicsClientId=cid, **_shape_args(seen),
    )


def _link_properties(plan: BodyPlan, elements: Sequence[Element], scale: float) -> MassProperties:
    solid = [e for e in elements if e.collide]
    props = mass_properties(solid, [plan.material_of(e).density for e in solid])
    if scale != 1.0:
        props = MassProperties(props.mass * scale, props.com, props.inertia * scale, props.volume)
    return props


def _roll_radius(elements: Sequence[Element]) -> float:
    """The radius a link rolls on, or 0 if it has flat faces and will not roll."""
    solid = [e for e in elements if e.collide]
    if not solid or any(e.kind not in _ROUND for e in solid):
        return 0.0
    return max(e.size[0] for e in solid)


def spawn(cid: int, name: str, plan: BodyPlan, position: Sequence[float],
          rotation: Sequence[float] = IDENTITY) -> Thing:
    """Build ``plan`` in the physics world with its origin at ``position``."""
    groups = _groups(plan)
    rigid = plan.mass_properties()
    natural = mass_properties(plan.solid(), [plan.material_of(e).density for e in plan.solid()]).mass
    scale = (rigid.mass / natural) if (plan.mass is not None and natural > 0) else 1.0

    link_names: List[str] = []
    link_elements: List[Sequence[Element]] = []
    link_materials: List[str] = []
    link_props: List[MassProperties] = []
    link_joints: List[Optional[Joint]] = []
    for group_name, elements, material in groups:
        link_names.append(group_name)
        link_elements.append(elements)
        link_materials.append(material)
        link_props.append(_link_properties(plan, elements, scale))
        link_joints.append(None)
    for part in plan.parts:
        material = get_material(part.material or plan.material).key
        for e in part.elements:
            if e.kind == "mesh":
                raise ValueError("Moving parts are built from boxes, spheres, cylinders and capsules")
        link_names.append(part.name)
        link_elements.append(part.elements)
        link_materials.append(material)
        solid = [e for e in part.elements if e.collide]
        link_props.append(mass_properties(
            solid, [get_material(e.material or material).density for e in solid]))
        link_joints.append(part.joint)

    def inertial(props: MassProperties) -> Tuple[List[float], List[float], np.ndarray]:
        moments, axes = props.principal()
        return [float(v) for v in props.com], [float(v) for v in axes], moments

    base_pos, base_orn, base_moments = inertial(link_props[0])
    kwargs: Dict[str, Any] = {}
    n_links = len(link_names) - 1
    moments: List[np.ndarray] = [base_moments]
    if n_links:
        positions, orientations, com_pos, com_orn, axes, types = [], [], [], [], [], []
        for i in range(1, len(link_names)):
            joint = link_joints[i]
            pos, orn, mom = inertial(link_props[i])
            moments.append(mom)
            origin = np.zeros(3) if joint is None else np.asarray(joint.origin, dtype=np.float64)
            positions.append(origin.tolist())
            orientations.append(list(IDENTITY))
            com_pos.append(pos)
            com_orn.append(orn)
            if joint is None:
                types.append(p.JOINT_FIXED)
                axes.append([0.0, 0.0, 1.0])
            else:
                types.append(p.JOINT_PRISMATIC if joint.kind == "prismatic" else p.JOINT_REVOLUTE)
                axes.append([float(v) for v in joint.axis])
        kwargs = {
            "linkMasses": [float(link_props[i].mass) for i in range(1, len(link_names))],
            "linkCollisionShapeIndices": [_collision(link_elements[i], cid) for i in range(1, len(link_names))],
            "linkVisualShapeIndices": [_visual(plan, link_elements[i], cid) for i in range(1, len(link_names))],
            "linkPositions": positions,
            "linkOrientations": orientations,
            "linkInertialFramePositions": com_pos,
            "linkInertialFrameOrientations": com_orn,
            "linkParentIndices": [0] * n_links,
            "linkJointTypes": types,
            "linkJointAxis": axes,
        }
        if plan.static:
            # A fixed thing keeps its moving parts movable: only what is rigidly
            # attached to the base weighs nothing.
            kwargs["linkMasses"] = [0.0 if link_joints[i] is None else float(link_props[i].mass)
                                    for i in range(1, len(link_names))]

    body = p.createMultiBody(
        baseMass=0.0 if plan.static else float(link_props[0].mass),
        baseCollisionShapeIndex=_collision(link_elements[0], cid),
        baseVisualShapeIndex=_visual(plan, link_elements[0], cid),
        basePosition=[float(v) for v in position],
        baseOrientation=[float(v) for v in rotation],
        baseInertialFramePosition=base_pos,
        baseInertialFrameOrientation=base_orn,
        physicsClientId=cid,
        **kwargs,
    )

    thing = Thing(name=name, body=body, plan=plan, link_groups=groups)
    inv_pos, inv_orn = p.invertTransform(base_pos, base_orn)
    thing.origin_from_com = (tuple(float(v) for v in inv_pos), tuple(float(v) for v in inv_orn))
    total = 0.0
    for i, link_name in enumerate(link_names):
        index = i - 1
        thing.links[link_name] = index
        thing.link_materials[index] = link_materials[i]
        material = get_material(link_materials[i])
        friction = material.friction if plan.friction is None else float(plan.friction)
        restitution = material.restitution if plan.restitution is None else float(plan.restitution)
        radius = _roll_radius(link_elements[i])
        dynamics: Dict[str, Any] = {
            "lateralFriction": friction,
            "restitution": restitution,
            "linearDamping": 0.0,
            "angularDamping": 0.0,
        }
        if radius > 0.0:
            rolling = material.rolling * radius
            if any(e.collide and e.kind != "sphere" for e in link_elements[i]):
                rolling = max(rolling, ROD_ROLLING)
            dynamics.update(rollingFriction=rolling, spinningFriction=0.02 * radius)
        else:
            dynamics.update(rollingFriction=0.0005, spinningFriction=0.002, frictionAnchor=1)
        solid = [e for e in link_elements[i] if e.collide]
        if solid and solid[0].kind == "mesh":
            dynamics["collisionMargin"] = _mesh_margin(solid[0])     # with the corners drawn in, the true shape
        elif any(e.kind == "cylinder" and min(e.size[0], e.size[1] / 2) < THIN_CYLINDER for e in solid):
            dynamics["collisionMargin"] = THIN_MARGIN
        moving = (index >= 0 and link_joints[i] is not None) or not plan.static
        if moving and link_props[i].mass > 0:
            dynamics["localInertiaDiagonal"] = [max(float(v), 1e-9) for v in moments[i]]
            total += link_props[i].mass
        p.changeDynamics(body, index, physicsClientId=cid, **dynamics)

        joint = link_joints[i]
        if joint is not None:
            thing.joints[joint.name] = index
            # The limits are enforced from here on, though getJointInfo does not echo them.
            p.changeDynamics(body, index, jointLowerLimit=float(joint.lower), jointUpperLimit=float(joint.upper),
                             jointLimitForce=1000.0, physicsClientId=cid)
            p.resetJointState(body, index, targetValue=float(joint.rest), targetVelocity=0.0, physicsClientId=cid)
            hold_joint(cid, body, index, joint)
    thing.mass = total if not plan.static else plan.total_mass()
    if not plan.static and link_props[0].mass <= 0.0:
        p.removeBody(body, physicsClientId=cid)
        raise ValueError(f"'{name}' ({plan.type}) has no solid shape to carry its weight")
    return thing


def hold_joint(cid: int, body: int, index: int, joint: Joint) -> None:
    """Give a joint its friction, or the spring that returns it to rest."""
    if joint.spring > 0.0:
        p.setJointMotorControl2(
            body, index, controlMode=p.POSITION_CONTROL, targetPosition=float(joint.rest),
            force=float(joint.spring), positionGain=0.2, velocityGain=1.0, physicsClientId=cid,
        )
    else:
        p.setJointMotorControl2(
            body, index, controlMode=p.VELOCITY_CONTROL, targetVelocity=0.0,
            force=float(joint.friction), physicsClientId=cid,
        )


def guard_joints(cid: int, thing: Thing, guarded: set) -> None:
    """Bring a moving part back inside its travel if a knock has carried it past the end.

    The engine stops a joint at its limit but does not push it back once it
    is beyond, so a lever that is slapped hard would stay bent too far. Call
    this before each physics step.
    """
    for part in thing.plan.parts:
        joint = part.joint
        index = thing.joints[joint.name]
        value = float(p.getJointState(thing.body, index, physicsClientId=cid)[0])
        slack = 0.0004 if joint.kind == "prismatic" else 0.004
        key = (thing.body, index)
        if value > joint.upper + slack or value < joint.lower - slack:
            p.setJointMotorControl2(
                thing.body, index, controlMode=p.POSITION_CONTROL,
                targetPosition=min(max(value, float(joint.lower)), float(joint.upper)),
                force=400.0 if joint.kind == "prismatic" else 40.0,
                positionGain=0.3, velocityGain=1.0, physicsClientId=cid,
            )
            guarded.add(key)
        elif key in guarded:
            hold_joint(cid, thing.body, index, joint)
            guarded.discard(key)


# -------------------------------------------------------------- reading --
def origin_pose(cid: int, thing: Thing) -> Tuple[np.ndarray, np.ndarray]:
    """World position and quaternion of a thing's origin (the middle of its bounding box)."""
    pos, orn = p.getBasePositionAndOrientation(thing.body, physicsClientId=cid)
    pos, orn = p.multiplyTransforms(pos, orn, thing.origin_from_com[0], thing.origin_from_com[1])
    return np.array(pos, dtype=np.float64), np.array(orn, dtype=np.float64)


def part_pose(cid: int, thing: Thing, part: str) -> Tuple[np.ndarray, np.ndarray]:
    """World pose of a moving part's frame (or of the body, for ``""``)."""
    if not part:
        return origin_pose(cid, thing)
    state = p.getLinkState(thing.body, thing.links[part], physicsClientId=cid)
    return np.array(state[4], dtype=np.float64), np.array(state[5], dtype=np.float64)


def joint_values(cid: int, thing: Thing) -> Dict[str, float]:
    return {name: float(p.getJointState(thing.body, index, physicsClientId=cid)[0])
            for name, index in thing.joints.items()}


def materials_of(plan: BodyPlan) -> List[Any]:
    """What a thing is made of, the material there is most of first (a hammer: wood, then steel)."""
    volume: Dict[str, float] = {}
    for e in plan.all_elements():
        if not e.collide:
            continue
        key = plan.material_of(e).key
        volume[key] = volume.get(key, 0.0) + max(float(e.volume()), 0.0)
    total = sum(volume.values())
    if total <= 0.0:
        return [get_material(plan.material)]
    # A sliver of something else (a steel pin in a wooden block) is not what the thing is made of.
    keys = [k for k in sorted(volume, key=lambda k: -volume[k]) if volume[k] >= 0.03 * total]
    return [get_material(k) for k in keys]


def _listed(words: Sequence[str]) -> str:
    """["Wood", "Steel"] as a person says it: "Wood and steel"."""
    words = [w for w in words if w]
    if not words:
        return ""
    rest = [w[:1].lower() + w[1:] for w in words[1:]]
    if not rest:
        return words[0]
    return ", ".join([words[0]] + rest[:-1]) + " and " + rest[-1]


def describe(thing: Thing, kind: Optional[str] = None) -> Dict[str, Any]:
    """A thing as plain data for a renderer: its links, their shapes, colours and looks."""
    plan = thing.plan
    links = []
    named: Dict[int, Tuple[str, Sequence[Element]]] = {}
    for group_name, elements, _material in thing.link_groups:
        named[thing.links[group_name]] = (group_name, elements)
    for part in plan.parts:
        named[thing.links[part.name]] = (part.name, part.elements)
    for index in sorted(named):
        link_name, elements = named[index]
        shapes = []
        for e in elements:
            if not e.draw:
                continue
            shape = e.describe()
            shape["rgba"] = _rgba(plan, e)
            shape["look"] = plan.material_of(e).look()
            if e.role:
                shape["role"] = e.role
            shapes.append(shape)
        links.append({"index": index, "name": link_name, "shapes": shapes})
    material = get_material(plan.material)
    made_of = materials_of(plan)
    size = plan.size()
    details = details_of(plan)
    return {
        **({"details": [[key.replace("_", " ").capitalize(), text] for key, text in details]} if details else {}),
        "id": int(thing.body),
        "name": thing.name,
        "kind": kind or plan.kind,
        "type": plan.type,
        "title": plan.title or plan.type,
        "material": material.key,
        "material_title": _listed([m.title for m in made_of]) or material.title,
        "materials": [m.key for m in made_of],
        "mass": round_mass(thing.mass),
        "size": [round(v, 4) for v in size],
        "static": bool(plan.static),
        "links": links,
    }


# What a part made to a standard says about itself, in the order it is worth reading.
_DETAILS = ("thread", "size", "length", "thread_length", "wrench", "driver", "hex_key", "drive", "head_diameter",
            "height", "inside", "outside", "thickness", "for", "fits", "depth", "shank", "graduations")


def details_of(plan: BodyPlan) -> List[Tuple[str, str]]:
    """The facts a part carries about itself as text: its thread, its length, the wrench it takes."""
    out = [(key, str(plan.features[key])) for key in _DETAILS if isinstance(plan.features.get(key), str)]
    have = dict(out)
    if "thread" in have:
        out = [q for q in out if q[0] != "size"]
    if "driver" in have:
        out = [q for q in out if q[0] != "hex_key"]
    return out


def round_mass(mass: float) -> float:
    """Kilograms to a tenth of a gram, and to two figures below a gram (a small washer weighs 0.02 g)."""
    mass = float(mass)
    return round(mass, 4) if mass >= 0.001 else float(f"{mass:.2g}")


__all__: Sequence[str] = (
    "details_of", "round_mass",
    "BodyPlan", "Thing", "Grasp", "Cavity", "Joint", "Part", "spawn", "describe", "hold_joint",
    "origin_pose", "part_pose", "joint_values", "guard_joints",
)
