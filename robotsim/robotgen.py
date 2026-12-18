"""Robot models: arms, tool heads and the URDF they are written as.

The bundled arms share their tool heads, and every link's mass properties are
derived from its collision shapes, so the models are generated here instead of
being written by hand. ``scripts/build_robots.py`` writes the two stock models
to ``assets/urdf``; :func:`build_urdf` makes any other combination of arm,
head and joint limits on demand (see ``robotsim.design``).

Conventions every RobotSim robot follows (see docs/ARCHITECTURE.md):

* ``tool0`` is the mounting flange, +Z pointing out of the arm.
* ``tcp`` is the tool centre point, where the tool does its work: the middle
  of the grasp for a gripper, the lip of a suction cup, the face of a magnet,
  the arc of a welding torch, the end of a pusher. Inverse kinematics and
  ``obs["ee_position"]`` refer to this frame. +Z is the approach direction;
  for a gripper +X is the axis the fingers close along.
* ``finger_left_joint`` / ``finger_right_joint`` are prismatic; each value is
  that finger's distance from the centre line, so their sum is the opening.
* ``wrist_camera`` is an optical frame: +Z forward, +X right, +Y down.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# One light shell colour, one dark for joints and rubber, one mid tone for caps.
MATERIALS = {
    "shell": (0.86, 0.86, 0.84, 1.0),
    "joint": (0.13, 0.13, 0.14, 1.0),
    "cap": (0.80, 0.80, 0.78, 1.0),
    "pad": (0.07, 0.07, 0.08, 1.0),
    "lens": (0.02, 0.02, 0.03, 1.0),
}

# Colours only some tool heads use. They are written into a model only when it needs them.
EXTRA_MATERIALS = {
    "steel": (0.62, 0.64, 0.66, 1.0),
    "copper": (0.78, 0.47, 0.32, 1.0),
    "rubber": (0.10, 0.10, 0.11, 1.0),
    "signal": (0.96, 0.42, 0.12, 1.0),
}

AXIS_RPY = {"z": (0.0, 0.0, 0.0), "x": (0.0, math.pi / 2, 0.0), "y": (math.pi / 2, 0.0, 0.0)}


def fmt(v: float) -> str:
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def vec(values: Sequence[float]) -> str:
    return " ".join(fmt(float(v)) for v in values)


def matrix_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    """Rotation matrix to URDF roll-pitch-yaw (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    sin_pitch = -float(R[2, 0])
    if abs(sin_pitch) > 1.0 - 1e-9:
        # Gimbal lock: yaw and roll turn about the same axis, so use roll only.
        return math.atan2(-float(R[1, 2]), float(R[1, 1])), math.copysign(math.pi / 2, sin_pitch), 0.0
    return (math.atan2(float(R[2, 1]), float(R[2, 2])), math.asin(sin_pitch),
            math.atan2(float(R[1, 0]), float(R[0, 0])))


class Shape:
    def __init__(self, kind: str, dims: Tuple[float, ...], xyz: Sequence[float],
                 rpy: Sequence[float], material: str, axis: str = "z"):
        self.kind = kind          # "box" | "cylinder" | "sphere"
        self.dims = dims          # box: (x, y, z) full size; cylinder: (radius, length); sphere: (radius,)
        self.xyz = tuple(float(v) for v in xyz)
        self.rpy = tuple(float(v) for v in rpy)
        self.material = material
        self.axis = axis

    def geometry(self) -> str:
        if self.kind == "box":
            return f'<box size="{vec(self.dims)}"/>'
        if self.kind == "sphere":
            return f'<sphere radius="{fmt(self.dims[0])}"/>'
        return f'<cylinder radius="{fmt(self.dims[0])}" length="{fmt(self.dims[1])}"/>'

    # Mass properties of the solid, for an axis-aligned shape.
    def volume(self) -> float:
        if self.kind == "box":
            return self.dims[0] * self.dims[1] * self.dims[2]
        if self.kind == "sphere":
            return 4.0 / 3.0 * math.pi * self.dims[0] ** 3
        return math.pi * self.dims[0] ** 2 * self.dims[1]

    def unit_inertia(self) -> np.ndarray:
        """Diagonal inertia about the shape centre for unit mass (link axes)."""
        if self.kind == "box":
            x, y, z = self.dims
            return np.array([(y * y + z * z) / 12, (x * x + z * z) / 12, (x * x + y * y) / 12])
        if self.kind == "sphere":
            return np.full(3, 0.4 * self.dims[0] ** 2)
        r, h = self.dims
        along = r * r / 2
        across = (3 * r * r + h * h) / 12
        return np.array([along if a == self.axis else across for a in "xyz"])


# The collision margin the physics engine adds around a cylinder (m).
CYLINDER_MARGIN = 0.001


class Link:
    def __init__(self, name: str, mass: float = 0.0):
        self.name = name
        self.mass = mass
        self.visuals: List[Shape] = []
        self.collisions: List[Shape] = []

    def cyl(self, radius: float, length: float, xyz: Sequence[float], axis: str = "z",
            material: str = "shell", collide: bool = False, visible: bool = True) -> "Link":
        shape = Shape("cylinder", (radius, length), xyz, AXIS_RPY[axis], material, axis)
        if visible:
            self.visuals.append(shape)
        if collide:
            self.collisions.append(shape)
        return self

    def span(self, radius: float, start: float, end: float, axis: str = "z",
             offset: Sequence[float] = (0.0, 0.0, 0.0), **kw) -> "Link":
        """A cylinder running from ``start`` to ``end`` along ``axis``."""
        centre = list(offset)
        centre["xyz".index(axis)] += (start + end) / 2
        return self.cyl(radius, abs(end - start), centre, axis=axis, **kw)

    def pad(self, radius: float, start: float, end: float, material: str = "rubber") -> "Link":
        """A round working face that ends at ``end`` along Z: what touches the things a head works on.

        The physics engine keeps a margin of a millimetre around a cylinder,
        so the solid is made that much smaller than what is drawn. Things then
        touch the face where it is seen to be.
        """
        self.span(radius, start, end, material=material)
        self.span(radius - CYLINDER_MARGIN, start, end - CYLINDER_MARGIN, visible=False, collide=True)
        return self

    def ball(self, radius: float, xyz: Sequence[float], material: str = "shell",
             collide: bool = False, visible: bool = True) -> "Link":
        shape = Shape("sphere", (radius,), xyz, (0.0, 0.0, 0.0), material)
        if visible:
            self.visuals.append(shape)
        if collide:
            self.collisions.append(shape)
        return self

    def box(self, size: Sequence[float], xyz: Sequence[float], material: str = "shell",
            collide: bool = False, visible: bool = True,
            rpy: Sequence[float] = (0.0, 0.0, 0.0)) -> "Link":
        shape = Shape("box", tuple(float(v) for v in size), xyz, rpy, material)
        if visible:
            self.visuals.append(shape)
        if collide:
            if any(abs(v) > 1e-9 for v in rpy):
                raise ValueError("collision boxes must be axis aligned")
            self.collisions.append(shape)
        return self

    def caps(self, radius: float, half_length: float, centre: Sequence[float], axis: str = "y",
             thickness: float = 0.004, sides: Sequence[int] = (-1, 1)) -> "Link":
        """Thin light discs on the end faces of a joint housing."""
        i = "xyz".index(axis)
        for side in sides:
            c = list(centre)
            c[i] += side * (half_length + thickness / 2)
            self.cyl(radius, thickness, c, axis=axis, material="cap")
        return self

    def xml(self) -> str:
        out = [f'  <link name="{self.name}">']
        if self.mass > 0:
            com, inertia = self._mass_properties()
            out += [
                "    <inertial>",
                f'      <origin xyz="{vec(com)}" rpy="0 0 0"/>',
                f'      <mass value="{fmt(self.mass)}"/>',
                f'      <inertia ixx="{inertia[0]:.3e}" ixy="0" ixz="0" iyy="{inertia[1]:.3e}" '
                f'iyz="0" izz="{inertia[2]:.3e}"/>',
                "    </inertial>",
            ]
        for tag, shapes in (("visual", self.visuals), ("collision", self.collisions)):
            for s in shapes:
                out.append(f"    <{tag}>")
                out.append(f'      <origin xyz="{vec(s.xyz)}" rpy="{vec(s.rpy)}"/>')
                out.append(f"      <geometry>{s.geometry()}</geometry>")
                if tag == "visual":
                    out.append(f'      <material name="{s.material}"/>')
                out.append(f"    </{tag}>")
        out.append("  </link>")
        return "\n".join(out)

    def _mass_properties(self) -> Tuple[np.ndarray, np.ndarray]:
        shapes = self.collisions
        if not shapes:                             # a bare frame: tiny point mass
            return np.zeros(3), np.full(3, max(self.mass * 1e-4, 1e-8))
        volumes = np.array([s.volume() for s in shapes])
        masses = self.mass * volumes / volumes.sum()
        centres = np.array([s.xyz for s in shapes])
        com = (masses[:, None] * centres).sum(axis=0) / self.mass
        inertia = np.zeros(3)
        for m, c, s in zip(masses, centres, shapes):
            d = c - com
            inertia += m * s.unit_inertia()
            inertia += m * np.array([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
        return com, inertia


def joint_xml(name: str, kind: str, parent: str, child: str, xyz: Sequence[float],
              rpy: Sequence[float] = (0.0, 0.0, 0.0), axis: Optional[Sequence[float]] = None,
              limit: Optional[Tuple[float, float, float, float]] = None,
              damping: float = 0.0) -> str:
    out = [f'  <joint name="{name}" type="{kind}">',
           f'    <parent link="{parent}"/>',
           f'    <child link="{child}"/>',
           f'    <origin xyz="{vec(xyz)}" rpy="{vec(rpy)}"/>']
    if axis is not None:
        out.append(f'    <axis xyz="{vec(axis)}"/>')
    if limit is not None:
        lower, upper, effort, velocity = limit
        out.append(f'    <limit lower="{fmt(lower)}" upper="{fmt(upper)}" effort="{fmt(effort)}" '
                   f'velocity="{fmt(velocity)}"/>')
    if damping > 0:
        out.append(f'    <dynamics damping="{fmt(damping)}" friction="0"/>')
    out.append("  </joint>")
    return "\n".join(out)


# ------------------------------------------------------------------ gripper --
# All gripper dimensions in one place (metres). The open fingers are further
# apart than the diagonal of the 8 cm task cubes (11.3 cm), so they fit around
# a cube at any angle and can never be forced over one that is too wide.
GRIPPER = {
    "coupling": 0.012,        # adapter plate between flange and palm
    "palm": (0.170, 0.046, 0.036),
    "finger_thickness": 0.016,
    "finger_width": 0.026,
    "finger_length": 0.080,
    "max_half_opening": 0.062,   # opening = 2 * this = 0.124 m
    "tcp_from_tip": 0.025,       # grasp centre sits this far up from the fingertips
    "finger_effort": 60.0,       # N, upper bound for the finger motor
    "finger_velocity": 0.2,      # m/s
    # The wrist camera sits on a bracket out to one side, aimed back at the
    # grasp point, so it sees the fingers, what they hold and the table around.
    "camera_side": 0.130,        # out along -Y from the tool axis
    "camera_drop": 0.0,          # below the flange
    "camera_aim": 0.030,         # it looks at the tool axis this far past the grasp point
}


def gripper(parent: str = "tool0", opening: Optional[float] = None, finger_length: Optional[float] = None,
            finger_effort: Optional[float] = None) -> List[str]:
    """Parallel-jaw gripper: palm, two sliding fingers, a tcp frame and a wrist camera.

    ``opening`` is the distance between the pads when fully open; the palm
    grows with it. With no arguments this is the stock gripper.
    """
    g = dict(GRIPPER)
    if opening is not None:
        g["max_half_opening"] = float(opening) / 2
        g["palm"] = (float(opening) + 2 * g["finger_thickness"] + 0.014, g["palm"][1], g["palm"][2])
    if finger_length is not None:
        g["finger_length"] = float(finger_length)
    if finger_effort is not None:
        g["finger_effort"] = max(float(finger_effort), g["finger_effort"])
    px, py, pz = g["palm"]
    palm_bottom = g["coupling"] + pz
    t, w, length = g["finger_thickness"], g["finger_width"], g["finger_length"]

    base = Link("gripper_base", mass=0.45)
    base.span(0.033, 0.0, g["coupling"], material="joint")
    base.box((px, py, pz), (0, 0, g["coupling"] + pz / 2), material="shell", collide=True)
    # The slot the fingers slide in, read as a dark strip under the palm.
    base.box((px - 0.012, py - 0.016, 0.002), (0, 0, palm_bottom + 0.001), material="joint")
    # Wrist camera: a slim housing on a bracket, tilted to look at the grasp point.
    tcp_z = palm_bottom + length - g["tcp_from_tip"]
    cam = (0.0, -g["camera_side"], g["camera_drop"])
    tilt = math.atan2(g["camera_side"], tcp_z + g["camera_aim"] - g["camera_drop"])
    look = (0.0, math.sin(tilt), math.cos(tilt))
    reach = g["camera_side"] - py / 2
    base.box((0.030, reach, 0.006), (0, -(py / 2 + reach / 2), g["coupling"] + 0.003), material="joint")
    base.box((0.074, 0.026, 0.024), cam, material="joint", rpy=(-tilt, 0.0, 0.0))
    lens_centre = tuple(c + 0.0125 * d for c, d in zip(cam, look))
    base.visuals.append(Shape("cylinder", (0.0085, 0.004), lens_centre, (-tilt, 0.0, 0.0), "lens"))

    parts = [base.xml(), joint_xml("gripper_mount", "fixed", parent, "gripper_base", (0, 0, 0))]

    for name, sign in (("finger_left", -1.0), ("finger_right", 1.0)):
        finger = Link(name, mass=0.06)
        # Link origin = the gripping face, at the underside of the palm.
        # ``sign`` is the side this finger sits on (and the way it opens).
        finger.box((t, w, length), (sign * t / 2, 0, length / 2), visible=False, collide=True)
        finger.box((t - 0.002, w, length), (sign * (t / 2 + 0.001), 0, length / 2), material="shell")
        finger.box((0.002, w - 0.004, length - 0.014), (sign * 0.001, 0, 0.014 + (length - 0.014) / 2),
                   material="pad")
        # The carriage that rides in the palm slot.
        finger.box((t + 0.006, w + 0.006, 0.006), (sign * (t / 2 + 0.001), 0, 0.003), material="joint")
        parts.append(finger.xml())
        parts.append(joint_xml(
            f"{name}_joint", "prismatic", "gripper_base", name, (0, 0, palm_bottom),
            axis=(sign, 0, 0),
            limit=(0.0, g["max_half_opening"], g["finger_effort"], g["finger_velocity"]),
        ))

    parts.append(Link("tcp", mass=0.001).xml())
    parts.append(joint_xml("tcp_joint", "fixed", "gripper_base", "tcp", (0, 0, tcp_z)))

    # Optical frame looking from the housing toward the grasp point: +Z forward,
    # +Y down in the image. rpy = (tilt, 0, pi) gives exactly that.
    parts.append(Link("wrist_camera", mass=0.001).xml())
    parts.append(joint_xml("wrist_camera_joint", "fixed", "gripper_base", "wrist_camera",
                           lens_centre, rpy=(tilt, 0.0, math.pi)))
    return parts


def robot_xml(name: str, parts: List[str]) -> str:
    header = [
        '<?xml version="1.0"?>',
        "<!-- Generated by scripts/build_robots.py. Edit that script and re-run it. -->",
        f'<robot name="{name}">',
    ]
    for mat, rgba in MATERIALS.items():
        header.append(f'  <material name="{mat}"><color rgba="{vec(rgba)}"/></material>')
    text = "\n\n".join(parts)
    for mat, rgba in EXTRA_MATERIALS.items():
        if f'<material name="{mat}"/>' in text:
            header.append(f'  <material name="{mat}"><color rgba="{vec(rgba)}"/></material>')
    return "\n".join(header) + "\n\n" + text + "\n</robot>\n"


Limits = Dict[str, Dict[str, float]]


def _lim(limits: Optional[Limits], name: str, default: Tuple[float, float, float, float]
         ) -> Tuple[float, float, float, float]:
    """A joint's (lower, upper, effort, velocity), with any overrides for it applied."""
    over = (limits or {}).get(name)
    if not over:
        return default
    lower, upper, effort, velocity = default
    return (float(over.get("lower", lower)), float(over.get("upper", upper)),
            float(over.get("effort", effort)), float(over.get("velocity", velocity)))


# -------------------------------------------------------------- six axis arm --
def six_axis_arm(head: Optional[List[str]] = None, limits: Optional[Limits] = None,
                 name: str = "six_axis_arm") -> str:
    """An industrial-style arm with a spherical wrist (axes 4, 5 and 6 meet in a point).

    Zero pose: upper arm straight up, forearm and tool pointing along +X.
    """
    shoulder_z = 0.20          # table to shoulder axis
    upper = 0.42               # shoulder to elbow
    fore = 0.40                # elbow to wrist centre
    roll_at = 0.14             # where the forearm roll joint sits
    wrist_to_flange = 0.085

    parts: List[str] = []

    base = Link("base_link", mass=6.0)
    base.cyl(0.105, 0.014, (0, 0, 0.007), material="joint")
    base.span(0.078, 0.014, 0.10, material="joint", collide=True)
    parts.append(base.xml())

    link1 = Link("link1", mass=4.0)
    link1.span(0.070, 0.0, 0.07, material="shell", collide=True)
    link1.cyl(0.066, 0.14, (0, 0, 0.10), axis="y", material="joint", collide=True)
    link1.caps(0.048, 0.07, (0, 0, 0.10))
    parts.append(link1.xml())
    parts.append(joint_xml("joint1", "revolute", "base_link", "link1", (0, 0, 0.10),
                           axis=(0, 0, 1), limit=_lim(limits, "joint1", (-2.967, 2.967, 150, 3.14))))

    link2 = Link("link2", mass=3.0)
    link2.span(0.043, 0.0, upper, material="shell", collide=True)
    link2.cyl(0.058, 0.124, (0, 0, upper), axis="y", material="joint", collide=True)
    link2.caps(0.042, 0.062, (0, 0, upper))
    parts.append(link2.xml())
    parts.append(joint_xml("joint2", "revolute", "link1", "link2", (0, 0, shoulder_z - 0.10),
                           axis=(0, 1, 0), limit=_lim(limits, "joint2", (-1.75, 2.1, 150, 3.14))))

    link3 = Link("link3", mass=1.6)
    link3.span(0.041, 0.0, roll_at - 0.012, axis="x", material="shell", collide=True)
    parts.append(link3.xml())
    parts.append(joint_xml("joint3", "revolute", "link2", "link3", (0, 0, upper),
                           axis=(0, 1, 0), limit=_lim(limits, "joint3", (-3.3, 1.05, 150, 3.14))))

    link4 = Link("link4", mass=1.2)
    link4.span(0.046, -0.012, 0.012, axis="x", material="joint")
    link4.span(0.036, 0.012, fore - roll_at, axis="x", material="shell", collide=True)
    link4.cyl(0.045, 0.10, (fore - roll_at, 0, 0), axis="y", material="joint", collide=True)
    link4.caps(0.032, 0.05, (fore - roll_at, 0, 0))
    parts.append(link4.xml())
    parts.append(joint_xml("joint4", "revolute", "link3", "link4", (roll_at, 0, 0),
                           axis=(1, 0, 0), limit=_lim(limits, "joint4", (-3.3, 3.3, 28, 6.28))))

    link5 = Link("link5", mass=0.5)
    link5.span(0.037, 0.0, 0.055, axis="x", material="shell", collide=True)
    parts.append(link5.xml())
    parts.append(joint_xml("joint5", "revolute", "link4", "link5", (fore - roll_at, 0, 0),
                           axis=(0, 1, 0), limit=_lim(limits, "joint5", (-2.09, 2.09, 28, 6.28))))

    link6 = Link("link6", mass=0.2)
    link6.span(0.034, 0.0, wrist_to_flange - 0.055, axis="x", material="joint", collide=True)
    parts.append(link6.xml())
    parts.append(joint_xml("joint6", "revolute", "link5", "link6", (0.055, 0, 0),
                           axis=(1, 0, 0), limit=_lim(limits, "joint6", (-6.28, 6.28, 28, 6.28))))

    # Flange frame: +Z out of the arm (along link6 +X), +X along link6 +Z.
    flange = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    parts.append(Link("tool0", mass=0.001).xml())
    parts.append(joint_xml("flange", "fixed", "link6", "tool0", (wrist_to_flange - 0.055, 0, 0),
                           rpy=matrix_to_rpy(flange)))
    parts += head if head is not None else gripper("tool0")
    return robot_xml(name, parts)


# ------------------------------------------------------------------ ur5 like --
def ur5_like(head: Optional[List[str]] = None, limits: Optional[Limits] = None,
             name: str = "ur5_like") -> str:
    """A collaborative arm with the kinematic layout and link lengths of a UR5.

    Zero pose: the arm lies straight out along +X with the tool pointing along +Y.
    """
    d1, a2, a3 = 0.089159, 0.425, 0.39225
    shoulder_offset, elbow_offset = 0.13585, 0.1197
    d4_link, d5, d6 = 0.093, 0.09465, 0.0823
    half_pi = math.pi / 2

    parts: List[str] = []

    base = Link("base_link", mass=4.0)
    base.cyl(0.088, 0.012, (0, 0, 0.006), material="joint")
    base.span(0.064, 0.012, d1 - 0.062, material="joint", collide=True)
    parts.append(base.xml())

    shoulder = Link("shoulder_link", mass=3.7)
    shoulder.span(0.060, -0.062, 0.060, material="shell", collide=True)
    shoulder.span(0.060, 0.0, 0.074, axis="y", material="shell")
    shoulder.cyl(0.047, 0.004, (0, 0, 0.062), material="cap")
    parts.append(shoulder.xml())
    parts.append(joint_xml("shoulder_pan_joint", "revolute", "base_link", "shoulder_link",
                           (0, 0, d1), axis=(0, 0, 1), limit=_lim(limits, "shoulder_pan_joint", (-6.2832, 6.2832, 150, 3.15))))

    upper = Link("upper_arm_link", mass=8.393)
    upper.span(0.060, -0.060, 0.060, axis="y", material="joint", collide=True)
    upper.caps(0.047, 0.060, (0, 0, 0), sides=(1,))
    upper.span(0.045, 0.0, a2, material="shell", collide=True)
    upper.cyl(0.055, 0.118, (0, 0, a2), axis="y", material="joint", collide=True)
    upper.caps(0.042, 0.059, (0, 0, a2), sides=(1,))
    parts.append(upper.xml())
    parts.append(joint_xml("shoulder_lift_joint", "revolute", "shoulder_link", "upper_arm_link",
                           (0, shoulder_offset, 0), rpy=(0, half_pi, 0), axis=(0, 1, 0),
                           limit=_lim(limits, "shoulder_lift_joint", (-3.4, 0.3, 150, 3.15))))

    forearm = Link("forearm_link", mass=2.275)
    forearm.span(0.052, -0.055, 0.055, axis="y", material="joint", collide=True)
    forearm.caps(0.040, 0.055, (0, 0, 0), sides=(-1,))
    forearm.span(0.038, 0.0, a3, material="shell", collide=True)
    forearm.cyl(0.040, 0.090, (0, 0, a3), axis="y", material="joint", collide=True)
    forearm.caps(0.030, 0.045, (0, 0, a3), sides=(-1,))
    parts.append(forearm.xml())
    parts.append(joint_xml("elbow_joint", "revolute", "upper_arm_link", "forearm_link",
                           (0, -elbow_offset, a2), axis=(0, 1, 0), limit=_lim(limits, "elbow_joint", (-2.9, 2.9, 150, 3.15))))

    wrist1 = Link("wrist_1_link", mass=1.219)
    wrist1.span(0.040, 0.047, d4_link + 0.040, axis="y", material="shell", collide=True)
    wrist1.caps(0.030, 0.0, (0, d4_link + 0.040, 0), sides=(1,))
    parts.append(wrist1.xml())
    parts.append(joint_xml("wrist_1_joint", "revolute", "forearm_link", "wrist_1_link",
                           (0, 0, a3), rpy=(0, half_pi, 0), axis=(0, 1, 0),
                           limit=_lim(limits, "wrist_1_joint", (-6.2832, 6.2832, 28, 3.2))))

    wrist2 = Link("wrist_2_link", mass=1.219)
    wrist2.span(0.040, 0.042, d5 + 0.040, material="shell", collide=True)
    wrist2.caps(0.030, 0.0, (0, 0, d5 + 0.040), axis="z", sides=(1,))
    wrist2.span(0.040, -0.040, 0.040, axis="y", offset=(0, 0, d5), material="shell")
    wrist2.caps(0.030, 0.040, (0, 0, d5), sides=(-1,))
    parts.append(wrist2.xml())
    parts.append(joint_xml("wrist_2_joint", "revolute", "wrist_1_link", "wrist_2_link",
                           (0, d4_link, 0), axis=(0, 0, 1), limit=_lim(limits, "wrist_2_joint", (-6.2832, 6.2832, 28, 3.2))))

    wrist3 = Link("wrist_3_link", mass=0.1879)
    wrist3.span(0.036, 0.042, d6, axis="y", material="joint", collide=True)
    parts.append(wrist3.xml())
    parts.append(joint_xml("wrist_3_joint", "revolute", "wrist_2_link", "wrist_3_link",
                           (0, 0, d5), axis=(0, 1, 0), limit=_lim(limits, "wrist_3_joint", (-6.2832, 6.2832, 28, 3.2))))

    parts.append(Link("tool0", mass=0.001).xml())
    parts.append(joint_xml("flange", "fixed", "wrist_3_link", "tool0", (0, d6, 0),
                           rpy=(-half_pi, 0, 0)))
    parts += head if head is not None else gripper("tool0")
    return robot_xml(name, parts)


# ------------------------------------------------------------- other heads --
def _wrist_camera(base: Link, tcp_z: float, half_width: float, coupling: float = 0.012) -> List[str]:
    """Put the wrist camera on a head: a housing on a bracket, aimed just past the tcp.

    Adds the housing to ``base`` and returns the parts for its optical frame.
    """
    g = GRIPPER
    cam = (0.0, -g["camera_side"], g["camera_drop"])
    tilt = math.atan2(g["camera_side"], tcp_z + g["camera_aim"] - g["camera_drop"])
    look = (0.0, math.sin(tilt), math.cos(tilt))
    reach = g["camera_side"] - half_width
    base.box((0.030, reach, 0.006), (0, -(half_width + reach / 2), coupling + 0.003), material="joint")
    base.box((0.074, 0.026, 0.024), cam, material="joint", rpy=(-tilt, 0.0, 0.0))
    lens_centre = tuple(c + 0.0125 * d for c, d in zip(cam, look))
    base.visuals.append(Shape("cylinder", (0.0085, 0.004), lens_centre, (-tilt, 0.0, 0.0), "lens"))
    return [Link("wrist_camera", mass=0.001).xml(),
            joint_xml("wrist_camera_joint", "fixed", base.name, "wrist_camera", lens_centre,
                      rpy=(tilt, 0.0, math.pi))]


def _tcp(base: str, z: float) -> List[str]:
    return [Link("tcp", mass=0.001).xml(), joint_xml("tcp_joint", "fixed", base, "tcp", (0, 0, z))]


# A suction cup on a sprung stem, so it can be pressed onto something without a jolt.
SUCTION = {
    "coupling": 0.012,
    "body_radius": 0.020,
    "body_length": 0.050,
    "stem_radius": 0.007,
    "stem_length": 0.022,
    "cup_height": 0.012,
    "travel": 0.012,          # how far the stem gives when the cup is pressed
    "cup_radius": 0.015,
}


def suction(parent: str = "tool0", cup_radius: Optional[float] = None) -> List[str]:
    """Vacuum cup: a body, and a rubber cup on a stem that slides back into it. The tcp is the lip of the cup."""
    s = SUCTION
    radius = float(cup_radius) if cup_radius is not None else s["cup_radius"]
    body_end = s["coupling"] + s["body_length"]
    lip = s["stem_length"] + s["cup_height"]

    base = Link("suction_base", mass=0.30)
    base.span(0.033, 0.0, s["coupling"], material="joint")
    base.span(s["body_radius"], s["coupling"], body_end, material="shell", collide=True)
    base.span(s["body_radius"] + 0.002, body_end - 0.012, body_end - 0.004, material="joint")
    camera = _wrist_camera(base, body_end + lip, s["body_radius"])

    cup = Link("suction_cup", mass=0.05)
    cup.span(s["stem_radius"], -s["travel"], s["stem_length"], material="steel")
    cup.span(radius * 0.55, s["stem_length"] - 0.002, s["stem_length"] + s["cup_height"] * 0.5, material="rubber")
    cup.pad(radius, s["stem_length"] + s["cup_height"] * 0.5, lip, material="rubber")

    return [
        base.xml(), joint_xml("suction_mount", "fixed", parent, "suction_base", (0, 0, 0)),
        cup.xml(),
        # The joint value is how far the cup is pressed in.
        joint_xml("suction_joint", "prismatic", "suction_base", "suction_cup", (0, 0, body_end),
                  axis=(0, 0, -1), limit=(0.0, s["travel"], 30.0, 0.5)),
        *_tcp("suction_base", body_end + lip), *camera,
    ]


MAGNET = {"coupling": 0.012, "body_length": 0.038, "face_thickness": 0.006, "radius": 0.028}
# The last links of every bundled arm are no wider than this: what has to fit where a head goes down into something.
WRIST_RADIUS = 0.040


def magnet(parent: str = "tool0", radius: Optional[float] = None) -> List[str]:
    """Electromagnet: a round body with a flat steel face. The tcp is the middle of the face."""
    m = MAGNET
    r = float(radius) if radius is not None else m["radius"]
    body_end = m["coupling"] + m["body_length"]

    base = Link("magnet_base", mass=0.55)
    base.span(0.033, 0.0, m["coupling"], material="joint")
    base.span(r + 0.003, m["coupling"], body_end, material="joint", collide=True)
    base.span(r + 0.0045, m["coupling"] + 0.010, m["coupling"] + 0.016, material="signal")
    camera = _wrist_camera(base, body_end + m["face_thickness"], r + 0.003)

    face = Link("magnet_face", mass=0.08)
    face.pad(r, 0.0, m["face_thickness"], material="steel")

    return [
        base.xml(), joint_xml("magnet_mount", "fixed", parent, "magnet_base", (0, 0, 0)),
        face.xml(), joint_xml("magnet_face_joint", "fixed", "magnet_base", "magnet_face", (0, 0, body_end)),
        *_tcp("magnet_base", body_end + m["face_thickness"]), *camera,
    ]


WELDER = {"coupling": 0.012, "body_radius": 0.017, "body_length": 0.088, "nozzle_radius": 0.012,
          "nozzle_length": 0.032, "wire": 0.012, "stickout": 0.012}


def welder(parent: str = "tool0", stickout: Optional[float] = None) -> List[str]:
    """Welding torch: a body, a copper gas nozzle and the wire. The tcp is where the arc lands,
    ``stickout`` beyond the end of the wire."""
    w = WELDER
    gap = float(stickout) if stickout is not None else w["stickout"]
    body_end = w["coupling"] + w["body_length"]
    nozzle_end = body_end + w["nozzle_length"]

    base = Link("torch_base", mass=0.45)
    base.span(0.033, 0.0, w["coupling"], material="joint")
    base.span(w["body_radius"], w["coupling"], body_end, material="joint", collide=True)
    base.span(w["body_radius"] + 0.0015, w["coupling"] + 0.014, w["coupling"] + 0.022, material="signal")
    base.span(w["nozzle_radius"], body_end, nozzle_end, material="copper", collide=True)
    camera = _wrist_camera(base, nozzle_end + w["wire"] + gap, w["body_radius"])

    tip = Link("torch_tip", mass=0.02)
    tip.span(0.0013, 0.0, w["wire"], material="steel")
    tip.span(0.002, 0.0, w["wire"], visible=False, collide=True)

    return [
        base.xml(), joint_xml("torch_mount", "fixed", parent, "torch_base", (0, 0, 0)),
        tip.xml(), joint_xml("torch_tip_joint", "fixed", "torch_base", "torch_tip", (0, 0, nozzle_end)),
        *_tcp("torch_base", nozzle_end + w["wire"] + gap), *camera,
    ]


PUSHER = {"coupling": 0.012, "rod_radius": 0.010, "rod_length": 0.080, "tip_radius": 0.016, "tip_length": 0.030}


def pusher(parent: str = "tool0", length: Optional[float] = None, tip_radius: Optional[float] = None
           ) -> List[str]:
    """Pusher: a rod with a rubber end, for pushing, pressing and knocking over. The tcp is the end of the tip."""
    u = PUSHER
    rod = float(length) if length is not None else u["rod_length"]
    r = float(tip_radius) if tip_radius is not None else u["tip_radius"]
    rod_end = u["coupling"] + rod

    base = Link("pusher_base", mass=0.25)
    base.span(0.033, 0.0, u["coupling"], material="joint")
    base.span(u["rod_radius"], u["coupling"], rod_end, material="cap", collide=True)
    camera = _wrist_camera(base, rod_end + u["tip_length"], u["rod_radius"])

    tip = Link("pusher_tip", mass=0.05)
    tip.pad(r, 0.0, u["tip_length"], material="rubber")

    return [
        base.xml(), joint_xml("pusher_mount", "fixed", parent, "pusher_base", (0, 0, 0)),
        tip.xml(), joint_xml("pusher_tip_joint", "fixed", "pusher_base", "pusher_tip", (0, 0, rod_end)),
        *_tcp("pusher_base", rod_end + u["tip_length"]), *camera,
    ]


ARMS = {"six_axis_arm": six_axis_arm, "ur5_like": ur5_like}
HEADS = {"gripper": gripper, "suction": suction, "magnet": magnet, "welder": welder, "pusher": pusher}


def build_urdf(arm: str = "six_axis_arm", head: str = "gripper", head_args: Optional[Dict[str, float]] = None,
               limits: Optional[Limits] = None, name: Optional[str] = None) -> str:
    """The URDF text for an arm with a tool head and, optionally, changed joint limits.

    ``limits`` maps a joint name to any of ``lower``, ``upper`` (rad), ``effort``
    (N m) and ``velocity`` (rad/s).
    """
    if arm not in ARMS:
        raise KeyError(f"Unknown arm '{arm}'. Known: {', '.join(ARMS)}")
    if head not in HEADS:
        raise KeyError(f"Unknown tool head '{head}'. Known: {', '.join(HEADS)}")
    parts = HEADS[head]("tool0", **(head_args or {}))
    return ARMS[arm](head=parts, limits=limits, name=name or arm)


def write_stock_models(out_dir: str) -> List[str]:
    """Write the bundled models. Returns the paths written."""
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for name, build in ARMS.items():
        path = os.path.join(out_dir, f"{name}.urdf")
        with open(path, "w", encoding="utf-8") as f:
            f.write(build())
        written.append(path)
    return written
