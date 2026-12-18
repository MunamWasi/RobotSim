"""Robot designs: an arm, the head on its flange, and the limits it works within.

A :class:`RobotDesign` is the part of a scenario that says what the robot is:

* which **arm** (a registered robot, such as ``six_axis_arm`` or ``ur5_like``),
* which **head** it carries and how that is set up (``robotsim.heads``),
* how **strong** and how **fast** its joints are, and how far each one turns.

The stock design is the bundled model. Anything else is generated on demand:
the URDF is written from the same generator, with the head and the limits
asked for, so the kinematics, the motors and the physics all agree.
"""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import robotgen
from .heads import Head, head_key, make_head
from .kinematics import KinematicChain
from .robots import RobotSpec, get_robot_spec, resolve_urdf_path

# What the stock motors are held to, whatever the model file allows (see EnvConfig).
STOCK_MAX_TORQUE = 150.0
STOCK_MAX_SPEED = 2.5
# Where every design rests: the tool pointing straight down over the middle of the table.
HOME_TOOL_POSITION = (0.45, 0.0, 0.72)


@dataclass
class RobotDesign:
    arm: Optional[str] = None                 # None: whichever arm is selected
    head: str = "gripper"
    head_params: Dict[str, Any] = field(default_factory=dict)
    strength: float = 1.0                     # scales the torque limit of every joint
    speed: float = 1.0                        # scales the speed limit of every joint
    # Per joint, by number ("1" is the base) or by name:
    # {"range": [low, high] in degrees, "max_torque": N m, "max_speed": deg/s}
    joints: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.head = head_key(self.head)

    def make_head(self) -> Head:
        return make_head(self.head, **self.head_params)

    def custom_limits(self) -> bool:
        return bool(self.joints) or abs(self.strength - 1.0) > 1e-9 or abs(self.speed - 1.0) > 1e-9

    def is_stock(self) -> bool:
        return not self.custom_limits() and self.make_head().is_stock()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RobotDesign":
        """The design that :meth:`to_dict` wrote. (A scenario file's ``robot`` is checked by ``robotsim.spec``.)"""
        head = data.get("head", "gripper")
        params: Dict[str, Any] = {}
        if isinstance(head, dict):
            params = {k: v for k, v in head.items() if k != "type"}
            head = head.get("type", "gripper")
        return cls(arm=data.get("arm"), head=str(head), head_params=params,
                   strength=float(data.get("strength", 1.0)), speed=float(data.get("speed", 1.0)),
                   joints={str(k): dict(v) for k, v in (data.get("joints") or {}).items()})

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.arm:
            out["arm"] = self.arm
        out["head"] = {"type": self.head, **self.head_params} if self.head_params else self.head
        if abs(self.strength - 1.0) > 1e-9:
            out["strength"] = self.strength
        if abs(self.speed - 1.0) > 1e-9:
            out["speed"] = self.speed
        if self.joints:
            out["joints"] = self.joints
        return out


@dataclass
class JointLimit:
    name: str
    lower: float          # rad
    upper: float
    torque: float         # N m
    speed: float          # rad/s


@dataclass
class BuiltRobot:
    """A design made real: the model file to load and the facts that go with it."""

    spec: RobotSpec
    design: RobotDesign
    head: Head
    urdf_path: str
    joints: List[JointLimit]
    custom_limits: bool
    generated: bool


_STOCK_TABLES: Dict[str, List[JointLimit]] = {}


def stock_joint_table(arm: str, assets_dir: str) -> List[JointLimit]:
    """The arm's joints as the stock model has them, held to the stock motor limits."""
    if arm not in _STOCK_TABLES:
        spec = get_robot_spec(arm)
        chain = KinematicChain.from_urdf(resolve_urdf_path(assets_dir, spec), tip_link=spec.ee_link_name)
        table = []
        for i, name in enumerate(chain.joint_names):
            effort = float(chain.effort_limits[i])
            velocity = float(chain.velocity_limits[i])
            table.append(JointLimit(
                name, float(chain.lower[i]), float(chain.upper[i]),
                min(STOCK_MAX_TORQUE, effort) if effort > 0 else STOCK_MAX_TORQUE,
                min(STOCK_MAX_SPEED, velocity) if velocity > 0 else STOCK_MAX_SPEED,
            ))
        _STOCK_TABLES[arm] = table
    return [JointLimit(j.name, j.lower, j.upper, j.torque, j.speed) for j in _STOCK_TABLES[arm]]


def joint_index(key: Any, names: Sequence[str]) -> Optional[int]:
    """Which joint ``key`` means: a number from 1, ``"j2"``, ``"joint2"`` or the joint's own name."""
    text = str(key).strip().lower()
    if text in [n.lower() for n in names]:
        return [n.lower() for n in names].index(text)
    for prefix in ("joint", "axis", "j", "a"):
        if text.startswith(prefix) and text[len(prefix):].lstrip("_ ").isdigit():
            text = text[len(prefix):].lstrip("_ ")
            break
    if text.isdigit() and 1 <= int(text) <= len(names):
        return int(text) - 1
    return None


def design_joints(design: RobotDesign, arm: str, assets_dir: str) -> List[JointLimit]:
    """Every joint's limits under a design."""
    table = stock_joint_table(arm, assets_dir)
    names = [j.name for j in table]
    for joint in table:
        joint.torque *= float(design.strength)
        joint.speed *= float(design.speed)
    for key, change in design.joints.items():
        index = joint_index(key, names)
        if index is None:
            raise KeyError(f"The {arm} has no joint '{key}'. Its joints are 1 to {len(names)}: {', '.join(names)}")
        joint = table[index]
        if change.get("range") is not None:
            low, high = change["range"]
            joint.lower, joint.upper = math.radians(float(low)), math.radians(float(high))
        if change.get("max_torque") is not None:
            joint.torque = float(change["max_torque"])
        if change.get("max_speed") is not None:
            joint.speed = math.radians(float(change["max_speed"]))
    return table


def _cache_dir() -> str:
    path = os.path.join(tempfile.gettempdir(), "robotsim-models")
    os.makedirs(path, exist_ok=True)
    return path


def build_robot(design: Optional[RobotDesign], arm: str, assets_dir: str) -> BuiltRobot:
    """Turn a design (or none, for the stock robot) into a model that can be loaded."""
    design = design or RobotDesign()
    arm = design.arm or arm
    spec = get_robot_spec(arm)
    head = design.make_head()
    joints = design_joints(design, arm, assets_dir)
    if design.is_stock() or arm not in robotgen.ARMS:
        if arm not in robotgen.ARMS and not design.is_stock():
            raise ValueError(f"The robot '{arm}' comes from its own model file: it cannot be given another "
                             "head or other limits. Use six_axis_arm or ur5_like.")
        return BuiltRobot(spec, design, head, resolve_urdf_path(assets_dir, spec), joints, False, False)

    limits = None
    if design.custom_limits():
        limits = {j.name: {"lower": j.lower, "upper": j.upper, "effort": j.torque, "velocity": j.speed}
                  for j in joints}
    text = robotgen.build_urdf(arm, head.key, head.urdf_args(), limits=limits, name=arm)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
    path = os.path.join(_cache_dir(), f"{arm}-{head.key}-{digest}.urdf")
    if not os.path.exists(path):
        temporary = f"{path}.{os.getpid()}.tmp"
        with open(temporary, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(temporary, path)
    return BuiltRobot(spec, design, head, path, joints, design.custom_limits(), True)


__all__: Sequence[str] = ("RobotDesign", "BuiltRobot", "JointLimit", "build_robot", "design_joints",
                          "stock_joint_table", "joint_index", "HOME_TOOL_POSITION")
