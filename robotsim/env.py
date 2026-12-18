from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p
import pybullet_data

from . import catalog
from .design import HOME_TOOL_POSITION, BuiltRobot, RobotDesign, build_robot
from .geometry import IDENTITY, quat_from_rpy
from .heads import CARRY_SHARE, Head, MagnetHead, can_hold as head_can_hold, hold_share, hold_warning, make_head
from .kinematics import IKResult, KinematicChain, matrix_to_quat, quat_to_matrix, rpy_to_matrix
from .materials import Material, get_material
from .robots import RobotSpec, get_robot_spec
from .scenarios import Scenario, make_scenario, scenario_key
from .things import (
    BodyPlan, Thing, describe as describe_thing, guard_joints, joint_values, origin_pose, part_pose, spawn,
)
from .utils import to_np
from .weld import WeldBook

# Height of the table top (m). The robot base and every object rest on it.
TABLE_TOP = 0.42
FINE_SHARE = 0.3        # of its thinnest piece: how far a small part may travel in one physics step
FINE_SPLIT = 8          # into how many finer steps one step of the clock is split at most
_DOWN = np.array([1.0, 0.0, 0.0, 0.0])               # the tool pointing straight down (x, y, z, w)
# The far edge of where every bundled arm works with the tool pointing down (see spec.REACH_NOTE).
_FAR_REACH = ((0.75, 0.0), (0.75, 0.25), (0.75, -0.25), (0.65, 0.45), (0.65, -0.45))
# What the stock cubes and the stock table are to a tool that asks: smooth, solid, and neither steel nor weldable.
_PLAIN = Material("plain", "Plain", 1000.0, 1.0, 0.0, 0.001, (0.8, 0.8, 0.8))


@dataclass
class EnvConfig:
    gui: bool = True
    realtime: bool = False
    timestep: float = 1.0 / 240.0
    sim_substeps: int = 1

    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)

    # Upper bounds for the arm motors. Every joint also carries its own effort
    # and velocity limits in the URDF; the smaller of the two applies.
    max_joint_force: float = 150.0
    max_joint_velocity: float = 2.5
    use_self_collision: bool = False

    ee_link_name: str = "tcp"
    enable_single_step_render: bool = True

    # which robot to load (can be set by daemon/UI)
    robot_key: str = "six_axis_arm"

    # which task to run (see SCENARIOS in scenarios.py)
    scenario: str = "reach_cube_v0"

    # Gripper. Nothing is ever attached to the hand: an object is held only by
    # the friction of the two finger pads squeezing it.
    grip_force: float = 20.0           # N, how hard each finger pushes
    grip_speed: float = 0.10           # m/s, how fast each finger travels
    pad_friction: float = 1.0          # rubber pads
    object_friction: float = 1.0
    table_friction: float = 0.6
    # Both fingers must press on the same object with at least this force (N)
    # for obs["grasped"] to be true.
    grasp_min_force: float = 1.0

    # Contact solver effort per step. Friction grasps need more than the default.
    solver_iterations: int = 150

    # The robot's design: another tool head, other joint limits (robotsim.design).
    # None is the stock robot. A scenario that brings its own design overrides this.
    design: Optional[RobotDesign] = None
    # Mount this head whatever the scenario says: gripper | suction | magnet | welder | pusher.
    head: Optional[str] = None


class RobotEnv:
    def __init__(self, config: Optional[EnvConfig] = None, assets_dir: Optional[str] = None):
        self.config = config or EnvConfig()
        self.assets_dir = assets_dir or os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets")

        # optional env override (only once, at startup)
        env_robot = os.getenv("ROBOSIM_ROBOT")
        if env_robot:
            self.config.robot_key = env_robot

        self.cid: Optional[int] = None

        self.robot_id: Optional[int] = None
        self.table_id: Optional[int] = None
        self.cube_id: Optional[int] = None
        # Every named body by name: the stock tasks' cubes and everything a
        # scenario adds. ``things`` holds the ones built from the catalog, with
        # what they are made of and what can be done with them.
        self.objects: Dict[str, int] = {}
        self.things: Dict[str, Thing] = {}
        self._names: Dict[int, str] = {}
        self._still: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}    # poses of things that cannot move
        # Things that were put where something else already was: name -> (what it overlapped, how deep in m).
        self.clashes: Dict[str, Tuple[str, float]] = {}
        self._fixtures: List[Thing] = []      # things with moving parts
        self._guarded: set = set()
        self.focus: Optional[str] = None      # the object the legacy cube_* observations describe
        self.gravity: Tuple[float, float, float] = tuple(self.config.gravity)
        self.welds = WeldBook()
        self.goal_status: List[Dict[str, Any]] = []
        self.target_id: Optional[int] = None
        self.target_position: Optional[np.ndarray] = None
        self.target_yaw: float = 0.0

        # Arm: the joints on the kinematic chain from the base to the tcp link.
        self.spec: Optional[RobotSpec] = None
        self.chain: Optional[KinematicChain] = None
        self.joint_indices: List[int] = []
        self.joint_lower: List[float] = []
        self.joint_upper: List[float] = []
        self.joint_forces: List[float] = []
        self.joint_velocities_max: List[float] = []
        self.home_joints: np.ndarray = np.zeros(0, dtype=np.float32)
        self.ee_link_index: Optional[int] = None
        self.camera_link_index: Optional[int] = None
        self._base_pos = np.zeros(3)
        self._base_rot = np.eye(3)

        # Gripper: two sliding fingers, each joint value is that finger's
        # distance from the centre line.
        self.finger_indices: List[int] = []
        self.finger_travel: float = 0.0     # max distance of one finger from the centre
        self.finger_axes: List[np.ndarray] = []   # opening direction of each finger, in its own frame

        # The tool head on the flange. The stock one is the gripper.
        self.head: Head = make_head("gripper")
        self.built: Optional[BuiltRobot] = None
        self._tool_links: set = set()        # link indices of the flange and what is mounted on it
        # True from the moment a reset starts taking the world apart until the
        # new one stands. Still true after a reset that failed half way.
        self.rebuilding = False
        self._grip_force = float(self.config.grip_force)
        self._grip_speed = float(self.config.grip_speed)

        self.scenario: Scenario = make_scenario(self.config.scenario).fresh()
        self.gripper: float = 1.0           # last command: 1.0 = open (tool off), 0.0 = closed (tool on)
        self.grasped: bool = False          # are both fingers squeezing an object right now?
        self.grasped_object: Optional[str] = None
        self.grip_force: float = 0.0        # N, measured on the weaker finger
        self._grasped_ever: bool = False    # has anything been held this episode?
        self._contact_streak = 0
        self._free_streak = 0

        self._t = 0            # episode steps (what scenarios time out on)
        self._steps = 0        # physics steps since reset (never paused)
        self._rng = np.random.default_rng(0)

        self._connect()

    # ---------- connection ----------
    def _is_connected(self) -> bool:
        if self.cid is None:
            return False
        try:
            return bool(p.isConnected(physicsClientId=self.cid))
        except Exception:
            return False

    def _connect(self) -> None:
        if self.cid is not None and not self._is_connected():
            self.cid = None
        if self.cid is None:
            self.cid = p.connect(p.GUI if self.config.gui else p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.cid)
        self._configure_physics()

        if self.config.gui:
            try:
                p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.cid)
            except Exception:
                pass

    def _configure_physics(self) -> None:
        p.setGravity(*self.gravity, physicsClientId=self.cid)
        p.setTimeStep(self.config.timestep, physicsClientId=self.cid)
        p.setRealTimeSimulation(0, physicsClientId=self.cid)
        p.setPhysicsEngineParameter(
            numSolverIterations=int(self.config.solver_iterations),
            deterministicOverlappingPairs=1,
            physicsClientId=self.cid,
        )

    def _require_connected(self) -> None:
        if not self._is_connected():
            raise RuntimeError(
                "PyBullet is not connected to a physics server. "
                "If the PyBullet window was closed, restart the program."
            )

    def close(self) -> None:
        if self.cid is None:
            return
        try:
            if p.isConnected(physicsClientId=self.cid):
                p.disconnect(physicsClientId=self.cid)
        except Exception:
            pass
        finally:
            self.cid = None

    # ---------- setup ----------
    def _load_world(self) -> None:
        self._require_connected()

        if self.config.gui:
            try:
                p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=self.cid)
            except Exception:
                pass

        p.resetSimulation(physicsClientId=self.cid)

        self.robot_id = None
        self.table_id = None
        self.cube_id = None
        self.objects = {}
        self.things = {}
        self._fine = {}
        self._names = {}
        self._still = {}
        self._fixtures = []
        self._guarded = set()
        self.focus = None
        self.welds = WeldBook()
        self.goal_status = []
        gravity = getattr(self.scenario, "gravity", None)
        self.gravity = tuple(gravity) if gravity is not None else tuple(self.config.gravity)

        self._configure_physics()

        p.loadURDF("plane.urdf", physicsClientId=self.cid)

        # Table: one collision slab; the legs are visual only.
        # It reaches 0.3 m behind the robot so the base sits fully on the top.
        table_half = [0.75, 0.6, 0.02]
        table_collision = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=table_half, physicsClientId=self.cid
        )
        leg = [0.025, 0.025, 0.19]
        leg_xy = [(sx * 0.69, sy * 0.54) for sx in (-1, 1) for sy in (-1, 1)]
        table_visual = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX] * 5,
            halfExtents=[table_half] + [leg] * 4,
            rgbaColors=[[0.5, 0.5, 0.49, 1.0]] + [[0.2, 0.2, 0.21, 1.0]] * 4,
            visualFramePositions=[[0.0, 0.0, 0.0]] + [[x, y, -0.21] for x, y in leg_xy],
            physicsClientId=self.cid,
        )
        self.table_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=table_collision,
            baseVisualShapeIndex=table_visual,
            basePosition=[0.45, 0.0, TABLE_TOP - table_half[2]],
            physicsClientId=self.cid,
        )
        surface = getattr(self.scenario, "table_material", None)
        if surface is None:
            # The table the stock tasks were tuned on: medium grip, and dead (nothing bounces on it).
            p.changeDynamics(self.table_id, -1, lateralFriction=float(self.config.table_friction),
                             physicsClientId=self.cid)
        else:
            material = get_material(surface)
            p.changeDynamics(self.table_id, -1, lateralFriction=material.friction,
                             restitution=material.restitution, physicsClientId=self.cid)
        self._names[self.table_id] = "table"

        if self.config.gui:
            try:
                p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=self.cid)
            except Exception:
                pass

    def _design(self) -> Optional[RobotDesign]:
        """The robot design in force: the scenario's, else the configured one, with any head swap applied."""
        design = self.scenario.robot_design()
        if design is None:
            design = self.config.design
        if self.config.head:
            base = design or RobotDesign()
            if make_head(self.config.head).key != base.head:
                design = replace(base, head=self.config.head, head_params={})
        return design

    def _load_robot(self) -> None:
        self._require_connected()

        built = build_robot(self._design(), self.config.robot_key, self.assets_dir)
        spec = built.spec
        urdf_path = built.urdf_path
        self.built = built
        self.head = built.head
        self.spec = spec
        self.config.robot_key = spec.key
        self.config.ee_link_name = spec.ee_link_name

        flags = p.URDF_USE_SELF_COLLISION if self.config.use_self_collision else 0
        base_orn = p.getQuaternionFromEuler(spec.base_rpy)

        self.robot_id = p.loadURDF(
            urdf_path,
            basePosition=spec.base_position,
            baseOrientation=base_orn,
            useFixedBase=bool(spec.use_fixed_base),
            flags=flags,
            physicsClientId=self.cid,
        )
        self._base_pos = np.array(spec.base_position, dtype=np.float64)
        self._base_rot = rpy_to_matrix(*spec.base_rpy)

        joint_by_name: Dict[str, int] = {}
        link_by_name: Dict[str, int] = {}
        for j in range(p.getNumJoints(self.robot_id, physicsClientId=self.cid)):
            info = p.getJointInfo(self.robot_id, j, physicsClientId=self.cid)
            joint_by_name[info[1].decode("utf-8")] = j
            link_by_name[info[12].decode("utf-8")] = j

        if spec.ee_link_name not in link_by_name:
            raise RuntimeError(
                f"Could not find ee link '{spec.ee_link_name}' in URDF for robot '{spec.key}'."
            )
        self.ee_link_index = link_by_name[spec.ee_link_name]
        self.camera_link_index = link_by_name.get(spec.camera_link_name or "")

        # The arm is the chain of joints that leads to the tool centre point.
        # The same chain drives forward and inverse kinematics.
        self.chain = KinematicChain.from_urdf(urdf_path, tip_link=spec.ee_link_name)
        self.joint_indices = [joint_by_name[name] for name in self.chain.joint_names]
        self.joint_lower = [float(v) for v in self.chain.lower]
        self.joint_upper = [float(v) for v in self.chain.upper]
        if built.custom_limits:
            # A design sets its own limits: they are what the motors get.
            self.joint_forces = [float(j.torque) for j in built.joints]
            self.joint_velocities_max = [float(j.speed) for j in built.joints]
        else:
            self.joint_forces = [
                min(float(self.config.max_joint_force), float(e)) if e > 0 else float(self.config.max_joint_force)
                for e in self.chain.effort_limits
            ]
            cap = float(self.config.max_joint_velocity)
            self.joint_velocities_max = [
                (min(cap, float(v)) if cap > 0 else float(v)) if v > 0 else cap
                for v in self.chain.velocity_limits
            ]

        home = spec.home_joint_positions
        if home is None or len(home) != len(self.joint_indices):
            home = [0.0] * len(self.joint_indices)
        if built.generated:
            home = self._home_for(home)
        self.home_joints = np.array(home, dtype=np.float32)
        self.chain.set_seeds([home] + [list(s) for s in spec.ik_seeds])

        for idx, q in zip(self.joint_indices, home):
            p.resetJointState(self.robot_id, idx, targetValue=float(q), targetVelocity=0.0,
                              physicsClientId=self.cid)

        # The head finds its own links and sets itself up (a gripper starts open).
        self.finger_indices = []
        self.finger_travel = 0.0
        self.finger_axes = []
        self._grip_force = float(self.config.grip_force)
        self._grip_speed = float(self.config.grip_speed)
        self.head.attach(self, link_by_name, joint_by_name)
        self._names[self.robot_id] = "robot"
        self._tool_links = {link_by_name[name] for name in self._tool_link_names() if name in link_by_name}

    def _home_for(self, stock_home: Sequence[float]) -> List[float]:
        """Where a generated design rests: the tool pointing down over the table, like the stock robot.

        Another head puts the tool centre point somewhere else on the flange,
        and other joint limits may rule the stock posture out, so the posture
        is solved for. If the design cannot reach it, it rests as near as it gets.
        """
        start = np.clip(np.asarray(stock_home, dtype=np.float64), self.chain.lower, self.chain.upper)
        pos = self._base_rot.T @ (np.asarray(HOME_TOOL_POSITION, dtype=np.float64) - self._base_pos)
        down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        result = self.chain.ik(pos, self._base_rot.T @ down, start, seeds=())
        return [float(v) for v in result.joints]

    def _spawn_cube(self, rng: np.random.Generator) -> None:
        self._require_connected()
        x, y = self.scenario.sample_xy(rng)
        yaw = self.scenario.sample_yaw(rng)
        self.cube_id = self.add_box("cube", [x, y, TABLE_TOP + 0.04], rgba=(0.96, 0.42, 0.12, 1.0), yaw=yaw)

    def add_box(
        self,
        name: str,
        position,
        half_extent: float = 0.04,
        rgba=(0.8, 0.2, 0.2, 1.0),
        mass: float = 0.1,
        yaw: float = 0.0,
    ) -> int:
        """Spawn a graspable box and register it under ``name``."""
        self._require_connected()
        he = [float(half_extent)] * 3
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=he, physicsClientId=self.cid)
        vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=he, rgbaColor=list(rgba), physicsClientId=self.cid
        )
        body = p.createMultiBody(
            baseMass=float(mass),
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[float(v) for v in position],
            baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, float(yaw)]),
            physicsClientId=self.cid,
        )
        p.changeDynamics(
            body, -1,
            lateralFriction=float(self.config.object_friction),
            spinningFriction=0.002,
            rollingFriction=0.0005,
            frictionAnchor=1,
            physicsClientId=self.cid,
        )
        self.objects[name] = body
        self._names[body] = name
        return body

    def add_thing(
        self,
        name: str,
        kind: Any,
        position: Sequence[float],
        yaw: float = 0.0,
        rotation: Optional[Sequence[float]] = None,
        on_surface: bool = False,
        **options: Any,
    ) -> Thing:
        """Add something from the catalog and register it under ``name``.

        ``kind`` is a catalog type (``"ball"``, ``"crate"``, ...) or a ready
        :class:`~robotsim.things.BodyPlan`. Options are the type's own
        parameters plus ``material``, ``color``, ``static``, ``mass``,
        ``friction`` and ``restitution``. ``position`` is where its origin
        (the middle of its bounding box) goes; with ``on_surface=True`` the
        height given is that of the surface it stands on instead. ``yaw`` is
        in radians; ``rotation`` is a quaternion (x, y, z, w) and wins over it.
        """
        self._require_connected()
        if name in self.objects:
            raise ValueError(f"There is already something called '{name}'")
        if isinstance(kind, BodyPlan):
            plan = kind
        else:
            common = {k: options.pop(k) for k in ("material", "color", "static", "mass", "friction", "restitution")
                      if k in options}
            plan = catalog.make_plan(kind, options, **common)
        quat = tuple(rotation) if rotation is not None else quat_from_rpy(0.0, 0.0, float(yaw))
        pos = [float(v) for v in position]
        if on_surface:
            pos[2] = pos[2] - plan.lowest(quat) + 0.0005
        thing = spawn(self.cid, name, plan, pos, quat)
        self.things[name] = thing
        if thing.movable and float(getattr(thing.plan, "fine", 0.0)) > 0.0:
            self._fine[name] = (thing.body, FINE_SHARE * float(thing.plan.fine))
        self.objects[name] = thing.body
        self._names[thing.body] = name
        if thing.static:
            self._still[name] = origin_pose(self.cid, thing)
        if thing.joints:
            self._fixtures.append(thing)
        return thing

    def set_object_pose(self, name: str, position, yaw: float = 0.0) -> None:
        """Teleport an object (scenario setup only; it also zeroes its velocity)."""
        body = self.objects[name]
        orn = p.getQuaternionFromEuler([0.0, 0.0, float(yaw)])
        pos = [float(v) for v in position]
        thing = self.things.get(name)
        if thing is not None:
            # A thing is placed by its origin; the engine wants its centre of mass.
            inv_pos, inv_orn = p.invertTransform(*thing.origin_from_com)
            pos, orn = p.multiplyTransforms(pos, orn, inv_pos, inv_orn)
        p.resetBasePositionAndOrientation(body, pos, orn, physicsClientId=self.cid)
        p.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0], physicsClientId=self.cid)
        if thing is not None and thing.static:
            self._still[name] = origin_pose(self.cid, thing)

    def object_pose(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """World position and quaternion (x, y, z, w) of a named body's origin."""
        still = self._still.get(name)
        if still is not None:
            return still
        thing = self.things.get(name)
        if thing is not None:
            return origin_pose(self.cid, thing)
        pos, orn = p.getBasePositionAndOrientation(self.objects[name], physicsClientId=self.cid)
        return np.array(pos, dtype=np.float64), np.array(orn, dtype=np.float64)

    def part_pose(self, name: str, part: str = "") -> Tuple[np.ndarray, np.ndarray]:
        """World pose of a thing's moving part (a drawer, a door); of the thing itself for ``""``."""
        if not part:
            return self.object_pose(name)
        return part_pose(self.cid, self.things[name], part)

    def get_object_position(self, name: str) -> np.ndarray:
        return self.object_pose(name)[0].astype(np.float32)

    def get_object_orientation(self, name: str) -> np.ndarray:
        return self.object_pose(name)[1].astype(np.float32)

    def object_speed(self, name: str) -> Tuple[float, float]:
        """How fast a named body is moving: (m/s, rad/s)."""
        vel, ang = p.getBaseVelocity(self.objects[name], physicsClientId=self.cid)
        return float(np.linalg.norm(vel)), float(np.linalg.norm(ang))

    def joint_positions_of(self, name: str) -> Dict[str, float]:
        """The joints of a fixture by name: metres for a slide, radians for a hinge."""
        thing = self.things.get(name)
        return joint_values(self.cid, thing) if thing is not None and thing.joints else {}

    def material_of(self, name: Optional[str], link: int = -1) -> Material:
        """What a named body (or one link of it) is made of."""
        thing = self.things.get(name) if name is not None else None
        if thing is None:
            return _PLAIN
        return get_material(thing.link_materials.get(link, thing.plan.material))

    def mass_of(self, name: str) -> float:
        thing = self.things.get(name)
        if thing is not None:
            return float(thing.mass)
        return float(p.getDynamicsInfo(self.objects[name], -1, physicsClientId=self.cid)[0])

    def _own_materials(self) -> None:
        """Put this scenario's own materials back in place.

        A scenario may define materials of its own, and they are looked up by
        name. Another simulator in the same process (a second connection to
        the daemon, say) may have defined the same name its own way since
        this one last ran, so each takes its own before it works.
        """
        spec = getattr(self.scenario, "spec", None)
        if spec is not None and spec.materials:
            spec.register_materials()

    def can_hold(self, name: str) -> Optional[Tuple[bool, str]]:
        """Can the head that is mounted pick this thing up? ``(yes or no, why not)``.

        None for what the question does not apply to: a thing that is fixed in
        place or only marks a spot, and any thing when the head does not hold
        (a torch, a pusher).
        """
        thing = self.things.get(name)
        if thing is None or thing.static or thing.plan.kind == "zone" or not self.head.holds:
            return None
        self._own_materials()
        return head_can_hold(self.head, thing.plan, float(np.linalg.norm(self.gravity)), self.object_pose(name)[1])

    def _body_mass(self, body: int) -> float:
        """Mass of a body that can move, 0 for one that cannot."""
        thing = self.things.get(self._names.get(body, ""))
        if thing is not None:
            return 0.0 if thing.static else float(thing.mass)
        return float(p.getDynamicsInfo(body, -1, physicsClientId=self.cid)[0])

    # ---------- gripper ----------
    @property
    def gripper_max_opening(self) -> float:
        """Distance between the finger pads when fully open (m)."""
        return float(self.finger_travel) * len(self.finger_indices)

    def gripper_opening(self) -> float:
        """Measured distance between the finger pads (m)."""
        if not self.finger_indices:
            return 0.0
        states = p.getJointStates(self.robot_id, self.finger_indices, physicsClientId=self.cid)
        return float(sum(max(0.0, s[0]) for s in states))

    # A finger on its way open stops this close to whatever stands beside it (m).
    OPEN_STOP = 0.001

    def _drive_gripper(self, gripper: float) -> None:
        """Send the finger motors toward an opening: 1.0 = open, 0.0 = closed.

        Opening, the fingers stop where one of them meets something, and go
        on when there is room again. The two fingers are one mechanism, so a
        finger that ran into the wall of a tray would be pressed against it
        with the force of both, and whatever stood loose beside the hand
        would be shoved aside. ``gripper_opening`` reports how far they got.
        """
        self.gripper = float(min(1.0, max(0.0, gripper)))
        target = self.gripper * self.finger_travel
        if self.finger_indices:
            now = min(float(p.getJointState(self.robot_id, idx, physicsClientId=self.cid)[0])
                      for idx in self.finger_indices)
            if target > now + 2e-4 and self._finger_met():
                target = now
        for idx in self.finger_indices:
            p.setJointMotorControl2(
                self.robot_id, idx,
                controlMode=p.POSITION_CONTROL,
                targetPosition=target,
                force=self._grip_force,
                maxVelocity=self._grip_speed,
                positionGain=0.3,
                physicsClientId=self.cid,
            )

    def _finger_met(self) -> bool:
        """Has a finger come up against something on its outer side, the side it opens towards?"""
        for link, axis in zip(self.finger_indices, self.finger_axes):
            orn = p.getLinkState(self.robot_id, link, physicsClientId=self.cid)[5]
            outward = quat_to_matrix(orn) @ axis
            for name, body in self.objects.items():
                if name in ("table", "floor", "target"):
                    continue
                for pt in p.getClosestPoints(self.robot_id, body, self.OPEN_STOP, linkIndexA=link,
                                             physicsClientId=self.cid):
                    # pt[7] is the normal on the other body, pointing at the finger.
                    if float(np.dot(np.asarray(pt[7], dtype=np.float64), outward)) < -0.7:
                        return True
        return False

    # A finger pad that has closed to within this of a thing, facing it, is on
    # it (m). The two fingers travel together, so on something that cannot give
    # way (a handle on a cupboard door) one pad lands first and takes the load
    # while the other stops a few hundredths of a millimetre short. A real pad
    # gives more than that.
    PAD_GIVE = 3e-4

    def _finger_squeeze(self, body: int) -> float:
        """How hard the fingers pinch ``body`` between them (N); 0 if they do not.

        A finger squeezes when the object pushes it *outward*, along the
        direction the finger opens in. Pressing down on top of an object, or
        nudging it from the side, pushes the fingers some other way and counts
        for nothing. The pinch is as strong as its weaker finger. A finger that
        carries no load still counts as on the object when its pad has closed
        right up to it (see ``PAD_GIVE``) and another finger presses the object
        against it: then the pinch is what the loaded finger carries.
        """
        weakest = float("inf")
        resting = 0
        for link, axis in zip(self.finger_indices, self.finger_axes):
            points = p.getContactPoints(
                bodyA=self.robot_id, bodyB=body, linkIndexA=link, physicsClientId=self.cid
            )
            orn = p.getLinkState(self.robot_id, link, physicsClientId=self.cid)[5]
            outward = quat_to_matrix(orn) @ axis
            # pt[7] is the contact normal on the object, pointing at the finger.
            squeeze = sum(float(pt[9]) * float(np.dot(pt[7], outward)) for pt in points)
            if squeeze > 0.0:
                weakest = min(weakest, squeeze)
                continue
            near = p.getClosestPoints(
                bodyA=self.robot_id, bodyB=body, distance=self.PAD_GIVE, linkIndexA=link,
                physicsClientId=self.cid,
            )
            if not any(float(np.dot(pt[7], outward)) > 0.7 for pt in near):
                return 0.0
            resting += 1
        if weakest == float("inf") or resting >= len(self.finger_indices):
            return 0.0
        return weakest

    def _sense_grasp(self) -> None:
        """Decide from contacts whether the fingers are holding something.

        An object counts as held when *both* fingers squeeze it between them.
        Nothing else makes ``grasped`` true: there is no magnet and no
        invisible glue, so a gripper that closes beside an object, rests on top
        of it, or touches it with one finger holds nothing.
        """
        held: Optional[str] = None
        strongest = 0.0
        if len(self.finger_indices) >= 2:
            # Only what a finger presses on can be pinched between them.
            touching: set = set()
            for link in self.finger_indices:
                touching |= {int(pt[2]) for pt in p.getContactPoints(
                    bodyA=self.robot_id, linkIndexA=link, physicsClientId=self.cid)}
            for name, body in self.objects.items():
                if body not in touching:
                    continue
                squeeze = self._finger_squeeze(body)
                if squeeze >= float(self.config.grasp_min_force) and squeeze > strongest:
                    held, strongest = name, squeeze

        # Contacts can blink for a single step; ask for three in a row either way.
        if held is not None:
            self._contact_streak += 1
            self._free_streak = 0
            if self._contact_streak >= 3 or self.grasped:
                self.grasped = True
                self.grasped_object = held
                self.grip_force = strongest
                self._grasped_ever = True
        else:
            self._free_streak += 1
            self._contact_streak = 0
            if self._free_streak >= 3:
                self.grasped = False
                self.grasped_object = None
                self.grip_force = 0.0

    # ---------- API ----------
    def reset(self, seed: int = 0) -> Dict[str, Any]:
        self._connect()
        self._require_connected()

        # Find the task first. If its file cannot be read (SpecError says
        # what is wrong with it), nothing has been touched and the world
        # that was there carries on.
        scenario = make_scenario(self.config.scenario).fresh()
        self.rebuilding = True

        self.grasped = False
        self.grasped_object = None
        self.grip_force = 0.0
        self._grasped_ever = False
        self._contact_streak = 0
        self._free_streak = 0
        self.gripper = 1.0
        self.target_id = None
        self.target_position = None
        self.target_yaw = 0.0

        self.scenario = scenario

        self._rng = np.random.default_rng(seed)
        self._load_world()
        self._load_robot()
        if self.scenario.spawns_cube:
            self._spawn_cube(self._rng)
        self.scenario.setup(self, self._rng)
        self.focus = self.scenario.focus if self.scenario.focus in self.objects else None
        self.clashes = self._find_clashes()
        self._settle(float(self.scenario.settle_time))
        self.head.scene_changed(self)
        self.welds.refresh(self, force=True)
        self._t = 0
        self._steps = 0
        self.rebuilding = False
        return self._get_obs()

    def _advance(self, head: bool = False) -> None:
        """One step of the clock (1/240 s), taken in finer steps while a small part moves fast.

        Two things only meet when they are a fraction of a millimetre apart,
        so a part that travels further in one step than it is thick ends up
        inside what it hits: measured, an M8 nut let go at the tip of a 60 mm
        bolt reached the head at 1.1 m/s, 4.6 mm a step, and stuck inside it.
        A small part (``BodyPlan.fine``) therefore never travels more than
        ``FINE_SHARE`` of its thinnest piece in one step: the step is split
        in up to ``FINE_SPLIT`` while it would. What the head holds or pulls
        moves with the arm and is left out; a magnet's pull is a force set
        for one step, so it is set again before each finer one.
        """
        split = 1
        if self._fine:
            dt = float(self.config.timestep)
            held = self.grasped_object if self.grasped else None
            pulled = getattr(self.head, "pulled", None) or {}
            for name, (body, room) in self._fine.items():
                if name == held or name in pulled:
                    continue
                v = p.getBaseVelocity(body, physicsClientId=self.cid)[0]
                travel = dt * math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
                if travel > room * split:
                    split = min(FINE_SPLIT, int(math.ceil(travel / room)))
                    if split == FINE_SPLIT:
                        break
        if split == 1:
            p.stepSimulation(physicsClientId=self.cid)
            return
        p.setTimeStep(float(self.config.timestep) / split, physicsClientId=self.cid)
        try:
            for k in range(split):
                if k and head:
                    self.head.before_step(self)
                p.stepSimulation(physicsClientId=self.cid)
        finally:
            p.setTimeStep(float(self.config.timestep), physicsClientId=self.cid)

    def _settle(self, seconds: float) -> None:
        """Let what the scenario put down come to rest, with the arm held at home.

        It stops early once nothing has moved for a tenth of a second. The
        time this takes is not part of the episode.
        """
        steps = int(round(float(seconds) / float(self.config.timestep)))
        if steps <= 0:
            return
        self._command_arm([float(q) for q in self.home_joints])
        self.head.drive(self, 0.0)
        loose = [t.body for t in self.things.values() if t.movable]
        loose += [b for name, b in self.objects.items() if name not in self.things]
        calm = 0
        for n in range(steps):
            for fixture in self._fixtures:
                guard_joints(self.cid, fixture, self._guarded)
            self._advance()
            if n < 24 or n % 6:
                continue
            moving = False
            for body in loose:
                vel, ang = p.getBaseVelocity(body, physicsClientId=self.cid)
                if abs(vel[0]) + abs(vel[1]) + abs(vel[2]) > 0.004 or abs(ang[0]) + abs(ang[1]) + abs(ang[2]) > 0.05:
                    moving = True
                    break
            calm = 0 if moving else calm + 1
            if calm >= 4:
                break
        for body in loose:
            p.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0], physicsClientId=self.cid)

    def _span(self, body: int) -> Tuple[np.ndarray, np.ndarray]:
        spans = [p.getAABB(body, link, physicsClientId=self.cid)
                 for link in range(-1, p.getNumJoints(body, physicsClientId=self.cid))]
        return np.min([s[0] for s in spans], axis=0), np.max([s[1] for s in spans], axis=0)

    def extent(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """The box a thing fits in as it lies now, moving parts included: ``(lowest corner, highest corner)``."""
        return self._span(self.objects[name])

    CLASH = 0.003       # two things this deep in each other (m) were put in the same place

    def _find_clashes(self) -> Dict[str, Tuple[str, float]]:
        """What was put where something else already is, measured before the world is let go.

        For each thing: what it overlaps most, and how deep (m). The other can
        be another thing, the table, or the robot where it rests ("robot tool"
        for the flange and the head on it, "robot arm" for the rest). Two
        things that start inside each other are thrown apart by the first step
        of physics, and afterwards nothing shows why they moved.
        """
        boxes: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        def box(body: int) -> Tuple[np.ndarray, np.ndarray]:
            if body not in boxes:
                boxes[body] = self._span(body)
            return boxes[body]

        everything = [p.getBodyUniqueId(i, physicsClientId=self.cid)
                      for i in range(p.getNumBodies(physicsClientId=self.cid))]
        found: Dict[str, Tuple[str, float]] = {}
        for name, thing in self.things.items():
            if thing.kind == "zone":
                continue
            low, high = box(thing.body)
            for other in everything:
                if other == thing.body or other == self.target_id:
                    continue
                if thing.static and other != self.robot_id:
                    continue                         # fixed things may be built into each other
                o_low, o_high = box(other)
                if np.any(low > o_high) or np.any(o_low > high):
                    continue
                deepest: Optional[Tuple[float, int]] = None
                for pt in p.getClosestPoints(bodyA=thing.body, bodyB=other, distance=0.0, physicsClientId=self.cid):
                    if deepest is None or float(pt[8]) < deepest[0]:
                        deepest = (float(pt[8]), int(pt[4]))
                if deepest is None or -deepest[0] < self.CLASH:
                    continue
                if other == self.robot_id:
                    label = "robot tool" if deepest[1] in self._tool_links else "robot arm"
                else:
                    label = self._body_name(other)
                if name not in found or -deepest[0] > found[name][1]:
                    found[name] = (label, -deepest[0])
        return found

    @property
    def scenario_key(self) -> str:
        return self.scenario.key

    def begin_episode(self) -> None:
        """Reset only the episode step counter, keeping the current world pose.

        The daemon steps the sim continuously (so the view stays live), which
        would also advance ``_t`` while idle. Call this when a fresh control run
        starts so a scenario's ``t >= max_steps`` timeout is not already latched.
        """
        self._t = 0

    @property
    def control_dt(self) -> float:
        """Simulated seconds that one call to :meth:`step` advances."""
        return float(self.config.timestep) * max(1, int(self.config.sim_substeps))

    def step(self, action: Dict[str, Any], advance_clock: bool = True):
        """Advance the simulation by one control step.

        ``action`` is ``{"joint_positions": [...], "gripper": g}``: target
        angles for the arm joints (rad) and the gripper opening from 1.0 (open)
        to 0.0 (closed).

        Whatever head is mounted, ``"tool": 1.0`` switches it on (close the
        gripper, draw a vacuum, power the magnet, strike the arc) and
        ``"tool": 0.0`` switches it off. ``gripper`` is the same command the
        other way round (``tool = 1 - gripper``), so a controller written for
        the gripper works a suction cup or a magnet unchanged.

        ``advance_clock=False`` steps physics without counting an episode step.
        The daemon uses it while no controller is running, so the step counter
        only measures the run itself.
        """
        self._require_connected()
        if self.robot_id is None:
            raise RuntimeError("World not initialized. Call reset() first.")
        self._own_materials()

        if advance_clock:
            self._t += 1

        joint_targets = to_np(
            action.get("joint_positions", np.zeros(len(self.joint_indices))),
            dtype=np.float32,
        ).reshape(-1)

        if joint_targets.shape[0] != len(self.joint_indices):
            raise ValueError(f"Expected {len(self.joint_indices)} joint targets, got {joint_targets.shape[0]}")
        if not np.all(np.isfinite(joint_targets)):
            raise ValueError("Joint targets must be finite numbers")

        lo = np.asarray(self.joint_lower, dtype=np.float32)
        hi = np.asarray(self.joint_upper, dtype=np.float32)
        joint_targets = np.clip(joint_targets, lo, hi)

        if action.get("tool") is not None:
            engage = min(1.0, max(0.0, float(action["tool"])))
            self.gripper = 1.0 - engage
        else:
            self.gripper = min(1.0, max(0.0, float(action.get("gripper", 1.0))))
            engage = 1.0 - self.gripper
        self.head.drive(self, engage)

        self._command_arm(joint_targets.tolist())

        if self.config.gui and self.config.enable_single_step_render:
            try:
                p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING, 1, physicsClientId=self.cid)
            except Exception:
                pass

        substeps = max(1, int(self.config.sim_substeps))
        for _ in range(substeps):
            for fixture in self._fixtures:
                guard_joints(self.cid, fixture, self._guarded)
            self.head.before_step(self)
            try:
                self._advance(head=True)
            except p.error:
                raise RuntimeError("PyBullet physics server disconnected. Did the window close?")
            self._steps += 1
            self.head.after_step(self)

            if self.config.realtime and self.config.gui:
                time.sleep(self.config.timestep)

        obs = self._get_obs()
        reward, done, info = self.scenario.reward_done(self, obs, self._t)
        info = {"t": self._t, "table_contact": self._robot_touches_table(), **info}
        info.setdefault("success", False)
        return obs, reward, done, info

    def _command_arm(self, joint_targets: Sequence[float]) -> None:
        """Send the arm motors toward a set of joint angles, within each joint's torque and speed."""
        for idx, q, force, max_vel in zip(
            self.joint_indices, joint_targets, self.joint_forces, self.joint_velocities_max
        ):
            kwargs = {"maxVelocity": max_vel} if max_vel > 0 else {}
            p.setJointMotorControl2(
                self.robot_id,
                idx,
                controlMode=p.POSITION_CONTROL,
                targetPosition=q,
                force=force,
                physicsClientId=self.cid,
                **kwargs,
            )

    def contact_load(self) -> Tuple[float, Optional[str], np.ndarray]:
        """How hard the world pushes back on the arm, what it is, and which way.

        Returns ``(force, body, direction)``: the largest net force (N) that
        any one body puts on the robot, that body's name, and the unit
        direction the robot is being pushed in. The daemon uses this as a
        protective stop while the arm is driven by hand, the way a
        collaborative robot stops when it meets resistance.

        For the table, which cannot move, this is the sum of its contact
        forces on the robot. For an object that can move it is worked out from
        the object instead: whatever the robot does to it, the object passes on
        to what it rests on, so the push is what the object's other contacts
        carry beyond its own weight. A grip, or an object wedged between the
        fingers, then counts for nothing however the finger contacts happen
        to be angled and however heavy the object is: carrying something is
        not being pushed. An object pressed onto the table through the
        gripper counts in full. Friction between the object and what it rests
        on is left out, so this is the push straight into the support.
        """
        none = np.zeros(3)
        if self.robot_id is None:
            return 0.0, None, none
        direct: Dict[int, np.ndarray] = {}
        for pt in p.getContactPoints(bodyA=self.robot_id, physicsClientId=self.cid):
            other, force = int(pt[2]), float(pt[9])
            if other == self.robot_id or force <= 0.0:
                continue
            # pt[7] is the contact normal on the other body, pointing at the robot.
            direct[other] = direct.get(other, np.zeros(3)) + force * np.array(pt[7], dtype=np.float64)
        if not direct:
            return 0.0, None, none

        gravity = np.asarray(self.gravity, dtype=np.float64)
        net: Dict[int, np.ndarray] = {}
        for other, pushed in direct.items():
            mass = self._body_mass(other)
            if mass <= 0.0:
                net[other] = pushed
                continue
            carried = np.zeros(3)
            for pt in p.getContactPoints(bodyA=other, physicsClientId=self.cid):
                if int(pt[2]) in (self.robot_id, other) or float(pt[9]) <= 0.0:
                    continue
                carried += float(pt[9]) * np.array(pt[7], dtype=np.float64)
            # What its supports carry beyond its weight, along the way they
            # push. Hanging from the tool it touches nothing else: no push.
            size = float(np.linalg.norm(carried))
            if size < 1e-9:
                net[other] = np.zeros(3)
                continue
            toward = carried / size
            net[other] = max(0.0, float(np.dot(carried + mass * gravity, toward))) * toward
        body, vec = max(net.items(), key=lambda kv: float(np.linalg.norm(kv[1])))
        size = float(np.linalg.norm(vec))
        return size, self._body_name(body), (vec / size if size > 1e-9 else none)

    def pressed_against(self, name: Optional[str]) -> Optional[str]:
        """What an object is pressed against hardest, the robot aside: ``"table"``, another object's name, or None."""
        body = self.objects.get(name) if name is not None else None
        if body is None:
            return None
        carried: Dict[int, float] = {}
        for pt in p.getContactPoints(bodyA=body, physicsClientId=self.cid):
            other, force = int(pt[2]), float(pt[9])
            if other in (self.robot_id, body) or force <= 0.0:
                continue
            carried[other] = carried.get(other, 0.0) + force
        if not carried:
            return None
        return self._body_name(max(carried.items(), key=lambda kv: kv[1])[0])

    def support_below(self, name: Optional[str], reach: float = 0.02) -> Tuple[Optional[str], Optional[float]]:
        """What lies under an object and how far away: ``(body name, gap in metres)``.

        The gap is the distance to the nearest surface that faces up at the
        object (the table, another object, the floor): zero when the object
        touches it, slightly negative when it is pressed into it, and
        ``(None, None)`` when nothing is within ``reach``. The robot does not
        count. This is a measurement of the scene, not of forces, so it is the
        same whether a gripper is holding the object or not.
        """
        body = self.objects.get(name) if name is not None else None
        if body is None:
            return None, None
        nearest: Optional[Tuple[int, float]] = None
        for i in range(p.getNumBodies(physicsClientId=self.cid)):
            other = p.getBodyUniqueId(i, physicsClientId=self.cid)
            if other in (body, self.robot_id):
                continue
            for pt in p.getClosestPoints(bodyA=body, bodyB=other, distance=reach, physicsClientId=self.cid):
                # pt[7] is the normal on the other body, pointing at the object.
                if float(pt[7][2]) < 0.7:
                    continue
                gap = float(pt[8])
                if nearest is None or gap < nearest[1]:
                    nearest = (other, gap)
        if nearest is None:
            return None, None
        return self._body_name(nearest[0]), nearest[1]

    def tallest_point(self, ignore: Optional[str] = None,
                      within: Optional[Tuple[Sequence[float], float]] = None) -> float:
        """How high the tallest thing on the table stands (world z). What the tool holds (``ignore``) does not count.

        ``within`` is ``((x, y), radius)``: only what reaches into that circle
        counts, which is what stands under a load about to come down there.
        """
        top = TABLE_TOP
        for name, body in self.objects.items():
            if name == ignore or name in ("table", "floor", "target"):
                continue
            thing = self.things.get(name)
            if thing is not None and thing.plan.kind == "zone":
                continue
            for link in range(-1, p.getNumJoints(body, physicsClientId=self.cid)):
                low, high = p.getAABB(body, link, physicsClientId=self.cid)
                if within is not None:
                    (x, y), radius = within
                    nearest = (min(max(float(x), low[0]), high[0]), min(max(float(y), low[1]), high[1]))
                    if math.hypot(nearest[0] - float(x), nearest[1] - float(y)) > float(radius):
                        continue
                top = max(top, float(high[2]))
        return float(top)

    def clearance_below(self, ignore: Optional[str] = None, reach: float = 0.02) -> Optional[float]:
        """How far the tool is above the nearest thing under it (m), or None if nothing is within ``reach``.

        Measured between shapes, from the flange and whatever is mounted on
        it down to any surface that faces up at it. What the tool holds
        (``ignore``) does not count.
        """
        if self.robot_id is None:
            return None
        skip = self.objects.get(ignore) if ignore is not None else None
        nearest: Optional[float] = None
        for i in range(p.getNumBodies(physicsClientId=self.cid)):
            other = p.getBodyUniqueId(i, physicsClientId=self.cid)
            if other in (self.robot_id, skip):
                continue
            for pt in p.getClosestPoints(bodyA=self.robot_id, bodyB=other, distance=reach,
                                         physicsClientId=self.cid):
                # pt[7] is the normal on the other body, pointing at the robot.
                if int(pt[3]) not in self._tool_links or float(pt[7][2]) < 0.7:
                    continue
                gap = float(pt[8])
                if nearest is None or gap < nearest:
                    nearest = gap
        return nearest

    def pushed_to_end(self) -> Optional[Tuple[str, str]]:
        """A moving part that the robot is pushing against the end of its travel: ``(object, part)``, or None.

        A button pressed all the way down, a lever thrown over, a drawer
        pushed shut: the part is at one end of its joint and the robot is
        still pressing it that way. A handle that is held does not count.
        """
        if self.robot_id is None or not self._fixtures:
            return None
        held = self.held_part()
        for thing in self._fixtures:
            points = p.getContactPoints(bodyA=self.robot_id, bodyB=thing.body, physicsClientId=self.cid)
            if not points:
                continue
            pos, orn = origin_pose(self.cid, thing)
            R = quat_to_matrix(orn)
            values = joint_values(self.cid, thing)
            for part in thing.plan.parts:
                if held == part.name and self.grasped_object == thing.name:
                    continue
                joint = part.joint
                slide = joint.kind == "prismatic"
                value = values[joint.name]
                slack = 0.0004 if slide else 0.006
                at_upper = value >= joint.upper - slack
                at_lower = value <= joint.lower + slack
                if not (at_upper or at_lower):
                    continue
                link = thing.links[part.name]
                axis = R @ np.asarray(joint.axis, dtype=np.float64)
                origin = pos + R @ np.asarray(joint.origin, dtype=np.float64)
                effort = 0.0
                for pt in points:
                    if int(pt[4]) != link or float(pt[9]) <= 0.0:
                        continue
                    # pt[7] points from the part at the robot: the robot pushes the part the other way.
                    force = -float(pt[9]) * np.asarray(pt[7], dtype=np.float64)
                    if slide:
                        effort += float(np.dot(force, axis))
                    else:
                        effort += float(np.dot(np.cross(np.asarray(pt[6], dtype=np.float64) - origin, force), axis))
                least = 2.0 if slide else 0.08            # newtons, or newton metres
                if (at_upper and effort > least) or (at_lower and effort < -least):
                    return thing.name, part.name
        return None

    def held_part(self) -> Optional[str]:
        """The moving part of a fixture that the tool has hold of (``"drawer"``, ``"door"``), or None."""
        if not self.grasped or self.grasped_object is None or self.robot_id is None:
            return None
        thing = self.things.get(self.grasped_object)
        if thing is None or not thing.plan.parts:
            return None
        by_link = {thing.links[part.name]: part.name for part in thing.plan.parts}
        sealed = getattr(self.head, "sealed_on", None)
        if sealed is not None and len(sealed) == 3 and sealed[1] == thing.body and sealed[2] in by_link:
            return by_link[sealed[2]]
        touched: Dict[int, int] = {}
        for pt in p.getContactPoints(bodyA=self.robot_id, bodyB=thing.body, physicsClientId=self.cid):
            if self.finger_indices and int(pt[3]) not in self.finger_indices:
                continue
            link = int(pt[4])
            if link in by_link and float(pt[9]) > 0.0:
                touched[link] = touched.get(link, 0) + 1
        if not touched:
            return None
        return by_link[max(touched.items(), key=lambda kv: kv[1])[0]]

    def held_track(self) -> Optional[Dict[str, Any]]:
        """The path a handle in the tool can take: along a slide, or around a hinge.

        None unless the tool holds a moving part of something that is fixed
        in place. Otherwise the
        joint that part turns or slides on, in the world: ``kind`` (``slide``
        or ``hinge``), a point on its axis (``origin``), the unit ``axis``,
        the joint's ``value`` now and its ``lower`` and ``upper`` ends. A
        slide's value grows along the axis; a hinge's grows turning the
        right-handed way about it.
        """
        name = self.held_part()
        if name is None:
            return None
        thing = self.things[self.grasped_object]
        if not thing.static:
            return None         # a loose cabinet goes where it is carried, drawer and all
        joint = next(part.joint for part in thing.plan.parts if part.name == name)
        pos, orn = origin_pose(self.cid, thing)
        R = quat_to_matrix(orn)
        axis = R @ np.asarray(joint.axis, dtype=np.float64)
        axis = axis / (float(np.linalg.norm(axis)) or 1.0)
        return {
            "object": thing.name, "part": name, "joint": joint.name,
            "kind": "slide" if joint.kind == "prismatic" else "hinge",
            "origin": pos + R @ np.asarray(joint.origin, dtype=np.float64),
            "axis": axis,
            "value": float(joint_values(self.cid, thing)[joint.name]),
            "lower": float(joint.lower), "upper": float(joint.upper),
        }

    def _body_name(self, body: int) -> str:
        return self._names.get(body, "floor")

    def _robot_touches_table(self) -> bool:
        if self.table_id is None or self.robot_id is None:
            return False
        pts = p.getContactPoints(bodyA=self.robot_id, bodyB=self.table_id, physicsClientId=self.cid)
        return len(pts) > 0

    # ---------- camera ----------
    CAMERA_VIEWS = ("overview", "top", "side", "wrist", "plan")
    WRIST_CAMERA_FOV = 80.0   # vertical field of view, degrees (a wide lens, as wrist cameras have)

    def wrist_camera_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """World position and rotation of the wrist camera (+Z forward, +Y down)."""
        link = self.camera_link_index if self.camera_link_index is not None else self.ee_link_index
        ls = p.getLinkState(self.robot_id, link, computeForwardKinematics=True, physicsClientId=self.cid)
        return np.array(ls[4], dtype=np.float64), quat_to_matrix(ls[5])

    def render_camera(self, view: str = "overview", width: int = 320, height: int = 240,
                      depth: bool = False):
        """Render an RGB (and optionally depth) image. Works headless.

        Returns ``rgb`` as a uint8 array (H, W, 3); with ``depth=True`` returns
        ``(rgb, depth_m)`` where depth is in meters (float32, H x W).

        ``plan`` looks straight down on the work area with the robot left
        out, like a drawing of the layout: the robot's base is at the bottom
        edge, +x points up the picture and +y to the left.
        """
        self._require_connected()
        if view not in self.CAMERA_VIEWS:
            raise ValueError(f"Unknown camera view '{view}'. Known: {', '.join(self.CAMERA_VIEWS)}")
        width, height = int(width), int(height)
        near, far = 0.02, 4.0
        center = [0.5, 0.0, 0.5]

        if view == "wrist" and self.robot_id is not None:
            eye, R = self.wrist_camera_pose()
            look = eye + R @ np.array([0.0, 0.0, 0.5])
            up = -(R @ np.array([0.0, 1.0, 0.0]))
            view_m = p.computeViewMatrix(eye.tolist(), look.tolist(), up.tolist())
            fov = self.WRIST_CAMERA_FOV
        else:
            if view == "plan":
                center = [0.5, 0.0, TABLE_TOP]
            yaw, pitch, dist = {"top": (90.0, -89.0, 1.5), "side": (0.0, -15.0, 1.6),
                                "plan": (-90.0, -89.9, 1.0)}.get(view, (50.0, -30.0, 1.35))
            view_m = p.computeViewMatrixFromYawPitchRoll(center, dist, yaw, pitch, 0.0, 2)
            fov = 55.0

        proj_m = p.computeProjectionMatrixFOV(fov, width / float(height), near, far)
        renderer = p.ER_BULLET_HARDWARE_OPENGL if self.config.gui else p.ER_TINY_RENDERER
        hidden = []
        if view == "plan" and self.robot_id is not None:
            # Leave the robot out of the drawing: it would cover what lies under it.
            for shape in p.getVisualShapeData(self.robot_id, physicsClientId=self.cid):
                hidden.append((shape[1], list(shape[7])))
                p.changeVisualShape(self.robot_id, shape[1], rgbaColor=list(shape[7][:3]) + [0.0],
                                    physicsClientId=self.cid)
        try:
            _w, _h, rgba, zbuf, _seg = p.getCameraImage(
                width, height, viewMatrix=view_m, projectionMatrix=proj_m,
                renderer=renderer, physicsClientId=self.cid,
            )
        finally:
            for link, color in hidden:
                p.changeVisualShape(self.robot_id, link, rgbaColor=color, physicsClientId=self.cid)
        rgb = np.reshape(np.array(rgba, dtype=np.uint8), (height, width, 4))[:, :, :3].copy()
        if not depth:
            return rgb
        z = np.reshape(np.array(zbuf, dtype=np.float32), (height, width))
        depth_m = (far * near / (far - (far - near) * z)).astype(np.float32)
        return rgb, depth_m

    # ---------- scene description (for external renderers) ----------
    _GEOM_NAMES = {p.GEOM_BOX: "box", p.GEOM_CYLINDER: "cylinder", p.GEOM_SPHERE: "sphere"}

    def _scene_bodies(self) -> List[Tuple[int, str, str]]:
        """(body id, name, kind) for every body a renderer should draw."""
        bodies: List[Tuple[int, str, str]] = []
        if self.table_id is not None:
            bodies.append((self.table_id, "table", "table"))
        if self.robot_id is not None:
            bodies.append((self.robot_id, self.config.robot_key, "robot"))
        for name, body in self.objects.items():
            bodies.append((body, name, "object"))
        if self.target_id is not None:
            bodies.append((self.target_id, "target", "target"))
        return bodies

    def _tool_link_names(self) -> List[str]:
        """The flange and everything mounted on it: the links that make up the tool."""
        if self.robot_id is None:
            return []
        names: Dict[int, str] = {}
        parents: Dict[int, int] = {}
        for j in range(p.getNumJoints(self.robot_id, physicsClientId=self.cid)):
            info = p.getJointInfo(self.robot_id, j, physicsClientId=self.cid)
            names[j] = info[12].decode("utf-8")
            parents[j] = int(info[16])
        root = next((j for j, name in names.items() if name == "tool0"), self.ee_link_index)
        tool: List[str] = []
        for j in sorted(names):
            k = j
            while k not in (-1, root):
                k = parents.get(k, -1)
            if k == root and root is not None:
                tool.append(names[j])
        return tool

    def describe_scene(self) -> Dict[str, Any]:
        """Static description of what is in the world: bodies, links and shapes.

        Every shape is a primitive with a size, a colour and a pose relative to
        its link. Combine it with :meth:`link_poses` to draw the scene anywhere
        (the Studio UI renders it with WebGL). Cylinders run along local Z.
        """
        self._require_connected()
        self._own_materials()
        bodies = []
        for body, name, kind in self._scene_bodies():
            thing = self.things.get(name) if kind == "object" else None
            if thing is not None:
                # Built from the catalog: the plan knows its shapes, materials and what it is.
                entry = describe_thing(thing, "object")
                entry["category"] = thing.plan.kind
                able = self.can_hold(name)
                if able is not None:
                    entry["hold"] = {"ok": able[0], "why": able[1]}
                    lie, g = self.object_pose(name)[1], float(np.linalg.norm(self.gravity))
                    share = hold_share(self.head, thing.plan, g, lie)
                    if share is not None:
                        # How much of what the head holds steadily it weighs; above CARRY_SHARE it may be dropped.
                        entry["hold"]["share"] = round(share, 3)
                        entry["hold"]["carry"] = bool(share <= CARRY_SHARE)
                    doubt = hold_warning(self.head, thing.plan, g, lie)
                    if doubt is not None:
                        entry["hold"]["doubt"] = doubt["why"]
                if any(g.part for g in thing.plan.grasps):
                    entry["handle"] = True              # a drawer, a door: a hand takes it by its handle
                bodies.append(entry)
                continue
            links: Dict[int, Dict[str, Any]] = {-1: {"index": -1, "name": "base", "shapes": []}}
            for j in range(p.getNumJoints(body, physicsClientId=self.cid)):
                info = p.getJointInfo(body, j, physicsClientId=self.cid)
                links[j] = {"index": j, "name": info[12].decode("utf-8"), "shapes": []}
            for shape in p.getVisualShapeData(body, physicsClientId=self.cid):
                geom = self._GEOM_NAMES.get(shape[2])
                if geom is None or shape[1] not in links:
                    continue
                dims = [float(v) for v in shape[3]]
                if geom == "cylinder":
                    size = {"length": dims[0], "radius": dims[1]}
                elif geom == "sphere":
                    size = {"radius": dims[0]}
                else:
                    size = {"extents": dims}
                links[shape[1]]["shapes"].append({
                    "type": geom,
                    **size,
                    "position": [float(v) for v in shape[5]],
                    "orientation": [float(v) for v in shape[6]],
                    "rgba": [float(v) for v in shape[7]],
                })
            entry = {
                "id": int(body),
                "name": name,
                "kind": kind,
                "links": [links[k] for k in sorted(links)],
            }
            if kind == "object":
                extents = next((sh["extents"] for sh in links[-1]["shapes"] if sh["type"] == "box"), None)
                entry.update(category="object", type="box", title="Cube", material="plain",
                             material_title="Plain", mass=round(self._body_mass(body), 4), static=False,
                             size=[round(float(v), 4) for v in extents] if extents else None)
                label = self.scenario.labels.get(name)
                if label:
                    entry["label"] = label
            bodies.append(entry)
        return {
            "up": "z",
            "units": "m",
            "ee_link": self.config.ee_link_name,
            "camera_link": self.spec.camera_link_name if self.spec is not None else None,
            "camera_fov": self.WRIST_CAMERA_FOV,
            "tool_links": self._tool_link_names(),
            "table_top": TABLE_TOP,
            "gripper_max_opening": self.gripper_max_opening,
            "head": self.head.describe(),
            "bodies": bodies,
        }

    def link_poses(self) -> Dict[str, List[List[float]]]:
        """World pose ``[x, y, z, qx, qy, qz, qw]`` of every link frame, per body.

        Keys are body ids (as strings); each list starts with the base link and
        then follows the link order of :meth:`describe_scene`.
        """
        self._require_connected()
        out: Dict[str, List[List[float]]] = {}
        for body, name, kind in self._scene_bodies():
            pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=self.cid)
            # The base pose is reported at the centre of mass; shift to the link frame.
            thing = self.things.get(name) if kind == "object" else None
            if thing is not None:
                inv_pos, inv_orn = thing.origin_from_com
            else:
                dyn = p.getDynamicsInfo(body, -1, physicsClientId=self.cid)
                inv_pos, inv_orn = p.invertTransform(dyn[3], dyn[4])
            pos, orn = p.multiplyTransforms(pos, orn, inv_pos, inv_orn)
            poses = [[round(float(v), 5) for v in tuple(pos) + tuple(orn)]]
            n = p.getNumJoints(body, physicsClientId=self.cid)
            if n:
                for st in p.getLinkStates(body, list(range(n)), physicsClientId=self.cid):
                    poses.append([round(float(v), 5) for v in tuple(st[4]) + tuple(st[5])])
            out[str(int(body))] = poses
        return out

    # ---------- observations ----------
    def _get_joint_positions(self) -> np.ndarray:
        states = p.getJointStates(self.robot_id, self.joint_indices, physicsClientId=self.cid)
        return np.array([s[0] for s in states], dtype=np.float32)

    def _get_joint_velocities(self) -> np.ndarray:
        states = p.getJointStates(self.robot_id, self.joint_indices, physicsClientId=self.cid)
        return np.array([s[1] for s in states], dtype=np.float32)

    def _get_ee_pose(self):
        ls = p.getLinkState(
            self.robot_id,
            self.ee_link_index,
            computeForwardKinematics=True,
            physicsClientId=self.cid,
        )
        pos = np.array(ls[4], dtype=np.float32)
        orn = np.array(ls[5], dtype=np.float32)
        return pos, orn

    def _get_cube_pos(self):
        """Pose of the object the ``cube_*`` observations describe: the stock cube, or a scenario's focus."""
        if self.focus is not None:
            pos, orn = self.object_pose(self.focus)
            return pos.astype(np.float32), orn.astype(np.float32)
        if self.cube_id is None:
            return np.zeros(3, dtype=np.float32), np.array(IDENTITY, dtype=np.float32)
        pos, orn = p.getBasePositionAndOrientation(self.cube_id, physicsClientId=self.cid)
        return np.array(pos, dtype=np.float32), np.array(orn, dtype=np.float32)

    def _get_obs(self) -> Dict[str, Any]:
        jp = self._get_joint_positions()
        jv = self._get_joint_velocities()
        ee_pos, ee_orn = self._get_ee_pose()
        cube_pos, cube_orn = self._get_cube_pos()

        return {
            "t": self._t,
            "time": self._steps * float(self.config.timestep),
            "joint_positions": jp,
            "joint_velocities": jv,
            # Pose of the tool centre point: the middle of the grasp, between
            # the finger pads. +Z points out of the gripper.
            "ee_position": ee_pos,
            "ee_orientation": ee_orn,
            "cube_position": cube_pos,
            "cube_orientation": cube_orn,
            "gripper": float(self.gripper),                    # commanded, 1 = open (tool off)
            "gripper_opening": self.gripper_opening(),         # measured, metres
            # Is the head holding something right now, and what? Measured, for
            # every head: a pinch, a vacuum seal, or steel on the magnet.
            "grasped": bool(self.grasped),
            "grasped_object": self.grasped_object,
            "grip_force": float(self.grip_force),
            "tool": self.head.state(self),
            "objects": {name: self.get_object_position(name) for name in self.objects},
            "object_orientations": {name: self.get_object_orientation(name) for name in self.objects},
            # Fixtures: {"cabinet": {"slide": 0.14}}. Metres for a slide, radians for a hinge.
            "joints": {name: joint_values(self.cid, t) for name, t in self.things.items() if t.joints},
            "goals": self.scenario.goal_status(self),
            "target_position": (
                self.target_position if self.target_position is not None else None
            ),
            "target_yaw": float(self.target_yaw),
        }

    # ---------- kinematics ----------
    def _branch_filter(self, elbow: str, wrist: str):
        """Predicate on a joint vector for the requested elbow/wrist posture."""
        rules = []
        spec = self.spec
        if spec is not None and spec.elbow_up is not None and elbow in ("up", "down"):
            idx, threshold, side = spec.elbow_up
            rules.append((idx, threshold, (side == "greater") == (elbow == "up")))
        if spec is not None and spec.wrist_normal is not None and wrist in ("normal", "flip"):
            idx, threshold, side = spec.wrist_normal
            rules.append((idx, threshold, (side == "greater") == (wrist == "normal")))
        if not rules:
            return None

        def accept(q: np.ndarray) -> bool:
            return all((q[i] > th) == greater for i, th, greater in rules)

        return accept

    def solve_ik(
        self,
        target_pos: Sequence[float],
        target_orn: Optional[Sequence[float]] = None,
        elbow: str = "auto",          # auto | down | up
        wrist: str = "auto",          # auto | normal | flip
        start: Optional[Sequence[float]] = None,
        retry: bool = True,
    ) -> IKResult:
        """Inverse kinematics with a verdict.

        Returns an :class:`~robotsim.kinematics.IKResult`: ``joints`` (always
        usable as a motor target), ``reachable``, and the remaining
        ``position_error`` / ``orientation_error``. An unreachable pose gives
        the closest pose the arm can make.

        ``target_pos`` and ``target_orn`` (quaternion x, y, z, w) are the world
        pose of the tool centre point. Leave the orientation out to keep the
        tool's current one. The search starts from ``start`` (default: where
        the arm is now), so consecutive calls along a path give a continuous
        motion. With ``retry=False`` the solver never falls back to another arm
        posture: use it while tracking a path, where a jump would be worse than
        stopping at the edge of reach.
        """
        self._require_connected()
        if self.robot_id is None or self.chain is None:
            raise RuntimeError("Robot is not loaded. Call reset() first.")

        if target_orn is None:
            _, target_orn = self._get_ee_pose()
        pos = self._base_rot.T @ (np.asarray(target_pos, dtype=np.float64).reshape(3) - self._base_pos)
        rot = self._base_rot.T @ quat_to_matrix(target_orn)

        if start is None:
            states = p.getJointStates(self.robot_id, self.joint_indices, physicsClientId=self.cid)
            q0 = np.array([s[0] for s in states], dtype=np.float64)
        else:
            q0 = np.asarray(start, dtype=np.float64)
        return self.chain.ik(pos, rot, q0, seeds=None if retry else (),
                             accept=self._branch_filter(elbow, wrist))

    def ik(
        self,
        target_pos: np.ndarray,
        target_orn: Optional[np.ndarray] = None,
        elbow: str = "auto",          # auto | down | up
        wrist: str = "auto",          # auto | normal | flip
    ) -> np.ndarray:
        """Joint angles that put the tool centre point at a world pose.

        The agent-facing shortcut for :meth:`solve_ik`: it returns only the
        joint vector (the closest pose if the target is out of reach).
        """
        return self.solve_ik(target_pos, target_orn, elbow=elbow, wrist=wrist).joints.astype(np.float32)

    def fk(self, joints: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """World position and quaternion (x, y, z, w) of the tool centre point for a joint vector."""
        if self.chain is None:
            raise RuntimeError("Robot is not loaded. Call reset() first.")
        pos, rot = self.chain.fk(joints)
        return self._base_pos + self._base_rot @ pos, matrix_to_quat(self._base_rot @ rot)

    def _swapped_head(self) -> Optional[Head]:
        """The mounted head, if it is not the one the task calls for."""
        design = self.scenario.robot_design()
        own = make_head(design.head if design is not None else "gripper").key
        return self.head if self.head.key != own else None

    def autopilot(self) -> Tuple[bool, str]:
        """Can the task's autopilot run with the robot as it is now? ``(yes or no, why not)``."""
        return self.scenario.autopilot(self._swapped_head())

    def make_controller(self, **kwargs):
        """The task's autopilot for the robot as it is now, or None if there is none."""
        if not self.autopilot()[0]:
            return None
        swapped = self._swapped_head()
        if swapped is not None:
            kwargs["head"] = swapped
        return self.scenario.make_controller(**kwargs)

    def tools(self) -> Dict[str, Any]:
        """The helper functions handed to agents as ``info["tools"]``.

        ``autopilot()`` makes a new controller for the task at hand, with
        ``step(obs, ik) -> (joint_targets, gripper)``. It returns None when
        the task has no autopilot for the head that is mounted.
        """
        return {"ik": self.ik, "solve_ik": self.solve_ik, "fk": self.fk, "autopilot": self.make_controller}

    def objects_info(self) -> Dict[str, Dict[str, Any]]:
        """What each thing in the world is: its type, material, mass, size, and whether it is fixed in place."""
        keys = ("category", "type", "title", "material", "mass", "size", "static")
        return {body["name"]: {k: body.get(k) for k in keys}
                for body in self.describe_scene()["bodies"] if body["kind"] == "object"}

    def agent_info(self, seed: int) -> Dict[str, Any]:
        """What an agent is told when an episode starts (``info`` in ``Agent.reset``)."""
        return {
            "seed": int(seed),
            "scenario": self.scenario.key,
            "robot_key": self.config.robot_key,
            "task": self.scenario.instruction,
            "goals": [str(g.get("text", "")) for g in self.scenario.goal_status(self)],
            "objects": self.objects_info(),
            "tools": self.tools(),
            "robot": self.robot_info(),
        }

    def robot_info(self) -> Dict[str, Any]:
        """Facts about the loaded robot that controllers and UIs need."""
        names = self.chain.joint_names if self.chain is not None else []
        return {
            "home_joint_positions": [float(v) for v in self.home_joints],
            "gripper_max_opening": self.gripper_max_opening,
            "table_top": TABLE_TOP,
            "control_dt": self.control_dt,
            "arm": self.spec.key if self.spec is not None else None,
            "head": self.head.describe(),
            # How close to a surface the tool centre point may be taken with this head (m).
            "tool_floor": float(self.head.floor),
            "joints": [
                {"name": name, "lower": float(lo), "upper": float(hi), "max_torque": float(force),
                 "max_speed": float(speed)}
                for name, lo, hi, force, speed in zip(names, self.joint_lower, self.joint_upper,
                                                      self.joint_forces, self.joint_velocities_max)
            ],
        }

    def _arm_kg(self, q: Sequence[float]) -> Tuple[float, Optional[str]]:
        """The heaviest load the joint torques hold still at the tool centre point in one pose, and the joint
        that gives out first. Zero when the motors cannot even hold the arm itself there."""
        g = float(np.linalg.norm(self.gravity))
        q = np.asarray(q, dtype=np.float64)
        movable = []
        for j in range(p.getNumJoints(self.robot_id, physicsClientId=self.cid)):
            if p.getJointInfo(self.robot_id, j, physicsClientId=self.cid)[2] != p.JOINT_FIXED:
                movable.append(j)
        current = {j: float(p.getJointState(self.robot_id, j, physicsClientId=self.cid)[0]) for j in movable}
        for idx, value in zip(self.joint_indices, q):
            current[idx] = float(value)
        zeros = [0.0] * len(movable)
        hold = p.calculateInverseDynamics(self.robot_id, [current[j] for j in movable], zeros, zeros,
                                          physicsClientId=self.cid)
        hold_by_joint = dict(zip(movable, hold))
        # A load at the tool pulls with its weight; each joint feels J^T times that.
        jac = self.chain.jacobian(q)[:3, :]
        pull = self._base_rot.T @ (np.asarray(self.gravity, dtype=np.float64) / (g or 1.0))
        per_kg = -(jac.T @ pull) * g                         # torque to hold 1 kg, per joint
        arm_kg = float("inf")
        weakest = None
        for i, idx in enumerate(self.joint_indices):
            limit = float(self.joint_forces[i])
            base = float(hold_by_joint.get(idx, 0.0))
            slope = float(per_kg[i])
            if abs(base) > limit and (weakest is None or arm_kg > 0.0):
                arm_kg, weakest = 0.0, self.chain.joint_names[i]     # it cannot hold the arm itself
            if abs(slope) < 1e-9:
                continue
            room = (limit - base) / slope if slope > 0 else (-limit - base) / slope
            if room < arm_kg:
                arm_kg, weakest = max(0.0, room), self.chain.joint_names[i]
        return arm_kg, weakest

    def arm_payload_at(self, x: float, y: float, low: float, high: float) -> Tuple[Optional[float], Optional[str]]:
        """What the arm's motors hold still at the tool on the way straight up from ``low`` to ``high`` over
        ``(x, y)``, tool pointing down: ``(kg, the joint that gives out first)``.

        The least over that stretch, since a load picked up there passes through all of it.
        ``(None, None)`` when the motors are not what limits it, or the arm does not reach.
        """
        self._require_connected()
        if self.robot_id is None or self.chain is None:
            raise RuntimeError("Robot is not loaded. Call reset() first.")
        least: Optional[float] = None
        joint: Optional[str] = None
        steps = max(1, int(math.ceil((float(high) - float(low)) / 0.04)))
        for i in range(steps + 1):
            z = float(low) + (float(high) - float(low)) * i / steps
            found = self.solve_ik([float(x), float(y), z], _DOWN, start=self.home_joints)
            if not found.reachable:
                continue
            kg, name = self._arm_kg(found.joints.astype(np.float64))
            if np.isfinite(kg) and (least is None or kg < least):
                least, joint = float(kg), name
        return least, joint

    def payload(self, position: Optional[Sequence[float]] = None) -> Dict[str, Any]:
        """What this design can carry, worked out from its motors and its head.

        ``arm_kg`` is the heaviest load the joint torques can hold still at
        the tool centre point, with the tool pointing down at ``position``
        (default: where it rests). ``arm_kg_least`` is the same at the far
        edge of where the arm works, stretched out and low, where it does
        worst. ``head_kg`` is what the head can hang on to: the friction of
        the pads for a gripper (on a surface as grippy as the pads), the seal
        for a suction cup, the pull for a magnet. The smaller of ``arm_kg``
        and ``head_kg`` is ``kg``; ``limited_by`` says which it is.
        """
        self._require_connected()
        if self.robot_id is None or self.chain is None:
            raise RuntimeError("Robot is not loaded. Call reset() first.")
        g = float(np.linalg.norm(self.gravity))
        if position is None:
            q = np.asarray(self.home_joints, dtype=np.float64)
        else:
            q = self.solve_ik(position, _DOWN, start=self.home_joints).joints.astype(np.float64)
        arm_kg, weakest = self._arm_kg(q)
        # The arm does worst stretched out and low: the same at the far edges of where it works.
        least, least_at = arm_kg, None
        for x, y in _FAR_REACH:
            for z in (TABLE_TOP + 0.05, TABLE_TOP + 0.25):
                found = self.solve_ik([x, y, z], _DOWN, start=self.home_joints)
                if not found.reachable:
                    continue
                kg, _joint = self._arm_kg(found.joints.astype(np.float64))
                if kg < least:
                    least, least_at = kg, [x, y, round(z, 3)]
        head_kg: Optional[float] = None
        how = ""
        force: Optional[float] = None
        examples: List[Dict[str, Any]] = []
        if self.head.key == "gripper" and g > 0:
            pad = p.getDynamicsInfo(self.robot_id, self.finger_indices[0], physicsClientId=self.cid)[1] \
                if self.finger_indices else 1.0
            force = float(self._grip_force)
            # Friction carries the load: two pads, each pressing with the grip force.
            # What that holds depends on the surface, so say it for two real ones.
            for key in ("plastic", "rubber"):
                material = get_material(key)
                examples.append({"of": material.title.lower(),
                                 "kg": round(2.0 * force * float(pad) * material.friction / g, 3)})
            head_kg = examples[0]["kg"]
            how = "two pads pressing with %.0f N each on plastic; grippier surfaces hold more" % force
        elif self.head.key == "suction" and g > 0:
            force = float(self.head.params["force"])
            head_kg = force / g
            examples.append({"of": "a smooth, airtight surface", "kg": round(head_kg, 3)})
            how = "a perfect seal; rough or porous materials hold less"
        elif self.head.key == "magnet" and g > 0:
            force = float(self.head.params["force"])
            head_kg = force / MagnetHead.MARGIN / g
            examples.append({"of": "steel flat on its face", "kg": round(head_kg, 3)})
            how = "steel flat against the face"
        limits = [(arm_kg, "arm")] + ([(head_kg, "head")] if head_kg is not None else [])
        kg, by = min(limits, key=lambda kv: kv[0])
        return {
            "kg": round(float(kg), 3) if np.isfinite(kg) else None,
            "limited_by": by if self.head.holds else "arm",
            "arm_kg": round(float(arm_kg), 3) if np.isfinite(arm_kg) else None,
            "arm_kg_least": round(float(least), 3) if np.isfinite(least) else None,
            "arm_kg_least_at": least_at,
            "weakest_joint": weakest,
            "head_kg": round(float(head_kg), 3) if head_kg is not None else None,
            "head_basis": how,
            "head_force": round(force, 3) if force is not None else None,
            "examples": examples,
            "holds": bool(self.head.holds),
        }

    def world_info(self) -> Dict[str, Any]:
        """What is in the scene, as facts a planner can work with (plain data).

        Positions are where each thing's origin (the middle of its bounding
        box) is now. Sizes are its bounding box, lying the way it was made.
        """
        self._require_connected()
        self._own_materials()
        things: List[Dict[str, Any]] = []
        for name in self.objects:
            pos, orn = self.object_pose(name)
            thing = self.things.get(name)
            entry: Dict[str, Any] = {
                "name": name,
                "position": [round(float(v), 4) for v in pos],
                "orientation": [round(float(v), 5) for v in orn],
            }
            if thing is None:
                entry.update(type="box", title=name.capitalize(), kind="object", material="plain",
                             mass=round(self.mass_of(name), 4), fixed=False)
                things.append(entry)
                continue
            plan = thing.plan
            entry.update(
                type=plan.type, title=plan.title or plan.type, kind=plan.kind, material=plan.material,
                mass=round(float(thing.mass), 4), fixed=bool(plan.static),
                size=[round(float(v), 4) for v in plan.size()],
            )
            if plan.grasps:
                entry["grasps"] = [
                    {"position": [round(float(v), 4) for v in g.position], "axis": list(g.axis),
                     "width": round(float(g.width), 4), **({"part": g.part} if g.part else {}),
                     **({"label": g.label} if g.label else {})}
                    for g in plan.grasps
                ]
            if plan.cavity is not None:
                entry["inside"] = {
                    "low": [round(float(v), 4) for v in plan.cavity.low],
                    "high": [round(float(v), 4) for v in plan.cavity.high],
                    "open_top": bool(plan.cavity.open_top),
                    **({"part": plan.cavity.part} if plan.cavity.part else {}),
                }
            if plan.top is not None:
                entry["top"] = round(float(plan.top), 4)
            if thing.joints:
                values = joint_values(self.cid, thing)
                entry["joints"] = {
                    part.joint.name: {
                        "kind": "slide" if part.joint.kind == "prismatic" else "hinge",
                        "value": round(values[part.joint.name], 4),
                        "lower": round(float(part.joint.lower), 4), "upper": round(float(part.joint.upper), 4),
                        "states": {k: round(float(v), 4) for k, v in part.joint.states.items()},
                        "part": part.name,
                    }
                    for part in plan.parts
                }
            if plan.features:
                entry["features"] = plan.features
            things.append(entry)
        surface = getattr(self.scenario, "table_material", None)
        return {
            "gravity": [float(v) for v in self.gravity],
            "table": {
                "top": TABLE_TOP,
                "material": get_material(surface).key if surface else "plain",
                "x": [-0.30, 1.20], "y": [-0.60, 0.60],
            },
            "workspace": {"x": list(Scenario.WORKSPACE[:2]), "y": list(Scenario.WORKSPACE[2:])},
            "things": things,
            "seams": self.welds.summary(self),
        }
