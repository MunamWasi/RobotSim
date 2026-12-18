from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np
import pybullet as p

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .env import RobotEnv

# Heights, in metres.
TABLE_TOP = 0.42
CUBE = 0.08                      # edge length of the task cubes
REST_Z = TABLE_TOP + CUBE / 2    # centre of a cube resting on the table


def _norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


class Scenario:
    """A task definition: what to spawn beyond the robot+cube, and how to score it.

    The env always spawns a table + cube and owns the PyBullet handles. A
    scenario adds any extra props in ``setup`` and defines the reward/termination
    in ``reward_done``. This is the seam to grow into "scenario packs".
    """

    key: str = "base"
    display_name: str = "Base"
    uses_gripper: bool = False
    max_steps: int = 2000
    # Plain-language task statement, handed to agents as info["task"].
    instruction: str = ""

    # Where objects and goals are laid out on the table: (x_lo, x_hi, y_lo, y_hi).
    # Every bundled robot can reach this whole box with the gripper pointing
    # straight down, from the table up to a two-cube stack plus carrying height
    # (tests/test_kinematics.py checks that), so a seed gives the same, solvable
    # layout whichever robot is loaded.
    WORKSPACE: Tuple[float, float, float, float] = (0.36, 0.66, -0.24, 0.24)
    # Objects are dropped at a random heading, so a grasp has to line up with them.
    random_yaw: bool = True

    # Where Studio lists it, and a sentence about what it shows.
    group: str = "Basics"
    description: str = ""
    # The stock tasks are built around one orange cube, which the env spawns for them.
    spawns_cube: bool = True
    # What the table top is made of (a material name). None is the table the
    # stock tasks were tuned on: medium grip, and nothing bounces on it.
    table_material: Optional[str] = None
    # Gravity as (x, y, z) in m/s^2. None: EnvConfig.gravity.
    gravity: Optional[Tuple[float, float, float]] = None
    # Seconds of physics after setup and before the episode starts, so that
    # what was put down has come to rest.
    settle_time: float = 0.0
    # The object the cube_* observations describe. None: the stock cube.
    focus: Optional[str] = None
    # What to call an object when its name alone would mislead ("base" next to a robot's base).
    labels: Dict[str, str] = {}

    def fresh(self) -> "Scenario":
        """The scenario to run one episode with.

        The stock tasks keep nothing between episodes, so they are their own
        fresh copy. A scenario that does (what it spawned, how long a goal has
        held) returns a new one.
        """
        return self

    def robot_design(self):
        """The robot this task calls for (a ``robotsim.design.RobotDesign``), or None for the one that is loaded."""
        return None

    def goal_status(self, env: "RobotEnv") -> List[Dict[str, Any]]:
        """What has to be true for the task to be done, one line each, with whether it is true now."""
        return []

    def sample_xy(self, rng: np.random.Generator) -> Tuple[float, float]:
        x_lo, x_hi, y_lo, y_hi = self.WORKSPACE
        return float(rng.uniform(x_lo, x_hi)), float(rng.uniform(y_lo, y_hi))

    def sample_yaw(self, rng: np.random.Generator) -> float:
        # A cube looks the same every quarter turn, so +-45 degrees covers every case.
        return float(rng.uniform(-math.pi / 4, math.pi / 4)) if self.random_yaw else 0.0

    def sample_xy_away_from(self, rng: np.random.Generator, x: float, y: float,
                            min_dist: float = 0.18) -> Tuple[float, float]:
        """A spot in the workspace at least ``min_dist`` from (x, y)."""
        tx, ty = x, y
        for _ in range(200):
            tx, ty = self.sample_xy(rng)
            if math.hypot(tx - x, ty - y) >= min_dist:
                break
        return tx, ty

    def setup(self, env: "RobotEnv", rng: np.random.Generator) -> None:
        """Spawn task-specific bodies. Called after the cube exists."""

    def reward_done(self, env: "RobotEnv", obs: Dict[str, Any], t: int) -> Tuple[float, bool, Dict[str, Any]]:
        raise NotImplementedError

    def make_controller(self, **kwargs):
        """The scripted solution for this task (what Studio calls the autopilot).

        Returns an object with ``step(obs, ik) -> (joint_targets, gripper)`` and
        a ``phase`` attribute, or ``None`` if the task has no scripted solution.
        """
        return None

    @property
    def has_autopilot(self) -> bool:
        return type(self).make_controller is not Scenario.make_controller

    def autopilot(self, head: Any = None) -> Tuple[bool, str]:
        """Can this task's autopilot run, with ``head`` mounted in place of the task's own? ``(yes or no, why not)``."""
        if not self.has_autopilot:
            return False, "this task has no autopilot"
        if head is not None:
            return False, "this task's autopilot is written for the gripper"
        return True, ""


class ReachCube(Scenario):
    key = "reach_cube_v0"
    display_name = "Reach the cube"
    description = "Bring the open gripper down around the cube. Nothing is picked up: the fingers only have to straddle it."
    instruction = (
        "Bring the open gripper down around the object named 'cube', lined up with its sides, "
        "until the tool centre point (the middle of the grasp) is within 2 cm of the cube's centre."
    )
    uses_gripper = False
    max_steps = 2000

    # Distance from the tool centre point to the cube centre. The fingers have
    # to straddle the cube to get this close: hovering above it does not count.
    reach_tol: float = 0.02

    def reward_done(self, env: "RobotEnv", obs: Dict[str, Any], t: int):
        ee = np.asarray(obs["ee_position"], dtype=np.float32)
        cube = np.asarray(obs["cube_position"], dtype=np.float32)
        dist = _norm(ee - cube)
        reward = -dist
        success = dist < self.reach_tol
        done = success or t >= self.max_steps
        return reward, done, {"dist_to_cube": dist, "success": bool(success)}

    def make_controller(self, **kwargs):
        from .controllers import ReachController
        return ReachController(**kwargs)


class PickPlace(Scenario):
    key = "pick_place_v0"
    display_name = "Pick and place"
    description = "Pick the cube up and set it down on the goal mark."
    instruction = (
        "Pick up the object named 'cube' and put it down so its center rests at the "
        "goal position on the table, then let go."
    )
    uses_gripper = True
    max_steps = 5000

    # The cube must end up inside the 14 cm pad: at most 3 cm off centre.
    place_xy_tol: float = 0.03
    rest_z_max: float = REST_Z + 0.01
    still_speed: float = 0.05

    def setup(self, env: "RobotEnv", rng: np.random.Generator) -> None:
        cube = env.get_object_position("cube")
        tx, ty = self.sample_xy_away_from(rng, float(cube[0]), float(cube[1]))

        # A thin decal on the table top: the cube rests on the table, not the pad.
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.07, 0.07, 0.001],
            rgbaColor=[0.93, 0.93, 0.91, 1.0],
            physicsClientId=env.cid,
        )
        # Visual-only marker (no collision) so it never blocks the arm or cube.
        env.target_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis,
            basePosition=[tx, ty, TABLE_TOP + 0.001],
            physicsClientId=env.cid,
        )
        env.target_position = np.array([tx, ty, REST_Z], dtype=np.float32)
        env.target_yaw = 0.0

    def reward_done(self, env: "RobotEnv", obs: Dict[str, Any], t: int):
        ee = np.asarray(obs["ee_position"], dtype=np.float32)
        cube = np.asarray(obs["cube_position"], dtype=np.float32)
        target = np.asarray(env.target_position, dtype=np.float32)

        horiz = float(np.hypot(cube[0] - target[0], cube[1] - target[1]))

        if env.grasped:
            # Carrying: reward getting the cube above the pad.
            above = target + np.array([0.0, 0.0, 0.12], dtype=np.float32)
            reward = -_norm(cube - above)
        elif not env._grasped_ever:
            # Approach: reward getting the gripper to the cube.
            reward = -_norm(ee - cube)
        else:
            # Released somewhere: reward closing the gap to the pad.
            reward = -horiz

        vel, _ang = p.getBaseVelocity(env.cube_id, physicsClientId=env.cid)
        still = _norm(np.asarray(vel, dtype=np.float32)) < self.still_speed
        resting = float(cube[2]) < self.rest_z_max
        placed = (
            (not env.grasped) and env._grasped_ever
            and horiz < self.place_xy_tol and resting and still
        )
        done = placed or t >= self.max_steps

        info = {
            "dist_to_cube": _norm(ee - cube),
            "dist_cube_target": horiz,
            "grasped": bool(env.grasped),
            "placed": bool(placed),
            "success": bool(placed),
        }
        return reward, done, info

    def make_controller(self, **kwargs):
        from .controllers import PickPlaceController
        return PickPlaceController(**kwargs)


class StackCubes(Scenario):
    """Pick up the orange cube and stack it on top of the grey base cube."""

    key = "stack_v0"
    display_name = "Stack two cubes"
    labels = {"base": "dark cube"}
    description = "Pick the orange cube up and stack it on the dark one."
    instruction = (
        "Stack the object named 'cube' on top of the object named 'base', then let go."
    )
    uses_gripper = True
    max_steps = 5000

    CUBE = CUBE               # cube edge length
    stack_xy_tol: float = 0.03
    stack_z_tol: float = 0.015
    still_speed: float = 0.05

    def setup(self, env: "RobotEnv", rng: np.random.Generator) -> None:
        cube = env.get_object_position("cube")
        bx, by = self.sample_xy_away_from(rng, float(cube[0]), float(cube[1]))
        yaw = self.sample_yaw(rng)
        # Heavier base so a slightly rough placement doesn't shove it around.
        env.add_box("base", [bx, by, REST_Z], rgba=(0.3, 0.31, 0.33, 1.0), mass=0.5, yaw=yaw)
        env.target_position = np.array([bx, by, REST_Z + self.CUBE], dtype=np.float32)
        env.target_yaw = yaw

    def reward_done(self, env: "RobotEnv", obs: Dict[str, Any], t: int):
        from .controllers import flat_yaw

        ee = np.asarray(obs["ee_position"], dtype=np.float32)
        cube = np.asarray(obs["cube_position"], dtype=np.float32)
        base = env.get_object_position("base")
        # Track the base in case it gets nudged.
        target = base + np.array([0.0, 0.0, self.CUBE], dtype=np.float32)
        env.target_position = target
        env.target_yaw = flat_yaw(env.get_object_orientation("base"))

        horiz = float(np.hypot(cube[0] - target[0], cube[1] - target[1]))
        dz = float(cube[2] - target[2])

        if env.grasped and env.grasped_object == "cube":
            reward = -_norm(cube - (target + np.array([0.0, 0.0, 0.10], dtype=np.float32)))
        elif not env._grasped_ever:
            reward = -_norm(ee - cube)
        else:
            reward = -_norm(cube - target)

        vel, _ang = p.getBaseVelocity(env.cube_id, physicsClientId=env.cid)
        still = _norm(np.asarray(vel, dtype=np.float32)) < self.still_speed
        stacked = (
            (not env.grasped) and env._grasped_ever
            and horiz < self.stack_xy_tol and abs(dz) < self.stack_z_tol and still
        )
        done = stacked or t >= self.max_steps
        info = {
            "dist_to_cube": _norm(ee - cube),
            "dist_cube_target": horiz,
            "height_error": dz,
            "grasped": bool(env.grasped),
            "stacked": bool(stacked),
            "success": bool(stacked),
        }
        return reward, done, info

    def make_controller(self, **kwargs):
        from .controllers import PickPlaceController
        return PickPlaceController(**kwargs)


_REGISTRY: Dict[str, Scenario] = {
    s.key: s for s in (ReachCube(), PickPlace(), StackCubes())
}


def register_scenario(scenario: Scenario, replace: bool = False) -> Scenario:
    """Add a scenario to the registry so every tool (runner, bench, daemon, UI) sees it.

        class MyTask(Scenario):
            key = "my_task_v0"
            ...
        register_scenario(MyTask())
    """
    if not scenario.key or scenario.key == "base":
        raise ValueError("Scenario needs a unique `key`")
    if scenario.key in _REGISTRY and not replace:
        raise ValueError(f"Scenario '{scenario.key}' is already registered (pass replace=True)")
    _REGISTRY[scenario.key] = scenario
    return scenario


# Other ways to find a scenario by name (a file on disk, the bundled library).
# Each takes the name and returns a Scenario or None. See robotsim.build.
_RESOLVERS: List[Callable[[str], Optional[Scenario]]] = []


def add_scenario_resolver(resolver: Callable[[str], Optional[Scenario]]) -> None:
    if resolver not in _RESOLVERS:
        _RESOLVERS.append(resolver)


# Other places that scenarios are listed from (the bundled library). Each returns Scenarios.
_LISTERS: List[Callable[[], List[Scenario]]] = []


def add_scenario_lister(lister: Callable[[], List[Scenario]]) -> None:
    if lister not in _LISTERS:
        _LISTERS.append(lister)


def _load_library() -> None:
    """Scenario files and the bundled library register themselves when their module loads."""
    from . import build  # noqa: F401


def make_scenario(key: Any) -> Scenario:
    """The scenario for a key, a scenario file, or a Scenario that is passed straight through."""
    if isinstance(key, Scenario):
        return key
    _load_library()
    if key in _REGISTRY:
        return _REGISTRY[key]
    for resolver in _RESOLVERS:
        found = resolver(str(key))
        if found is not None:
            return found
    known = ", ".join(s.key for s in all_scenarios())
    raise KeyError(f"Unknown scenario '{key}'. Known: {known}. A scenario file is given by its path, "
                   f"and one in the scenarios folder as my/<name>.")


def scenario_key(scenario: Any) -> str:
    return scenario.key if isinstance(scenario, Scenario) else str(scenario)


def describe_scenario(s: Scenario) -> Dict[str, Any]:
    """A scenario as a list shows it. One made from a file also says what its goals and rules are."""
    design = s.robot_design()
    out = {
        "key": s.key, "display_name": s.display_name, "uses_gripper": s.uses_gripper,
        "instruction": s.instruction, "max_steps": s.max_steps,
        "autopilot": s.has_autopilot,
        "group": s.group, "description": s.description,
        "head": design.head if design is not None else "gripper",
        "arm": design.arm if design is not None else None,
    }
    more = getattr(s, "describe", None)
    if callable(more):
        told = more()
        out.update({k: told[k] for k in ("goals", "rules", "objects", "time_limit", "file") if k in told})
    return out


def all_scenarios() -> List[Scenario]:
    """Every scenario that can be run by key: the registered ones, then the bundled library."""
    _load_library()
    found = list(_REGISTRY.values())
    for lister in _LISTERS:
        found.extend(s for s in lister() if s.key not in _REGISTRY)
    return found


def list_scenarios() -> List[Dict[str, Any]]:
    return [describe_scenario(s) for s in all_scenarios()]
