"""Scripted controllers and the small math helpers they share.

Everything here is written against the *public* agent interface (an ``obs``
dict plus the ``ik`` tool), so the same controller drives Studio's autopilot,
the example agents, the motion primitives and the headless tests.

How the motions are built:

* The gripper works top-down. Its pose is a position plus one angle, the yaw
  of the finger axis; :func:`top_down_quat` turns that into a quaternion.
* A :class:`PoseServo` walks a setpoint toward the goal in a straight line with
  limited speed and acceleration. Inverse kinematics is solved for that
  setpoint on every tick, so the tool travels in straight lines instead of
  swinging through whatever arc the joints happen to make.
* Grasping is physical: the controller lines the fingers up with two opposite
  faces of the object, lowers them around it, closes, and only lifts once the
  env reports that both fingers are actually squeezing the object.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from .kinematics import matrix_to_quat, quat_to_matrix


def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return v
    return v / n


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> quaternion (x, y, z, w)."""
    return matrix_to_quat(np.asarray(R, dtype=np.float64)).astype(np.float32)


def aim_quat(
    from_pos: np.ndarray, to_pos: np.ndarray, prev_x: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Quaternion pointing tool +Z from ``from_pos`` toward ``to_pos``.

    Returns ``(quat, x_axis)``; pass ``x_axis`` back in as ``prev_x`` on the next
    call to avoid 180 degree roll flips between consecutive solutions.
    """
    z_axis = normalize(np.asarray(to_pos, dtype=np.float32) - np.asarray(from_pos, dtype=np.float32))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(up, z_axis))) > 0.95:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    x_axis = normalize(np.cross(up, z_axis))
    y_axis = normalize(np.cross(z_axis, x_axis))

    if prev_x is not None and float(np.dot(x_axis, prev_x)) < 0.0:
        x_axis = -x_axis
        y_axis = -y_axis

    R = np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)
    return rotmat_to_quat(R), x_axis


# ----------------------------------------------------------- top-down poses --
def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def top_down_quat(yaw: float = 0.0) -> np.ndarray:
    """Quaternion (x, y, z, w) for a gripper pointing straight down.

    ``yaw`` is the heading of the finger axis (tool +X) about world +Z; at
    ``yaw = 0`` the fingers close along world X.
    """
    half = 0.5 * float(yaw)
    # Rz(yaw) * Rx(pi)
    return np.array([math.cos(half), math.sin(half), 0.0, 0.0], dtype=np.float32)


def tool_yaw(quat) -> float:
    """Heading of the finger axis (tool +X) about world +Z."""
    R = quat_to_matrix(quat)
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def flat_yaw(quat) -> float:
    """Heading of a box resting on a face: the direction of its most level side."""
    R = quat_to_matrix(quat)
    i = int(np.argmin(np.abs(R[2, :])))
    return math.atan2(float(R[1, i]), float(R[0, i]))


def nearest_grasp_yaw(object_yaw: float, reference_yaw: float, symmetry: float = math.pi / 2) -> float:
    """The finger heading that lines up with a box and needs the least turning.

    A cube can be grasped across either pair of faces, so every quarter turn
    of ``object_yaw`` is equally good; pick the one closest to ``reference_yaw``.
    """
    k = round((reference_yaw - object_yaw) / symmetry)
    return object_yaw + k * symmetry


def _slerp_toward(q: np.ndarray, goal: np.ndarray, max_angle: float) -> np.ndarray:
    """Rotate unit quaternion ``q`` toward ``goal`` by at most ``max_angle`` radians."""
    dot = float(np.dot(q, goal))
    if dot < 0.0:
        goal, dot = -goal, -dot
    dot = min(1.0, dot)
    angle = 2.0 * math.acos(dot)
    if angle <= max_angle or angle < 1e-9:
        return goal
    f = max_angle / angle
    s = math.sin(angle / 2.0)
    out = (math.sin((1.0 - f) * angle / 2.0) * q + math.sin(f * angle / 2.0) * goal) / s
    return out / np.linalg.norm(out)


class PoseServo:
    """A pose setpoint that travels to its goal in a straight line.

    Call :meth:`step` once per control tick with the goal and the time since
    the last tick. The position moves along the line to the goal with a speed
    and acceleration limit (and brakes before arriving); the orientation turns
    at a limited rate. Feed the result to inverse kinematics.
    """

    def __init__(self, speed: float = 0.30, accel: float = 1.2, turn_speed: float = 2.0) -> None:
        self.speed = float(speed)
        self.accel = float(accel)
        self.turn_speed = float(turn_speed)
        self.pos: Optional[np.ndarray] = None
        self.quat: Optional[np.ndarray] = None
        self._v = 0.0

    @property
    def ready(self) -> bool:
        return self.pos is not None

    def reset(self, pos, quat) -> None:
        """Start from a pose, at rest (normally where the tool is right now)."""
        self.pos = np.asarray(pos, dtype=np.float64).copy()
        q = np.asarray(quat, dtype=np.float64)
        self.quat = q / np.linalg.norm(q)
        self._v = 0.0

    def step(self, goal_pos, goal_quat, dt: float, speed: Optional[float] = None
             ) -> Tuple[np.ndarray, np.ndarray]:
        goal_pos = np.asarray(goal_pos, dtype=np.float64)
        goal_quat = np.asarray(goal_quat, dtype=np.float64)
        goal_quat = goal_quat / np.linalg.norm(goal_quat)
        limit = self.speed if speed is None else float(speed)

        delta = goal_pos - self.pos
        dist = float(np.linalg.norm(delta))
        # Fastest speed from which we can still brake to a stop at the goal.
        v = min(limit, math.sqrt(2.0 * self.accel * dist), self._v + self.accel * dt)
        travel = min(dist, v * dt)
        if dist > 1e-9:
            self.pos = self.pos + delta * (travel / dist)
        self._v = v if travel < dist else 0.0

        self.quat = _slerp_toward(self.quat, goal_quat, self.turn_speed * dt)
        return self.pos.copy(), self.quat.copy()

    def distance_to(self, goal_pos) -> float:
        return float(np.linalg.norm(np.asarray(goal_pos, dtype=np.float64) - self.pos))

    def angle_to(self, goal_quat) -> float:
        g = np.asarray(goal_quat, dtype=np.float64)
        g = g / np.linalg.norm(g)
        return 2.0 * math.acos(min(1.0, abs(float(np.dot(self.quat, g)))))


IkFn = Callable[..., Any]

# The fingertips reach this far below the tool centre point, and must stay
# this far above whatever the object rests on.
FINGERTIP_BELOW_TCP = 0.025
FINGERTIP_CLEARANCE = 0.006


class _TopDownController:
    """Shared plumbing: timing, the straight-line servo and the IK call."""

    def __init__(self, elbow: str = "auto", wrist: str = "auto", object_name: str = "cube") -> None:
        self.elbow = elbow
        self.wrist = wrist
        self.object_name = object_name
        self.servo = PoseServo()
        self.phase = "approach"
        self.failed = False
        self.message = ""
        self._last_time: Optional[float] = None
        self._phase_time = 0.0
        self._settled = 0.0

    # ---- helpers ----
    def _dt(self, obs: Dict[str, Any]) -> float:
        now = obs.get("time")
        if now is None:
            return 1.0 / 240.0
        now = float(now)
        dt = 1.0 / 240.0 if self._last_time is None else now - self._last_time
        self._last_time = now
        return min(0.1, dt) if dt > 0.0 else 1.0 / 240.0

    def _advance(self, phase: str) -> None:
        self.phase = phase
        self._phase_time = 0.0
        self._settled = 0.0

    def _fail(self, message: str) -> None:
        self.failed = True
        self.message = message
        self._advance("done")

    def _object_pose(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        objects = obs.get("objects") or {}
        orientations = obs.get("object_orientations") or {}
        if self.object_name in objects:
            pos = np.asarray(objects[self.object_name], dtype=np.float64)
            quat = orientations.get(self.object_name)
        else:
            pos = np.asarray(obs["cube_position"], dtype=np.float64)
            quat = obs.get("cube_orientation")
        yaw = flat_yaw(quat) if quat is not None else 0.0
        return pos, yaw

    def _arrived(self, obs: Dict[str, Any], goal: np.ndarray, quat: np.ndarray, dt: float,
                 tol: float = 0.003, hold: float = 0.05) -> bool:
        """True once the real tool (not just the setpoint) has stayed at the goal."""
        ee = np.asarray(obs["ee_position"], dtype=np.float64)
        close = (
            self.servo.distance_to(goal) < 1e-6
            and self.servo.angle_to(quat) < 1e-4
            and float(np.linalg.norm(ee - goal)) < tol
        )
        self._settled = self._settled + dt if close else 0.0
        return self._settled >= hold

    def _command(self, ik: IkFn, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
        return np.array(ik(pos, quat, elbow=self.elbow, wrist=self.wrist), dtype=np.float32)

    def compute(self, env) -> Tuple[np.ndarray, float]:
        """Convenience wrapper for callers that hold the env (daemon, tests)."""
        return self.step(env._get_obs(), env.ik)


class ReachController(_TopDownController):
    """Bring the open gripper down around an object, lined up with its sides."""

    PHASES = ("approach", "descend", "done")

    def __init__(self, hover: float = 0.10, speed: float = 0.30, table_top: float = 0.42,
                 elbow: str = "auto", wrist: str = "auto", object_name: str = "cube") -> None:
        super().__init__(elbow=elbow, wrist=wrist, object_name=object_name)
        self.hover = float(hover)
        self.speed = float(speed)
        self.table_top = float(table_top)
        self._yaw: Optional[float] = None
        self._hold: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def step(self, obs: Dict[str, Any], ik: IkFn) -> Tuple[np.ndarray, float]:
        dt = self._dt(obs)
        self._phase_time += dt
        if not self.servo.ready:
            self.servo.reset(obs["ee_position"], obs["ee_orientation"])
        obj, obj_yaw = self._object_pose(obs)
        if self._yaw is None:
            self._yaw = nearest_grasp_yaw(obj_yaw, tool_yaw(obs["ee_orientation"]))
        quat = top_down_quat(self._yaw).astype(np.float64)
        floor = self.table_top + FINGERTIP_BELOW_TCP + FINGERTIP_CLEARANCE

        if self.phase == "approach":
            goal = obj + np.array([0.0, 0.0, self.hover])
            pos, q = self.servo.step(goal, quat, dt, self.speed)
            if self._arrived(obs, goal, quat, dt):
                self._advance("descend")
            elif self._phase_time > 8.0:
                self._fail("could not get above the object (out of reach?)")
        elif self.phase == "descend":
            goal = np.array([obj[0], obj[1], max(obj[2], floor)])
            pos, q = self.servo.step(goal, quat, dt, self.speed * 0.5)
            if self._arrived(obs, goal, quat, dt):
                self._hold = (goal, quat)
                self._advance("done")
            elif self._phase_time > 6.0:
                self._fail("could not lower the gripper around the object")
        else:
            pos, q = self._hold if self._hold is not None else (self.servo.pos, self.servo.quat)

        return self._command(ik, pos, q), 1.0


class PickPlaceController(_TopDownController):
    """Scripted pick -> carry -> place state machine.

    Moves the object named ``object_name`` so that its center ends up at
    ``obs["target_position"]`` (turned to ``obs["target_yaw"]``). The target may
    be on the table (pick & place) or on top of another object (stacking).

    ``step(obs, ik)`` returns ``(joint_targets, gripper)`` for one control tick.
    ``phase`` names the current stage; it ends at ``"done"``, with ``failed``
    and ``message`` set if the task could not be completed.
    """

    PHASES = ("approach", "descend", "grasp", "lift", "transfer", "place", "release", "retreat", "done")
    MAX_RETRIES = 2

    # Seconds each stage may take before the controller gives up on it.
    _BUDGET = {
        "approach": 8.0, "descend": 6.0, "grasp": 2.0, "lift": 6.0,
        "transfer": 10.0, "place": 6.0, "release": 2.0, "retreat": 6.0,
    }

    def __init__(
        self,
        hover: float = 0.10,
        lift: float = 0.12,
        place_clearance: float = 0.0015,
        speed: float = 0.30,
        table_top: float = 0.42,
        elbow: str = "auto",
        wrist: str = "auto",
        object_name: str = "cube",
        target: Optional[np.ndarray] = None,
        target_yaw: Optional[float] = None,
    ):
        super().__init__(elbow=elbow, wrist=wrist, object_name=object_name)
        self.hover = float(hover)              # tool height above the object before descending
        self.lift = float(lift)                # carrying height above pick-up and drop-off
        self.place_clearance = float(place_clearance)   # how far above its seat the object is released
        self.speed = float(speed)
        self.table_top = float(table_top)
        # Fixed place target; when None the scenario's obs["target_position"] is used.
        self.target = None if target is None else np.asarray(target, dtype=np.float64)
        self.target_yaw = target_yaw
        self.reset()

    def reset(self) -> None:
        self.servo = PoseServo()
        self.phase = "approach"
        self.failed = False
        self.message = ""
        self._last_time = None
        self._phase_time = 0.0
        self._settled = 0.0
        self._retries = 0
        self._yaw: Optional[float] = None            # finger heading for the current stage
        self._pick_pos: Optional[np.ndarray] = None  # where the object was picked up
        self._carry_z = 0.0
        self._hold: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._last_opening: Optional[float] = None
        self._opening_still = 0.0

    def begin_place(self, obs: Dict[str, Any]) -> None:
        """Skip the pick: start from "already holding the object" (see primitives)."""
        obj, _ = self._object_pose(obs)
        self._pick_pos = obj.copy()
        target = self.target if self.target is not None else obj
        self._carry_z = max(float(obj[2]), float(target[2]) + self.lift)
        self._yaw = tool_yaw(obs["ee_orientation"])
        self._advance("lift")

    # ---- main entry point ----
    def step(self, obs: Dict[str, Any], ik: IkFn) -> Tuple[np.ndarray, float]:
        dt = self._dt(obs)
        self._phase_time += dt
        if not self.servo.ready:
            self.servo.reset(obs["ee_position"], obs["ee_orientation"])

        ee = np.asarray(obs["ee_position"], dtype=np.float64)
        obj, obj_yaw = self._object_pose(obs)
        holding = bool(obs.get("grasped", False)) and obs.get("grasped_object", self.object_name) in (
            None, self.object_name)

        tp = obs.get("target_position")
        if self.target is not None:
            target = self.target
        elif tp is not None:
            target = np.asarray(tp, dtype=np.float64)
        elif self._pick_pos is not None:
            target = self._pick_pos       # nowhere to go: put it back
        else:
            target = obj
        goal_yaw = self.target_yaw if self.target_yaw is not None else float(obs.get("target_yaw") or 0.0)

        if self._yaw is None:
            self._yaw = nearest_grasp_yaw(obj_yaw, tool_yaw(obs["ee_orientation"]))
        floor = self.table_top + FINGERTIP_BELOW_TCP + FINGERTIP_CLEARANCE
        timed_out = self._phase_time > self._BUDGET.get(self.phase, 10.0)
        gripper = 1.0

        if self.phase == "approach":
            quat = top_down_quat(self._yaw).astype(np.float64)
            goal = obj + np.array([0.0, 0.0, self.hover])
            pos, q = self.servo.step(goal, quat, dt, self.speed)
            if self._arrived(obs, goal, quat, dt):
                self._advance("descend")
            elif timed_out:
                self._fail(f"could not get above '{self.object_name}' (out of reach?)")

        elif self.phase == "descend":
            quat = top_down_quat(self._yaw).astype(np.float64)
            goal = np.array([obj[0], obj[1], max(obj[2], floor)])
            pos, q = self.servo.step(goal, quat, dt, self.speed * 0.5)
            if self._arrived(obs, goal, quat, dt, tol=0.002):
                self._hold = (goal, quat)
                self._last_opening = None
                self._opening_still = 0.0
                self._advance("grasp")
            elif timed_out:
                self._retry_or_fail(f"could not lower the gripper around '{self.object_name}'")

        elif self.phase == "grasp":
            pos, q = self._hold
            gripper = 0.0
            opening = float(obs.get("gripper_opening", 0.0))
            moved = abs(opening - self._last_opening) if self._last_opening is not None else 1.0
            self._last_opening = opening
            self._opening_still = self._opening_still + dt if moved < 2e-5 else 0.0
            # Wait until the fingers have stopped on the object, then lift.
            if holding and self._opening_still >= 0.1:
                self._pick_pos = obj.copy()
                self._carry_z = max(float(obj[2]), float(target[2])) + self.lift
                self._advance("lift")
            elif timed_out or (self._opening_still >= 0.15 and not holding):
                self._retry_or_fail(f"closed the gripper but did not get hold of '{self.object_name}'")

        elif self.phase == "lift":
            gripper = 0.0
            quat = top_down_quat(self._yaw).astype(np.float64)
            goal = np.array([self.servo.pos[0], self.servo.pos[1], self._carry_z + (ee[2] - obj[2])])
            pos, q = self.servo.step(goal, quat, dt, self.speed * 0.7)
            if not holding:
                self._retry_or_fail(f"'{self.object_name}' slipped out while lifting")
            elif self._arrived(obs, goal, quat, dt, tol=0.004) or timed_out:
                # Turn the object to the heading it should be put down in.
                self._yaw = self._yaw + wrap_quarter(goal_yaw - obj_yaw)
                self._advance("transfer")

        elif self.phase == "transfer":
            gripper = 0.0
            quat = top_down_quat(self._yaw).astype(np.float64)
            # Aim the *object* at the target: correct for where it sits in the hand.
            goal = np.array([target[0] + (ee[0] - obj[0]), target[1] + (ee[1] - obj[1]),
                             self._carry_z + (ee[2] - obj[2])])
            if self.servo.angle_to(quat) > 0.02 and self._phase_time < 3.0:
                # Still turning: the offset moves with the hand, so do not chase it yet.
                goal = np.array([self.servo.pos[0], self.servo.pos[1], goal[2]])
            pos, q = self.servo.step(goal, quat, dt, self.speed)
            if not holding:
                self._fail(f"dropped '{self.object_name}' on the way")
            elif self._arrived(obs, goal, quat, dt, tol=0.003) or timed_out:
                self._advance("place")

        elif self.phase == "place":
            gripper = 0.0
            quat = top_down_quat(self._yaw).astype(np.float64)
            want = target + np.array([0.0, 0.0, self.place_clearance])
            goal = want + (ee - obj)
            goal[2] = max(goal[2], floor)
            pos, q = self.servo.step(goal, quat, dt, self.speed * 0.4)
            if not holding:
                self._fail(f"dropped '{self.object_name}' while setting it down")
            elif self._arrived(obs, goal, quat, dt, tol=0.002) or timed_out:
                self._hold = (self.servo.pos.copy(), quat)
                self._advance("release")

        elif self.phase == "release":
            pos, q = self._hold
            gripper = 1.0
            opening = float(obs.get("gripper_opening", 1.0))
            # Clear of the object on both sides before moving away.
            if (not obs.get("grasped", False) and self._phase_time >= 0.25 and opening > 0.095) or timed_out:
                self._advance("retreat")

        elif self.phase == "retreat":
            hold_pos, quat = self._hold
            goal = np.array([hold_pos[0], hold_pos[1], hold_pos[2] + self.hover])
            pos, q = self.servo.step(goal, quat, dt, self.speed * 0.7)
            if self._arrived(obs, goal, quat, dt, tol=0.005) or timed_out:
                self._hold = (goal, quat)
                self._advance("done")

        else:  # done: stay put
            if self._hold is None:
                self._hold = (self.servo.pos.copy(), self.servo.quat.copy())
            pos, q = self._hold
            gripper = 0.0 if (holding and self.failed) else 1.0

        return self._command(ik, pos, q), gripper

    def _retry_or_fail(self, message: str) -> None:
        if self._retries < self.MAX_RETRIES:
            self._retries += 1
            self._yaw = None          # re-read the object's heading
            self._advance("approach")
        else:
            self._fail(message)


def wrap_quarter(angle: float) -> float:
    """Wrap an angle to [-45, 45] degrees (a cube repeats every quarter turn)."""
    quarter = math.pi / 2
    return angle - quarter * round(angle / quarter)
