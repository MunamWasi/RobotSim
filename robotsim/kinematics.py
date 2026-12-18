"""Forward and inverse kinematics for serial arms, read straight from a URDF.

The simulator needs to know *exactly* which joint angles put the gripper at a
given pose: a real grasp fails if the fingers are a few millimetres off. This
module gives that:

    chain = KinematicChain.from_urdf("arm.urdf", tip_link="tcp")
    pos, rot = chain.fk(q)                      # pose of the tip in the base frame
    result = chain.ik(target_pos, target_rot, q_start)
    result.joints, result.reachable, result.position_error

It works for any serial chain of revolute, continuous, prismatic and fixed
joints, so adding a robot is a matter of dropping in its URDF. Nothing here
depends on the physics engine; ``tests/test_kinematics.py`` checks the forward
kinematics against PyBullet to within a micron.

The solver is damped least squares (Levenberg-Marquardt) on the full 6-D pose
error with joint limits. Started from the arm's current joints it converges in
a few iterations and stays on the same elbow/wrist branch, which is what makes
straight-line Cartesian motion possible. When that start fails (a joint limit,
a far-away target) it retries from a fixed list of seeds, so the result never
depends on chance. An unreachable target returns the closest pose the arm can
make as it stands, with ``reachable=False``, rather than raising: the arm
leans toward the target and never swings into another posture for a pose it
cannot arrive at anyway.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import _false_alarms  # noqa: F401  (hides NumPy's false warnings on the machines that give them)

__all__ = [
    "IKResult",
    "KinematicChain",
    "matrix_to_quat",
    "quat_to_matrix",
    "rotation_error",
    "rpy_to_matrix",
]

_MOVABLE = ("revolute", "continuous", "prismatic")


# ---------------------------------------------------------------- rotations --
def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF roll-pitch-yaw (fixed axes X, Y, Z) to a rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    """Quaternion (x, y, z, w) to a rotation matrix. The input need not be unit length."""
    x, y, z, w = (float(v) for v in q)
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1.0 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1.0 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1.0 - s * (x * x + y * y)],
    ], dtype=np.float64)


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix to a unit quaternion (x, y, z, w)."""
    m = np.asarray(R, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    out = np.array(q, dtype=np.float64)
    return out / np.linalg.norm(out)


def rotation_error(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle, base frame) that turns ``R`` into ``R_target``."""
    E = R_target @ R.T
    v = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]], dtype=np.float64)
    s = 0.5 * float(np.linalg.norm(v))          # sin(angle)
    c = 0.5 * (float(E[0, 0] + E[1, 1] + E[2, 2]) - 1.0)   # cos(angle)
    angle = math.atan2(s, c)
    if s > 1e-9:
        return v * (angle / (2.0 * s))
    if c > 0.0:
        return 0.5 * v                           # tiny rotation
    # A half turn: the axis is the eigenvector of E for eigenvalue 1.
    diag = np.array([E[0, 0], E[1, 1], E[2, 2]]) + 1.0
    k = int(np.argmax(diag))
    axis = (E[:, k] + np.eye(3)[k])
    axis = axis / np.linalg.norm(axis)
    return axis * math.pi


def _skew(a: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)


# -------------------------------------------------------------------- chain --
@dataclass
class ChainJoint:
    """One joint on the way from the base link to the tip link."""

    name: str
    kind: str                 # revolute | continuous | prismatic | fixed
    parent: str
    child: str
    origin_xyz: np.ndarray    # joint frame in the parent link frame
    origin_rot: np.ndarray
    axis: np.ndarray          # unit axis in the joint frame
    lower: float
    upper: float
    velocity: float           # rad/s (or m/s); 0 = not given
    effort: float             # N m (or N); 0 = not given

    @property
    def movable(self) -> bool:
        return self.kind in _MOVABLE


@dataclass
class IKResult:
    """Outcome of an inverse kinematics request."""

    joints: np.ndarray            # best joint vector found, inside the limits
    reachable: bool               # True when the pose is met within tolerance
    position_error: float         # metres
    orientation_error: float      # radians
    iterations: int

    def __iter__(self):           # lets callers write: joints, ok = chain.ik(...)
        yield self.joints
        yield self.reachable


@dataclass
class _Search:
    """What the last search from the seeds came to, so that it is not repeated needlessly."""

    key: tuple                    # the seeds and the iteration limit it used
    pos: np.ndarray               # the target it was made for
    rot: np.ndarray
    found: Optional[np.ndarray]   # joints of the pose it settled on; None if nothing reached the target
    grade: Tuple[int, int]        # how good that was: (0 if it arrives, 0 if the posture is accepted)


def _floats(text: Optional[str], default: Sequence[float]) -> List[float]:
    if not text:
        return list(default)
    return [float(v) for v in text.split()]


class KinematicChain:
    """A serial chain of joints from ``base_link`` to ``tip_link``."""

    # Convergence tolerances: 0.05 mm and 0.2 mrad, far below anything the
    # physics can resolve at 240 Hz.
    POSITION_TOL = 5e-5
    ORIENTATION_TOL = 2e-4
    # One radian of orientation error counts like this many metres of position
    # error. It only matters for unreachable targets, where it decides how the
    # leftover error is split; 0.5 keeps the tool level instead of tilting it.
    ROTATION_WEIGHT = 0.5
    # A search from the seeds is not repeated for a target this close (m, rad)
    # to the one it was last made for. See :meth:`ik`.
    SAME_SEARCH = (0.02, 0.1)

    def __init__(self, joints: List[ChainJoint]):
        if not joints:
            raise ValueError("A kinematic chain needs at least one joint")
        self.joints = joints
        self.base_link = joints[0].parent
        self.tip_link = joints[-1].child
        self.movable = [j for j in joints if j.movable]
        self.dof = len(self.movable)
        self.joint_names = [j.name for j in self.movable]
        self.lower = np.array([j.lower for j in self.movable], dtype=np.float64)
        self.upper = np.array([j.upper for j in self.movable], dtype=np.float64)
        self.velocity_limits = np.array([j.velocity for j in self.movable], dtype=np.float64)
        self.effort_limits = np.array([j.effort for j in self.movable], dtype=np.float64)
        self._prismatic = np.array([j.kind == "prismatic" for j in self.movable], dtype=bool)
        # Rodrigues terms per movable joint: R(q) = I + sin(q) K + (1 - cos(q)) K^2
        self._K = [_skew(j.axis) for j in joints]
        self._K2 = [k @ k for k in self._K]
        self._seeds: List[np.ndarray] = []
        self._search: Optional[_Search] = None

    # ---- construction ----
    @classmethod
    def from_urdf(cls, path: str, tip_link: str, base_link: Optional[str] = None) -> "KinematicChain":
        """Build the chain that ends at ``tip_link``.

        ``base_link`` defaults to the root of the URDF. Joints that branch off
        the chain (gripper fingers, cameras) are ignored.
        """
        root = ET.parse(path).getroot()
        by_child: Dict[str, ChainJoint] = {}
        for el in root.findall("joint"):
            kind = el.get("type", "fixed")
            parent = el.find("parent").get("link")
            child = el.find("child").get("link")
            origin = el.find("origin")
            xyz = _floats(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
            rpy = _floats(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))
            axis_el = el.find("axis")
            axis = np.array(_floats(axis_el.get("xyz") if axis_el is not None else None,
                                    (1.0, 0.0, 0.0)), dtype=np.float64)
            norm = float(np.linalg.norm(axis))
            axis = axis / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
            limit = el.find("limit")
            lower = float(limit.get("lower", "0")) if limit is not None else 0.0
            upper = float(limit.get("upper", "0")) if limit is not None else 0.0
            if kind == "continuous":
                lower, upper = -2.0 * math.pi, 2.0 * math.pi
            if kind not in _MOVABLE and kind != "fixed":
                raise ValueError(f"{path}: joint '{el.get('name')}' has unsupported type '{kind}'")
            by_child[child] = ChainJoint(
                name=el.get("name", child),
                kind=kind,
                parent=parent,
                child=child,
                origin_xyz=np.array(xyz, dtype=np.float64),
                origin_rot=rpy_to_matrix(*rpy),
                axis=axis,
                lower=lower,
                upper=upper,
                velocity=float(limit.get("velocity", "0")) if limit is not None else 0.0,
                effort=float(limit.get("effort", "0")) if limit is not None else 0.0,
            )

        if tip_link not in by_child:
            raise ValueError(f"{path}: no joint leads to link '{tip_link}'")
        joints: List[ChainJoint] = []
        link = tip_link
        while link in by_child and link != base_link:
            joint = by_child[link]
            joints.append(joint)
            link = joint.parent
        if base_link is not None and link != base_link:
            raise ValueError(f"{path}: link '{tip_link}' does not descend from '{base_link}'")
        joints.reverse()
        return cls(joints)

    def set_seeds(self, seeds: Sequence[Sequence[float]]) -> None:
        """Joint vectors to retry from when the solver's first start fails."""
        self._seeds = [np.clip(np.asarray(s, dtype=np.float64), self.lower, self.upper) for s in seeds]

    # ---- forward kinematics ----
    def _forward(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Tip pose plus the origin and world axis of every movable joint."""
        R = np.eye(3)
        p = np.zeros(3)
        origins = np.empty((self.dof, 3))
        axes = np.empty((self.dof, 3))
        k = 0
        for i, joint in enumerate(self.joints):
            p = p + R @ joint.origin_xyz
            R = R @ joint.origin_rot
            if joint.kind == "fixed":
                continue
            axis_world = R @ joint.axis
            origins[k] = p
            axes[k] = axis_world
            angle = float(q[k])
            if joint.kind == "prismatic":
                p = p + axis_world * angle
            else:
                R = R @ (np.eye(3) + math.sin(angle) * self._K[i] + (1.0 - math.cos(angle)) * self._K2[i])
            k += 1
        return p, R, origins, axes

    def fk(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Position and rotation matrix of the tip link in the base link frame."""
        p, R, _o, _a = self._forward(np.asarray(q, dtype=np.float64))
        return p, R

    def jacobian(self, q: Sequence[float]) -> np.ndarray:
        """6 x dof geometric Jacobian: linear rows first, then angular."""
        p, _R, origins, axes = self._forward(np.asarray(q, dtype=np.float64))
        return self._jacobian(p, origins, axes)

    def _jacobian(self, p: np.ndarray, origins: np.ndarray, axes: np.ndarray) -> np.ndarray:
        J = np.empty((6, self.dof))
        J[:3] = np.cross(axes, p - origins).T
        J[3:] = axes.T
        if self._prismatic.any():
            J[:3, self._prismatic] = axes[self._prismatic].T
            J[3:, self._prismatic] = 0.0
        return J

    # ---- inverse kinematics ----
    def _descend(self, q0: np.ndarray, target_pos: np.ndarray, target_rot: np.ndarray,
                 max_iters: int) -> IKResult:
        w = self.ROTATION_WEIGHT
        q = np.clip(q0, self.lower, self.upper)
        damping = 1e-3
        p, R, origins, axes = self._forward(q)
        e_pos = target_pos - p
        e_rot = rotation_error(target_rot, R)
        cost = float(e_pos @ e_pos + (w * w) * (e_rot @ e_rot))
        iterations = 0
        for iterations in range(1, max_iters + 1):
            if (float(np.linalg.norm(e_pos)) < self.POSITION_TOL
                    and float(np.linalg.norm(e_rot)) < self.ORIENTATION_TOL):
                break
            J = self._jacobian(p, origins, axes)
            J[3:] *= w
            err = np.concatenate([e_pos, w * e_rot])
            # Joints resting on a limit and pushed further into it are frozen,
            # so the others do the work instead of the step being clipped away.
            grad = J.T @ err
            free = ~(((q <= self.lower + 1e-9) & (grad < 0.0)) | ((q >= self.upper - 1e-9) & (grad > 0.0)))
            if not free.any():
                break
            Jf = J[:, free]
            improved = False
            for _ in range(8):
                A = Jf @ Jf.T + (damping * damping) * np.eye(6)
                try:
                    step_free = Jf.T @ np.linalg.solve(A, err)
                except np.linalg.LinAlgError:
                    damping *= 4.0
                    continue
                step = np.zeros(self.dof)
                step[free] = step_free
                biggest = float(np.max(np.abs(step)))
                if biggest > 0.6:                 # keep the linearisation honest
                    step *= 0.6 / biggest
                q_new = np.clip(q + step, self.lower, self.upper)
                p_n, R_n, o_n, a_n = self._forward(q_new)
                e_pos_n = target_pos - p_n
                e_rot_n = rotation_error(target_rot, R_n)
                cost_n = float(e_pos_n @ e_pos_n + (w * w) * (e_rot_n @ e_rot_n))
                if cost_n < cost:
                    q, p, R, origins, axes = q_new, p_n, R_n, o_n, a_n
                    e_pos, e_rot = e_pos_n, e_rot_n
                    gain = cost - cost_n
                    cost = cost_n
                    damping = max(damping * 0.4, 1e-6)
                    improved = gain > 1e-16
                    break
                damping = min(damping * 4.0, 1e3)
            if not improved:
                break
        pos_err = float(np.linalg.norm(e_pos))
        rot_err = float(np.linalg.norm(e_rot))
        return IKResult(
            joints=q,
            reachable=pos_err < self.POSITION_TOL * 4.0 and rot_err < self.ORIENTATION_TOL * 4.0,
            position_error=pos_err,
            orientation_error=rot_err,
            iterations=iterations,
        )

    def ik(
        self,
        target_pos: Sequence[float],
        target_rot: np.ndarray,
        q_start: Sequence[float],
        seeds: Optional[Sequence[Sequence[float]]] = None,
        accept=None,
        max_iters: int = 60,
    ) -> IKResult:
        """Joint angles that put the tip at ``target_pos`` / ``target_rot`` (base frame).

        ``q_start`` is normally the arm's current joints: the answer is then the
        solution nearest to where the arm already is. ``seeds`` (default: the
        ones given to :meth:`set_seeds`) are tried only if that fails.
        ``accept(joints) -> bool`` can veto a solution, e.g. to demand an elbow-up
        posture; vetoed solutions are used only when nothing else works.

        A posture found from a seed can be far from the arm's own, and getting
        there swings the arm through the scene. That is worth it to arrive at
        the target and for nothing less: when no start reaches the target, the
        answer is the closest pose from ``q_start``, however near another
        posture would come.

        Controllers call this at every control step with a target that stays
        put or creeps along, so the search from the seeds is remembered rather
        than repeated. Near the target it was last made for, a posture it found
        is followed as the target moves, and a search that found nothing is
        taken at its word.
        """
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        target_rot = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
        q_start = np.asarray(q_start, dtype=np.float64).reshape(self.dof)

        first = self._descend(q_start, target_pos, target_rot, max_iters)
        if first.reachable and (accept is None or accept(first.joints)):
            return first
        starts = [np.asarray(seed, dtype=np.float64) for seed in (self._seeds if seeds is None else seeds)]
        if not starts:
            return first

        key = (int(max_iters), tuple(start.tobytes() for start in starts))
        spent = first.iterations
        last = self._search
        if (last is not None and last.key == key
                and float(np.linalg.norm(target_pos - last.pos)) < self.SAME_SEARCH[0]
                and float(np.linalg.norm(rotation_error(target_rot, last.rot))) < self.SAME_SEARCH[1]):
            if last.found is None:
                return first
            again = self._descend(last.found, target_pos, target_rot, max_iters)
            spent += again.iterations
            pick = min((first, again), key=lambda result: self._rank(result, q_start, accept))
            if self._rank(pick, q_start, accept)[:2] <= last.grade:
                if pick is again:
                    last.found = again.joints.copy()
                return replace(pick, iterations=spent)

        best, best_rank = first, self._rank(first, q_start, accept)
        for start in starts:
            trial = self._descend(start, target_pos, target_rot, max_iters)
            spent += trial.iterations
            if not trial.reachable:
                continue
            rank = self._rank(trial, q_start, accept)
            if rank < best_rank:
                best, best_rank = trial, rank
        self._search = _Search(key, target_pos.copy(), target_rot.copy(),
                               best.joints.copy() if best.reachable else None, best_rank[:2])
        return replace(best, iterations=spent)

    def _rank(self, result: IKResult, q_ref: np.ndarray, accept) -> Tuple[int, int, float]:
        """Sort key: reachable first, then accepted, then closest (pose or joints)."""
        vetoed = 0 if (accept is None or accept(result.joints)) else 1
        if result.reachable:
            return (0, vetoed, float(np.linalg.norm(result.joints - q_ref)))
        return (1, vetoed, result.position_error + self.ROTATION_WEIGHT * result.orientation_error)
