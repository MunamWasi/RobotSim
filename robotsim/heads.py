"""Tool heads: what is mounted on the end of the arm, and what it does to the world.

Every head has one switch, the tool command, which runs from 0 (off) to 1
(on): closing a gripper, drawing a vacuum, powering a magnet, striking an arc.
What happens next is physics, and what a head reports is measured:

* A **gripper** holds by the friction of two pads. It "holds" only while both
  fingers are squeezing the same object.
* A **suction cup** holds once its whole lip has sealed on one surface. The
  seal carries a limited force, less on rough or porous materials, and it
  breaks when it is overloaded or peeled.
* A **magnet** pulls on steel, harder the closer it is. It holds what is
  against its face; everything else it ignores.
* A **welding torch** strikes an arc when its wire is near something
  weldable, and fuses a seam where the arc dwells (see ``robotsim.weld``).
* A **pusher** is a rod with a rubber end. It has no switch at all.

Nothing is ever glued to a head because a controller asked for it.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p

from . import robotgen
from .catalog import GRASP_ROOM, Param
from .geometry import IDENTITY, bounds, quat_to_matrix, surface_along, top_surface
from .materials import get_material, has_material
from .weld import MAX_ARC_GAP

P = Param
# Links of a head that sees with rays are put in this collision group, so the
# rays can skip the head itself. It does not change what they collide with.
HEAD_GROUP = 64


class Head:
    key = "head"
    title = "Tool"
    summary = ""
    holds = False                 # can it carry things?
    switch = True                 # does it have an on/off command?
    on_label, off_label = "On", "Off"
    floor = 0.001                 # how close to a surface the tcp may be taken (m)
    PARAMS: Tuple[Param, ...] = ()

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = {q.name: q.default for q in self.PARAMS}
        self.params.update({k: v for k, v in params.items() if v is not None})
        self.on = False
        self.note = ""

    # ---- building ----
    def urdf_args(self) -> Dict[str, float]:
        return {}

    def is_stock(self) -> bool:
        return False

    def signature(self) -> str:
        return self.key + ":" + ",".join(f"{k}={self.params[k]}" for k in sorted(self.params))

    # ---- life in a scene ----
    def attach(self, env, links: Dict[str, int], joints: Dict[str, int]) -> None:
        """Called once the robot is loaded: find the head's links and set them up."""

    def scene_changed(self, env) -> None:
        """Called when the things in the scene have been (re)built."""

    def drive(self, env, engage: float) -> None:
        """The tool command for this control step: 0 is off, 1 is on."""
        self.on = engage >= 0.5

    def before_step(self, env) -> None:
        """Forces the head puts on the world, before each physics step."""

    def after_step(self, env) -> None:
        """Measure what the head is doing, after each physics step."""

    def state(self, env) -> Dict[str, Any]:
        return {"type": self.key, "on": bool(self.on), "holding": env.grasped_object if env.grasped else None,
                "note": self.note}

    def describe(self) -> Dict[str, Any]:
        return {"type": self.key, "title": self.title, "holds": self.holds, "switch": self.switch,
                "on_label": self.on_label, "off_label": self.off_label, "floor": self.floor,
                **{k: v for k, v in self.params.items()}}

    @classmethod
    def catalog(cls) -> Dict[str, Any]:
        return {"type": cls.key, "title": cls.title, "summary": cls.summary, "holds": cls.holds,
                "switch": cls.switch, "params": [q.describe() for q in cls.PARAMS]}

    # ---- helpers ----
    @staticmethod
    def _set_group(env, links: Sequence[int]) -> None:
        for link in links:
            p.setCollisionFilterGroupMask(env.robot_id, link, HEAD_GROUP, -1, physicsClientId=env.cid)

    @staticmethod
    def _link_frame(env, link: int) -> Tuple[np.ndarray, np.ndarray]:
        state = p.getLinkState(env.robot_id, link, computeForwardKinematics=True, physicsClientId=env.cid)
        return np.array(state[4], dtype=np.float64), quat_to_matrix(state[5])

    def _hold(self, env, name: Optional[str], force: float = 0.0) -> None:
        """Report what the head holds, asking for three ticks in a row before it changes."""
        if name is not None:
            env._contact_streak += 1
            env._free_streak = 0
            if env._contact_streak >= 3 or env.grasped:
                env.grasped = True
                env.grasped_object = name
                env.grip_force = float(force)
                env._grasped_ever = True
        else:
            env._free_streak += 1
            env._contact_streak = 0
            if env._free_streak >= 3:
                env.grasped = False
                env.grasped_object = None
                env.grip_force = 0.0


# ------------------------------------------------------------------ gripper --
class GripperHead(Head):
    key = "gripper"
    title = "Gripper"
    summary = ("Two parallel fingers with rubber pads. It holds by friction alone, so what it can carry "
               "depends on how hard it squeezes and on what the pads and the object are made of.")
    holds = True
    on_label, off_label = "Close", "Open"
    floor = 0.031                 # fingertips 25 mm below the tcp, 6 mm clear of the surface
    # The fingers count as moving until the gap between them has held still for this many
    # simulator steps. That is longer than it takes to tell that they hold something, so fingers
    # that are still closing, or have only just met a thing, are never said to hold nothing.
    SETTLE_STEPS = 12
    GAP_MOVED = 5e-5              # a change of the gap in one step that counts as moving (m)
    GAP_ARRIVED = 5e-4            # this close to the opening that was asked for, the fingers are there (m)
    PARAMS = (
        P("opening", "length", 0.124, "Distance between the pads when fully open.", 0.03, 0.22),
        P("finger_length", "length", 0.080, "Length of the fingers.", 0.05, 0.14),
        P("force", "number", 20.0, "How hard each finger squeezes (N).", 1.0, 300.0),
        P("speed", "number", 0.10, "How fast each finger travels (m/s).", 0.01, 0.5),
        P("pads", "material", None, "What the finger pads are made of. Default: a grippy rubber."),
    )

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._gap: Optional[float] = None       # the gap at the last step
        self._asked: Optional[float] = None     # the command at the last step
        self._still = self.SETTLE_STEPS

    def urdf_args(self) -> Dict[str, float]:
        g = robotgen.GRIPPER
        args: Dict[str, float] = {}
        if abs(float(self.params["opening"]) - 2 * g["max_half_opening"]) > 1e-9:
            args["opening"] = float(self.params["opening"])
        if abs(float(self.params["finger_length"]) - g["finger_length"]) > 1e-9:
            args["finger_length"] = float(self.params["finger_length"])
        if float(self.params["force"]) > g["finger_effort"]:
            args["finger_effort"] = float(self.params["force"])
        return args

    def is_stock(self) -> bool:
        return not self.urdf_args()

    def attach(self, env, links: Dict[str, int], joints: Dict[str, int]) -> None:
        cid = env.cid
        spec = env.spec
        env.finger_indices = [joints[n] for n in spec.finger_joint_names if n in joints]
        env.finger_travel = 0.0
        env.finger_axes = []
        pads = self.params.get("pads")
        friction = get_material(pads).friction if has_material(pads) else float(env.config.pad_friction)
        # A pad is not a point. It touches a round handle along a line as long
        # as the finger is wide, and friction along that line is what stops
        # the handle turning between the fingers: at most friction x squeeze
        # x width / 4 for an even pressure. The engine finds one or two points
        # of that line, so the pad is given the line's grip on twisting.
        twist = friction * robotgen.GRIPPER["finger_width"] / 4.0
        env._grip_force = float(self.params["force"]) if self._custom("force") else float(env.config.grip_force)
        env._grip_speed = float(self.params["speed"]) if self._custom("speed") else float(env.config.grip_speed)
        if env.finger_indices:
            info = p.getJointInfo(env.robot_id, env.finger_indices[0], physicsClientId=cid)
            env.finger_travel = float(info[9])
            for idx in env.finger_indices:
                # Each finger slides outward along its joint axis as it opens.
                axis = p.getJointInfo(env.robot_id, idx, physicsClientId=cid)[13]
                env.finger_axes.append(np.array(axis, dtype=np.float64))
                p.resetJointState(env.robot_id, idx, targetValue=env.finger_travel,
                                  targetVelocity=0.0, physicsClientId=cid)
                p.changeDynamics(
                    env.robot_id, idx,
                    lateralFriction=friction,
                    spinningFriction=twist,
                    frictionAnchor=1,
                    physicsClientId=cid,
                )
        if len(env.finger_indices) == 2:
            # The two fingers are driven by one mechanism: tie their travel
            # together so the gripper closes symmetrically and centres what it
            # holds, like a real parallel gripper.
            gear = p.createConstraint(
                env.robot_id, env.finger_indices[0], env.robot_id, env.finger_indices[1],
                jointType=p.JOINT_GEAR, jointAxis=[1, 0, 0],
                parentFramePosition=[0, 0, 0], childFramePosition=[0, 0, 0],
                physicsClientId=cid,
            )
            p.changeConstraint(gear, gearRatio=-1, erp=0.2, maxForce=200, physicsClientId=cid)
        self.floor = 0.025 + 0.006

    def _custom(self, name: str) -> bool:
        default = next(q.default for q in self.PARAMS if q.name == name)
        return abs(float(self.params[name]) - float(default)) > 1e-12

    def drive(self, env, engage: float) -> None:
        self.on = engage >= 0.5
        if self._asked is not None and abs(float(env.gripper) - self._asked) > 1e-6:
            # Told to go somewhere else: on their way from this step on, until they are seen to stand still.
            self._still = 0
        self._asked = float(env.gripper)
        env._drive_gripper(env.gripper)

    def scene_changed(self, env) -> None:
        # A reset puts the fingers where they start: that is not a move of theirs.
        self._gap = None
        self._asked = None
        self._still = self.SETTLE_STEPS

    def after_step(self, env) -> None:
        env._sense_grasp()
        gap = env.gripper_opening()
        if self._gap is not None and abs(gap - self._gap) > self.GAP_MOVED:
            self._still = 0
        elif self._still < self.SETTLE_STEPS:
            self._still += 1
        self._gap = gap

    def state(self, env) -> Dict[str, Any]:
        """``moving`` is "closing" or "opening" while the fingers travel, and "" once they are still
        or have reached the opening that was asked for."""
        out = super().state(env)
        gap = env.gripper_opening()
        asked = float(env.gripper) * float(env.gripper_max_opening)
        moving = ""
        if self._still < self.SETTLE_STEPS and abs(gap - asked) > self.GAP_ARRIVED:
            moving = "closing" if gap > asked else "opening"
        out.update(opening=gap, max_opening=env.gripper_max_opening, asked_opening=asked,
                   force=float(env.grip_force), moving=moving)
        return out


# ------------------------------------------------------------------ suction --
class SuctionHead(Head):
    key = "suction"
    title = "Suction cup"
    summary = ("A vacuum cup on a sprung stem. It lifts flat, smooth things from above, also ones too thin "
               "or too wide for a gripper. The whole lip has to sit on one surface to seal.")
    holds = True
    on_label, off_label = "Vacuum on", "Vacuum off"
    floor = -0.004                # the stem gives, so the cup may be pressed onto a surface
    PARAMS = (
        P("cup_radius", "length", 0.015, "Radius of the cup.", 0.006, 0.05),
        P("force", "number", 40.0, "What a perfect seal carries (N). Rough or porous materials carry less.",
          1.0, 600.0),
    )
    RAYS = 8
    GAP = 0.0003                  # the vacuum holds a surface this far off the lip, so the two never fight (m)
    PATIENCE = 0.1                # seconds a seal survives being levered sideways before it peels

    def urdf_args(self) -> Dict[str, float]:
        return {"cup_radius": float(self.params["cup_radius"])}

    def attach(self, env, links: Dict[str, int], joints: Dict[str, int]) -> None:
        s = robotgen.SUCTION
        self.cup = links["suction_cup"]
        self.joint = joints["suction_joint"]
        self.lip = s["stem_length"] + s["cup_height"]
        self.radius = float(self.params["cup_radius"])
        self.travel = s["travel"]
        self.seal: Optional[int] = None           # the constraint that is the vacuum
        self.sealed_on: Optional[Tuple[str, int, int]] = None
        self.capacity = 0.0
        self._ready = 0
        self._over = 0
        self._peel = 0
        self._offset = 0.0
        self.compression = 0.0
        p.changeDynamics(env.robot_id, self.cup, lateralFriction=get_material("rubber").friction,
                         spinningFriction=0.002, physicsClientId=env.cid)
        # The spring in the stem: a few newtons, whatever the travel.
        p.setJointMotorControl2(env.robot_id, self.joint, controlMode=p.POSITION_CONTROL, targetPosition=0.0,
                                force=6.0, positionGain=0.15, velocityGain=1.0, physicsClientId=env.cid)
        self._set_group(env, [self.cup])

    def _lip_frame(self, env) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos, R = self._link_frame(env, self.cup)
        return pos + R @ np.array([0.0, 0.0, self.lip]), R[:, 2], R

    def _probe(self, env) -> Tuple[Optional[Tuple[int, int]], str, float]:
        """Is the whole lip on one surface? Returns ((body, link), "", how far it is off the lip) or (None, why not, 0)."""
        centre, axis, R = self._lip_frame(env)
        give = 0.3 * self.radius                      # how much curve the rubber can follow
        back, ahead = 0.006, 0.004 + give
        starts, ends = [], []
        for i in range(self.RAYS + 1):
            if i == self.RAYS:
                offset = np.zeros(3)
            else:
                angle = 2 * math.pi * i / self.RAYS
                offset = 0.9 * self.radius * (math.cos(angle) * R[:, 0] + math.sin(angle) * R[:, 1])
            starts.append((centre + offset - back * axis).tolist())
            ends.append((centre + offset + ahead * axis).tolist())
        hits = p.rayTestBatch(starts, ends, collisionFilterMask=~HEAD_GROUP & 0xFFFF, physicsClientId=env.cid)
        length = back + ahead
        first = (int(hits[0][0]), int(hits[0][1]))
        depths = []
        if all(int(hit[0]) < 0 for hit in hits):
            return None, "not touching", 0.0
        for hit in hits:
            if int(hit[0]) < 0:
                return None, "nothing under part of the cup", 0.0
            if (int(hit[0]), int(hit[1])) != first:
                return None, "the cup is over an edge", 0.0
            if float(np.dot(hit[4], -axis)) < 0.86:
                return None, "the surface is too curved or tilted for the cup", 0.0
            depths.append(float(hit[2]) * length - back)
        if min(depths) > 0.0015:
            return None, "not touching", 0.0
        if max(depths) - min(depths) > give:
            return None, "the surface is too curved or tilted for the cup", 0.0
        return first, "", min(depths)

    def after_step(self, env) -> None:
        cid = env.cid
        self.compression = float(p.getJointState(env.robot_id, self.joint, physicsClientId=cid)[0])
        if self.seal is not None:
            reason = ""
            if not self.on:
                reason = "released"
            else:
                state = p.getConstraintState(self.seal, physicsClientId=cid)
                force = np.array(state[:3], dtype=np.float64)       # what the load does to the cup, world frame
                _centre, axis, _R = self._lip_frame(env)
                along = float(np.dot(force, axis))
                shear = float(np.linalg.norm(force - along * axis))
                # Pressing the cup onto a surface is no load on the seal; pulling and sliding are.
                load = math.hypot(max(0.0, along), shear)
                torque = float(np.linalg.norm(state[3:6])) if len(state) >= 6 else 0.0
                env.grip_force = load
                # The seal pulls with all it has (the constraint is capped at its capacity).
                # A load it cannot hold, or cannot speed up fast enough, comes away from the
                # lip: once that is further than the rubber stretches, the seal is gone.
                patience = max(3, int(round(self.PATIENCE / float(env.config.timestep))))
                self._peel = self._peel + 1 if torque > 0.6 * self.capacity * self.radius else 0
                if self._drift(env) > max(0.003, 0.4 * self.radius):
                    reason = "the load was more than the seal could hold"
                elif self._peel >= patience:
                    reason = "the load hung too far to one side and peeled the cup off"
            if reason:
                self._detach(env)
                self._over = 0
                self._peel = 0
                self._ready = 0
                self.note = "" if reason == "released" else f"Seal lost: {reason}"
                env.grasped = False
                env.grasped_object = None
                env.grip_force = 0.0
                env._free_streak = 3
                env._contact_streak = 0
            return
        if not self.on:
            self._ready = 0
            self.note = ""
            self._hold(env, None)
            return
        target, why, depth = self._probe(env)
        if target is None:
            self._ready = 0
            # Why a seal was lost stays on show until the vacuum is switched off or seals again.
            if not self.note.startswith("Seal lost"):
                self.note = "" if why == "not touching" else f"No seal: {why}"
            self._hold(env, None)
            return
        body, link = target
        name = env._body_name(body)
        if name in ("table", "floor") or name not in env.objects:
            self._ready = 0
            self.note = f"On the {name}"
            self._hold(env, None)
            return
        material = env.material_of(name, link)
        if material.seal < 0.05:
            self._ready = 0
            self.note = f"No seal: {material.title.lower()} is too porous"
            self._hold(env, None)
            return
        self._ready += 1
        if self._ready < 3:
            return
        self.capacity = float(self.params["force"]) * float(material.seal)
        self.seal = self._attach(env, body, link, depth)
        self.sealed_on = (name, body, link)
        self.note = ""
        env.grasped = True
        env.grasped_object = name
        env._grasped_ever = True
        env._contact_streak = 3
        env._free_streak = 0

    def _attach(self, env, body: int, link: int, depth: float) -> int:
        cid = env.cid
        centre, axis, _R = self._lip_frame(env)
        # Hold the surface a hair off the lip, wherever it was when the seal formed.
        # The distance is the physics engine's own, which is what its contacts act on.
        near = p.getClosestPoints(env.robot_id, body, 0.01, linkIndexA=self.cup, linkIndexB=link,
                                  physicsClientId=cid)
        distance = min(float(pt[8]) for pt in near) if near else float(depth)
        self._offset = self.GAP - distance
        cup = p.getLinkState(env.robot_id, self.cup, computeForwardKinematics=True, physicsClientId=cid)
        anchor_orn = cup[5]
        if link < 0:
            child_pos, child_orn = p.getBasePositionAndOrientation(body, physicsClientId=cid)
        else:
            child = p.getLinkState(body, link, computeForwardKinematics=True, physicsClientId=cid)
            child_pos, child_orn = child[0], child[1]
        inv = p.invertTransform(cup[0], cup[1])
        parent_p, parent_q = p.multiplyTransforms(inv[0], inv[1], (centre + self._offset * axis).tolist(),
                                                  anchor_orn)
        inv = p.invertTransform(child_pos, child_orn)
        child_p, child_q = p.multiplyTransforms(inv[0], inv[1], centre.tolist(), anchor_orn)
        self._anchor = (body, link, np.array(child_p), child_q)
        seal = p.createConstraint(
            env.robot_id, self.cup, body, link, p.JOINT_FIXED, [0, 0, 0],
            parentFramePosition=parent_p, childFramePosition=child_p,
            parentFrameOrientation=parent_q, childFrameOrientation=child_q, physicsClientId=cid,
        )
        p.changeConstraint(seal, maxForce=self.capacity, physicsClientId=cid)
        return seal

    def _detach(self, env) -> None:
        if self.seal is None:
            return
        try:
            p.removeConstraint(self.seal, physicsClientId=env.cid)
        except Exception:
            pass
        self.seal = None
        self.sealed_on = None

    def _drift(self, env) -> float:
        """How far the sealed surface has come away from the lip (m)."""
        body, link, local, _q = self._anchor
        if link < 0:
            pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=env.cid)
        else:
            state = p.getLinkState(body, link, computeForwardKinematics=True, physicsClientId=env.cid)
            pos, orn = state[0], state[1]
        there = np.asarray(pos) + quat_to_matrix(orn) @ local
        centre, axis, _R = self._lip_frame(env)
        return float(np.linalg.norm(there - (centre + self._offset * axis)))

    def state(self, env) -> Dict[str, Any]:
        out = super().state(env)
        out.update(sealed=self.seal is not None, capacity=round(self.capacity, 2) if self.seal is not None else 0.0,
                   load=round(float(env.grip_force), 2), pressed=round(self.compression, 4),
                   touching=self.compression > 0.0008)
        return out


# ------------------------------------------------------------------- magnet --
def _rings(count: int) -> Tuple[Tuple[float, int], ...]:
    """Rings of points that each stand for the same share of a disc: (radius as a fraction, points)."""
    return ((0.0, 1),) + tuple((k / (count + 0.5), 6 * k) for k in range(1, count + 1))


class MagnetHead(Head):
    key = "magnet"
    title = "Magnet"
    summary = ("An electromagnet with a flat face. It picks up steel, including things too thin or awkward "
               "to grip, and several at once. Other materials do not notice it.")
    holds = True
    on_label, off_label = "Magnet on", "Magnet off"
    floor = 0.0005
    PARAMS = (
        P("radius", "length", 0.028, "Radius of the face.", 0.012, 0.06),
        P("force", "number", 60.0, "Pull on steel that covers the whole face and touches it (N).", 2.0, 1500.0),
        P("reach", "length", 0.03, "Beyond this gap the pull is not worth counting.", 0.004, 0.10),
    )
    GAP = 0.004                   # the gap at which the pull has dropped to a quarter (m)
    # The field is felt at points spread evenly over the face, each standing for the same share of
    # its area. Steel that is still on its way to the face is felt coarsely: one point in the
    # middle and rings round it, 6, 12, 18 ... to a ring. Steel that has all but arrived (this
    # near, and moving this little in a step) is felt on a grid as fine as the one a hold is
    # worked out on beforehand (:func:`magnet_landing`), so that a hex key or the edge of a
    # bracket gets its fair share of the pull however it lies under the face.
    RINGS = _rings(5)
    NEAR = 0.003                  # m
    SMALL = 0.015                 # m: steel that fits in a ball this size can lie between the coarse points
    SLOW = 0.00025                # m in one step
    # The pull on a piece of steel is worked out again once it has moved this far against the face
    # (m, and the same in radians at the rim). Steel that sits still on the face costs nothing.
    STILL = 3e-5
    # Steel snaps onto a magnet. So that a washer does not shoot through the
    # face between two physics steps, the pull fades as the gap closes fast,
    # and never speeds a thing up harder than this.
    MAX_APPROACH = 0.4            # m/s
    MAX_ACCELERATION = 150.0      # m/s^2
    MARGIN = 1.05                 # steel is held once the pull is this many times its weight

    def urdf_args(self) -> Dict[str, float]:
        return {"radius": float(self.params["radius"])}

    @classmethod
    def face_points(cls, radius: float, turn: float = 0.0) -> np.ndarray:
        """Where on the face the field is felt: (x, y) from its middle, with the face turned by ``turn``."""
        points = []
        for n, (fraction, count) in enumerate(cls.RINGS):
            for i in range(count):
                angle = turn + 2 * math.pi * (i + 0.5 * (n % 2)) / count
                points.append((fraction * radius * math.cos(angle), fraction * radius * math.sin(angle)))
        return np.array(points, dtype=np.float64)

    @staticmethod
    def face_grid(radius: float) -> Tuple[np.ndarray, float]:
        """The fine points on the face, (x, y) from its middle, and the area each stands for."""
        h = max(LANDING_GRID, radius / 40.0)
        ticks = np.arange(-math.floor(radius / h), math.floor(radius / h) + 1) * h
        points = np.stack(np.meshgrid(ticks, ticks, indexing="ij"), axis=-1).reshape(-1, 2)
        return points[np.sum(points ** 2, axis=1) <= radius * radius], h * h

    @classmethod
    def fade(cls, gap: Any) -> Any:
        """How much of its pull a point of the face keeps across a gap (1 when it touches)."""
        return (cls.GAP / (np.maximum(gap, 0.0) + cls.GAP)) ** 2

    def attach(self, env, links: Dict[str, int], joints: Dict[str, int]) -> None:
        self.face = links["magnet_face"]
        self.thickness = robotgen.MAGNET["face_thickness"]
        self.power = 0.0
        self._steel: List[Dict[str, Any]] = []
        self.pull = 0.0
        self.pulled: Dict[str, float] = {}
        self.holding: List[str] = []
        radius = float(self.params["radius"])
        self._points = self.face_points(radius)
        self._fine, cell = self.face_grid(radius)
        # The share of the whole pull that one point stands for: coarse, fine.
        self._shares = (1.0 / len(self._points), cell / (math.pi * radius * radius))
        # The face is steel under a thin coat, so what lands on it stays instead of ringing off. A
        # round bar does not roll along it freely either: without that a screwdriver held by its
        # shaft spins itself off the face (the engine keeps pushing where the bar touched a moment ago).
        p.changeDynamics(env.robot_id, self.face, lateralFriction=get_material("steel").friction,
                         restitution=0.0, spinningFriction=0.002, rollingFriction=0.0005, frictionAnchor=1,
                         physicsClientId=env.cid)
        self._set_group(env, [self.face, links["magnet_base"]])

    def scene_changed(self, env) -> None:
        self._steel = []
        for name, thing in env.things.items():
            # The steel in each thing, by the link it is built into and in that link's own frame.
            for group, elements, material in thing.link_groups:
                if get_material(material).magnetic:
                    self._note_steel(name, thing, thing.links[group], "", [e for e in elements if e.collide])
            for part in thing.plan.parts:
                material = part.material or thing.plan.material
                self._note_steel(name, thing, thing.links[part.name], part.name,
                                 [e for e in part.elements if e.collide and get_material(e.material or material).magnetic])

    def _note_steel(self, name: str, thing: Any, link: int, part: str, elements: List[Any]) -> None:
        if elements:
            low, high = bounds(elements)
            self._steel.append({"name": name, "thing": thing, "link": link, "part": part, "elements": elements,
                                "centre": (low + high) / 2.0, "radius": float(np.linalg.norm(high - low)) / 2.0})

    def drive(self, env, engage: float) -> None:
        super().drive(env, engage)
        self.power = float(min(1.0, max(0.0, engage)))

    @classmethod
    def field(cls, elements: Sequence[Any], points: np.ndarray, toward: np.ndarray, reach: float
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """What each point of the face gets hold of in a piece of steel. All in the frame the steel is in.

        ``points`` are on the face and ``toward`` points from the steel to the
        face. Per point: the gap to the steel straight under it (``inf`` if
        there is none within ``reach``), how much of the point's pull acts on
        it, where it acts and in which direction.

        The pull is square to the steel's surface, the way a real magnet's
        is. On steel lying flat against the face that is the whole pull,
        straight into the face. On the round of a ball it is less and it
        leans outward, so that a ball under the middle of the face stays
        there and one at its edge is drawn in, instead of being rolled away.
        Across a round bar the sideways parts cancel, so there the pull goes
        straight to the face through the bar's own axis and does not turn it.
        """
        s, which, normal = surface_along(elements, points, toward)
        gap = np.where(which >= 0, np.maximum(-s, 0.0), np.inf)
        gap = np.where((gap <= reach) & (s < 0.003), gap, np.inf)       # steel behind the face is not under it
        square = np.clip(normal @ toward, 0.0, 1.0)                     # how squarely the steel faces the magnet
        felt = np.isfinite(gap)
        strength = np.where(felt, cls.fade(np.where(felt, gap, 0.0)) * square, 0.0)
        at = points + np.where(felt, s, 0.0)[:, None] * toward
        along = normal.copy()
        for i, e in enumerate(elements):
            if e.kind not in ("cylinder", "capsule"):
                continue
            wall = felt & (which == i) & (np.abs(normal @ quat_to_matrix(e.rotation)[:, 2]) < 1e-6)
            if np.any(wall):
                at = np.where(wall[:, None], at - e.size[0] * normal, at)
                along = np.where(wall[:, None], toward, along)
                strength = np.where(wall, strength * square, strength)
        return gap, strength, at, along

    def before_step(self, env) -> None:
        self.pull = 0.0
        self.pulled = {}
        if self.power <= 0.0 or not self._steel:
            return
        cid = env.cid
        state = p.getLinkState(env.robot_id, self.face, computeLinkVelocity=1, computeForwardKinematics=True,
                               physicsClientId=cid)
        pos, R = np.array(state[4], dtype=np.float64), quat_to_matrix(state[5])
        face_velocity = np.array(state[6], dtype=np.float64)
        axis = R[:, 2]                                           # out of the face
        reach, radius = float(self.params["reach"]), float(self.params["radius"])
        middle = pos + axis * self.thickness
        # The steel under the face, each piece in its own frame, and whether any of it has all but arrived.
        near: List[Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        fine = False
        for steel in self._steel:
            where, quat = env.part_pose(steel["name"], steel["part"])
            F = quat_to_matrix(quat)
            if float(np.linalg.norm(where + F @ steel["centre"] - middle)) > steel["radius"] + radius + reach:
                steel["seen"] = steel["was"] = None
                continue
            turn, at = F.T @ R, F.T @ (middle - where)           # the face, as the steel sees it
            was, seen = steel.get("was"), steel.get("seen")
            arrived = seen is not None and seen["gap"] < self.NEAR
            if not arrived and steel["radius"] < self.SMALL:
                # The few points that look out for steel can miss a small piece altogether (a nut, with
                # its hole under the middle of the face): for one of those, go by where it is.
                off = steel["centre"] - at
                depth = float(off @ turn[:, 2])
                arrived = depth - steel["radius"] < self.NEAR \
                    and float(np.linalg.norm(off - depth * turn[:, 2])) < radius + steel["radius"]
            if was is not None and arrived and float(np.abs(at - was).max()) < self.SLOW:
                fine = True
            steel["was"] = at
            near.append((steel, where, F, turn, at))
        if not near:
            return
        spread = self._fine if fine else self._points
        share = self.power * float(self.params["force"]) * self._shares[1 if fine else 0]
        for steel, _where, _F, turn, at in near:
            # Worked out again only when the steel has moved against the face.
            seen = steel.get("seen")
            if seen is None or seen["fine"] != fine or float(np.abs(at - seen["at"]).max()) > self.STILL \
                    or float(np.abs(turn - seen["turn"]).max()) * radius > self.STILL:
                points = at + spread @ turn[:, :2].T
                felt = self.field(steel["elements"], points, -turn[:, 2], reach)
                steel["seen"] = {"turn": turn, "at": at, "fine": fine, "gap": float(np.min(felt[0])), "field": felt,
                                 "pushes": None}
        # Each point of the face pulls on the first steel under it, across air or anything that is not steel.
        first = None
        if len(near) > 1:
            first = np.argmin(np.stack([steel["seen"]["field"][0] for steel, *_rest in near]), axis=0)
        for k, (steel, where, F, turn, _at) in enumerate(near):
            seen = steel["seen"]
            pushes = seen["pushes"] if first is None else None
            if pushes is None:
                _gap, strength, on, along = seen["field"]
                mine = strength > 0.0 if first is None else (strength > 0.0) & (first == k)
                pushes = []
                if np.any(mine):
                    # In the steel's own frame: one push where the pulls balance, and a pair of pushes
                    # for the turning they add up to about that point.
                    forces = strength[mine][:, None] * along[mine]
                    weights = np.linalg.norm(forces, axis=1)
                    centre = (weights[:, None] * on[mine]).sum(axis=0) / float(weights.sum())
                    turning = np.cross(on[mine] - centre, forces).sum(axis=0)
                    pushes = [(forces.sum(axis=0), centre)]
                    size = float(np.linalg.norm(turning))
                    if size > 1e-12:
                        arm = np.cross(turning, (1.0, 0.0, 0.0) if abs(turning[0]) < 0.9 * size else (0.0, 1.0, 0.0))
                        arm = 0.01 * arm / float(np.linalg.norm(arm))
                        couple = np.cross(turning, arm) / (2.0 * float(arm @ arm))
                        pushes += [(couple, centre + arm), (-couple, centre - arm)]
                if first is None:
                    seen["pushes"] = pushes
            if not pushes:
                continue
            lift = share * float(pushes[0][0] @ -turn[:, 2])     # what of the pull is straight into the face
            if lift <= 0.0:
                continue
            name, thing, link = steel["name"], steel["thing"], steel["link"]
            body = thing.body
            scale = 1.0
            if steel["part"]:
                velocity = np.array(p.getLinkState(body, link, computeLinkVelocity=1, physicsClientId=cid)[6],
                                    dtype=np.float64)
                mass = float(p.getDynamicsInfo(body, link, physicsClientId=cid)[0])
            else:
                velocity = np.array(p.getBaseVelocity(body, physicsClientId=cid)[0], dtype=np.float64)
                mass = 0.0 if thing.static else float(thing.mass)
            if mass > 0.0:
                scale = min(1.0, mass * self.MAX_ACCELERATION / lift)
                closing = float(np.dot(velocity - face_velocity, -axis))
                scale *= min(1.0, max(0.0, 1.0 - closing / self.MAX_APPROACH))
            # Too little to matter, unless the thing is so light that this little lifts it (a small washer).
            if lift * scale < 0.01 and lift * scale < 2.0 * mass * float(np.linalg.norm(env.gravity)):
                continue
            # The same pull on the steel and, the other way, on the magnet.
            for force, spot in pushes:
                force = (F @ force) * (share * scale)
                spot = where + F @ spot
                p.applyExternalForce(body, link, force.tolist(), spot.tolist(), p.WORLD_FRAME, physicsClientId=cid)
                p.applyExternalForce(env.robot_id, self.face, (-force).tolist(), spot.tolist(), p.WORLD_FRAME,
                                     physicsClientId=cid)
            self.pulled[name] = self.pulled.get(name, 0.0) + lift * scale
        self.pull = max(self.pulled.values()) if self.pulled else 0.0

    def after_step(self, env) -> None:
        held: Optional[str] = None
        strongest = 0.0
        holding: List[str] = []
        if self.power > 0.0:
            g = float(np.linalg.norm(env.gravity))
            for name, pull in self.pulled.items():
                thing = env.things[name]
                if pull <= 0.0 or thing.static or pull < self.MARGIN * float(thing.mass) * g:
                    continue
                # It is held where the thing is against the face, with its steel or with a coat over its steel.
                if not p.getContactPoints(env.robot_id, thing.body, linkIndexA=self.face, physicsClientId=env.cid):
                    continue
                holding.append(name)
                if pull > strongest:
                    held, strongest = name, pull
        self._hold(env, held, strongest)
        self.holding = holding if env.grasped else []

    def touch(self, env) -> float:
        """How hard the head is set down on things (N): what they push back with, all told."""
        push = 0.0
        for pt in p.getContactPoints(bodyA=env.robot_id, physicsClientId=env.cid):
            if int(pt[3]) in env._tool_links and int(pt[2]) != env.robot_id:
                push += max(0.0, float(pt[9]))
        return push

    def state(self, env) -> Dict[str, Any]:
        out = super().state(env)
        out.update(power=round(self.power, 3), pull=round(self.pull, 2), holding_all=list(self.holding),
                   touch=round(self.touch(env), 2))
        return out


# ------------------------------------------------------------------- welder --
class WelderHead(Head):
    key = "welder"
    title = "Welding torch"
    summary = ("A wire-feed torch. With the arc on and the wire a centimetre above steel or aluminium it lays "
               "a bead, and fuses two parts where it dwells on the seam between them.")
    on_label, off_label = "Arc on", "Arc off"
    floor = 0.0
    PARAMS = (
        P("stickout", "length", 0.012, "Distance from the end of the wire to where the arc lands.", 0.006, 0.02),
    )

    def urdf_args(self) -> Dict[str, float]:
        return {"stickout": float(self.params["stickout"])}

    def attach(self, env, links: Dict[str, int], joints: Dict[str, int]) -> None:
        self.tip = links["torch_tip"]
        self.wire = robotgen.WELDER["wire"]
        self.arc: Optional[Dict[str, Any]] = None
        self._set_group(env, [links["torch_base"], self.tip])

    def after_step(self, env) -> None:
        if not self.on:
            if self.arc is not None:
                env.welds.quench()
            self.arc = None
            self.note = ""
            return
        pos, R = self._link_frame(env, self.tip)
        axis = R[:, 2]
        tip = pos + axis * self.wire
        self.arc = env.welds.strike(env, tip, axis, float(env.config.timestep), HEAD_GROUP)
        self.note = "" if self.arc.get("lit") else f"No arc: {self.arc.get('why', '')}"

    def state(self, env) -> Dict[str, Any]:
        out = super().state(env)
        arc = self.arc or {}
        out.update(arc=bool(arc.get("lit")), arc_on=arc.get("on") if arc.get("lit") else None,
                   arc_point=arc.get("point") if arc.get("lit") else None, seam=arc.get("seam"),
                   reach=MAX_ARC_GAP, seams=env.welds.summary(env))
        return out


# ------------------------------------------------------------------- pusher --
class PusherHead(Head):
    key = "pusher"
    title = "Pusher"
    summary = ("A rod with a rubber end and no moving parts. It pushes things along, presses buttons, "
               "flips levers and knocks things over.")
    switch = False
    floor = 0.002
    PARAMS = (
        P("length", "length", 0.08, "Length of the rod.", 0.03, 0.2),
        P("tip_radius", "length", 0.016, "Radius of the rubber end.", 0.006, 0.04),
    )

    def urdf_args(self) -> Dict[str, float]:
        return {"length": float(self.params["length"]), "tip_radius": float(self.params["tip_radius"])}

    def attach(self, env, links: Dict[str, int], joints: Dict[str, int]) -> None:
        p.changeDynamics(env.robot_id, links["pusher_tip"], lateralFriction=get_material("rubber").friction,
                         spinningFriction=0.002, physicsClientId=env.cid)

    def drive(self, env, engage: float) -> None:
        self.on = False


HEAD_TYPES: Dict[str, type] = {
    "gripper": GripperHead, "suction": SuctionHead, "magnet": MagnetHead,
    "welder": WelderHead, "pusher": PusherHead,
}
HEAD_ALIASES = {
    "vacuum": "suction", "suction_cup": "suction", "vacuum_gripper": "suction", "electromagnet": "magnet",
    "torch": "welder", "welding_torch": "welder", "weld": "welder", "probe": "pusher", "push": "pusher",
    "parallel_gripper": "gripper", "fingers": "gripper",
}


def head_key(name: Any) -> str:
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    return HEAD_ALIASES.get(key, key)


def make_head(kind: str = "gripper", **params: Any) -> Head:
    key = head_key(kind)
    if key not in HEAD_TYPES:
        raise KeyError(f"Unknown tool head '{kind}'. Known: {', '.join(HEAD_TYPES)}")
    return HEAD_TYPES[key](**params)


def catalog_heads() -> List[Dict[str, Any]]:
    return [cls.catalog() for cls in HEAD_TYPES.values()]


# ------------------------------------------------------- what a head holds --
# What a head holds at rest is not what it can carry about: lifted off and swung
# to its place a load pulls harder than its weight. This much of the figure at
# rest is carried without slipping, on both arms and at the autopilot's pace.
CARRY_SHARE = 0.85


def steel_middle(plan: Any) -> Optional[np.ndarray]:
    """The middle of the steel in a thing, in its own frame: where a magnet comes down on it. None if it has none."""
    centres, weights = [], []
    for e in plan.elements:
        if e.collide and get_material(e.material or plan.material).magnetic:
            centres.append(np.asarray(e.position, dtype=np.float64)
                           + quat_to_matrix(e.rotation) @ np.asarray(e.centroid(), dtype=np.float64))
            weights.append(max(float(e.volume()), 1e-9))
    if not centres:
        return None
    return np.average(np.array(centres), axis=0, weights=np.array(weights))


# How finely a thing is looked at from above to work out a magnet's hold on it (m), and how many
# points that may come to: a wide plate is looked at more coarsely.
LANDING_GRID = 0.001
LANDING_POINTS = 60000
# Where the head and the thing are this close they count as touching (m), and so does what a turn
# of this much would bring against the face: a hammer's head that lies a degree off level is
# pressed level by the magnet coming down on it.
LANDING_TOUCH = 0.00005
LANDING_TILT = math.tan(math.radians(2.0))
# A thing held this near its balance point is held at it (m): it gives that much on the face.
LANDING_GIVE = 0.0003
# How much of the pull is counted on for a thing that has to swing up against the face first.
LANDING_SWING = 0.6
# Carried about, a thing is pushed sideways by this much of its weight, at its balance point. The
# lower that hangs under the face, the harder it levers the thing off: a bottle held by its cap.
CARRY_SWAY = 0.10
_AROUND = np.array([(math.cos(a), math.sin(a)) for a in np.linspace(0.0, 2 * math.pi, 48, endpoint=False)])


def magnet_landing(head: "Head", plan: Any, rotation: Sequence[float] = IDENTITY) -> Optional[Dict[str, Any]]:
    """Where a magnet comes down on a thing, and what it gets hold of there. None for a thing with no steel in it.

    The face comes straight down and stops on the highest point under the
    head: under its face, or under the wider wrist behind it when the face
    goes down into a crate. Each bit of the face then pulls on the steel
    straight below it, less across a gap, and less where the steel does not
    face it squarely. That is the sum the simulator makes while it runs
    (:meth:`MagnetHead.before_step`), made here from the thing's shape alone:
    a plate gets the whole pull, a ball a fraction of it, a weight with a
    knob on top hardly any.

    A pull that is enough for the weight is not yet a hold. A hammer taken
    by the middle of its head hangs beside its balance point: the handle
    drops, the head peels off the face and the pull goes with the gap. So
    the thing must also hang level: the pull, its weight and the push of the
    face where they touch have to balance, also while it is carried about
    (``CARRY_SWAY``). The heaviest it can be for that is the ``limit``, and
    the face comes down where that is greatest, which is as near the balance
    point as there is steel to hold.

    ``rotation`` is how the thing lies, turned from how it is made. The
    answer has ``point``, where the middle of the face ends up, measured from
    the thing's origin along the world's axes; ``pull`` (N) at full power
    there; ``limit`` (N), the most it may weigh to hang level; ``off`` (m),
    how far to the side its balance point is from where the pull acts, and
    ``below`` (m), how far under the face; ``swings``, whether the face
    meets it on an edge or a slope, so that it swings up against the face as
    it is picked up; and ``on``, the material the head lands on.
    """
    radius, force, reach = (float(head.params[k]) for k in ("radius", "force", "reach"))
    rotation = tuple(round(float(v), 5) for v in rotation)
    known = plan.__dict__.setdefault("_landings", {})
    key = (radius, force, reach, rotation, plan.material, plan.mass)
    if key not in known:
        if len(known) > 64:
            known.clear()
        known[key] = _magnet_landing(plan, rotation, radius, force, reach)
    found = known[key]
    return dict(found) if found is not None else None


def _magnet_landing(plan: Any, rotation: Sequence[float], radius: float, force: float, reach: float
                    ) -> Optional[Dict[str, Any]]:
    middle = steel_middle(plan)
    if middle is None:
        return None
    pairs = [(e, get_material(e.material or plan.material)) for e in plan.elements]
    for part in plan.parts:
        material = part.material or plan.material
        pairs += [(e, get_material(e.material or material)) for e in part.placed()]
    pairs = [(e.moved((0.0, 0.0, 0.0), rotation), material) for e, material in pairs if e.collide]
    elements = [e for e, _material in pairs]
    steel = [e for e, material in pairs if material.magnetic]
    R = quat_to_matrix(rotation)
    weight = R @ np.asarray(plan.mass_properties().com, dtype=np.float64)
    balance = weight[:2]
    m = robotgen.MAGNET
    body, wrist = radius + 0.0045, max(robotgen.WRIST_RADIUS, radius + 0.0045)
    length = m["coupling"] + m["body_length"] + m["face_thickness"]

    # The thing from above, once: how high it stands and how high its steel stands, on a fine grid.
    low, high = bounds(steel)
    span = high[:2] - low[:2]
    h = max(LANDING_GRID, math.sqrt(float((span[0] + 2 * wrist) * (span[1] + 2 * wrist)) / LANDING_POINTS))
    xs = np.arange(low[0] - wrist, high[0] + wrist + h, h)
    ys = np.arange(low[1] - wrist, high[1] + wrist + h, h)
    grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)
    flat = grid.reshape(-1, 2)
    top, which, _facing = top_surface(elements, flat)
    iron, piece, facing = top_surface(steel, flat)
    square = np.clip(facing[:, 2], 0.0, 1.0) ** 2            # the share of a point's pull that lifts
    acts = flat.copy()                                       # where that pull acts, seen from above
    for i, e in enumerate(steel):
        if e.kind in ("cylinder", "capsule"):
            wall = (piece == i) & (np.abs(facing @ quat_to_matrix(e.rotation)[:, 2]) < 1e-6)
            acts[wall] -= e.size[0] * facing[wall, :2]
    shape = grid.shape[:2]
    top, which, iron, square = (a.reshape(shape) for a in (top, which, iron, square))
    acts = acts.reshape(shape + (2,))

    def land(centre: np.ndarray) -> Optional[Dict[str, Any]]:
        i0, i1 = np.searchsorted(xs, (centre[0] - wrist, centre[0] + wrist))
        j0, j1 = np.searchsorted(ys, (centre[1] - wrist, centre[1] + wrist))
        window = (slice(i0, i1 + 1), slice(j0, j1 + 1))
        away = np.sum((grid[window] - centre) ** 2, axis=-1)
        height = top[window]
        under = np.where(away <= body * body, height, -np.inf)
        behind = np.where(away <= wrist * wrist, height, -np.inf)
        stop, touching = float(np.max(under)), under
        if float(np.max(behind)) - length > stop:
            stop, touching = float(np.max(behind)) - length, behind - length
        if not math.isfinite(stop):
            return None
        first = int(np.argmax(touching))
        landed = int(which[window].reshape(-1)[first])
        gap = stop - iron[window]
        felt = (away <= radius * radius) & (gap <= reach) & (gap > -0.003)
        lift = np.where(felt, MagnetHead.fade(np.where(felt, gap, 0.0)) * square[window], 0.0)
        total = float(np.sum(lift))
        pull = total * force * h * h / (math.pi * radius * radius)
        if pull <= 0.0:
            return {"point": (float(centre[0]), float(centre[1]), stop), "pull": 0.0, "limit": 0.0, "off": 0.0,
                    "below": 0.0, "swings": False, "on": pairs[landed][1].key}
        acting = np.tensordot(lift, acts[window], axes=([0, 1], [0, 1])) / total
        # It hangs level while the face can push back somewhere among the places they touch.
        near = np.sqrt(np.sum((grid[window] - grid[window].reshape(-1, 2)[first]) ** 2, axis=-1))
        patch = grid[window][touching >= stop - LANDING_TOUCH - LANDING_TILT * near]
        room = np.max(patch @ _AROUND.T, axis=0) + LANDING_GIVE - _AROUND @ acting
        lever = _AROUND @ (acting - balance) + CARRY_SWAY * max(0.0, stop - float(weight[2]))
        share, swings = 1.0, False
        if float(np.min(room)) < 0.0:
            # The pull acts beside where they touch, on a slope or past an edge. Then the thing does
            # not hang as it lies: the pull swings it up against the face about that edge, if it
            # has the leverage over the weight. How it hangs after that is not worked out here,
            # so only part of that is counted on.
            way = _AROUND[int(np.argmin(room))]
            edge = float(np.max(patch @ way))
            pulled, weighed = float(way @ acting) - edge, float(way @ balance) - edge
            share = LANDING_SWING * (1.0 if weighed <= pulled else pulled / weighed)
            swings = True
        elif np.any(lever > 1e-9):
            ratio = float(np.min(room[lever > 1e-9] / lever[lever > 1e-9]))
            share = ratio / (1.0 + ratio)
        return {"point": (float(centre[0]), float(centre[1]), stop), "pull": pull, "limit": pull * share,
                "off": float(np.linalg.norm(acting - balance)), "below": max(0.0, stop - float(weight[2])),
                "swings": swings, "on": pairs[landed][1].key}

    # Try it over the middle of the steel, over the balance point, and all over the steel between.
    # The ends of the steel are among them: the foot of a bracket is taken at its far edge, clear of the upright.
    step = max(radius / 3.0, float(np.max(span)) / 14.0)
    spots = [(R @ middle)[:2], balance]
    for x in np.linspace(low[0], high[0], int(math.ceil(span[0] / step)) + 1):
        for y in np.linspace(low[1], high[1], int(math.ceil(span[1] / step)) + 1):
            spots.append(np.array([x, y]))
    best: Optional[Dict[str, Any]] = None
    for spot in spots:
        found = land(np.asarray(spot, dtype=np.float64))
        if found is None:
            continue
        # The most it holds level; between two that hold the same, the one nearer the balance point.
        if best is None or found["limit"] > best["limit"] * 1.02 + 1e-9 or \
                (found["limit"] >= best["limit"] * 0.98 and found["off"] < best["off"] - 1e-4):
            best = found
        if best is not None and best["limit"] >= 0.97 * force:
            break                                            # the whole pull, held level: it gets no better
    return best


def magnet_pull(head: "Head", plan: Any, rotation: Sequence[float] = IDENTITY) -> Tuple[float, str]:
    """The pull (N) of a magnet at full power on a thing it has come down on, and the material it comes down on."""
    landing = magnet_landing(head, plan, rotation)
    if landing is None:
        return 0.0, ""
    return float(landing["pull"]), str(landing["on"])


# What two fingers need of a small thing on a table. Measured with the stock gripper over screws, rods,
# nuts and washers from M1.6 to M5 and #2 to #8, each standing and lying (tests/test_hardware.py):
FINGERTIP_CLEAR = 0.003      # the fingertips stop this far above what a thin thing lies on
THINNEST_GRIP = 0.0023       # a rod 2.2 mm thick was never held between the pads, one of 2.8 mm always
SURE_GRIP = 0.0028           # between the two, 2.5 mm, some were held and some were not
# How much of a thing has to stand above the fingertips for the pads to get hold of it every time:
# something round that lies down (a screw's shank), something narrow that stands (a pin, a set screw,
# a small sleeve) and something wide (a nut on its face).
FINGER_BITE = {"lying": 0.0035, "narrow": 0.005, "wide": 0.0015}
NARROW = 0.006               # thinner than this between the pads counts as narrow


def finger_bite(plan: Any, rotation: Sequence[float] = IDENTITY) -> Optional[Dict[str, Any]]:
    """What two fingers that come from above find to close on, for a thing made like this one.

    ``width`` is how thick it is between the pads (None where it has no grip
    of its own and is taken across its outline), ``top`` how high above what
    it lies on the piece they close on reaches, and ``shape`` whether that
    piece is round and lies down (``lying``), or else whether the thing is
    ``narrow`` or ``wide`` between the pads. None for a thing with nothing solid.
    """
    R = quat_to_matrix(rotation)
    solid = [e for e in plan.all_elements() if e.collide and e.kind != "drawn"]
    if not solid:
        return None
    up = R.T @ np.array([0.0, 0.0, 1.0])
    bottom = -max(float(e.support(-up)) for e in solid)
    width: Optional[float] = None
    here = solid
    if R[2, 2] > 0.9:
        grasps = [g for g in plan.grasps if not g.part and abs(float((R @ np.asarray(g.axis, dtype=np.float64))[2])) <= 0.3]
        if grasps:
            grasp = min(grasps, key=lambda g: g.width)
            width = float(grasp.width)
            across = np.cross(up, np.asarray(grasp.axis, dtype=np.float64))
            across /= max(float(np.linalg.norm(across)), 1e-12)
            station = float(np.asarray(grasp.position, dtype=np.float64) @ across)
            half = robotgen.GRIPPER["finger_width"] / 2
            # Every piece that reaches a millimetre or more into the strip the pads cover.
            here = [e for e in solid if float(e.support(across)) > station - half + 0.001
                    and -float(e.support(-across)) < station + half - 0.001] or solid
    highest = max(here, key=lambda e: float(e.support(up)))
    lying = highest.kind == "sphere"
    if highest.kind in ("cylinder", "capsule"):
        axis = quat_to_matrix(highest.rotation) @ np.array([0.0, 0.0, 1.0])
        lying = abs(float(axis @ up)) <= 0.7
    shape = "lying" if lying else ("narrow" if width is not None and width < NARROW else "wide")
    return {"width": width, "top": float(highest.support(up)) - bottom, "shape": shape}


def _too_small(plan: Any, rotation: Sequence[float] = IDENTITY) -> str:
    """Why two fingers cannot take hold of a thing this small at all. "" when they can."""
    bite = finger_bite(plan, rotation)
    if bite is None:
        return ""
    if bite["width"] is not None and bite["width"] < THINNEST_GRIP:
        return (f"it is {bite['width'] * 1000:.1f} mm thick where the fingers close, and the pads do not hold "
                f"anything thinner than {THINNEST_GRIP * 1000:.1f} mm")
    if bite["top"] <= FINGERTIP_CLEAR + 1e-9:
        return (f"it lies {bite['top'] * 1000:.1f} mm high, and the fingertips stop "
                f"{FINGERTIP_CLEAR * 1000:.0f} mm above what it lies on: they close over it")
    return ""


def _grip(head: "Head", plan: Any, rotation: Sequence[float] = IDENTITY) -> Tuple[Optional[float], str]:
    """The weight (N) this head holds at rest of a thing made like this one, or None and why it cannot take it."""
    if head.key == "gripper":
        opening = float(head.params["opening"])
        room = opening - GRASP_ROOM
        widths = [g.width for g in plan.grasps if not g.part]
        if not widths:
            return None, "it has no side a gripper can take hold of"
        if min(widths) > room:
            return None, (f"its narrowest grip is {min(widths) * 100:.1f} cm wide, and a gripper that opens "
                          f"{opening * 100:.1f} cm takes at most {room * 100:.1f} cm")
        small = _too_small(plan, rotation)
        if small:
            return None, small
        pads = head.params.get("pads")
        pad = get_material(pads).friction if has_material(pads) else 1.0
        surface = plan.friction if plan.friction is not None else get_material(plan.material).friction
        return 2.0 * float(head.params["force"]) * pad * surface, ""
    if head.key == "suction":
        if plan.top is None:
            return None, "it has no flat top for the cup to seal on"
        if plan.top_radius and plan.top_radius < float(head.params["cup_radius"]):
            return None, (f"its top is {plan.top_radius * 200:.1f} cm across, narrower than the "
                          f"{float(head.params['cup_radius']) * 200:.1f} cm cup")
        return float(head.params["force"]) * get_material(plan.material).seal, ""
    if head.key == "magnet":
        keys = {plan.material} | {e.material for e in plan.elements if e.material}
        if not any(get_material(k).magnetic for k in keys if k):
            return None, f"it is made of {get_material(plan.material).title.lower()}, which a magnet does not attract"
        # Steel counts as held once the pull is a little more than its weight (MagnetHead.after_step).
        pull, _landed = magnet_pull(head, plan, rotation)
        # Hardly any pull, unless the thing is so light that this little still lifts it (a small screw).
        if pull < 0.01 * float(head.params["force"]) and pull < 3.0 * MagnetHead.MARGIN * plan.total_mass() * 9.81:
            return None, "the way it lies, hardly any of its steel comes near the magnet's face"
        return pull / MagnetHead.MARGIN, ""
    return None, f"a {head.title.lower()} cannot carry things"


def can_hold(head: "Head", plan: Any, gravity: float = 9.81,
             rotation: Sequence[float] = IDENTITY) -> Tuple[bool, str]:
    """Can this head pick this thing up? ``(yes or no, and why not)``.

    Worked out from the head's settings and the thing's plan: its shape, what it is
    made of and what it weighs under this gravity. The numbers are the most the head
    holds at rest; a load close to them slips when it is swung about (:func:`hold_share`).
    ``rotation`` is how the thing lies, turned from how it is made (a magnet
    finds more steel under it on a bolt lying down than on one standing up).
    """
    capacity, why = _grip(head, plan, rotation)
    if capacity is None:
        return False, why
    mass = plan.total_mass()
    if mass * gravity > capacity:
        kilos = capacity / max(gravity, 1e-9)
        material = get_material(plan.material).title.lower()
        if head.key == "gripper":
            return False, f"it weighs {mass:.2f} kg and the pads can hold about {kilos:.2f} kg of {material}"
        if head.key == "suction":
            return False, f"it weighs {mass:.2f} kg and the seal on {material} carries about {kilos:.2f} kg"
        pull, landed = magnet_pull(head, plan, rotation)
        if pull >= 0.9 * float(head.params["force"]):
            return False, f"it weighs {mass:.2f} kg and the magnet holds about {kilos:.2f} kg of steel flat on its face"
        if landed and not get_material(landed).magnetic:
            return False, (f"it weighs {mass:.2f} kg and the magnet comes down on its "
                           f"{get_material(landed).title.lower()}: across that it holds about {kilos:.2f} kg")
        return False, (f"it weighs {mass:.2f} kg and its steel meets only part of the magnet's face, "
                       f"which holds about {kilos:.2f} kg of it")
    return True, ""


def _steady(head: "Head", plan: Any, rotation: Sequence[float] = IDENTITY) -> Optional[float]:
    """The weight (N) this head holds at rest without the thing turning on it. None if it cannot take it at all."""
    capacity, _why = _grip(head, plan, rotation)
    if capacity is None:
        return None
    if head.key == "magnet":
        landing = magnet_landing(head, plan, rotation)
        return min(capacity, float(landing["limit"]) / MagnetHead.MARGIN) if landing else 0.0
    return capacity


def hold_share(head: "Head", plan: Any, gravity: float = 9.81,
               rotation: Sequence[float] = IDENTITY) -> Optional[float]:
    """How much of what the head holds steadily at rest this thing weighs: 0.5 is half of it.

    Up to ``CARRY_SHARE`` it is carried about without slipping. Beyond that
    it comes off the table and may be dropped on the way (:func:`hold_warning`
    says why). None when the head cannot take the thing at all.
    """
    steady = _steady(head, plan, rotation)
    if steady is None:
        return None
    return float(min(99.0, plan.total_mass() * gravity / max(steady, 1e-9)))


OFF_BALANCE_SHARE = 0.75     # the same for a magnet that holds a thing off its balance point


# A load is carried well at this share of what the head holds steadily at rest: it leaves
# room for the arm speeding up and for the thing swinging.
EASY_SHARE = 0.7


def _force_for(head: "Head", share: float) -> Optional[int]:
    """The force setting at which a load that is ``share`` of the limit now would be carried well.

    Every holding head carries in proportion to its force. None if the head cannot be set that strong.
    """
    most = next((float(q.high) for q in head.PARAMS if q.name == "force" and q.high is not None), None)
    if most is None:
        return None
    force = int(math.ceil(float(head.params["force"]) * min(float(share), 1e6) / EASY_SHARE / 5.0) * 5)
    return force if force <= most else None


def tuned_to_hold(head: "Head", plan: Any, gravity: float = 9.81,
                  rotation: Sequence[float] = IDENTITY) -> Optional[Dict[str, Any]]:
    """What to change on a head of this kind so that it carries this thing well. None if no setting does.

    The answer holds only the settings that change: a gripper opened wide enough
    (``opening``), and any head made strong enough (``force``). Empty when the
    head carries the thing well as it is.
    """
    if not head.holds:
        return None
    limits = {q.name: q for q in head.PARAMS}
    change: Dict[str, Any] = {}
    if head.key == "gripper":
        widths = [g.width for g in plan.grasps if not g.part]
        if not widths:
            return None
        need = min(widths) + GRASP_ROOM
        if need > float(head.params["opening"]):
            opening = math.ceil(need * 100.0 - 1e-9) / 100.0
            if opening > float(limits["opening"].high):
                return None
            change["opening"] = opening
    trial = make_head(head.key, **{**head.params, **change})
    share = hold_share(trial, plan, gravity, rotation)
    if share is None:
        return None
    if share > EASY_SHARE:
        force = _force_for(trial, share)
        if force is None:
            return None
        change["force"] = force
        if not can_hold(make_head(head.key, **{**head.params, **change}), plan, gravity, rotation)[0]:
            return None
    return change


def hold_warning(head: "Head", plan: Any, gravity: float = 9.81,
                 rotation: Sequence[float] = IDENTITY) -> Optional[Dict[str, Any]]:
    """Why a thing this head can pick up may still be dropped on the way. None when it is held well.

    The answer has ``share`` (:func:`hold_share`), ``why``, which finishes a
    sentence that starts with the thing's name, and ``hint``, what to do
    about it.
    """
    if not can_hold(head, plan, gravity, rotation)[0]:
        return None
    share = hold_share(head, plan, gravity, rotation)
    if share is None:
        return None
    if head.key == "gripper" and share <= CARRY_SHARE:
        bite = finger_bite(plan, rotation)
        over = bite["top"] - FINGERTIP_CLEAR if bite else 1.0
        other = ("a magnet picks it up more surely" if get_material(plan.material).magnetic
                 else "a bigger one is held more surely")
        if bite and over < FINGER_BITE[bite["shape"]]:
            stand = " Stood on end it gives the fingers more to hold." if bite["shape"] == "lying" else ""
            return {"share": share,
                    "hint": f"The fingers sometimes miss this little: {other}.{stand}",
                    "why": f"is small for the gripper: it reaches {bite['top'] * 1000:.1f} mm high where the fingers "
                           f"close and the fingertips stop {FINGERTIP_CLEAR * 1000:.0f} mm above what it lies on, "
                           f"which leaves them {max(over, 0.0) * 1000:.1f} mm of it to hold"}
        if bite and bite["width"] is not None and bite["width"] < SURE_GRIP:
            return {"share": share,
                    "hint": f"The pads sometimes let go of something this thin: {other}.",
                    "why": f"is thin for the gripper: {bite['width'] * 1000:.1f} mm where the fingers close, and "
                           f"the pads hold {SURE_GRIP * 1000:.1f} mm and thicker every time"}
    carry = CARRY_SHARE
    if head.key == "magnet":
        # Hanging off its balance point or from an edge it swings: measured on bent rods (J and U
        # bolts), 78% and 81% of what holds at rest were dropped on the way; 59% of it, and a hammer
        # at 72%, were carried.
        found = magnet_landing(head, plan, rotation) or {}
        if float(found.get("limit", 0.0)) < 0.9 * float(found.get("pull", 0.0)):
            carry = OFF_BALANCE_SHARE
    if share <= carry:
        return None
    mass = plan.total_mass()
    title = head.title.lower()
    # A force that would carry it with room to spare, if the head can be set that strong.
    more = _force_for(head, share)
    stronger = (f", or give the {title} more force, for example "
                f"\"head\": {{\"type\": \"{head.key}\", \"force\": {more}}}") if more is not None else ""
    if head.key == "magnet":
        landing = magnet_landing(head, plan, rotation) or {}
        pull, limit = float(landing.get("pull", 0.0)), float(landing.get("limit", 0.0))
        if limit < 0.9 * pull:
            other = "Carry it with a gripper, or lay it so that its steel lies flat under the magnet."
            kilos = limit / MagnetHead.MARGIN / max(gravity, 1e-9)
            hint = f"Make it lighter{stronger}. {other}"
            if landing.get("swings"):
                return {"share": share, "hint": hint,
                        "why": f"weighs {mass:.2f} kg and does not lie level under the magnet: the face meets it "
                               f"on an edge or a slope, and it has to swing up against the face as it is lifted. "
                               f"About {kilos:.2f} kg does that safely; this may come off"}
            if float(landing["off"]) < 0.003:
                return {"share": share, "hint": hint,
                        "why": f"weighs {mass:.2f} kg and hangs from a small patch of the magnet's face, with its "
                               f"weight {landing['below'] * 100:.0f} cm below. Carried about, about {kilos:.2f} kg "
                               f"of it stays on; heavier than that it swings off"}
            return {"share": share, "hint": hint,
                    "why": f"weighs {mass:.2f} kg and the magnet can only take it {landing['off'] * 100:.1f} cm from "
                           f"its balance point, where about {kilos:.2f} kg hangs level. Heavier than that it tips "
                           f"on the face and may come off"}
    return {"share": share,
            "hint": f"Keep loads under {CARRY_SHARE * 100:.0f}% of the limit: make it lighter{stronger}.",
            "why": f"weighs {mass:.2f} kg, {share * 100:.0f}% of what the {title} holds at rest. That close to the "
                   f"limit it is likely to be dropped on the way"}


__all__: Sequence[str] = ("Head", "GripperHead", "SuctionHead", "MagnetHead", "WelderHead", "PusherHead",
                          "HEAD_TYPES", "make_head", "head_key", "catalog_heads", "HEAD_GROUP", "can_hold",
                          "hold_share", "hold_warning", "finger_bite", "CARRY_SHARE", "magnet_pull", "magnet_landing", "steel_middle",
                          "tuned_to_hold", "EASY_SHARE")
