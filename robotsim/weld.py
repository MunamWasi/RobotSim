"""Welding: where two parts can be joined, and what an arc does there.

A *seam* is a line along which two weldable parts meet: the top of the gap
between two plates lying side by side (a butt joint), or the outline of a
plate lying on another (a lap joint). Seams are found from the geometry of the
scene, so they follow the parts if those are moved before they are joined.

An arc is struck when the torch is switched on with the end of its wire close
above something weldable. Where the arc dwells on a seam, the seam fuses, a
few millimetres at a time. Go too fast, or too far to one side, and the metal
does not get the heat it needs: the bead is laid, but the parts stay apart.
Once enough of a seam is fused the two parts are one piece.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p

from .geometry import quat_to_matrix
from .materials import get_material
from .things import Thing, origin_pose

CELL = 0.005                # a seam fuses in pieces this long (m)
BEAD_RADIUS = 0.005         # the arc heats this far around where it lands (m)
DWELL = 0.25                # seconds of arc a piece of seam needs before it fuses
MAX_ARC_GAP = 0.024         # the arc reaches this far from the end of the wire (m)
MAX_TRAVEL_SPEED = 2 * BEAD_RADIUS / DWELL      # the fastest pass that still fuses (m/s), 0.04
GOOD_TRAVEL_SPEED = 0.02    # a comfortable speed for a sound weld (m/s)
STRENGTH = 40000.0          # newtons a fused seam carries per metre
TORCH_ACCESS = 0.022        # a part standing higher than this beside a seam keeps the torch off it (m)
_FACE_GAP = (-0.0015, 0.0025)


@dataclass
class Seam:
    a: str                              # the part the seam is measured on
    b: str
    kind: str                           # "butt" | "lap"
    segments: List[Tuple[np.ndarray, np.ndarray]]       # straight runs, in a's frame
    cells: np.ndarray                   # (N, 3) points along the seam, in a's frame
    dose: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fused: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    @property
    def length(self) -> float:
        return float(sum(np.linalg.norm(e - s) for s, e in self.segments))

    @property
    def fused_length(self) -> float:
        return float(self.fused.sum()) * CELL

    @property
    def coverage(self) -> float:
        return float(self.fused.mean()) if len(self.fused) else 0.0


def _weldable_boxes(thing: Thing) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
    """(centre, rotation, half extents, material) of a thing's weldable boxes, in its own frame."""
    out = []
    for e in thing.plan.elements:
        if e.kind != "box" or not e.collide:
            continue
        material = get_material(e.material or thing.plan.material)
        if not material.weldable:
            continue
        out.append((np.asarray(e.position, dtype=np.float64), quat_to_matrix(e.rotation),
                    np.asarray(e.size, dtype=np.float64) / 2, material.key))
    return out


def _faces(centre: np.ndarray, R: np.ndarray, half: np.ndarray):
    """The six faces of a box: (centre, normal, u, v, half u, half v, thickness along the normal)."""
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for sign in (1.0, -1.0):
            yield (centre + sign * half[i] * R[:, i], sign * R[:, i], R[:, j], R[:, k],
                   float(half[j]), float(half[k]), float(2 * half[i]))


def _clip(polygon: List[np.ndarray], hu: float, hv: float) -> List[np.ndarray]:
    """Clip a 2D polygon to the rectangle [-hu, hu] x [-hv, hv]."""
    def cut(points: List[np.ndarray], axis: int, limit: float, keep_below: bool) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for n, current in enumerate(points):
            previous = points[n - 1]
            inside_c = (current[axis] <= limit) if keep_below else (current[axis] >= limit)
            inside_p = (previous[axis] <= limit) if keep_below else (previous[axis] >= limit)
            if inside_c != inside_p:
                t = (limit - previous[axis]) / (current[axis] - previous[axis])
                out.append(previous + t * (current - previous))
            if inside_c:
                out.append(current)
        return out

    for axis, limit in ((0, hu), (1, hv)):
        polygon = cut(polygon, axis, limit, True)
        if not polygon:
            return []
        polygon = cut(polygon, axis, -limit, False)
        if not polygon:
            return []
    return polygon


def _area(polygon: Sequence[np.ndarray]) -> float:
    total = 0.0
    for n, q in enumerate(polygon):
        r = polygon[(n + 1) % len(polygon)]
        total += float(q[0] * r[1] - r[0] * q[1])
    return abs(total) / 2


def find_seams(a: Thing, b: Thing, pose_a, pose_b) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Where two parts meet so that a torch pointing down can join them.

    Returns straight runs ``(kind, start, end)`` in world coordinates.
    """
    pos_a, Ra = np.asarray(pose_a[0], dtype=np.float64), quat_to_matrix(pose_a[1])
    pos_b, Rb = np.asarray(pose_b[0], dtype=np.float64), quat_to_matrix(pose_b[1])
    runs: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for ca, Rea, ha, metal_a in _weldable_boxes(a):
        box_a = (pos_a + Ra @ ca, Ra @ Rea, ha)
        for cb, Reb, hb, metal_b in _weldable_boxes(b):
            if metal_a != metal_b:
                continue                    # steel does not weld to aluminium
            box_b = (pos_b + Rb @ cb, Rb @ Reb, hb)
            runs.extend(_box_seams(box_a, box_b))
    return runs


def _box_seams(box_a, box_b) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    runs: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for fa_c, fa_n, fa_u, fa_v, fa_hu, fa_hv, a_thick in _faces(*box_a):
        for fb_c, fb_n, fb_u, fb_v, fb_hu, fb_hv, b_thick in _faces(*box_b):
            if float(np.dot(fa_n, fb_n)) > -0.985:
                continue
            gap = float(np.dot(fb_c - fa_c, fa_n))
            if not (_FACE_GAP[0] <= gap <= _FACE_GAP[1]):
                continue
            # b's face in the 2D frame of a's face
            corners = []
            for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                corner = fb_c + su * fb_hu * fb_u + sv * fb_hv * fb_v - fa_c
                corners.append(np.array([float(np.dot(corner, fa_u)), float(np.dot(corner, fa_v))]))
            overlap = _clip(corners, fa_hu, fa_hv)
            if len(overlap) < 3 or _area(overlap) < 2e-6:
                continue

            def world(q: np.ndarray, lift: float = 0.0) -> np.ndarray:
                return fa_c + q[0] * fa_u + q[1] * fa_v + lift * fa_n

            centroid = np.mean(overlap, axis=0)
            upright = abs(float(fa_n[2]))
            if upright < 0.35:
                # Side by side: the seam runs along the top of where the two faces meet.
                tops = [float(world(q)[2]) for q in overlap]
                top = max(tops)
                for n, q in enumerate(overlap):
                    r = overlap[(n + 1) % len(overlap)]
                    if tops[n] < top - 0.0015 or tops[(n + 1) % len(overlap)] < top - 0.0015:
                        continue
                    if float(np.linalg.norm(r - q)) < 0.004:
                        continue
                    runs.append(("butt", world(q, gap / 2), world(r, gap / 2)))
            elif upright > 0.9:
                # One lying on the other: the seam is the outline of the upper one on the lower one.
                upper_is_b = float(fa_n[2]) > 0
                upper_thick = b_thick if upper_is_b else a_thick
                if upper_thick > TORCH_ACCESS:
                    continue
                lower_hu, lower_hv = (fa_hu, fa_hv)
                if not upper_is_b:
                    # a is the upper part: its own face outline is the seam where b reaches beyond it.
                    continue
                for n, q in enumerate(overlap):
                    r = overlap[(n + 1) % len(overlap)]
                    if float(np.linalg.norm(r - q)) < 0.004:
                        continue
                    mid = (q + r) / 2
                    # Room on the lower part beyond this edge, or it is the lower part's own edge.
                    room = min(lower_hu - abs(mid[0]), lower_hv - abs(mid[1]))
                    if room < 0.003:
                        continue
                    out = mid - centroid
                    along = (r - q) / np.linalg.norm(r - q)
                    out = out - np.dot(out, along) * along
                    out = out / (np.linalg.norm(out) or 1.0) * 0.0015
                    runs.append(("lap", world(q + out), world(r + out)))
    return runs


class WeldBook:
    """Everything welded in a scene: seams, how much of each is fused, and the beads laid down."""

    def __init__(self) -> None:
        self.seams: List[Seam] = []
        self.beads: List[Dict[str, Any]] = []       # {"body", "link", "p" (link frame)}
        self.joints: Dict[Tuple[str, str], int] = {}        # pair -> constraint id
        self.version = 0
        self.arc: Optional[Dict[str, Any]] = None
        self._poses: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._last_bead: Optional[Tuple[int, np.ndarray]] = None

    # ---- seams ----
    def refresh(self, env, force: bool = False) -> None:
        """Find the seams again where a part has moved since they were last worked out."""
        things = [t for t in env.things.values() if not t.plan.parts and _weldable_boxes(t)]
        poses = {t.name: origin_pose(env.cid, t) for t in things}
        moved = force or set(poses) != set(self._poses)
        if not moved:
            for name, (pos, orn) in poses.items():
                old = self._poses[name]
                if float(np.linalg.norm(pos - old[0])) > 0.001 or abs(float(np.dot(orn, old[1]))) < 0.99999:
                    moved = True
                    break
        if not moved:
            return
        self._poses = poses
        kept = {(s.a, s.b): s for s in self.seams if s.fused.any()}
        seams: List[Seam] = list(kept.values())
        for i, a in enumerate(things):
            for b in things[i + 1:]:
                for first, second in ((a, b), (b, a)):
                    if (first.name, second.name) in kept or (second.name, first.name) in kept:
                        continue
                    runs = find_seams(first, second, poses[first.name], poses[second.name])
                    if not runs:
                        continue
                    seam = self._make_seam(first, second, runs, poses[first.name])
                    if seam is not None and not any({s.a, s.b} == {seam.a, seam.b} for s in seams):
                        seams.append(seam)
        self.seams = seams
        self.version += 1

    @staticmethod
    def _make_seam(a: Thing, b: Thing, runs, pose_a) -> Optional[Seam]:
        pos, R = np.asarray(pose_a[0]), quat_to_matrix(pose_a[1])
        segments, cells = [], []
        for _kind, start, end in runs:
            s, e = R.T @ (start - pos), R.T @ (end - pos)
            length = float(np.linalg.norm(e - s))
            count = max(1, int(round(length / CELL)))
            for k in range(count):
                cells.append(s + (e - s) * ((k + 0.5) / count))
            segments.append((s, e))
        if not cells:
            return None
        pts = np.array(cells)
        return Seam(a.name, b.name, runs[0][0], segments, pts, np.zeros(len(pts)), np.zeros(len(pts), dtype=bool))

    def seam_between(self, a: str, b: str) -> Optional[Seam]:
        return next((s for s in self.seams if {s.a, s.b} == {a, b}), None)

    def coverage(self, a: str, b: str) -> float:
        seam = self.seam_between(a, b)
        return seam.coverage if seam is not None else 0.0

    def fused_length(self, a: str, b: str) -> float:
        seam = self.seam_between(a, b)
        return seam.fused_length if seam is not None else 0.0

    # ---- the arc ----
    def strike(self, env, tip: np.ndarray, axis: np.ndarray, dt: float, torch_group: int) -> Dict[str, Any]:
        """One tick with the torch on. ``tip`` is the end of the wire, ``axis`` the way it points."""
        end = tip + axis * MAX_ARC_GAP
        hits = p.rayTestBatch([tip.tolist()], [end.tolist()], collisionFilterMask=~torch_group & 0xFFFF,
                              physicsClientId=env.cid)
        hit = hits[0]
        body, link = int(hit[0]), int(hit[1])
        if body < 0:
            self.arc = {"lit": False, "why": "too far from the work"}
            return self.arc
        name = env._body_name(body)
        thing = env.things.get(name)
        material = get_material(thing.link_materials.get(link, thing.plan.material)) if thing is not None else None
        if material is None or not material.weldable:
            what = material.title.lower() if material is not None else name
            self.arc = {"lit": False, "why": f"{what} does not weld", "on": name}
            return self.arc
        point = np.array(hit[3], dtype=np.float64)
        self.arc = {"lit": True, "on": name, "point": [float(v) for v in point],
                    "gap": float(np.linalg.norm(point - tip))}
        self._lay_bead(env, body, link, point)
        self.refresh(env)
        changed = False
        for seam in self.seams:
            a = env.things.get(seam.a)
            if a is None or name not in (seam.a, seam.b):
                continue
            pos, orn = origin_pose(env.cid, a)
            local = quat_to_matrix(orn).T @ (point - pos)
            near = np.linalg.norm(seam.cells - local, axis=1) <= BEAD_RADIUS
            if not near.any():
                continue
            seam.dose[near] += dt
            now = seam.dose >= DWELL
            if (now != seam.fused).any():
                seam.fused = now
                changed = True
                self._join(env, seam)
            self.arc["seam"] = [seam.a, seam.b]
        if changed:
            self.version += 1
        return self.arc

    def quench(self) -> None:
        self.arc = None
        self._last_bead = None

    def _lay_bead(self, env, body: int, link: int, point: np.ndarray) -> None:
        if self._last_bead is not None and self._last_bead[0] == body:
            if float(np.linalg.norm(point - self._last_bead[1])) < 0.002:
                return
        self._last_bead = (body, point.copy())
        if link < 0:
            name = env._body_name(body)
            thing = env.things.get(name)
            pos, orn = origin_pose(env.cid, thing) if thing is not None else p.getBasePositionAndOrientation(
                body, physicsClientId=env.cid)
        else:
            state = p.getLinkState(body, link, physicsClientId=env.cid)
            pos, orn = state[4], state[5]
        local = quat_to_matrix(orn).T @ (point - np.asarray(pos, dtype=np.float64))
        if len(self.beads) < 6000:
            self.beads.append({"body": body, "link": link, "p": [round(float(v), 5) for v in local]})
            self.version += 1

    def _join(self, env, seam: Seam) -> None:
        """Hold two parts together as strongly as the fused length of their seam allows."""
        if seam.fused.sum() < 2:
            return
        key = (seam.a, seam.b)
        strength = STRENGTH * seam.fused_length
        if key not in self.joints:
            a, b = env.things[seam.a], env.things[seam.b]
            pa, qa = p.getBasePositionAndOrientation(a.body, physicsClientId=env.cid)
            pb, qb = p.getBasePositionAndOrientation(b.body, physicsClientId=env.cid)
            inv_p, inv_q = p.invertTransform(pa, qa)
            rel_p, rel_q = p.multiplyTransforms(inv_p, inv_q, pb, qb)
            self.joints[key] = p.createConstraint(
                a.body, -1, b.body, -1, p.JOINT_FIXED, [0, 0, 0],
                parentFramePosition=rel_p, childFramePosition=[0, 0, 0],
                parentFrameOrientation=rel_q, childFrameOrientation=[0, 0, 0, 1],
                physicsClientId=env.cid,
            )
        p.changeConstraint(self.joints[key], maxForce=strength, physicsClientId=env.cid)

    # ---- reporting ----
    def describe(self, env, cells: bool = False) -> Dict[str, Any]:
        """Seams and beads for a renderer.

        ``path`` is where each seam runs in the world now. ``segments`` is
        the same in the frame of the part it is measured on (``body``), which
        stays true while that part is carried about. With ``cells`` every
        seam also lists the points it fuses at, in that frame, and which of
        them have fused: ``"fused": "0011100"``.
        """
        seams = []
        for seam in self.seams:
            a = env.things.get(seam.a)
            if a is None:
                continue
            pos, orn = origin_pose(env.cid, a)
            R = quat_to_matrix(orn)
            extra: Dict[str, Any] = {}
            if cells:
                extra["cells"] = [[round(float(v), 5) for v in c] for c in seam.cells]
                extra["fused"] = "".join("1" if f else "0" for f in seam.fused)
            seams.append({
                **extra,
                "between": [seam.a, seam.b],
                "kind": seam.kind,
                "body": int(a.body),
                "segments": [[[round(float(v), 5) for v in s], [round(float(v), 5) for v in e]]
                             for s, e in seam.segments],
                "path": [[[round(float(v), 5) for v in pos + R @ s], [round(float(v), 5) for v in pos + R @ e]]
                         for s, e in seam.segments],
                "length": round(seam.length, 4),
                "fused_length": round(seam.fused_length, 4),
                "coverage": round(seam.coverage, 3),
            })
        return {"version": self.version, "seams": seams, "beads": self.beads,
                "good_speed": GOOD_TRAVEL_SPEED, "max_speed": MAX_TRAVEL_SPEED}

    def summary(self, env) -> List[Dict[str, Any]]:
        """The seams as an agent needs them: where they run now, and how much is done."""
        out = []
        for seam in self.describe(env)["seams"]:
            out.append({k: seam[k] for k in ("between", "kind", "path", "length", "fused_length", "coverage")})
        return out


__all__: Sequence[str] = ("WeldBook", "Seam", "find_seams", "CELL", "DWELL", "MAX_ARC_GAP",
                          "GOOD_TRAVEL_SPEED", "MAX_TRAVEL_SPEED", "BEAD_RADIUS")
