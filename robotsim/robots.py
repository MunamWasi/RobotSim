from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import os


@dataclass(frozen=True)
class RobotSpec:
    """How to load one robot model and how to talk about its posture.

    The URDF is expected to follow the conventions in ``scripts/build_robots.py``:
    a ``tcp`` link at the grasp centre (+Z = approach direction, +X = the axis
    the fingers close along), two prismatic finger joints whose values are each
    finger's distance from the centre line, and optionally a ``wrist_camera``
    optical frame.
    """

    key: str
    display_name: str
    urdf_relpath: str          # relative to assets_dir
    ee_link_name: str
    base_position: List[float]
    base_rpy: List[float]
    use_fixed_base: bool = True
    # Arm joints at rest: gripper pointing straight down over the table.
    home_joint_positions: Optional[List[float]] = None
    finger_joint_names: Tuple[str, ...] = ("finger_left_joint", "finger_right_joint")
    camera_link_name: Optional[str] = "wrist_camera"
    # Posture branches, as (joint index, threshold, "greater" | "less"):
    # the elbow counts as "up" and the wrist as "normal" when the joint is on
    # that side of the threshold. Used by ik(..., elbow=, wrist=).
    elbow_up: Optional[Tuple[int, float, str]] = None
    wrist_normal: Optional[Tuple[int, float, str]] = None
    # Extra starting points for the IK solver (other branches of the arm).
    ik_seeds: Tuple[Tuple[float, ...], ...] = field(default_factory=tuple)


def _default_registry() -> Dict[str, RobotSpec]:
    return {
        "six_axis_arm": RobotSpec(
            key="six_axis_arm",
            display_name="Six-axis arm",
            urdf_relpath=os.path.join("urdf", "six_axis_arm.urdf"),
            ee_link_name="tcp",
            base_position=[0.0, 0.0, 0.42],
            base_rpy=[0.0, 0.0, 0.0],
            use_fixed_base=True,
            # Tool centre point at (0.45, 0, 0.72), pointing straight down.
            home_joint_positions=[0.0, 0.1684, 0.1522, 0.0, 1.2502, 0.0],
            elbow_up=(2, -1.5708, "greater"),
            wrist_normal=(4, 0.0, "greater"),
            ik_seeds=(
                (0.0, 0.1684, 0.1522, 3.1416, -1.2502, -3.1416),   # wrist flipped
                # Elbow below the shoulder line. On a table that only works
                # reaching back over the base, so these are a last resort.
                (-2.83, -0.895, -2.874, 3.1416, 0.943, 0.812),
                (-2.83, -0.895, -2.874, 0.0, -0.943, -2.33),
            ),
        ),
        "ur5_like": RobotSpec(
            key="ur5_like",
            display_name="UR5-like arm",
            urdf_relpath=os.path.join("urdf", "ur5_like.urdf"),
            ee_link_name="tcp",
            base_position=[0.0, 0.0, 0.42],
            base_rpy=[0.0, 0.0, 0.0],
            use_fixed_base=True,
            # Same tool pose as the six-axis arm's home.
            home_joint_positions=[-0.2450, -1.6876, 1.7538, -1.6370, -1.5708, -1.8158],
            elbow_up=(2, 0.0, "greater"),
            wrist_normal=(4, 0.0, "less"),
            ik_seeds=(
                (-0.245, -1.238, 1.252, 1.557, 1.5708, 1.326),     # wrist flipped
                (-0.245, -0.030, -1.754, 0.213, -1.5708, -1.816),  # elbow down
                (-0.245, -0.044, -1.252, 2.866, 1.5708, 1.326),    # elbow down, wrist flipped
            ),
        ),
    }


_REGISTRY: Dict[str, RobotSpec] = _default_registry()


def register_robot(spec: RobotSpec, replace: bool = False) -> RobotSpec:
    """Add a robot so the runner, the daemon and Studio can load it by key."""
    if spec.key in _REGISTRY and not replace:
        raise ValueError(f"Robot '{spec.key}' is already registered (pass replace=True)")
    _REGISTRY[spec.key] = spec
    return spec


def list_robot_specs() -> List[Dict[str, str]]:
    return [{"key": s.key, "display_name": s.display_name} for s in _REGISTRY.values()]


def get_robot_spec(key: str) -> RobotSpec:
    if key not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY.keys()))
        raise KeyError(f"Unknown robot '{key}'. Known: {known}")
    return _REGISTRY[key]


def resolve_urdf_path(assets_dir: str, spec: RobotSpec) -> str:
    p = os.path.join(assets_dir, spec.urdf_relpath)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"URDF not found for robot '{spec.key}': {p}\n"
            f"Expected at: {spec.urdf_relpath} under assets_dir={assets_dir}"
        )
    return p
