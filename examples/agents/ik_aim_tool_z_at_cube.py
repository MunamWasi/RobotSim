from __future__ import annotations
import numpy as np
import pybullet as p
import math

def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return v
    return v / n

def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    # R is 3x3 rotation matrix (world_from_local)
    tr = float(np.trace(R))
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + float(R[0, 0]) - float(R[1, 1]) - float(R[2, 2])) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + float(R[1, 1]) - float(R[0, 0]) - float(R[2, 2])) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + float(R[2, 2]) - float(R[0, 0]) - float(R[1, 1])) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S
    return np.array([qx, qy, qz, qw], dtype=np.float32)

class Agent:
    def reset(self, obs, info):
        self.ik = info["tools"]["ik"]

    def act(self, obs):
        cube = np.array(obs["cube_position"], dtype=np.float32)
        ee = np.array(obs["ee_position"], dtype=np.float32)

        # target position: hover above cube
        target_pos = cube + np.array([0.0, 0.0, 0.12], dtype=np.float32)

        # Aim the TOOL's +Z axis at the cube.
        z_axis = _normalize(cube - ee)  # desired tool Z in world

        # Choose an "up" that isn't parallel to z_axis
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(np.dot(up, z_axis))) > 0.95:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        x_axis = _normalize(np.cross(up, z_axis))
        y_axis = _normalize(np.cross(z_axis, x_axis))

        # Rotation matrix columns = tool axes in world (world_from_tool)
        R = np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)
        target_orn = _rotmat_to_quat(R)

        joints = self.ik(target_pos, target_orn)
        return {"joint_positions": joints, "gripper": 1.0}
