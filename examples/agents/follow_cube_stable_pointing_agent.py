from __future__ import annotations
import math
import numpy as np
import pybullet as p

def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v if n < 1e-8 else (v / n)

def wrap_to_pi(a: float) -> float:
    # maps angle to (-pi, pi]
    return (a + math.pi) % (2 * math.pi) - math.pi

def wrap_close(new: np.ndarray, ref: np.ndarray) -> np.ndarray:
    # adjust by +/- 2pi per joint to be closest to ref
    out = new.copy()
    for i in range(len(out)):
        a = float(out[i])
        r = float(ref[i])
        # try three candidates
        cands = [a, a + 2 * math.pi, a - 2 * math.pi]
        out[i] = min(cands, key=lambda x: abs(x - r))
        out[i] = wrap_to_pi(float(out[i]))
    return out

def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    # R is 3x3 rotation matrix (world_from_tool)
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
        self.prev = np.array(obs["joint_positions"], dtype=np.float32)
        self.alpha = 0.25  # smoothing (0..1). lower = smoother
        self.hover_z = 0.12

        # If you drag the cube super far, IK will look weird; clamp to a reasonable reach
        self.base = np.array([0.0, 0.0, 0.42], dtype=np.float32)
        self.max_reach = 0.95

    def act(self, obs):
        cube = np.array(obs["cube_position"], dtype=np.float32)

        # hover above cube
        target_pos = cube + np.array([0.0, 0.0, self.hover_z], dtype=np.float32)

        # clamp target within reach sphere (prevents bizarre folded poses when cube is far away)
        v = target_pos - self.base
        d = float(np.linalg.norm(v))
        if d > self.max_reach:
            target_pos = self.base + (v / (d + 1e-6)) * self.max_reach

        # IMPORTANT: aim tool +Z from hover point DOWN toward the cube
        z_axis = normalize(cube - target_pos)

        # stable "up" choice (avoid near-parallel)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(np.dot(up, z_axis))) > 0.95:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        x_axis = normalize(np.cross(up, z_axis))
        y_axis = normalize(np.cross(z_axis, x_axis))

        R = np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)
        target_orn = rotmat_to_quat(R)

        sol = np.array(self.ik(target_pos, target_orn), dtype=np.float32)

        # keep continuity (avoid wrist/elbow flips)
        sol = wrap_close(sol, self.prev)

        # smooth motion
        cmd = (1.0 - self.alpha) * self.prev + self.alpha * sol
        self.prev = cmd

        return {"joint_positions": cmd, "gripper": 1.0}
