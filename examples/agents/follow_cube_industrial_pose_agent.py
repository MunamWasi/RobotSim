from __future__ import annotations
import math
import numpy as np

def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v if n < 1e-8 else (v / n)

class Agent:
    def reset(self, obs, info):
        self.ik = info["tools"]["ik"]
        self.prev_x = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # tool x-axis continuity
        self.hover_z = 0.12

    def act(self, obs):
        cube = np.array(obs["cube_position"], dtype=np.float32)
        ee   = np.array(obs["ee_position"], dtype=np.float32)

        target_pos = cube + np.array([0.0, 0.0, self.hover_z], dtype=np.float32)

        # Aim tool +Z toward cube FROM hover point (points "down" at it)
        z_axis = normalize(cube - target_pos)

        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(np.dot(up, z_axis))) > 0.95:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        x_axis = normalize(np.cross(up, z_axis))
        y_axis = normalize(np.cross(z_axis, x_axis))

        # Prevent 180° roll flips: keep x_axis consistent with previous
        if float(np.dot(x_axis, self.prev_x)) < 0.0:
            x_axis = -x_axis
            y_axis = -y_axis

        self.prev_x = x_axis.copy()

        # rotation matrix columns = tool axes in world
        R = np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)

        # convert rotation matrix to quaternion (x,y,z,w)
        # (compact numeric method)
        tr = float(np.trace(R))
        if tr > 0:
            S = math.sqrt(tr + 1.0) * 2
            qw = 0.25 * S
            qx = (R[2,1] - R[1,2]) / S
            qy = (R[0,2] - R[2,0]) / S
            qz = (R[1,0] - R[0,1]) / S
        else:
            # fall back to simple stable branches
            i = int(np.argmax([R[0,0], R[1,1], R[2,2]]))
            if i == 0:
                S = math.sqrt(1.0 + float(R[0,0]) - float(R[1,1]) - float(R[2,2])) * 2
                qw = (R[2,1] - R[1,2]) / S
                qx = 0.25 * S
                qy = (R[0,1] + R[1,0]) / S
                qz = (R[0,2] + R[2,0]) / S
            elif i == 1:
                S = math.sqrt(1.0 + float(R[1,1]) - float(R[0,0]) - float(R[2,2])) * 2
                qw = (R[0,2] - R[2,0]) / S
                qx = (R[0,1] + R[1,0]) / S
                qy = 0.25 * S
                qz = (R[1,2] + R[2,1]) / S
            else:
                S = math.sqrt(1.0 + float(R[2,2]) - float(R[0,0]) - float(R[1,1])) * 2
                qw = (R[1,0] - R[0,1]) / S
                qx = (R[0,2] + R[2,0]) / S
                qy = (R[1,2] + R[2,1]) / S
                qz = 0.25 * S

        target_orn = np.array([qx, qy, qz, qw], dtype=np.float32)

        joints = self.ik(target_pos, target_orn)
        return {"joint_positions": joints, "gripper": 1.0}
