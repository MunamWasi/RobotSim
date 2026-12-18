from __future__ import annotations
import math
import numpy as np
import pybullet as p

class Agent:
    def reset(self, obs, info):
        # env.ik(target_pos, target_orn) is provided by the runner
        self.ik = info["tools"]["ik"]

    def act(self, obs):
        cube = np.array(obs["cube_position"], dtype=np.float32)
        ee = np.array(obs["ee_position"], dtype=np.float32)

        # Position target: hover a bit above cube so it stays stable when you drag
        target_pos = cube + np.array([0.0, 0.0, 0.12], dtype=np.float32)

        # Orientation target: "look at" the cube (approx)
        d = (cube - ee).astype(np.float32)
        dx, dy, dz = float(d[0]), float(d[1]), float(d[2])

        yaw = math.atan2(dy, dx)
        horiz = math.sqrt(dx*dx + dy*dy) + 1e-6
        pitch = -math.atan2(dz, horiz)  # negative tends to pitch "down" toward cube
        roll = 0.0

        target_orn = np.array(p.getQuaternionFromEuler([roll, pitch, yaw]), dtype=np.float32)

        joints = self.ik(target_pos, target_orn)
        return {"joint_positions": joints, "gripper": 1.0}
