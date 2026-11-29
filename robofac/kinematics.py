"""Forward kinematics of the Franka Panda arm used in the RoboFAC (ManiSkill) recordings.

Modified Denavit-Hartenberg parameters as published by Franka Emika. Returns the
tool-centre point (between the fingertips) in the world frame, given the
articulation state that ManiSkill records: root pose (position, quaternion
w-x-y-z), root velocity, then joint positions and joint velocities.
"""

from __future__ import annotations

import numpy as np

# (a, d, alpha) per joint, modified DH (Craig convention)
DH = [
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
]
FLANGE = 0.107        # joint 7 -> flange
TCP_OFFSET = 0.1034   # flange -> point between the fingertips


def _transform(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st, 0, a],
        [st * ca, ct * ca, -sa, -d * sa],
        [st * sa, ct * sa, ca, d * ca],
        [0, 0, 0, 1],
    ])


def quaternion_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def tcp_pose(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World position and rotation matrix of the tool-centre point for one articulation state row."""
    base = np.eye(4)
    base[:3, :3] = quaternion_matrix(state[3:7])
    base[:3, 3] = state[0:3]
    joints = state[13:20]
    pose = base
    for (a, d, alpha), theta in zip(DH, joints):
        pose = pose @ _transform(a, d, alpha, theta)
    pose = pose @ _transform(0.0, FLANGE + TCP_OFFSET, 0.0, -np.pi / 4)
    return pose[:3, 3], pose[:3, :3]


def gripper_width(state: np.ndarray) -> float:
    """Distance between the two fingers (sum of the two prismatic finger joints), metres."""
    return float(state[20] + state[21])
