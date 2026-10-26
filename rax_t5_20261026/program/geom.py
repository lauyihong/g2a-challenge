"""Block geometry helpers (part of the delivered program; numpy only).

Block size 150 x 50 x 30 mm: the official Jenga block of the station asset (Foundation01 / TowerL2_01 geometry, used by
v007 and the precision devset probe) and consistent with the T4 demos' layout (50.0 mm slot pitch, 150 mm layer width).
Poses: [x, y, z, qx, qy, qz, qw] in the env frame, metres (the official pose_fields).
"""
import numpy as np

SIZE = np.array([0.150, 0.050, 0.030])
HALF = SIZE / 2


def qmat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_quat(a):
    return np.array([0.0, 0.0, np.sin(a / 2), np.cos(a / 2)])


def yaw_of(q):
    x, y, z, w = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


CORNER_SIGNS = np.array([[sx, sy, sz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)], float)
EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
TOP_EDGES = [(4, 5), (6, 7), (4, 6), (5, 7)]


def corners(pose, half=HALF):
    """[8, 3] world corners of a block (index bits: x, y, z sign; 4-7 are the top face)."""
    R = qmat(pose[3:])
    return pose[:3] + (CORNER_SIGNS * half) @ R.T


def edge_points(pose, edges=EDGES, n=12, half=HALF):
    """[len(edges) * n, 3] points sampled along the given box edges (endpoints excluded)."""
    C = corners(pose, half)
    s = (np.arange(n) + 0.5) / n
    return np.concatenate([C[a] + (C[b] - C[a]) * s[:, None] for a, b in edges])
