"""Pinhole camera model of the four official cameras (part of the delivered program; numpy only).

Constants come from program/cameras_t4.json (source: official station stage sha 5c96b410 for poses, T4 demo provenance
for intrinsics; see export/camera_extract.py). Static cameras are fixed in the world (env) frame; wrist cameras are fixed
in their arm's gripper_base frame and are placed with the program's own forward kinematics of the measured joints.
project() returns pixel coordinates in the OFFICIAL observation orientation (static cameras rotated 180 deg).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# rax-t5: cameras_t5.json = cameras_t4.json with the two static principal points refined on SimData train renders
# (export/calib_static_t5.py); the wrist cameras are unchanged.
_CAMS = json.loads((HERE / 'cameras_t5.json').read_text())
NAMES = ('left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera')


class Camera:
    def __init__(self, name, R_world=None, c_world=None):
        d = _CAMS[name]
        self.name = name
        self.K = np.array(d['K'], float)
        self.W, self.H = d['resolution_wh']
        self.rot180 = bool(d['rotate_180'])
        self.R = np.array(d['R'], float) if R_world is None else R_world
        self.c = np.array(d['c'], float) if c_world is None else c_world

    @classmethod
    def static(cls, name):
        assert _CAMS[name]['frame'] == 'world'
        return cls(name)

    @classmethod
    def wrist(cls, name, R_gb, p_gb):
        """Wrist camera placed by the gripper_base pose (R_gb, p_gb) in world (from the program's FK)."""
        d = _CAMS[name]
        Rl, cl = np.array(d['R'], float), np.array(d['c'], float)
        return cls(name, R_gb @ Rl, p_gb + R_gb @ cl)

    def project(self, P):
        """P [..., 3] world points (m) -> (uv [..., 2] in the official image orientation, depth [...])."""
        X = (np.asarray(P, float) - self.c) @ self.R  # camera coordinates (x right, y down, z forward)
        z = X[..., 2]
        uv = (X[..., :2] / np.maximum(z, 1e-6)[..., None]) * self.K[[0, 1], [0, 1]] + self.K[[0, 1], [2, 2]]
        if self.rot180:
            uv = np.stack([self.W - 1 - uv[..., 0], self.H - 1 - uv[..., 1]], -1)
        return uv, z

    def ray(self, uv):
        """Pixel (official orientation) -> unit ray direction in world."""
        uv = np.asarray(uv, float)
        if self.rot180:
            uv = np.stack([self.W - 1 - uv[..., 0], self.H - 1 - uv[..., 1]], -1)
        x = (uv[..., 0] - self.K[0, 2]) / self.K[0, 0]
        y = (uv[..., 1] - self.K[1, 2]) / self.K[1, 1]
        d = np.stack([x, y, np.ones_like(x)], -1) @ self.R.T
        return d / np.linalg.norm(d, axis=-1, keepdims=True)
