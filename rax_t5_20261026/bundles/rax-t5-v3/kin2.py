"""Pure-numpy forward kinematics / Jacobian / IK for both Nero arms (rax-policy-20261024).

Copied from sim_datagen_20261020/kin_np.py (BackArm, sha of source recorded in kin/SOURCES.json) and generalised to
either arm: the chain (body offsets, hinge axes, joint limits, tool point) is exported from the validated MuJoCo proxy
scene.mjb by export/export_chain_t4.py into kin/nero_{left,back}_chain.json. Frame: proxy world == sim/block_poses ==
v007 env frame, metres. q16 layout: [left j1-7, left w, back j1-7, back w].

This module is part of the delivered program: it reads only the chain JSON (a fixed robot-model constant) and joint
angles; it never reads simulator state.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COLS = {'left': slice(0, 7), 'back': slice(8, 15)}
GRIP = {'left': 7, 'back': 15}


def quat_wxyz_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_xyzw_to_mat(q):
    x, y, z, w = q
    return quat_wxyz_to_mat([w, x, y, z])


def mat_to_quat_xyzw(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def axis_angle(axis, a):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def rot_log(R):
    """so(3) log as a rotation vector."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    a = np.arccos(c)
    if a < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - a < 1e-6:
        M = (R + np.eye(3)) / 2
        ax = M[:, np.argmax(np.diag(M))]
        return a * ax / np.linalg.norm(ax)
    return a * v / (2 * np.sin(a))


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Arm:
    def __init__(self, side, path=None):
        assert side in COLS
        self.side = side
        path = path or HERE / f'nero_{side}_chain.json'
        d = json.loads(Path(path).read_text())
        assert d['meta']['side'] == side
        self.meta = d['meta']
        self.base_R = np.array(d['base_world']['R'])
        self.base_p = np.array(d['base_world']['p'])
        self.links = d['links']
        self.gc_local = np.array(d['tool']['gc_in_gripper_base'])
        self.lo = np.array(d['limits']['lo'])
        self.hi = np.array(d['limits']['hi'])
        self.cols = COLS[side]

    def fk(self, q7, all_frames=False, tool=None):
        """(p_tool, R_gripper_base) in world. tool: point in gripper_base frame (default gc)."""
        R, p = self.base_R.copy(), self.base_p.copy()
        origins, axes = [], []
        j = 0
        for L in self.links:
            p = p + R @ np.array(L['pos'])
            R = R @ quat_wxyz_to_mat(np.array(L['quat']))
            if L.get('axis') is not None:
                jp = np.array(L['jnt_pos'])
                origins.append(p + R @ jp)
                axes.append(R @ np.array(L['axis']))
                Rj = axis_angle(L['axis'], q7[j] - L['qpos0'])
                p = p + R @ (jp - Rj @ jp)
                R = R @ Rj
                j += 1
        assert j == 7
        pg = p + R @ (self.gc_local if tool is None else np.asarray(tool))
        if all_frames:
            return pg, R, np.array(origins), np.array(axes)
        return pg, R

    def jacobian(self, q7, tool=None):
        pg, R, o, a = self.fk(q7, all_frames=True, tool=tool)
        return np.vstack([np.cross(a, pg - o).T, a.T]), pg, R

    def ik(self, q_seed, p_target, R_target=None, iters=200, lam=1e-4, w_rot=0.05, tol_p=2e-5, tol_r=2e-4,
           max_step=0.2, tool=None):
        """Damped least squares to (p_target, R_target); joint limits clamped each iteration. Returns (q7, info)."""
        q = np.array(q_seed, float).copy()
        for it in range(iters):
            J, pg, R = self.jacobian(q, tool)
            ep = p_target - pg
            if R_target is not None:
                er = rot_log(R_target @ R.T)
                e = np.r_[ep, w_rot * er]
                Jx = np.vstack([J[:3], w_rot * J[3:]])
            else:
                er = np.zeros(3)
                e, Jx = ep, J[:3]
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                return q, dict(ok=True, iters=it, err_p=float(np.linalg.norm(ep)), err_r=float(np.linalg.norm(er)))
            dq = Jx.T @ np.linalg.solve(Jx @ Jx.T + lam * np.eye(len(e)), e)
            n = np.abs(dq).max()
            if n > max_step:
                dq *= max_step / n
            q = np.clip(q + dq, self.lo, self.hi)
        J, pg, R = self.jacobian(q, tool)
        ep = p_target - pg
        er = rot_log(R_target @ R.T) if R_target is not None else np.zeros(3)
        return q, dict(ok=bool(np.linalg.norm(ep) < 10 * tol_p and np.linalg.norm(er) < 10 * tol_r), iters=iters,
                       err_p=float(np.linalg.norm(ep)), err_r=float(np.linalg.norm(er)))
