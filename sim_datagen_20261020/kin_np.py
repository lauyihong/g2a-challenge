"""Pure-numpy forward kinematics / Jacobian / IK for the back arm (D1 teacher).

The chain (body offsets, hinge axes) is exported once from the validated MuJoCo proxy (scene.mjb on Aliyun) by
export_chain.py and stored in nero_back_chain.json, so the Isaac process on AutoDL needs no extra package.
Frame: proxy world == sim/block_poses == v007 env frame, metres.  q16 layout: [left j1-7, left w, back j1-7, back w].

Tool point ("gc", gripper centre): mean of back_gripper_link1/2 body origins at the model's default finger
positions, expressed as a fixed point in the back_gripper_base frame -- the same point E6 (relabel_v6.kin) used.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BACK = slice(8, 15)


def quat_wxyz_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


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
    if np.pi - a < 1e-6:  # near pi: use the symmetric part
        M = (R + np.eye(3)) / 2
        ax = M[:, np.argmax(np.diag(M))]
        return a * ax / np.linalg.norm(ax)
    return a * v / (2 * np.sin(a))


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class BackArm:
    def __init__(self, path=HERE / 'nero_back_chain.json'):
        d = json.loads(Path(path).read_text())
        self.meta = d['meta']
        self.base_R = np.array(d['base_world']['R'])
        self.base_p = np.array(d['base_world']['p'])
        self.links = d['links']  # ordered back_link1..7, then fixed bodies down to back_gripper_base
        self.gc_local = np.array(d['tool']['gc_in_gripper_base'])
        self.lo = np.array(d['limits']['lo'])
        self.hi = np.array(d['limits']['hi'])

    def fk(self, q7, all_frames=False):
        """Return (p_gc, R_gripper_base) in world; with all_frames also the joint origins/axes in world."""
        R, p = self.base_R.copy(), self.base_p.copy()
        origins, axes = [], []
        j = 0
        for L in self.links:
            p = p + R @ np.array(L['pos'])
            R = R @ quat_wxyz_to_mat(np.array(L['quat']))
            if L.get('axis') is not None:
                jp = np.array(L['jnt_pos'])
                o = p + R @ jp
                a = R @ np.array(L['axis'])
                origins.append(o)
                axes.append(a)
                Rj = axis_angle(L['axis'], q7[j] - L['qpos0'])
                # rotation about the axis through jnt_pos (body frame)
                p = p + R @ (jp - Rj @ jp)
                R = R @ Rj
                j += 1
        assert j == 7
        pg = p + R @ self.gc_local
        if all_frames:
            return pg, R, np.array(origins), np.array(axes)
        return pg, R

    def jacobian(self, q7):
        pg, R, o, a = self.fk(q7, all_frames=True)
        Jv = np.cross(a, pg - o).T
        Jw = a.T
        return np.vstack([Jv, Jw]), pg, R

    def ik(self, q_seed, p_target, R_target=None, iters=200, lam=1e-4, w_rot=0.05, tol_p=2e-5, tol_r=2e-4,
           max_step=0.2):
        """Damped least squares to (p_target, R_target). R_target None -> position only (3 rows).
        Returns (q7, info). Joint limits are clamped every iteration."""
        q = np.array(q_seed, float).copy()
        for it in range(iters):
            J, pg, R = self.jacobian(q)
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
        J, pg, R = self.jacobian(q)
        ep = p_target - pg
        er = rot_log(R_target @ R.T) if R_target is not None else np.zeros(3)
        return q, dict(ok=bool(np.linalg.norm(ep) < 10 * tol_p and np.linalg.norm(er) < 10 * tol_r), iters=iters,
                       err_p=float(np.linalg.norm(ep)), err_r=float(np.linalg.norm(er)))
