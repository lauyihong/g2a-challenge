"""TRAINING-TIME TEACHER ONLY (not part of the served bundle): RAX's rigid retargeting + IK, used to make augmented
training segments (a demo segment moved onto a random target offset). Copied verbatim in substance from
rax_policy_20261024/program/controller.py (weights / retarget / _slerp_z, v4 constants: PUSH_EXTRA_M = 0, PUSH_DZ_M = 0,
BLEND_IN_S = 1.0, BLEND_OUT_S = 1.5, IK_MAX_ERR_M = 0.001); the original file is not modified or imported.
"""
import numpy as np

from geom import yaw_of
from kin2 import Arm

ARMS = {0: Arm('left'), 1: Arm('back')}
BLEND_IN_S, BLEND_OUT_S, IK_MAX_ERR_M = 1.0, 1.5, 0.001


def stroke_end(cmd, seg):
    """Row of the farthest commanded tool point from its push-start position within the stroke (as RAX Plan)."""
    arm = ARMS[seg['arm']]
    f = seg['frames']
    f0 = f['push']
    f1 = min(f['retreat'], f['settle'], seg['row1'])
    p0, _ = arm.fk(cmd[f0, arm.cols])
    dist = np.array([np.linalg.norm(arm.fk(cmd[i, arm.cols])[0] - p0) for i in range(f0, f1)])
    return int(f0 + np.nonzero(dist >= dist.max() - 5e-4)[0][0])


def weights(seg, n):
    f = seg['frames']
    a, p, s = f['approach'] - seg['row0'], f['push'] - seg['row0'], f['settle'] - seg['row0']
    full = max(p - int(BLEND_IN_S * 30), 1)
    out_len = int(BLEND_OUT_S * 30)
    i = np.arange(n)
    w = np.clip((i - a) / full, 0, 1)
    w = np.minimum(w, np.clip((n - 1 - i) / out_len, 0, 1)) if n - s > out_len else np.minimum(w, np.where(i < s, 1.0, 0.0))
    return 0.5 - 0.5 * np.cos(np.pi * w)


def _slerp_z(Rt, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ Rt


def retarget(rows, seg, est_pose):
    """rows: the segment's commands [n,16]; seg: dict(arm, ref_pose, frames, row0); est_pose: new target pose."""
    arm = ARMS[seg['arm']]
    ref = np.array(seg['ref_pose'])
    dyaw = yaw_of(est_pose[3:]) - yaw_of(ref[3:])
    dyaw = float(np.arctan2(np.sin(dyaw), np.cos(dyaw)))
    c, s = np.cos(dyaw), np.sin(dyaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    shift = est_pose[:2] - ref[:2]
    out = rows.copy()
    n = len(rows)
    w = weights(seg, n)
    rep = dict(ik_rejected=0, max_dq=0.0)
    for i in range(n):
        if w[i] <= 1e-6:
            continue
        qt = rows[i, arm.cols]
        p, Rt = arm.fk(qt)
        p2 = p.copy()
        p2[:2] = (Rz[:2, :2] @ (p[:2] - ref[:2])) + ref[:2] + shift
        if w[i] < 1.0:
            p2 = p + w[i] * (p2 - p)
        R2 = Rz @ Rt if w[i] >= 1.0 else _slerp_z(Rt, w[i] * dyaw)
        qn, info = arm.ik(qt, p2, R2, iters=60)
        if info['err_p'] > IK_MAX_ERR_M:
            qn, info = arm.ik(qt, p2, R2, iters=200)
        if info['err_p'] > IK_MAX_ERR_M:
            rep['ik_rejected'] += 1
            qn = qt
        out[i, arm.cols] = qn
        rep['max_dq'] = max(rep['max_dq'], float(np.abs(qn - qt).max()))
    return out, rep
