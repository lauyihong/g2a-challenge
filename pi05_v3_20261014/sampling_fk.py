"""Metrics for the offline sampling study (round 3, 2026-10-14). CPU; simulation environment (mujoco for FK).

usage: sampling_fk.py DUMP.npz
Strategies, all computed from the same 8 samples per window and seed:
  plain   sample 0 (what the policy returns today);
  reject  pi05_v3_phase.acceptable over samples in order, as V3Candidate does (threshold from phase_audit.json);
  medoid  pi05_v3_phase.medoid_index over the 8 samples;
  mean    element-wise mean of the 8 samples (reference only; not a candidate).
Release windows: release present, step error versus the recorded release, back-gripper-centre position at the
released command (proxy-model forward kinematics) minus the same at the recorded release, split into the
per-window mean over seeds ('bias') and the spread over seeds ('noise'); arm RMSE versus recorded commands.
Boundary windows: arm RMSE, kinematic RMSE, and how often a chunk opens the gripper where the recording does not.
"""
import sys
import json
import pathlib
import numpy as np
import mujoco
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
from pi05_v3_phase import acceptable, medoid_index, release_motion, OPEN

P = pathlib.Path(__file__).resolve().parent
THR = json.loads((P / 'phase_audit.json').read_text())['release_motion_rad_per_step']['threshold']
m = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb'))
d = mujoco.MjData(m)
jadr = [m.jnt_qposadr[m.joint(f'{a}_joint{j + 1}').id] for a in ['left', 'back'] for j in range(7)]
J = slice(8, 15)


def fk(q):
    d.qpos[:] = m.qpos0
    for i, a in enumerate(jadr):
        d.qpos[a] = q[i if i < 7 else i + 1]
    mujoco.mj_kinematics(m, d)
    return (d.body('back_gripper_link1').xpos + d.body('back_gripper_link2').xpos) / 2


def pick(samples, hist, how):
    if how == 'plain':
        return samples[0]
    if how == 'mean':
        return samples.mean(0)
    if how == 'medoid':
        return samples[medoid_index(samples)]
    for c in samples:
        if acceptable(hist, c, THR)[0]:
            return c
    return samples[0]


def first_open(c, hist):
    k, motion = release_motion(hist, c)
    return k, motion


z = np.load(sys.argv[1])
STRATS = ['plain', 'reject', 'medoid', 'mean']
out = dict(dump=pathlib.Path(sys.argv[1]).name, threshold=THR, release={}, boundary={})
for how in STRATS:
    per_block = {}
    for block in (1, 2):
        idx = [i for i, mt in enumerate(z['rel_meta']) if mt[1] == block]
        has, err, moving, rmse, offs = [], [], [], [], []
        win_bias, win_noise = [], []
        for i in idx:
            rec, hist, back = z['rel_rec'][i], z['rel_hist'][i], int(z['rel_meta'][i][2])
            ref = fk(rec[back])
            w = []
            for seed_samples in z['rel_chunks'][i]:
                c = pick(seed_samples.astype(np.float64), hist, how)
                k, motion = first_open(c, hist)
                has.append(k is not None)
                rmse.append(float(np.sqrt(((c[:, J] - rec[:, J]) ** 2).mean())))
                if k is not None:
                    err.append(k - back)
                    moving.append(motion > THR)
                    o = (fk(c[k]) - ref) * 1000
                    offs.append(o)
                    w.append(o)
            if len(w) >= 2:
                w = np.array(w)
                win_bias.append(w.mean(0))
                win_noise.append(w.std(0))
        offs = np.array(offs)
        per_block[str(block)] = dict(
            samples=len(has), release_fraction=float(np.mean(has)),
            mean_release_step_error=float(np.mean(err)) if err else None, mean_abs_release_step_error=float(np.mean(np.abs(err))) if err else None,
            moving_release_fraction=float(np.mean(moving)) if moving else None, arm_rmse_rad=float(np.mean(rmse)),
            release_offset_mean_xyz_mm=np.round(offs.mean(0), 2).tolist() if len(offs) else None,
            release_offset_rms_xy_mm=float(np.sqrt((offs[:, :2] ** 2).sum(1).mean())) if len(offs) else None,
            release_offset_within_10mm_xy=float((np.linalg.norm(offs[:, :2], axis=1) < 10).mean()) if len(offs) else None,
            release_offset_within_5mm_xy=float((np.linalg.norm(offs[:, :2], axis=1) < 5).mean()) if len(offs) else None,
            bias_rms_xy_mm=float(np.sqrt((np.array(win_bias)[:, :2] ** 2).sum(1).mean())) if win_bias else None,
            noise_rms_xy_mm=float(np.sqrt((np.array(win_noise)[:, :2] ** 2).sum(1).mean())) if win_noise else None)
    out['release'][how] = per_block
    rm, km, opens = [], [], []
    for i in range(len(z['bnd_meta'])):
        rec, hist = z['bnd_rec'][i], z['bnd_hist'][i]
        ref = np.array([fk(x) for x in rec])
        for seed_samples in z['bnd_chunks'][i]:
            c = pick(seed_samples.astype(np.float64), hist, how)
            rm.append(float(np.sqrt(((c[:, J] - rec[:, J]) ** 2).mean())))
            km.append(float(np.sqrt(((np.array([fk(x) for x in c]) - ref) ** 2).sum(1).mean()) * 1000))
            opens.append(first_open(c, hist)[0] is not None)
    out['boundary'][how] = dict(samples=len(rm), arm_rmse_rad=float(np.mean(rm)), grip_centre_rmse_mm=float(np.mean(km)),
                                spurious_open_fraction=float(np.mean(opens)))
    print(how, json.dumps(out['release'][how]), json.dumps(out['boundary'][how]), flush=True)
dest = pathlib.Path(sys.argv[1]).with_suffix('.json')
dest.write_text(json.dumps(out, indent=2))
print('SAMPLING_FK_DONE', dest, flush=True)
