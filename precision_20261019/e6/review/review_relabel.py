"""Adversarial review of E6 relabel (independent re-derivation; read-only on all inputs).

Writes only e6/review/review_relabel.json. Run with evaluation/simulation/.venv/bin/python -I.
Independent of relabel_v6.py: own lift/r detection (with threshold sensitivity), own central-difference Jacobian with
a quaternion orientation error, own w(t), own array/symlink/events checks.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

B = Path('/nvme4/tower-challenge-training')
C = B / 'comparison'
SRC = C / 'prepared'
R6 = C / 'prepared_relabel_v6'
HDF = B / 'data/data/task3-2_vertical_stacking_2'
OUT = B / 'evaluation/precision_20261019/e6/review'

proto = json.loads((C / 'data_protocol.json').read_text())['split']
TEST = set(proto['test'])


def hook(ev, args):
    if ev == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0])
        if any(t in p for t in TEST):
            raise RuntimeError('REVIEW: test file opened ' + p)


sys.addaudithook(hook)
import h5py  # noqa: E402
import mujoco  # noqa: E402
sys.path.insert(0, str(B))
from pi05_v3_phase import episode_features  # noqa: E402

M = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb'))
D = mujoco.MjData(M)
LJ = [M.jnt_qposadr[M.joint(f'left_joint{j + 1}').id] for j in range(7)]
BJ = [M.jnt_qposadr[M.joint(f'back_joint{j + 1}').id] for j in range(7)]
L1, L2 = M.body('back_gripper_link1').id, M.body('back_gripper_link2').id
GB = M.body('back_gripper_base').id


def fk(q16):
    D.qpos[:] = M.qpos0
    D.qpos[LJ] = q16[0:7]
    D.qpos[BJ] = q16[8:15]
    mujoco.mj_kinematics(M, D)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, D.xmat[GB])
    return (D.xpos[L1] + D.xpos[L2]) / 2, quat


def quat_err(qa, qb):
    """rotation vector of qa * conj(qb) (world frame)."""
    qc = np.zeros(4)
    neg = np.zeros(4)
    mujoco.mju_negQuat(neg, qb)
    mujoco.mju_mulQuat(qc, qa, neg)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, qc, 1.0)
    return v


def jac_cd(q16, h=1e-5):
    J = np.zeros((6, 7))
    for j in range(7):
        qp, qm = q16.copy(), q16.copy()
        qp[8 + j] += h
        qm[8 + j] -= h
        cp, Rp = fk(qp)
        cm, Rm = fk(qm)
        J[:3, j] = (cp - cm) / (2 * h)
        J[3:, j] = quat_err(Rp, Rm) / (2 * h)
    return J


def s(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def w_profile(t, tr, tret):
    w = np.zeros_like(t)
    ta, tf = tr - 2.0, tr - 0.5
    up = (t >= ta) & (t < tf)
    w[up] = s((t[up] - ta) / 1.5)
    w[(t >= tf) & (t < tret)] = 1.0
    dn = t >= tret
    w[dn] = 1.0 - s((t[dn] - tret) / 1.0)
    return w


norm = dict(np.load(C / 'runs/pi05v3_G_events_s42_cont7500_lr5e6_20261015/pi_normalization.npz'))
rep = {'episodes': {}, 'errors': []}
# directory hygiene
train_dirs = sorted(p.name for p in (R6 / 'train').iterdir())
val_dirs = sorted(p.name for p in (R6 / 'validation_eval').iterdir())
rep['train_dirs_equal_split_train'] = train_dirs == sorted(proto['train'])
rep['val_dirs_equal_split_validation'] = val_dirs == sorted(proto['validation'])
all_names = [str(p.relative_to(R6)) for p in R6.rglob('*')]
rep['any_test_name_in_tree'] = any(t in n for n in all_names for t in TEST)
rep['n_tree_entries'] = len(all_names)
hm = {1: [], 2: []}
for split_dir, eps in (('train', proto['train']), ('validation_eval', proto['validation'])):
    for e in eps:
        assert e not in TEST
        er = {}
        with h5py.File(HDF / f'{e}.hdf5', 'r') as f:
            lq = f['leader/qpos'][:].astype(np.float64)
            oq = f['observations/qpos'][:].astype(np.float64)
            bp = f['sim/block_poses'][:].astype(np.float64)
            ph = f['sim/task_phase'][:]
            t = f['sim/time'][:].astype(np.float64)
            tm = json.loads(f['sim'].attrs['target_mapping'])
            names = json.loads(f['sim'].attrs['phase_names'])
        info = json.loads((R6 / 'relabel' / split_dir / e / 'info.json').read_text())
        dq30_s = np.load(R6 / 'relabel' / split_dir / e / 'delta_q30.npy')
        w30_s = np.load(R6 / 'relabel' / split_dir / e / 'w30.npy')
        dq10_s = np.load(R6 / 'relabel' / split_dir / e / 'delta_q10.npy')
        my_dq30 = np.zeros((len(t), 7))
        my_w = np.zeros((len(t), 2))
        for slot, x in enumerate(tm):
            k = x['block_index']
            goal = np.asarray(x['goal'], float)
            z = bp[:, k, 2] - bp[0, k, 2]
            rs = {}
            for thr in (0.005, 0.010, 0.020):
                lift = int(np.flatnonzero(z > thr)[0])
                op = lift + int(np.flatnonzero(lq[lift:, 15] >= 0.06)[0])
                rs[thr] = op - 1
            r = rs[0.010]
            ret = r + int(np.flatnonzero(ph[r:] == names.index('retreat'))[0])
            dp = goal[:2] - bp[r, k, :2]
            dp = dp * min(1.0, 0.006 / np.linalg.norm(dp))
            q = lq[r].copy()
            J = jac_cd(q)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.r_[dp, 0, 0, 0, 0])
            c0, R0 = fk(q)
            q1 = q.copy()
            q1[8:15] += dq
            c1, R1 = fk(q1)
            co, _ = fk(oq[r])
            hm[slot + 1].append((co - bp[r, k, :3]) * 1000)
            bi = info['blocks'][slot]
            w = w_profile(t, t[r], t[ret])
            my_w[:, slot] = w
            my_dq30 += w[:, None] * dq[None]
            # block heights / gripper status inside the ramp-up
            ia = int(np.searchsorted(t, t[r] - 2.0))
            er[f'block{slot + 1}'] = dict(
                block_index=k, r=r, r_builder=bi['r'], r_thr_sensitivity=list(rs.values()), retreat=ret,
                retreat_builder=bi['retreat_frame'], retreat_after_r_s=float(t[ret] - t[r]),
                dp_mm=(dp * 1000).tolist(), dp_builder_mm=bi['dp_mm'],
                dp_absdiff_um=float(np.abs(dp * 1000 - np.asarray(bi['dp_mm'])).max() * 1000),
                dq_maxabs_diff_vs_builder_rad=float(np.abs(dq - np.asarray(bi['dq_rad'])).max()),
                dq_maxabs_rad=float(np.abs(dq).max()),
                fk_shift_mm=((c1 - c0) * 1000).tolist(), fk_resid_mm=float(np.linalg.norm((c1 - c0) - np.r_[dp, 0]) * 1000),
                rot_change_deg=float(np.degrees(np.linalg.norm(quat_err(R1, R0)))),
                new_hand_target_err_mm=float(np.linalg.norm(bp[r, k, :2] + (c1 - c0)[:2] - goal[:2]) * 1000),
                hand_minus_block_obs_mm=((co - bp[r, k, :3]) * 1000).tolist(),
                grip_closed_ramp_to_r=bool((lq[ia:r + 1, 15] < 0.06).all()),
                phase_at_r=names[int(ph[r])], phase_at_ramp_start=names[int(ph[ia])])
        src = np.load(SRC / e / 'source_indices.npy')
        er['w30_maxdiff'] = float(np.abs(my_w - w30_s).max())
        er['dq30_maxdiff'] = float(np.abs(my_dq30 - dq30_s).max())
        er['dq10_equals_dq30_src'] = bool(np.array_equal(dq10_s, dq30_s[src]))
        er['windows_overlap'] = bool(((my_w[:, 0] > 0) & (my_w[:, 1] > 0)).any())
        rows = np.abs(dq10_s).max(1) > 0
        for name in ('actions', 'state'):
            old = np.load(SRC / e / f'{name}.npy')
            new = np.load(R6 / split_dir / e / f'{name}.npy')
            exp = old.copy()
            exp[rows, 8:15] = (old[rows, 8:15].astype(np.float64) + dq10_s[rows]).astype(np.float32)
            er[f'{name}_bitequal_expected'] = bool(np.array_equal(new, exp))
            cols = np.r_[0:8, 15:old.shape[1]]
            er[f'{name}_other_cols_bitequal'] = bool(np.array_equal(new[:, cols], old[:, cols]))
            er[f'{name}_shape'] = list(new.shape)
        a_old = np.load(SRC / e / 'actions.npy')
        a_new = np.load(R6 / split_dir / e / 'actions.npy')
        er['events_identical'] = bool(np.array_equal(episode_features(a_old, norm['action_scale'], 'events'),
                                                     episode_features(a_new, norm['action_scale'], 'events')))
        ln = {}
        for p in (R6 / split_dir / e).iterdir():
            if p.is_symlink():
                ln[p.name] = os.readlink(p) == str(SRC / e / p.name)
            else:
                ln[p.name] = 'regular'
        er['entries'] = ln
        er['relabel_rows_10hz'] = int(rows.sum())
        er['relabel_rows_contiguous_blocks'] = int((np.diff(rows.astype(int)) == 1).sum() + int(rows[0]))
        rep['episodes'][e] = dict(split=split_dir, **er)
        print('OK', split_dir, e[:14], er['block1']['r'] == er['block1']['r_builder'], round(er['dq30_maxdiff'], 9), flush=True)

E = rep['episodes'].values()
for o in (1, 2):
    arr = np.array(hm[o][:40])
    rep[f'hand_minus_block_train_mean_mm_block{o}'] = arr.mean(0).tolist()
    rep[f'hand_minus_block_train_sd_mm_block{o}'] = arr.std(0).tolist()
    bb = [x[f'block{o}'] for x in E]
    rep[f'block{o}_summary'] = dict(
        r_all_match=all(x['r'] == x['r_builder'] for x in bb),
        r_threshold_sensitive=[x for x in bb if len(set(x['r_thr_sensitivity'])) > 1 and False] == [],
        r_thr_varies_n=sum(len(set(x['r_thr_sensitivity'])) > 1 for x in bb),
        retreat_all_match=all(x['retreat'] == x['retreat_builder'] for x in bb),
        dp_max_absdiff_um=max(x['dp_absdiff_um'] for x in bb),
        dq_max_diff_rad=max(x['dq_maxabs_diff_vs_builder_rad'] for x in bb),
        fk_resid_max_mm=max(x['fk_resid_mm'] for x in bb),
        rot_change_max_deg=max(x['rot_change_deg'] for x in bb),
        new_hand_target_err_max_mm=max(x['new_hand_target_err_mm'] for x in bb),
        retreat_after_r_s=[min(x['retreat_after_r_s'] for x in bb), max(x['retreat_after_r_s'] for x in bb)],
        grip_closed_all=all(x['grip_closed_ramp_to_r'] for x in bb),
        phase_at_r=sorted({x['phase_at_r'] for x in bb}), phase_at_ramp_start=sorted({x['phase_at_ramp_start'] for x in bb}),
        train_dp_mean_mm=np.mean([x['dp_mm'] for x, s_ in zip(bb, E) if s_['split'] == 'train'], 0).tolist())
keys = ['w30_maxdiff', 'dq30_maxdiff']
rep['max_w30_diff'] = max(x['w30_maxdiff'] for x in E)
rep['max_dq30_diff'] = max(x['dq30_maxdiff'] for x in E)
for k in ('dq10_equals_dq30_src', 'actions_bitequal_expected', 'state_bitequal_expected', 'actions_other_cols_bitequal',
          'state_other_cols_bitequal', 'events_identical'):
    rep['all_' + k] = all(x[k] for x in E)
rep['any_window_overlap'] = any(x['windows_overlap'] for x in E)
rep['symlinks_ok'] = all(all(v is True for kk, v in x['entries'].items() if kk not in ('actions.npy', 'state.npy'))
                         and x['entries'].get('actions.npy') == 'regular' and x['entries'].get('state.npy') == 'regular' for x in E)
rep['entry_names'] = sorted({kk for x in E for kk in x['entries']})
rep['relabel_rows_total'] = sum(x['relabel_rows_10hz'] for x in E)
rep['contiguous_blocks_per_episode'] = sorted({x['relabel_rows_contiguous_blocks'] for x in E})
OUT.mkdir(exist_ok=True)
(OUT / 'review_relabel.json').write_text(json.dumps(rep, indent=1))
print('REVIEW_SUMMARY', json.dumps({k: v for k, v in rep.items() if k != 'episodes'}))
