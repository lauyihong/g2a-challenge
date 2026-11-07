"""Offline metrics of the exported RAX-AM Task5 models on the held-out VALIDATION demos (nominal + RAX-retargeted
offsets), numpy forward (the inference code path). Teacher-forced: true skill pointer and progress, true observed joints.
  executor : per skill, working-arm tool-point error (FK, mm) of the predicted command rows 0 and 15 vs the labels,
             max joint error (rad); also the same with the offsets zeroed (does the executor use the perception input?)
  selector : current-skill accuracy (classifier), remaining-rows MAE where the true remainder < 64, and the same for
             the median-duration timing rule (ablation reference)
usage: offline_eval_t5.py VARIANT DATA_DIR BUNDLE_OR_MODEL_DIR OUT_JSON [--stride 16]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('variant')
ap.add_argument('data')
ap.add_argument('models')
ap.add_argument('out')
ap.add_argument('--stride', type=int, default=16)
a = ap.parse_args()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
import am_common as C  # noqa: E402
from kin2 import Arm  # noqa: E402

V = a.variant
md = Path(a.models)
md = md / 'models' if (md / 'models').is_dir() else md
ex = C.NumpyMLP(md / f'exec_{V}.npz')
cl = C.NumpyMLP(md / f'selcls_{V}.npz')
rm = C.NumpyMLP(md / f'selrem_{V}.npz')
out_mu, out_sd, dur = ex.p['out_mu'], ex.p['out_sd'], ex.p['dur_med']
z = np.load(Path(a.data) / f'data_{V}_validation.npz')
G = C.n_skills(V)
arms = {0: Arm('left'), 1: Arm('back')}
t0 = time.time()
R = {g: dict(e0=[], e15=[], e0_nooff=[], e0_gapn=[], jmax=[]) for g in range(G)}
RNG = np.random.default_rng(0)
S = dict(acc=[], rem_err=[], rem_err_med=[])
for n in range(len(z['L'])):
    b = z['base'][n]
    T = int(z['L'][n])
    ts = np.arange(0, T, a.stride)
    X, XN, XG, Y, Q, GG = [], [], [], [], [], []
    XC, XR, RT, KS = [], [], [], []
    for t in ts:
        g, ks, rem = int(z['g'][b, t]), int(z['ks'][b, t]), int(z['rem'][b, t])
        q = z['q'][n, t].astype(np.float64)
        last = z['cmd'][n, t - 1].astype(np.float64) if t > 0 else q
        gap = last - q
        ev3 = z['ev3'][b, t].astype(np.float64)
        off = z['off'][n, g // C.NP].astype(np.float64)
        X.append(C.exec_features(V, g, ks, dur, q, gap, ev3, off))
        XN.append(C.exec_features(V, g, ks, dur, q, gap, ev3, np.zeros(5)))
        gn = gap.copy(); gn[np.r_[0:7, 8:15]] += RNG.normal(0, 0.003, 14)
        XG.append(C.exec_features(V, g, ks, dur, q, gn, ev3, off))
        Y.append(z['cmd'][n, t:t + C.CHUNK].astype(np.float64))
        Q.append(q)
        GG.append(g)
        XC.append(C.cls_features(q, gap, ev3, off, t))
        XR.append(C.rem_features(V, g, ks, dur, q, gap, ev3, off, t))
        RT.append(rem)
        KS.append(ks)
    X, XN, XG, Y, Q, GG = np.array(X), np.array(XN), np.array(XG), np.array(Y), np.array(Q), np.array(GG)
    for XX, key in ((X, 'pred'), (XN, 'nooff'), (XG, 'gapn')):
        P = ex(XX) * out_sd[GG] + out_mu[GG]
        P = P.reshape(len(GG), C.CHUNK, 16) + Q[:, None]
        for i, g in enumerate(GG):
            arm_i = C.TARGET_ARM[V][g // C.NP]
            cols = C.ARM_COLS[arm_i]
            arm = arms[arm_i]
            e0 = np.linalg.norm(arm.fk(P[i, 0, cols])[0] - arm.fk(Y[i, 0, cols])[0]) * 1000
            if key == 'pred':
                e15 = np.linalg.norm(arm.fk(P[i, 15, cols])[0] - arm.fk(Y[i, 15, cols])[0]) * 1000
                R[g]['e0'].append(e0)
                R[g]['e15'].append(e15)
                R[g]['jmax'].append(float(np.abs(P[i] - Y[i])[:, np.r_[0:7, 8:15]].max()))
            else:
                R[g]['e0_' + key].append(e0)
    lc = cl(np.array(XC))
    S['acc'] += list(lc.argmax(1) == GG)
    rp = rm(np.array(XR))[:, 0] * C.REM_CAP
    RT, KS = np.array(RT), np.array(KS)
    m = RT < C.REM_CAP
    S['rem_err'] += list(np.abs(rp - RT)[m])
    S['rem_err_med'] += list(np.abs(np.clip(dur[GG] - KS, 0, C.REM_CAP) - RT)[m])
skills = {}
for g in range(G):
    r = R[g]
    if not r['e0']:
        continue
    skills[C.skill_name(g)] = dict(n=len(r['e0']), tool_err_row0_mm_mean=float(np.mean(r['e0'])), tool_err_row0_mm_p95=float(np.percentile(r['e0'], 95)),
                                   tool_err_row15_mm_mean=float(np.mean(r['e15'])), tool_err_row15_mm_p95=float(np.percentile(r['e15'], 95)),
                                   tool_err_row0_mm_mean_offsets_zeroed=float(np.mean(r['e0_nooff'])),
                                   tool_err_row0_mm_mean_gap_noise_3mrad=float(np.mean(r['e0_gapn'])),
                                   max_joint_err_rad_mean=float(np.mean(r['jmax'])))
allv = lambda k: float(np.mean(np.concatenate([R[g][k] for g in range(G) if R[g][k]])))
res = dict(variant=V, models=str(md), n_trajectories=int(len(z['L'])), n_val_demos=int(len(z['stems'])), stride=a.stride,
           overall=dict(tool_err_row0_mm_mean=allv('e0'), tool_err_row15_mm_mean=allv('e15'), tool_err_row0_mm_mean_offsets_zeroed=allv('e0_nooff'), tool_err_row0_mm_mean_gap_noise_3mrad=allv('e0_gapn'),
                        selector_cls_acc=float(np.mean(S['acc'])), selector_rem_mae_rows=float(np.mean(S['rem_err'])),
                        median_timing_rem_mae_rows=float(np.mean(S['rem_err_med']))),
           skills=skills, seconds=round(time.time() - t0, 1))
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res['overall'], indent=1))
for k, v in skills.items():
    print(f"{k:16s} n={v['n']:5d} row0 {v['tool_err_row0_mm_mean']:6.2f} mm (p95 {v['tool_err_row0_mm_p95']:6.2f})  row15 {v['tool_err_row15_mm_mean']:6.2f}  no-offset {v['tool_err_row0_mm_mean_offsets_zeroed']:6.2f}  gap-noise {v['tool_err_row0_mm_mean_gap_noise_3mrad']:6.2f}  jmax {v['max_joint_err_rad_mean']:.4f}")
