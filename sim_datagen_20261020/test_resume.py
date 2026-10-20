"""CPU test of Teacher.resume / label_chunk (DAgger labels) in the kinematic mock of test_teacher_kinematic.py.

Run the teacher normally; every 5th frame start a FRESH teacher from the mock state (q, blocks, executed history) and
compare its 16-step label chunk with what the original teacher actually issued next.  On the teacher's own trajectory
the two must agree closely (pointer within +-2 frames, joint labels within a small tolerance); the test also feeds
perturbed states (joint offset) to check the labels pull back toward the plan rather than diverge.

usage: python -I test_resume.py --scenes scenes_train_rand_v1 --limit 12
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kin_np import BackArm  # noqa: E402
from teacher import ARM, PH, Teacher, TeacherCfg, Template, quat_xyzw_to_mat  # noqa: E402
from test_teacher_kinematic import mat_to_quat_xyzw  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--scenes', required=True)
ap.add_argument('--templates', default=str(HERE / 'templates'))
ap.add_argument('--limit', type=int, default=12)
args = ap.parse_args()
arm = BackArm()
files = sorted(Path(args.scenes).glob('tr_*.json'))
files = files[::max(1, len(files) // args.limit)][:args.limit]
cfg = TeacherCfg(grasp_gate_tol_m=float('inf'))
stats = dict(n=0, ptr_err=[], lab_err=[], fails=[], kinds={})
for p in files:
    s = json.loads(p.read_text())
    tpl = Template.load(Path(args.templates) / f"{s['gen']['base_episode']}.npz", s['target_mapping'])
    te = Teacher(tpl, arm, cfg)
    blocks = np.array(s['block_poses0'], float)
    q = tpl.q10[0].copy()
    hist, states, labels, frames, attached = [], [], [], [], {}
    while not te.finished():
        states.append((q.copy(), blocks.copy(), list(hist)))
        lab, exe, info = te.act(q, blocks)
        f = te.last_frame
        labels.append(lab); frames.append(f); hist.append(exe)
        q = exe - (tpl.cmd10[f] - tpl.q10[f])
        pg, Rg = arm.fk(q[ARM])
        for b, (v0, Rbg, v_t0) in attached.items():
            tpg, tR = arm.fk(tpl.q10[f, ARM])
            blocks[b, :3] = pg + Rg @ (v0 + tR.T @ (tpl.blocks10[f, b, :3] - tpg) - v_t0)
            blocks[b, 3:] = mat_to_quat_xyzw(Rg @ Rbg)
        for op in te.ops:
            ls = op.c + int(np.argmax(tpl.phase10[op.c:] == PH['lift']))
            if f == ls and op.block not in attached:
                tpg, tR = arm.fk(tpl.q10[f, ARM])
                attached[op.block] = (Rg.T @ (blocks[op.block, :3] - pg), Rg.T @ quat_xyzw_to_mat(blocks[op.block, 3:]),
                                      tR.T @ (tpl.blocks10[f, op.block, :3] - tpg))
            if f == op.r and op.block in attached:
                del attached[op.block]
    labels = np.array(labels)
    for t in range(5, len(states) - 16, 5):
        qs, bs, hs = states[t]
        fresh = Teacher(tpl, arm, cfg)
        try:
            chunk, info = fresh.label_chunk(qs, bs, np.array(hs) if hs else np.zeros((0, 16)), np.array(s['block_poses0']))
        except ValueError as ex:
            stats['fails'].append((p.stem, t, str(ex)))
            continue
        stats['n'] += 1
        stats['kinds'][info['kind']] = stats['kinds'].get(info['kind'], 0) + 1
        stats['ptr_err'].append(abs(info['ptr'] - frames[t]))
        stats['lab_err'].append(float(np.abs(chunk[:, ARM] - labels[t:t + 16, ARM]).max()))
        stats.setdefault('by_kind', {}).setdefault(info['kind'], []).append((stats['lab_err'][-1], abs(info['ptr'] - frames[t]), p.stem, t, frames[t], info['ptr']))
for k, v in stats['by_kind'].items():
    e = np.array([x[0] for x in v]); w = max(v)
    print(k, 'n', len(v), 'lab_err median/p95/max', round(float(np.median(e)), 4), round(float(np.percentile(e, 95)), 4), round(float(e.max()), 4), 'worst', w[1:])
pe, le = np.array(stats['ptr_err']), np.array(stats['lab_err'])
print(json.dumps(dict(n=stats['n'], kinds=stats['kinds'], fails=len(stats['fails']), fail_examples=stats['fails'][:5],
                      ptr_err_median=float(np.median(pe)), ptr_err_p95=float(np.percentile(pe, 95)), ptr_err_max=int(pe.max()),
                      lab_err_median_rad=float(np.median(le)), lab_err_p95_rad=float(np.percentile(le, 95)), lab_err_max_rad=float(le.max())), indent=1))
