"""Offline check that the learned executor really uses the perceived target offset (held-out VALIDATION demos only).
Each validation push segment is moved by RAX's retarget teacher onto random offsets (3 per segment, uniform +-15 mm /
+-8 deg); the executor (numpy path) predicts the 16-row chunks along the retargeted segment from the (residual-shifted)
measured q with (a) the true offset feature, (b) the offset feature zeroed (perception switched off). Reported: the
working-arm tool-point error (mm, FK) against the teacher path at chunk rows 0 / 15 during the push skill and over the
whole segment, plus (c) the error of the un-moved demo path (what an open-loop template would command).
usage: python offline_offset_eval.py DATA_DIR/<variant> MODEL_DIR/<variant> OUT.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'rax_lib'))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import build_data as BD  # noqa: E402
import retarget_teacher as RT  # noqa: E402
from geom import yaw_of  # noqa: E402
from t4am_feat import CHUNK, NumpyMLP, features, wrap_half_pi  # noqa: E402


def main(data, model, outp):
    data, model = Path(data), Path(model)
    pc = json.loads((data / 'percept.json').read_text())
    v = pc['variant']
    ref = [np.array(p['ref_pose']) for p in pc['pushes']]
    ex = NumpyMLP(model / 'executor.npz')
    qm, qs, ys = ex.extra['q_mean'], ex.extra['q_std'], ex.extra['y_scale']
    rng = np.random.default_rng(7)
    files = sorted((BD.LOW / 'validation' / v).glob('*.npz'))
    rows = {'true': [], 'zero': [], 'template': []}
    push_rows = {'true': [], 'zero': [], 'template': []}
    for f in files:
        d = BD.load_demo(f)
        skill, kk, prog, _, _ = BD.labels(d)
        for s in d['segs']:
            s2 = dict(s, frames=dict(s['frames']))
            s2['frames']['stroke_end'] = RT.stroke_end(d['cmd'], s2)
            arm = RT.ARMS[s['arm']]
            for _ in range(3):
                dl = np.r_[rng.uniform(-0.015, 0.015, 2), np.radians(rng.uniform(-8, 8))]
                p = np.array(s['ref_pose'])
                est = p.copy()
                est[:2] += dl[:2]
                qz = np.array([0, 0, np.sin(dl[2] / 2), np.cos(dl[2] / 2)])
                x1, y1, z1, w1 = qz
                x2, y2, z2, w2 = p[3:]
                est[3:] = [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                           w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]
                seg_rows, rep = RT.retarget(d['cmd'][s['row0']:s['row1']], s2, est)
                if rep['ik_rejected']:
                    continue
                cmd2 = d['cmd'].copy()
                cmd2[s['row0']:s['row1']] = seg_rows
                q2 = cmd2 + (d['qpos'] - d['cmd'])
                rk = ref[s['k']]
                o = np.array([est[0] - rk[0], est[1] - rk[1], wrap_half_pi(yaw_of(est[3:]) - yaw_of(rk[3:]))])
                ts = np.arange(s['row0'], s['row1'] - CHUNK, 8)
                n = len(cmd2)
                W = np.minimum(ts[:, None] + np.arange(CHUNK)[None], n - 1)
                Y = cmd2[W]
                for mode, off in (('true', o), ('zero', np.zeros(3))):
                    X = features(q2[ts], skill[ts], kk[ts], prog[ts], np.tile(off, (len(ts), 1)), qm, qs)
                    P = (ex(X) * ys).reshape(len(ts), CHUNK, 16) + q2[ts, None]
                    for i, t in enumerate(ts):
                        e = [1000 * np.linalg.norm(arm.fk(P[i, r, arm.cols])[0] - arm.fk(Y[i, r, arm.cols])[0]) for r in (0, 15)]
                        rows[mode].append(e)
                        if skill[t] == 2:
                            push_rows[mode].append(e)
                for i, t in enumerate(ts):
                    e = [1000 * np.linalg.norm(arm.fk(d['cmd'][W[i, r], arm.cols])[0] - arm.fk(Y[i, r, arm.cols])[0]) for r in (0, 15)]
                    rows['template'].append(e)
                    if skill[t] == 2:
                        push_rows['template'].append(e)
    res = dict(variant=v, n_chunks=len(rows['true']), n_push_chunks=len(push_rows['true']))
    for m in rows:
        a, b = np.array(rows[m]), np.array(push_rows[m])
        res[m] = dict(all_mean_mm_r0_r15=a.mean(0).round(3).tolist(), all_p95_mm_r15=float(np.quantile(a[:, 1], 0.95)),
                      push_mean_mm_r0_r15=b.mean(0).round(3).tolist(), push_p95_mm_r15=float(np.quantile(b[:, 1], 0.95)),
                      push_max_mm=float(b.max()))
    Path(outp).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
