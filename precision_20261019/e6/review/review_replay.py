"""Adversarial review: recompute E6 paired-replay P1-P4 and null-pair numbers from raw npz (numpy only, no Isaac)."""
import hashlib
import json
import pathlib
import sys

import numpy as np

H = pathlib.Path('/root/autodl-tmp/tower_sim/precision_20261019/e6_replay')
V = pathlib.Path('/root/autodl-tmp/tower_sim/v007')
out = {}
for tag in ('pair_e6_v1', 'null_e6_v1'):
    res = H / 'results' / tag
    cfg = json.loads((res / 'config.json').read_text())
    inputs = pathlib.Path(cfg['args']['inputs'])
    ids = cfg['args']['episodes'].split(',')
    rows = []
    for bi, e in enumerate(ids):
        sc = json.loads((V / 'scenes' / f'{e}.json').read_text())
        assert sc['split'] == 'train'
        info = json.loads((inputs / sc['source_file'][:-5] / 'info.json').read_text())
        z = np.load(res / f'{e}.npz')
        bo, br = z['blocks_orig'].astype(np.float64), z['blocks_relab'].astype(np.float64)
        qo, qr, rq, dq, w = z['q_orig'], z['q_relab'], z['ref_q'], z['dq30'], z['w30']
        d = dict(episode=e, batch=bi // 2)
        for o, bl in enumerate(info['blocks'], 1):
            k = bl['block_index']
            g = np.asarray(bl['goal_xy'])
            dp = np.asarray(bl['dp_mm'])
            fo, fr = bo[-1, k, :2], br[-1, k, :2]
            sh = (fr - fo) * 1000
            d[f'b{o}'] = dict(dp=dp.tolist(), shift=sh.tolist(), shift_minus_dp=float(np.linalg.norm(sh - dp)),
                              shift_norm=float(np.linalg.norm(sh)),
                              orig_err=float(np.linalg.norm(fo - g) * 1000), relab_err=float(np.linalg.norm(fr - g) * 1000),
                              relab_signed=((fr - g) * 1000).tolist(), orig_signed=((fo - g) * 1000).tolist())
        h = np.flatnonzero(w[:, 0] == 1.0)
        h = h[h < min(len(rq), len(qr))]
        resid = qr[h][:, 8:15] - (rq[h][:, 8:15] + dq[h])
        dl = qr[h][:, 8:15] - qo[h][:, 8:15]
        d['hold'] = dict(n=len(h), rms_resid=float(np.sqrt(np.mean(resid ** 2))),
                         rms_dq1=float(np.sqrt(np.mean(np.asarray(info['blocks'][0]['dq_rad']) ** 2))),
                         beta=float(np.sum(dl * dq[h]) / np.sum(dq[h] ** 2)) if np.sum(dq[h] ** 2) > 0 else None)
        d['bitident_q'] = bool(np.array_equal(qo, qr))
        d['bitident_blocks'] = bool(np.array_equal(bo, br))
        # first frame where slots diverge (null: identical commands)
        diff = np.abs(bo - br).max(axis=(1, 2))
        nz = np.flatnonzero(diff > 0)
        d['first_block_divergence_frame'] = int(nz[0]) if len(nz) else None
        d['r1'] = info['blocks'][0]['r']
        rows.append(d)
    b1 = [r['b1'] for r in rows]
    P = dict(
        P1=float(np.median([x['shift_minus_dp'] for x in b1])),
        P1_alt_componentwise=float(np.linalg.norm(np.median([x['shift'] for x in b1], 0) - np.median([x['dp'] for x in b1], 0))),
        P1_alt_mean_vector=float(np.linalg.norm(np.mean([np.asarray(x['shift']) - x['dp'] for x in b1], 0))),
        P2=float(np.median([x['relab_err'] for x in b1])),
        P2_orig=float(np.median([x['orig_err'] for x in b1])),
        P3=float(np.linalg.norm(np.mean([x['relab_signed'] for x in b1], 0))),
        P3_vec=np.mean([x['relab_signed'] for x in b1], 0).tolist(),
        P4_rms=float(np.median([r['hold']['rms_resid'] for r in rows])),
        P4_bound=float(0.1 * np.median([r['hold']['rms_dq1'] for r in rows])),
        P4_beta=(float(np.median([r['hold']['beta'] for r in rows])) if rows[0]['hold']['beta'] is not None else None),
        b1_shift_norm_median=float(np.median([x['shift_norm'] for x in b1])),
        b1_shift_norm_max=float(np.max([x['shift_norm'] for x in b1])),
        b2_shift_norm_median=float(np.median([r['b2']['shift_norm'] for r in rows])),
        b2_shift_norm_max=float(np.max([r['b2']['shift_norm'] for r in rows])),
        per_demo_P1=[round(x['shift_minus_dp'], 3) for x in b1],
        bitident_by_episode={r['episode']: r['bitident_blocks'] for r in rows},
        divergence_frame_vs_r1={r['episode']: [r['first_block_divergence_frame'], r['r1']] for r in rows},
    )
    out[tag] = dict(summary=P, per_episode=rows)
    print(tag, json.dumps({k: v for k, v in P.items()}), flush=True)
# replay inputs == training labels (sha of delta_q30 vs Aliyun manifest passed in argv[1])
if len(sys.argv) > 1:
    ali = dict(line.split('  ', 1)[::-1] for line in pathlib.Path(sys.argv[1]).read_text().splitlines() if line.strip())
    cmp = {}
    for p in sorted((H / 'inputs').glob('*/delta_q30.npy')):
        ep = p.parent.name
        cmp[ep] = hashlib.sha256(p.read_bytes()).hexdigest() == ali.get(f'relabel/train/{ep}/delta_q30.npy')
    out['inputs_equal_training_delta_q30'] = cmp
    print('INPUTS_EQ', json.dumps(cmp))
(H / 'review').mkdir(exist_ok=True)
(H / 'review' / 'review_replay.json').write_text(json.dumps(out, indent=1))
