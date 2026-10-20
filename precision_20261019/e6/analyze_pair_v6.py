"""E6 paired replay: post-hoc DIAGNOSTIC decomposition of the first-block shift (does not change any precheck verdict).

Reads results/<tag>/<ep>.npz written by replay_pair_v6.py plus the inputs/<episode>/info.json it used, and splits the
paired (relab - orig) block shift into
  in-hand  : shift of the block xy at the release frame r (gripper still closed; = what the relabelled arm command did)
  final    : shift of the settled block xy at the last frame (what P1 judges)
  release  : final - in-hand (what the gripper opening / drop / settling added)
and compares each with the label's dp. For a null-pair tag (identical commands in both slots, inputs_null/) the shifts
are the paired-replay noise floor. Writes results/<tag>/decomposition.json. numpy only, no Isaac.

usage: python analyze_pair_v6.py --tag pair_e6_v1 [--inputs DIR] [--offsets 0,3,6]
"""
import argparse
import json
import pathlib

import numpy as np

HERE = pathlib.Path('/root/autodl-tmp/tower_sim/precision_20261019/e6_replay')
V007 = pathlib.Path('/root/autodl-tmp/tower_sim/v007')

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--inputs', default=None, help='defaults to the inputs dir recorded in results/<tag>/config.json')
ap.add_argument('--offsets', default='0,3,6', help='frames before r at which the in-hand shift is also reported')
args = ap.parse_args()
res_dir = HERE / 'results' / args.tag
cfg = json.loads((res_dir / 'config.json').read_text())
inputs = pathlib.Path(args.inputs or cfg['args']['inputs'])
ids = cfg['args']['episodes'].split(',')
offs = [int(x) for x in args.offsets.split(',')]


def med(x):
    return float(np.median(x))


rows = []
for e in ids:
    scene = json.loads((V007 / 'scenes' / f'{e}.json').read_text())
    assert scene['split'] == 'train'
    info = json.loads((inputs / scene['source_file'][:-5] / 'info.json').read_text())
    z = np.load(res_dir / f'{e}.npz')
    bo, br = z['blocks_orig'].astype(np.float64), z['blocks_relab'].astype(np.float64)
    dq_applied = float(np.abs(z['dq30']).max())
    row = {'episode': e, 'dq30_max_abs_rad': dq_applied}
    for bl in info['blocks']:
        k, r, order = bl['block_index'], bl['r'], bl['order']
        dp = np.asarray(bl['dp_mm']) if dq_applied > 0 else np.zeros(2)
        fin = (br[-1, k, :2] - bo[-1, k, :2]) * 1000
        inh = {o: (br[r - o, k, :2] - bo[r - o, k, :2]) * 1000 for o in offs}
        rel_orig = (bo[-1, k, :2] - bo[r, k, :2]) * 1000   # how far the block moves from r to rest, original replay
        rel_relab = (br[-1, k, :2] - br[r, k, :2]) * 1000
        row[f'block{order}'] = {
            'r': r, 'dp_mm': dp.tolist(), 'final_shift_mm': fin.tolist(),
            'final_minus_dp_mm': float(np.linalg.norm(fin - dp)),
            'inhand_shift_mm': {str(o): inh[o].tolist() for o in offs},
            'inhand_minus_dp_mm': {str(o): float(np.linalg.norm(inh[o] - dp)) for o in offs},
            'release_added_mm': (fin - inh[0]).tolist(), 'release_added_norm_mm': float(np.linalg.norm(fin - inh[0])),
            'r_to_rest_orig_mm': rel_orig.tolist(), 'r_to_rest_relab_mm': rel_relab.tolist()}
    rows.append(row)

out = {'tag': args.tag, 'inputs': str(inputs), 'episodes': ids, 'null_pair': all(r['dq30_max_abs_rad'] == 0 for r in rows),
       'note': 'post-hoc diagnostic; the pre-registered precheck verdict is results/<pair tag>/precheck.json', 'per_episode': rows}
for order in (1, 2):
    b = [r[f'block{order}'] for r in rows]
    fmd = np.array([x['final_shift_mm'] for x in b]) - np.array([x['dp_mm'] for x in b])
    out[f'block{order}_medians'] = {
        'final_minus_dp_mm': med([x['final_minus_dp_mm'] for x in b]),
        'final_minus_dp_mean_vector_mm': fmd.mean(0).tolist(),
        'final_minus_dp_sd_vector_mm': fmd.std(0, ddof=1).tolist(),
        'inhand_minus_dp_mm': {str(o): med([x['inhand_minus_dp_mm'][str(o)] for x in b]) for o in offs},
        'release_added_norm_mm': med([x['release_added_norm_mm'] for x in b]),
        'final_shift_norm_mm': med([np.linalg.norm(x['final_shift_mm']) for x in b]),
        'max_final_shift_norm_mm': float(max(np.linalg.norm(x['final_shift_mm']) for x in b)),
        'r_to_rest_orig_norm_mm': med([np.linalg.norm(x['r_to_rest_orig_mm']) for x in b])}
    dp = np.array([x['dp_mm'] for x in b])
    fin = np.array([x['final_shift_mm'] for x in b])
    if np.abs(dp).sum() > 0:  # least-squares gain of final shift on dp (pooled over x and y)
        out[f'block{order}_medians']['ls_gain_final_on_dp'] = float((fin * dp).sum() / (dp * dp).sum())
        out[f'block{order}_medians']['componentwise_median_shift_minus_median_dp_norm_mm'] = float(
            np.linalg.norm(np.median(fin, 0) - np.median(dp, 0)))
(res_dir / 'decomposition.json').write_text(json.dumps(out, indent=1))
print('DECOMPOSITION', json.dumps({k: v for k, v in out.items() if k.endswith('_medians') or k == 'null_pair'}))
