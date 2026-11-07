"""Perception / task-structure reference for RAX-AM Task1-3 (CPU). Written into the delivered bundle as percref_t123.json.

From the frozen RAX-T123 v4 plan (bundles/rax-t123-v4/plan_t123.json + plan_<variant>.npz; SimData train template),
ONLY geometry is kept, never commands:
  * op table per variant (target_mapping order: block index / id, arm) = the task definition;
  * per op: the template's source reference pose at its approach start (what RAX perceive_source measures against),
    the template goal, and the occluder block poses around the target (RAX source_occluders);
  * the destination foundation block poses at frame 0 (RAX perceive_dest model) and RAX's per-variant render bias;
  * start preload: median over the train demos of (first command - first observed joints) (a constant used to form the
    first 'last command' from the first observation), and the median first gripper commands.
usage: python -I -B make_percref.py RAX_BUNDLE LOWDIM OUT_JSON
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'bundle_src'))
from geom import yaw_of  # noqa: E402

DEST_BIAS_MM = {'task1-2_tower_transfer_2': (-0.12, 0.15), 'task1-3_tower_transfer_3': (-0.05, 0.10),
                'task2-2_cross_tower_transfer_2': (-0.15, 0.35), 'task2-3_cross_tower_transfer_3': (-0.15, 0.25),
                'task3-2_vertical_stacking_2': (-0.45, 0.20), 'task3-3_vertical_stacking_3': (-0.45, 0.20)}  # rax_t123 constants


def main(bundle, low, out):
    bundle, low = Path(bundle), Path(low)
    P = json.loads((bundle / 'plan_t123.json').read_text())
    res = {}
    for v, p in P.items():
        z = np.load(bundle / f'plan_{v}.npz')
        blocks = z['blocks'].astype(float)
        ops = []
        for s in p['segments']:
            ref = np.array(s['ref_pose'])
            r0 = s['row0']
            occ = [blocks[r0][i].tolist() for i in range(len(p['block_ids']))
                   if i != s['block_index'] and np.linalg.norm(blocks[r0][i, :2] - ref[:2]) < 0.25]
            g = np.array(s['goal'])
            ops.append(dict(k=s['k'], block_index=s['block_index'], block_id=s['block_id'], arm=s['arm'],
                            ref_pose=ref.tolist(), ref=[ref[0], ref[1], ref[2], yaw_of(ref[3:])],
                            goal=[g[0], g[1], g[2], yaw_of(g[3:])], occluders=occ))
        d0, g0 = [], []
        for f in sorted((low / v).glob('episode_*.json')):
            if json.loads(f.read_text())['split'] != 'train':
                continue
            zz = np.load(f.with_suffix('.npz'))
            d0.append(zz['cmd'][0].astype(float) - zz['qpos'][0].astype(float))
            g0.append(zz['cmd'][0].astype(float))
        d0, g0 = np.array(d0), np.array(g0)
        res[v] = dict(ops=ops, n_ops=len(ops), dest_blocks=[blocks[0][i].tolist() for i in p['dest_foundation']],
                      dest_bias_mm=list(DEST_BIAS_MM[v]), preload=np.median(d0, 0).tolist(),
                      preload_sd=d0.std(0).tolist(), grip0=np.median(g0[:, [7, 15]], 0).tolist(),
                      source=dict(template=p['template_episode'], plan_npz_sha256=p['plan_npz_sha256']))
    text = json.dumps(res, indent=1)
    Path(out).write_text(text)
    print('PERCREF', out, hashlib.sha256(text.encode()).hexdigest())


if __name__ == '__main__':
    main(*sys.argv[1:])
