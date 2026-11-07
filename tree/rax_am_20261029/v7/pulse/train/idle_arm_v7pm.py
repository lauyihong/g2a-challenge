"""[v7pm] Idle-arm check of rax-am-t4-v7p-m against v2 on the gate's kin rows (CPU tests, not a score). For each row: which arm is moving most. While the back arm moves, how much does the left arm's tool move, and how low does the left tool go, in m and in v2. 4-3: the left arm's own stroke on L3 is a working stroke; separately shows where its tool is relative to the tower base height.
usage: idle_arm.py GATE_DIR V2_DIR BUNDLE"""
import glob
import pathlib
import sys

import numpy as np

gate, v2dir, bundle = sys.argv[1:4]
sys.path.insert(0, bundle + '/rax_lib')
from kin2 import Arm  # noqa: E402

L, K = Arm('left'), Arm('back')


def tool(arm, q):
    return np.array([arm.fk(x[arm.cols])[0] for x in q[::4]])


def stats(f):
    r = np.load(f)['rows']
    tl, tb = tool(L, r), tool(K, r)
    dl = np.r_[0, np.linalg.norm(np.diff(tl, axis=0), axis=1)]
    db = np.r_[0, np.linalg.norm(np.diff(tb, axis=0), axis=1)]
    back_busy = db > 0.0004
    left_busy = dl > 0.0004
    # rows where the back arm moves and the left arm moves too (both busy)
    both = (back_busy & left_busy).sum()
    return dict(rows=len(r), left_z_min=round(float(tl[:, 2].min()), 4), back_z_min=round(float(tb[:, 2].min()), 4),
                left_path_m=round(float(dl.sum()), 3), back_path_m=round(float(db.sum()), 3),
                left_range_xyz=np.round(tl.max(0) - tl.min(0), 3).tolist(), both_moving=int(both), back_moving=int(back_busy.sum()), left_moving=int(left_busy.sum()),
                left_path_while_back_moving_m=round(float(dl[back_busy].sum()), 3))


for f in sorted(glob.glob(gate + '/rows/new_4*_kin_*.npz')):
    n = pathlib.Path(f).name
    print('m ', n[:40], stats(f))
    g = pathlib.Path(v2dir) / n
    if g.exists():
        print('v2', n[:40], stats(g))
