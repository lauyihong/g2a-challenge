"""[v7pm] While the back arm is in a stroke (its tool low and moving), how far does the left tool move and where is it. m against v2, kin rows, CPU, not a score. Every 4th row.
usage: idle2.py GATE_DIR BUNDLE"""
import glob
import pathlib
import sys

import numpy as np

gate, bundle = sys.argv[1:3]
sys.path.insert(0, bundle + '/rax_lib')
from kin2 import Arm  # noqa: E402

L, K = Arm('left'), Arm('back')


def tool(arm, q):
    return np.array([arm.fk(x[arm.cols])[0] for x in q[::4]])


def windows(mask, minlen=6, gap=4):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            last = i
            while j < n and (mask[j] or j - last <= gap):
                if mask[j]:
                    last = j
                j += 1
            if last - i + 1 >= minlen:
                out.append((i, last + 1))
            i = j
        else:
            i += 1
    return out


def rep(f):
    r = np.load(f)['rows']
    tb, tl = tool(L, r), tool(K, r)
    db = np.r_[0, np.linalg.norm(np.diff(tb, axis=0), axis=1)]
    low = tb[:, 2] < tb[:, 2].min() + 0.05
    w = windows((db > 0.0003) & low)
    res = []
    for a, b in w:
        move = np.linalg.norm(tl[a:b] - tl[a], axis=1).max()
        res.append(f'[{a * 4}-{b * 4} leftmove {move * 1000:.1f}mm leftz {tl[a:b, 2].min():.3f}]')
    return res


for f in sorted(glob.glob(gate + '/rows/new_4*_kin_*.npz')):
    n = pathlib.Path(f).name
    print('m ', n[4:6], n[11:24], *rep(f))
    g = pathlib.Path(gate) / 'v2rows' / n
    if g.exists():
        print('v2', n[4:6], n[11:24], *rep(g))
