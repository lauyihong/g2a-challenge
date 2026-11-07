"""Tool-point workspace of the train demos (copy 0 = unmodified demo commands) per arm, for the safety filter.
usage: python -I -B workspace.py DATA_DIR"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'bundle_src'))
import am_core as C  # noqa: E402

lo = {0: np.full(3, 9.0), 1: np.full(3, 9.0)}
hi = {0: np.full(3, -9.0), 1: np.full(3, -9.0)}
mx = 0.0
for v in C.VARIANTS:
    z = np.load(Path(sys.argv[1]) / f'train_{v}.npz')
    m = z['copy'] == 0
    cmd = z['cmd'][m].astype(float)
    for a in (0, 1):
        p, _ = C.tool_pose(a, cmd[::5, C.WCOLS[a][:7]])
        lo[a], hi[a] = np.minimum(lo[a], p.min(0)), np.maximum(hi[a], p.max(0))
    allc = z['cmd'].astype(float)
    s = z['traj']
    for st_, T in s[:50]:
        d = np.abs(np.diff(allc[st_:st_ + T], axis=0))
        mx = max(mx, float(d[:, np.r_[0:7, 8:15]].max()))
for a in (0, 1):
    print('arm', a, 'lo', lo[a].round(4).tolist(), 'hi', hi[a].round(4).tolist())
print('max joint step incl. augmented copies', round(mx, 4))
