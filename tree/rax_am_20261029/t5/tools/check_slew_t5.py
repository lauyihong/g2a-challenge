"""Check am_safety.grip_slew on recorded closing commands of a replica run, and replay the replica gripper layer's contact
rule on a simple finger model fitted to the demo onset (obs lags the drive by one row; speed ~0.6 x lead).
usage: check_slew_t5.py BUNDLE RUN_NPZ COL ROW0"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import am_safety as S  # noqa: E402

r = np.load(sys.argv[2])
col, r0 = int(sys.argv[3]), int(sys.argv[4])
c = r['cmd']
nc = {7: 0, 15: 0}
last = c[r0 - 1].copy()
out = []
for i in range(r0, r0 + 32, 16):
    rows = S.grip_slew(c[i:i + 16], last, nc)
    last = rows[-1]
    out += list(rows[:, col])
out = np.array(out)
print('raw     ', np.round(c[r0:r0 + 16, col] * 1000, 2).tolist())
print('filtered', np.round(out[:16] * 1000, 2).tolist())
# contact rule of the replica layer (STALL 0.3 mm, GAP 1 mm) with a crude finger model
w, wp, latched = 0.1, 0.1, None
for k, cmd in enumerate(out[:16]):
    if abs(w - wp) < 0.0003 and (w - cmd) > 0.001 and latched is None:
        latched = (k, round(w * 1000, 2))
    wp, w = w, w + 0.6 * (max(cmd, w - 0.006) - w)
print('contact latched (row, width mm):', latched)
