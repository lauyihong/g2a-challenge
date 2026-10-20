"""Compare the wire actions two latency_probe.py runs saved (<output>.actions.npz). Both probes send the same synthetic
observations and seeds, so a difference comes from the server side only (weights, dtype, inference mode, code).
Usage: compare_actions.py NAME_A A.actions.npz NAME_B B.actions.npz [...more pairs]  -> one JSON line per pair."""
import sys
import json
import numpy as np

args = sys.argv[1:]
assert len(args) % 4 == 0, 'pairs of NAME_A A.npz NAME_B B.npz'
for i in range(0, len(args), 4):
    na, fa, nb, fb = args[i:i + 4]
    a, b = np.load(fa), np.load(fb)
    out = dict(a=na, b=nb)
    for k in ('seed_a', 'seed_b'):
        d = np.abs(a[k].astype(np.float64) - b[k].astype(np.float64))
        out[k] = dict(bit_identical=bool(np.array_equal(a[k], b[k])), max_abs=float(d.max()),
                      max_abs_back_joints_rad=float(d[:, :, 8:15].max()), max_abs_back_gripper_m=float(d[:, :, 15].max()),
                      mean_abs_back_joints_rad=float(d[:, :, 8:15].mean()))
    print('COMPARE', json.dumps(out), flush=True)
