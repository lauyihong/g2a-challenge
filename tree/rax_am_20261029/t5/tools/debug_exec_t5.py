"""Debug: executor outputs on a validation trajectory with teacher inputs (as offline_eval) at given rows; prints the
largest per-row step inside the predicted chunk and vs the previous command, and the label's own steps.
usage: debug_exec_t5.py VARIANT BUNDLE N_TRAJ ROWS(comma)"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
import am_common as C  # noqa: E402

V, B, n = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
rows = [int(x) for x in sys.argv[4].split(',')]
ex = C.NumpyMLP(B / 'models' / f'exec_{V}.npz')
mu, sd, dur = ex.p['out_mu'], ex.p['out_sd'], ex.p['dur_med']
z = np.load(HERE.parent / 'data' / f'data_{V}_validation.npz')
b = z['base'][n]
for t in rows:
    g, ks = int(z['g'][b, t]), int(z['ks'][b, t])
    q = z['q'][n, t].astype(np.float64)
    last = z['cmd'][n, t - 1].astype(np.float64) if t else q
    x = C.exec_features(V, g, ks, dur, q, last - q, z['ev3'][b, t].astype(np.float64), z['off'][n, g // C.NP].astype(np.float64))
    y = (ex(x)[0] * sd[g] + mu[g]).reshape(16, 16) + q
    lab = z['cmd'][n, t:t + 16].astype(np.float64)
    st = np.abs(np.diff(np.vstack([last, y]), axis=0))[:, np.r_[0:7, 8:15]]
    sl = np.abs(np.diff(np.vstack([last, lab]), axis=0))[:, np.r_[0:7, 8:15]]
    i, j = np.unravel_index(st.argmax(), st.shape)
    print(f't={t} g={C.skill_name(g)} ks={ks} pred max step {st.max():.4f} (row {i} j {j}) label max step {sl.max():.4f} '
          f'max |pred-label| {np.abs(y - lab)[:, np.r_[0:7, 8:15]].max():.4f}')
    if st.max() > 0.03:
        print('  pred col', j, np.round(y[:, np.r_[0:7, 8:15][j]], 4).tolist())
        print('  label   ', np.round(lab[:, np.r_[0:7, 8:15][j]], 4).tolist())
