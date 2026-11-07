"""Debug: run the policy in replay mode on a validation demo and compare the executor inputs it builds with the teacher
inputs of the dataset at the same rows. usage: debug_feats_t5.py VARIANT BUNDLE EPISODE N_TRAJ_IN_VAL_DATA MAXROWS"""
import io
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
V, B, EP, NT, MAXR = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, str(B))
import am_common as C  # noqa: E402
import controller_t5 as P  # noqa: E402
import runtime  # noqa: E402

z = np.load(HERE.parent / 'data' / f'data_{V}_validation.npz')
assert str(z['stems'][z['base'][NT]]) == EP, (z['stems'][z['base'][NT]], EP)
h = h5py.File(Path('/nvme2/tower-challenge-data/data/data') / V / f'{EP}.hdf5', 'r')
Q = h['observations/qpos'][:].astype(np.float64)
CAMS = ('left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera')
print('max |hdf5 qpos - data q|', float(np.abs(Q - z['q'][NT, :len(Q)]).max()))
rec = []
M = P.get_models(V)
orig = M.execute


def spy(g, ks, q16, gap, ev3, off5):
    rec.append((g, ks, q16.copy(), gap.copy(), np.array(ev3, float), np.array(off5, float)))
    return orig(g, ks, q16, gap, ev3, off5)


M.execute = spy
ex = [0]


def obs(flag=None):
    i = min(ex[0], len(Q) - 1)
    o = dict(task_variant=V, joint_positions=np.stack([Q[i, :7], Q[i, 8:15]]).astype(np.float32), gripper_widths_m=Q[i, [7, 15]].astype(np.float32))
    if flag is not False:
        o['images'] = {c: np.asarray(Image.open(io.BytesIO(bytes(h[f'observations/images/{c}'][i]))).convert('RGB')) for c in CAMS}
    return o


r = runtime.ProgramRunner(P.main, wait_s=300)
while ex[0] < MAXR:
    chunk, info = r.request(obs, Q[0])
    if info['kind'] != 'program':
        break
    ex[0] += len(chunk)
r.close()
dur = M.dur_med
for (g, ks, q, gap, ev3, off), t in zip(rec, np.cumsum([0] + [16] * len(rec))):
    tt = int(t)
    bi = z['base'][NT]
    dq = np.abs(q - z['q'][NT, tt]).max()
    lastd = z['cmd'][NT, tt - 1] if tt else z['q'][NT, 0]
    dgap = np.abs(gap - (lastd - z['q'][NT, tt])).max()
    dev = np.abs(ev3 - z['ev3'][bi, tt]).max()
    doff = np.abs(off - z['off'][NT, g // C.NP])
    print(f't~{tt} g={C.skill_name(g)} ks={ks} true g={C.skill_name(int(z["g"][bi, tt]))} ks={int(z["ks"][bi, tt])} |dq| {dq:.4f} |dgap| {dgap:.4f} '
          f'ev3 ours {np.round(ev3, 3).tolist()} true {np.round(z["ev3"][bi, tt], 3).tolist()} doff {np.round(doff * 1000, 2).tolist()}')
print([x for x in r.records if x.get('step') in ('safety_hold',)][:4])
