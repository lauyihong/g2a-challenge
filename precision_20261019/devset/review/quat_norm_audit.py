"""Root-cause audit for the 21 'independent pose reconstruction' FAILs in review/review_devset.log (attempt 2, 2026-10-19).

Hypothesis: the generator writes q_dev = qz(yaw) (x) q_base WITHOUT renormalising, so q_dev keeps the (slightly non-unit)
norm of the frozen frame-0 base quaternion, while the reviewer builds its expectation with scipy Rotation, which
normalises. Then the reviewer's quaternion error equals | |q_base| - 1 | (positions agree exactly), and the mismatch
vanishes once both sides are normalised.

This script is read-only (opens only v007 nominal validation scenes, the frozen dev scenes, the v007 block config and
data_protocol.json; never a demonstration HDF5 or a test-split file) and does not import the generator.

usage: python -I review/quat_norm_audit.py
"""
import hashlib
import json
import pathlib
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

D = pathlib.Path('/root/autodl-tmp/tower_sim/precision_20261019/devset')
V = pathlib.Path('/root/autodl-tmp/tower_sim/v007')
S = D / 'scenes'
PINNED = 'e96fb204b4392bd184bb95cdc0a83139366251d9f66c437a6d7a7a4c4c2f1a07'


def guard(event, params):
    if event == 'open' and params and isinstance(params[0], (str, bytes)):
        p = str(params[0]).lower()
        if '.hdf5' in p or '/tower_sim/data/' in p:
            raise PermissionError(f'audit refused to open {p}')


sys.addaudithook(guard)
raw = (S / 'MANIFEST.json').read_bytes()
assert hashlib.sha256(raw).hexdigest() == PINNED, 'dev manifest hash changed'
man = json.loads(raw)
fixed = np.array(json.loads((V / 'official_config_v007.json').read_text())['official']['block']['block_fixed_on_table'], bool)
RANGES = {'shifted': 'assembly', 'irregular': 'layer', 'combined': 'assembly'}

rows, fails = [], []
base_norm_dev_all = []
for sid, rec in sorted(man['scenes'].items()):
    s = json.loads((S / f'{sid}.json').read_text())
    b = json.loads((V / 'scenes' / f'{rec["base_episode"]}.json').read_text())
    P0, P = np.array(b['block_poses0']), np.array(s['block_poses0'])
    d = s['dev']
    mov = sorted(np.nonzero(~fixed)[0].tolist(), key=lambda i: P0[i, 2])
    # independent expectation (scipy, as in review_devset.py)
    E = P0.copy()
    if RANGES[d['case']] == 'assembly':
        yaws = {i: d['sampled']['assembly']['yaw_deg'] for i in mov}
    else:
        yaws = {i: d['sampled']['layers'][str(i)]['yaw_deg'] for i in mov}
    for i in mov:
        E[i, 3:] = (Rot.from_euler('z', yaws[i], degrees=True) * Rot.from_quat(P0[i, 3:])).as_quat()
    n0 = np.linalg.norm(P0[mov, 3:], axis=1)
    n1 = np.linalg.norm(P[mov, 3:], axis=1)
    base_norm_dev_all.extend(np.abs(np.linalg.norm(P0[:, 3:], axis=1) - 1).tolist())
    raw_err = max(min(np.abs(E[i, 3:] - P[i, 3:]).max(), np.abs(E[i, 3:] + P[i, 3:]).max()) for i in mov)
    Pn = P[mov, 3:] / n1[:, None]
    En = E[mov, 3:] / np.linalg.norm(E[mov, 3:], axis=1)[:, None]
    norm_err = max(min(np.abs(En[k] - Pn[k]).max(), np.abs(En[k] + Pn[k]).max()) for k in range(len(mov)))
    ang = max((Rot.from_quat(P[i, 3:]).inv() * Rot.from_quat(E[i, 3:])).magnitude() for i in mov)
    # predicted raw error if the hypothesis holds: q_dev = |q_base| * u, scipy gives u, so the largest elementwise
    # difference is | |q_base| - 1 | * max_k |u_k|
    pred = max(abs(n0[k] - 1) * np.abs(Pn[k]).max() for k in range(len(mov)))
    row = {'scene': sid, 'base_norm_minus_1_max': float(np.abs(n0 - 1).max()),
           'dev_norm_equals_base_norm_maxdiff': float(np.abs(n1 - n0).max()),
           'review_raw_quat_err': float(raw_err), 'quat_err_after_normalising': float(norm_err),
           'rotation_angle_diff_rad': float(ang)}
    rows.append(row)
    row['predicted_raw_quat_err'] = float(pred)
    if not (np.abs(n1 - n0).max() < 1e-15 and norm_err < 1e-12 and ang < 1e-9 and abs(raw_err - pred) < 1e-12):
        fails.append(sid)
    print(json.dumps(row))

nom = []
for e in sorted({r['base_episode'] for r in man['scenes'].values()}):
    P0 = np.array(json.loads((V / 'scenes' / f'{e}.json').read_text())['block_poses0'])
    nom.append(float(np.abs(np.linalg.norm(P0[:, 3:], axis=1) - 1).max()))
summary = {'scenes': len(rows), 'hypothesis_holds_for': len(rows) - len(fails), 'fails': fails,
           'max_review_raw_quat_err': max(r['review_raw_quat_err'] for r in rows),
           'max_quat_err_after_normalising': max(r['quat_err_after_normalising'] for r in rows),
           'max_rotation_angle_diff_rad': max(r['rotation_angle_diff_rad'] for r in rows),
           'nominal_v007_base_scenes_max_norm_minus_1': max(nom),
           'note': 'the frozen nominal v007 scenes themselves carry non-unit quaternions of the same size; the dev set '
                   'preserves the base norm exactly (unit yaw quaternion), so the review FAIL is a 1e-9 tolerance artefact '
                   'of comparing an unnormalised against a normalised quaternion, not a pose error'}
print('SUMMARY', json.dumps(summary))
sys.exit(1 if fails else 0)
