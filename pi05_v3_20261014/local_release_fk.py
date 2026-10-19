"""Read-only re-analysis of the saved local rollouts (round 3, 2026-10-14), CPU, simulation environment (mujoco FK).

For the final parameters of A, S43, G42 and G43 (calibrated environment, seeds 0 and 42-53):
1. Same kinematic release estimate as analysis_20261014/official_a_run.py: for the first two block releases (an open
   after a close that held a block, judged from the settled observed gripper width >= 47 mm), the commanded
   back-gripper-centre position (proxy FK) minus the mean of the same quantity at the training demonstrations'
   releases; signed xyz. Question: does the local A reproduce the official +x/+y second-release offset, and does G?
2. Failed rollouts that had both blocks near the target at some point (placed_near_target_max == 2) but not at the
   end: built, then disturbed.
3. Successes after 80 s: how many closes were commanded after the second release before the success.
Kinematics only; the saved trajectories are not changed.
"""
import sys
import json
import glob
import re
import pathlib
import collections
import numpy as np
import mujoco
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
from pi05_v3_phase import OPEN

C = B / 'comparison'
P = pathlib.Path(__file__).resolve().parent
V2 = B / 'evaluation/pi05_v2_20261013'
m = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb'))
d = mujoco.MjData(m)
jadr = [m.jnt_qposadr[m.joint(f'{a}_joint{j + 1}').id] for a in ['left', 'back'] for j in range(7)]
HOLD_MM, CLOSED = 47.0, .07


def fk(q):
    d.qpos[:] = m.qpos0
    for i, a in enumerate(jadr):
        d.qpos[a] = q[i if i < 7 else i + 1]
    mujoco.mj_kinematics(m, d)
    return (d.body('back_gripper_link1').xpos + d.body('back_gripper_link2').xpos) / 2


def gev(w):
    c = w < CLOSED
    return [('close' if c[i] else 'open', int(i)) for i in np.flatnonzero(np.diff(c.astype(int))) + 1]


DC = collections.defaultdict(list)
for ep in json.loads((C / 'data_protocol.json').read_text())['split']['train']:
    a = np.load(C / 'prepared' / ep / 'actions.npy')
    op = [i for k, i in gev(a[:, 15]) if k == 'open']
    for k in range(2):
        DC[k + 1].append(fk(a[op[k]]))
REF = {k: np.mean(v, 0) for k, v in DC.items()}


def folders(tag):
    out = [f for f in glob.glob(str(P / 'closed_loop' / tag / 'calibrated' / 's*' / '*'))]
    if tag.startswith('pi05v2_A_long'):
        have = {re.search(r'/s(\d+)/', f).group(1) for f in out}
        out += [f for f in glob.glob(str(V2 / 'closed_loop_seeds' / tag / 'c16' / 's*' / '*')) if re.search(r'/s(\d+)/', f).group(1) not in have]
        if '42' not in have:
            out += glob.glob(str(V2 / 'closed_loop' / tag / 'calibrated' / '*'))
    return [pathlib.Path(f) for f in out if (pathlib.Path(f) / 'summary.json').exists()]


result = {}
for tag in ['pi05v2_A_long_s42_20261013__final', 'pi05v3_S43_long_s43_20261014__final', 'pi05v3_G_events_s42_20261014__final', 'pi05v3_G_events_s43_20261014__final']:
    rel = {1: [], 2: []}
    built_then_lost, failures, late = 0, 0, []
    for f in folders(tag):
        s = json.loads((f / 'summary.json').read_text())
        tr = np.load(f / 'trajectory.npz')
        act, st = tr['actions'], tr['state']          # act[i] executed between state[i] and state[i+1]
        ev = gev(act[:, 15])
        events = list(zip(ev, [x[1] for x in ev[1:]] + [len(act)]))
        n, last_close, closes_after2, t2 = 0, None, 0, None
        for (kind, i), nxt in events:
            if kind == 'close':
                w = st[min(i + 11, len(st) - 1):min(nxt, len(st))][:20, 15] * 1000
                last_close = ('HOLD' if np.median(w) >= HOLD_MM else 'EMPTY') if len(w) else None
                if n >= 2:
                    closes_after2 += 1
            elif last_close == 'HOLD' and n < 2:
                n += 1
                last_close = None
                rel[n].append((fk(act[i]) - REF[n]) * 1000)
                if n == 2:
                    t2 = i / 10
        if not s['task_success']:
            failures += 1
            built_then_lost += s['placed_near_target_max'] == 2 and s['placed_near_target_final'] < 2
        elif s['seconds'] > 80:
            late.append(dict(seconds=s['seconds'], second_release_s=t2, closes_after_second_release=closes_after2))
    stats = {}
    for k in (1, 2):
        x = np.array(rel[k])
        stats[f'release{k}'] = dict(n=len(x), mean_xyz_mm=np.round(x.mean(0), 1).tolist(), median_xyz_mm=np.round(np.median(x, 0), 1).tolist(),
                                    xy_norm_median_mm=round(float(np.median(np.linalg.norm(x[:, :2], axis=1))), 1),
                                    xy_within_5mm=int((np.linalg.norm(x[:, :2], axis=1) < 5).sum()),
                                    xy_within_10mm=int((np.linalg.norm(x[:, :2], axis=1) < 10).sum()))
    result[tag] = dict(rollouts=len(folders(tag)), **stats, failures=failures, failures_built_then_disturbed=built_then_lost,
                       late_successes=late)
    print(tag, json.dumps(result[tag]), flush=True)
result['official_A_reference'] = 'official_a_run.json: release1 cmd-FK xy 1.8-5.6 mm; release2 6.2-12.0 mm, about x +7.7, y +5.7'
(P / 'local_release_fk.json').write_text(json.dumps(result, indent=2))
print('LOCAL_RELEASE_FK_DONE', flush=True)
