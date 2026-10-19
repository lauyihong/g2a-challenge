"""Read-only analysis of model A's official evaluation traffic (obslog of endpoint pi05-a15k), 2026-10-14.

For every connection that ran at least 3 inferences: trial id, start/end, whether it ran to 210 s, gripper
command events with hold/empty classification from the next observed widths, kinematic estimates of where the
two releases happened (proxy-model FK of the commanded and observed back-arm pose, minus the mean of the same
quantity at the training demonstrations' releases), back-arm command motion in the 1 s before each release
(pi05_v3_phase.release_motion, same definition as the round-3 threshold), closes after the second release
(blind replay), and the image means at step 0. Kinematics only: no simulator state; the official logs are not
used to set any threshold or to train. Writes official_a_run.json next to this script.
"""
import sys
import json
import pathlib
import collections
import datetime
import numpy as np
import mujoco
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
from pi05_v3_phase import release_motion, OPEN

C = B / 'comparison'
# Optional arguments (same analysis on another log in the obslog format, e.g. a replica rollout): LOG_PATH OUT_PATH
LOG = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else B / 'deployment/task32_v2_20261014/obslog/pi05-a15k.jsonl'
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).resolve().parent / 'official_a_run.json'
THR = json.loads((B / 'evaluation/pi05_v3_20261014/phase_audit.json').read_text())['release_motion_rad_per_step']['threshold']
m = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb'))
d = mujoco.MjData(m)
jadr = [m.jnt_qposadr[m.joint(f'{a}_joint{j + 1}').id] for a in ['left', 'back'] for j in range(7)]
HOLD_MM = 47.0          # closed width at or above this = holding (demonstrations ~49.7 mm; empty closes ~43.5-44.7 mm)
CLOSED = .07
r1 = lambda x, n=1: np.round(np.asarray(x, dtype=float), n).tolist()


def fk(q):
    d.qpos[:] = m.qpos0
    for i, a in enumerate(jadr):
        d.qpos[a] = q[i if i < 7 else i + 1]
    mujoco.mj_kinematics(m, d)
    return (d.body('back_gripper_link1').xpos + d.body('back_gripper_link2').xpos) / 2


def gev(w):
    c = w < CLOSED
    return [('close' if c[i] else 'open', int(i)) for i in np.flatnonzero(np.diff(c.astype(int))) + 1]


def motion_before_open(a, i, chunked=False):
    """release_motion at the 60 mm crossing that belongs to the 70 mm 'open' event at index i (the crossing comes first).

    chunked=True (served commands): split history/chunk at the real request boundary (steps are multiples of 16),
    exactly as V3Candidate sees it; demonstrations have no chunks and are split at the crossing itself.
    """
    j = max(x for x in range(1, i + 1) if a[x - 1, 15] < OPEN <= a[x, 15])
    c0 = j - j % 16 if chunked else j
    k, motion = release_motion(a[max(0, c0 - 10):c0, :16], a[c0:c0 + 16, :16])
    if k != j - c0:   # another crossing earlier in the same chunk: fall back to splitting at this crossing
        k, motion = release_motion(a[max(0, j - 10):j, :16], a[j:j + 16, :16])
    return motion


split = json.loads((C / 'data_protocol.json').read_text())['split']
DC, DS, DM = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
for ep in split['train']:
    s, a = np.load(C / 'prepared' / ep / 'state.npy'), np.load(C / 'prepared' / ep / 'actions.npy')
    op = [i for k, i in gev(a[:, 15]) if k == 'open']
    for k in range(2):
        DC[k + 1].append(fk(a[op[k]]))
        DM[k + 1].append(motion_before_open(a, op[k]))
        for off in range(-20, 21):
            DS[(k + 1, off)].append(fk(s[op[k] + off]))
demo = {k: dict(release_cmd_fk_std_mm=r1(np.std(DC[k], 0) * 1000), release_motion_median=round(float(np.median(DM[k])), 4),
                release_motion_max=round(float(np.max(DM[k])), 4)) for k in (1, 2)}

rows = [json.loads(line) for line in open(LOG)]
conns = collections.OrderedDict()
for r in rows:
    conns.setdefault(r['conn'], []).append(r)
episodes = []
for c, rs in conns.items():
    inf = [r for r in rs if r['type'] == 'infer']
    res = [r for r in rs if r['type'] == 'result']
    if len(inf) < 3:
        continue
    reset = [r for r in rs if r['type'] == 'reset']
    T = np.array([r['sim_time_s'] for r in inf])
    S = np.array([r['step_index'] for r in inf])
    Q = np.array([np.r_[np.array(r['joint_positions'])[0], r['gripper_widths_m'][0], np.array(r['joint_positions'])[1], r['gripper_widths_m'][1]] for r in inf])
    # Executed command timeline placed by step_index: a chunk runs from its request's step until the next request's step.
    cmd = np.zeros((int(S[-1]) + 16, 16))
    for k, r in enumerate(res[:len(inf)]):
        a = np.asarray(r['actions'], dtype=float)
        end = int(S[k + 1]) if k + 1 < len(S) else int(S[k]) + len(a)
        cmd[int(S[k]):end] = a[:end - int(S[k])]
    cmd = cmd[:int(S[len(res[:len(inf)]) - 1]) + 16]
    ev = gev(cmd[:, 15])
    events = [(kind, i, gev_next) for (kind, i), gev_next in zip(ev, [x[1] for x in ev[1:]] + [len(cmd)])]
    closes, releases, last_close = [], [], None
    for kind, i, nxt in events:
        if kind == 'close':
            # settled width: observations at least 1 s after the close command and before the next open command
            settled = [j for j in range(len(S)) if i + 10 <= S[j] < nxt]
            w = (Q[settled[:3], 15] * 1000).round(1).tolist()
            cls = ('HOLD' if np.median(w) >= HOLD_MM else 'EMPTY') if w else 'not observed settled'
            last_close = cls
            closes.append(dict(t_s=i / 10, settled_widths_mm=w, result=cls, after_second_release=len(releases) >= 2))
        else:
            if last_close != 'HOLD':
                continue          # only an open after a close that held a block counts as a block release
            last_close = None
            n = len(releases) + 1
            kk = min(n, 2)
            motion = motion_before_open(cmd, i, chunked=True)
            dc = (fk(cmd[i]) - np.mean(DC[kk], 0)) * 1000
            obs = [j for j in range(len(S)) if 0 < S[j] - i <= 20]
            ds = None
            if obs:
                j = obs[0]
                ds = dict(steps_after=int(S[j] - i), xyz_mm=r1((fk(Q[j]) - np.mean(DS[(kk, int(S[j] - i))], 0)) * 1000))
            releases.append(dict(n=n, t_s=i / 10, cmd_fk_minus_demo_xyz_mm=r1(dc), cmd_fk_xy_offset_mm=round(float(np.linalg.norm(dc[:2])), 1),
                                 state_fk_minus_demo=ds, arm_motion_prev_1s_rad_per_step=round(motion, 4), moving_release=motion > THR))
    episodes.append(dict(
        conn=c, trial_id=reset[0]['trial_id'] if reset else None, seed=reset[0]['seed'] if reset else None,
        start_utc=datetime.datetime.utcfromtimestamp(rs[0]['t']).strftime('%H:%M:%S'),
        end_utc=datetime.datetime.utcfromtimestamp(rs[-1]['t']).strftime('%H:%M:%S'),
        infers=len(inf), last_sim_time_s=round(float(T[-1]), 1), ran_to_210s=bool(T[-1] >= 209), closed_normally=rs[-1]['type'] == 'closed',
        step_increments=sorted(set(np.diff(S).tolist())), releases=releases, closes=closes,
        empty_closes=sum(x['result'] == 'EMPTY' for x in closes), closes_after_second_release=sum(x['after_second_release'] for x in closes),
        image_mean_rgb_step0={k: r1(v) for k, v in inf[0]['image_mean_rgb'].items()},
        final_back_gripper_mm=round(float(Q[-1, 15] * 1000), 1)))

complete = [e for e in episodes if e['ran_to_210s']]
summary = dict(
    scope='model A (task32-pi05-A15000-v1) official traffic; kinematic estimates with the proxy robot model; offsets are relative to the '
          'mean of the same quantity at the 40 training demonstrations (which placed within ~2 mm); not official scores',
    moving_release_threshold=THR, demo=demo, episodes_logged=len(episodes), episodes_to_210s=len(complete),
    interrupted=[dict(conn=e['conn'], trial_id=e['trial_id'], start=e['start_utc'], end=e['end_utc'], sim_s=e['last_sim_time_s']) for e in episodes if not e['ran_to_210s']],
    complete_release_offsets_xy_mm={e['conn']: [x['cmd_fk_xy_offset_mm'] for x in e['releases'][:2]] for e in complete},
    complete_moving_releases={e['conn']: [x['moving_release'] for x in e['releases'][:2]] for e in complete},
    complete_empty_closes={e['conn']: e['empty_closes'] for e in complete},
    complete_closes_after_second_release={e['conn']: e['closes_after_second_release'] for e in complete},
    episodes=episodes)
OUT.write_text(json.dumps(summary, indent=2))
for e in episodes:
    print(f"{e['conn']} {e['start_utc']}-{e['end_utc']} infers {e['infers']} sim {e['last_sim_time_s']}s closed={e['closed_normally']} "
          f"empty_closes {e['empty_closes']} closes_after_2nd_release {e['closes_after_second_release']}")
    for x in e['releases'][:3]:
        print(f"   release#{x['n']} @{x['t_s']}s cmdFK-demo {x['cmd_fk_minus_demo_xyz_mm']} (xy {x['cmd_fk_xy_offset_mm']}) "
              f"stateFK {x['state_fk_minus_demo']} motion {x['arm_motion_prev_1s_rad_per_step']} moving={x['moving_release']}")
    print('   step0 image means', e['image_mean_rgb_step0'])
print('DEMO', json.dumps(demo))
print('OFFICIAL_A_RUN_DONE', OUT)
