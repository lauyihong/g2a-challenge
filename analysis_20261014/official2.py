"""Read-only: official connections (>=3 inferences) - full gripper event list, hold/empty classification,
state- and command-based placement estimates vs. demonstrations (proxy-model FK)."""
import json, pathlib, collections, datetime
import numpy as np, mujoco

B = pathlib.Path('/nvme4/tower-challenge-training'); C = B / 'comparison'
LOG = B / 'deployment/task32_v2_20261014/obslog/pi05-a15k.jsonl'
m = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb')); d = mujoco.MjData(m)
jadr = [m.jnt_qposadr[m.joint(f'{a}_joint{j+1}').id] for a in ['left', 'back'] for j in range(7)]
def fk(q):
    d.qpos[:] = m.qpos0
    for i, a in enumerate(jadr): d.qpos[a] = q[i if i < 7 else i + 1]
    mujoco.mj_kinematics(m, d); return (d.body('back_gripper_link1').xpos + d.body('back_gripper_link2').xpos) / 2
def gev(w):
    c = w < .07
    return [('close' if c[i] else 'open', int(i)) for i in np.flatnonzero(np.diff(c.astype(int))) + 1]
split = json.loads((C / 'data_protocol.json').read_text())['split']
# demo: FK of state at release-relative offsets (steps), and of command at open step
DS = collections.defaultdict(list); DC = collections.defaultdict(list)
for ep in split['train']:
    s = np.load(C / 'prepared' / ep / 'state.npy'); a = np.load(C / 'prepared' / ep / 'actions.npy')
    op = [i for k, i in gev(a[:, 15]) if k == 'open']
    for k in range(2):
        DC[k + 1].append(fk(a[op[k]]))
        for off in range(-20, 21):
            DS[(k + 1, off)].append(fk(s[op[k] + off]))
rows = [json.loads(l) for l in open(LOG)]
conns = collections.OrderedDict()
for r in rows: conns.setdefault(r['conn'], []).append(r)
for c, rs in conns.items():
    inf = [r for r in rs if r['type'] == 'infer']; res = [r for r in rs if r['type'] == 'result']
    if len(inf) < 3: continue
    T = np.array([r['sim_time_s'] for r in inf]); S = np.array([r['step_index'] for r in inf])
    Q = np.array([np.r_[np.array(r['joint_positions'])[0], r['gripper_widths_m'][0], np.array(r['joint_positions'])[1], r['gripper_widths_m'][1]] for r in inf])
    cmd = np.concatenate([np.array(json.loads(r['actions']) if isinstance(r['actions'], str) else r['actions']) for r in res[:len(inf)]])
    ev = gev(cmd[:, 15])
    print(f'\n--- {c}: start {datetime.datetime.utcfromtimestamp(rs[0]["t"]).strftime("%H:%M:%S")} infers {len(inf)} last t {T[-1]:.1f}s last record {rs[-1]["type"]}')
    nopen = 0
    for k, i in ev:
        after = [j for j in range(len(S)) if S[j] > i][:3]
        w = (Q[after, 15] * 1000).round(1).tolist()
        if k == 'close':
            cls = 'HOLD' if any(47 <= x < 70 for x in w[1:] or w) else ('EMPTY' if any(x < 47 for x in w) else '?')
            print(f'  close @{i/10:6.1f}s  obs widths after {w} -> {cls}')
        else:
            nopen += 1
            kk = min(nopen, 2)
            dc = (fk(cmd[i]) - np.mean(DC[kk], 0)) * 1000
            line = f'  open  @{i/10:6.1f}s  cmd-FK minus demo release{kk} cmd-FK: xyz {np.round(dc, 1).tolist()} (xy {np.linalg.norm(dc[:2]):.1f} mm)'
            if nopen <= 2:
                for j in range(len(S)):
                    off = S[j] - i
                    if -20 <= off <= 20:
                        ref = np.array(DS[(kk, off)])
                        ds_ = (fk(Q[j]) - ref.mean(0)) * 1000
                        line += f' | obs {off:+d} steps: state-FK minus demo xyz {np.round(ds_, 1).tolist()} (demo std xy {np.round(ref.std(0)[:2] * 1000, 1).tolist()})'
            print(line)
    # where the episode ended
    print(f'  final obs: t={T[-1]:.1f}s back gripper {Q[-1, 15] * 1000:.1f} mm, back joints {np.round(Q[-1, 8:15], 3).tolist()}')
