"""Read-only analysis of the official-run observation log of endpoint pi05-a15k vs. training demonstrations.
Prints statistics only; writes nothing."""
import json, pathlib, collections, io
import numpy as np, h5py, mujoco

B = pathlib.Path('/nvme4/tower-challenge-training')
C = B / 'comparison'
LOG = B / 'deployment/task32_v2_20261014/obslog/pi05-a15k.jsonl'
RAW = B / 'data/data/task3-2_vertical_stacking_2'
PH = ["pause", "approach", "descend", "close", "verify", "lift", "transport", "place", "release", "retreat", "settle", "regrasp", "park", "done"]
CLOSED = 0.07   # gripper width below this = closed (m)
HOLD = 0.047    # closed width >= this = holding a block (official empty ~43.5-43.8 mm)
np.set_printoptions(precision=4, suppress=True, linewidth=220)
r3 = lambda x, n=4: np.round(np.asarray(x, dtype=float), n).tolist()

# ---------------- FK with the proxy MuJoCo model (kinematics only) ----------------
m = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb'))
d = mujoco.MjData(m)
jadr = [m.jnt_qposadr[m.joint(f'{a}_joint{j+1}').id] for a in ['left', 'back'] for j in range(7)]
def fk(q16):
    """q16: 16-dim [left7, lg, back7, bg] -> back grip centre xyz (m)."""
    d.qpos[:] = m.qpos0
    for i, a in enumerate(jadr):
        d.qpos[a] = q16[i if i < 7 else i + 1]
    mujoco.mj_kinematics(m, d)
    return (d.body('back_gripper_link1').xpos + d.body('back_gripper_link2').xpos) / 2

# ---------------- demonstrations (training split) ----------------
split = json.loads((C / 'data_protocol.json').read_text())['split']
train = split['train']
def events(width, t):
    c = width < CLOSED
    ch = np.flatnonzero(np.diff(c.astype(int))) + 1
    return [(('close' if c[i] else 'open'), int(i), float(t[i])) for i in ch]

D = []
for ep in train:
    p = C / 'prepared' / ep
    s, a, ph, t, src = (np.load(p / f) for f in ('state.npy', 'actions.npy', 'phase.npy', 'times.npy', 'source_indices.npy'))
    n = min(len(s), len(a))
    ev_cmd = events(a[:n, 15], t[:n])
    ev_st = events(s[:n, 15], t[:n])
    D.append(dict(ep=ep, s=s[:n], a=a[:n], ph=ph[:n], t=t[:n], src=src[:n], ev_cmd=ev_cmd, ev_st=ev_st))

print('=== DEMO timeline (40 train demos), command-gripper events (s) ===')
seq = collections.Counter(tuple(e[0] for e in x['ev_cmd']) for x in D)
print('event sequences', dict(seq))
ev_times = np.array([[e[2] for e in x['ev_cmd']][:4] + [x['t'][-1]] for x in D if len(x['ev_cmd']) >= 4])
print('close1/open1/close2/open2/end mean', r3(ev_times.mean(0), 2), 'std', r3(ev_times.std(0), 2), 'min', r3(ev_times.min(0), 1), 'max', r3(ev_times.max(0), 1))
# phase boundaries
pb = collections.defaultdict(list)
for x in D:
    cyc = 1
    prev = None
    for i, p_ in enumerate(x['ph']):
        if p_ == 0 and i > 0: cyc = 2
        key = (cyc, PH[p_])
        if key != prev:
            pb[key].append(float(x['t'][i]))
            prev = key
print('phase start times (mean s):', {f'{k[0]}:{k[1]}': round(float(np.mean(v)), 1) for k, v in sorted(pb.items(), key=lambda kv: np.mean(kv[1]))})
# held widths
hw = collections.defaultdict(list)
for x in D:
    cyc = np.cumsum(x['ph'] == 0) + 1
    for c in (1, 2):
        sel = (cyc == c) & np.isin(x['ph'], [5, 6]) & (x['s'][:, 15] < CLOSED)
        if sel.any(): hw[c].append(float(np.median(x['s'][sel, 15])) * 1000)
print('demo held width mm (median per demo over lift+transport): block1', r3([np.min(hw[1]), np.median(hw[1]), np.max(hw[1])], 2), 'block2', r3([np.min(hw[2]), np.median(hw[2]), np.max(hw[2])], 2))
# left j1 drift
fits = np.array([np.polyfit(x['t'], x['s'][:, 0], 1) for x in D])
print('demo left j1: slope rad/s mean %.4e std %.1e ; intercept mean %.7f std %.1e' % (fits[:, 0].mean(), fits[:, 0].std(), fits[:, 1].mean(), fits[:, 1].std()))
print('demo left j2..j7 range', r3(np.ptp(np.concatenate([x['s'][:, 1:7] for x in D]), 0), 6))
# command -> next state offset (back arm), static = command for that joint changed < 1e-3 rad over previous 5 steps
off_all, off_static = [], []
for x in D:
    s, a = x['s'], x['a']
    diff = s[1:, 8:15] - a[:-1, 8:15]
    off_all.append(diff)
    st = np.array([np.abs(np.diff(a[max(0, i - 5):i + 1, 8:15], axis=0)).max() < 1e-3 if i >= 1 else False for i in range(len(a) - 1)])
    off_static.append(diff[st])
off_all, off_static = np.concatenate(off_all), np.concatenate(off_static)
print('demo state[t+1]-cmd[t] back j1..j7 median all', r3(np.median(off_all, 0)), '| static n=%d' % len(off_static), r3(np.median(off_static, 0)))
# release kinematics in demos: command speed at open step and command displacement in previous 4 s; FK of command at open step
rel = collections.defaultdict(list)
for x in D:
    opens = [e for e in x['ev_cmd'] if e[0] == 'open']
    for k, e in enumerate(opens[:2]):
        i = e[1]
        a = x['a']
        sp = np.linalg.norm(a[i, 8:15] - a[i - 1, 8:15]) / 0.1
        sp2 = np.mean(np.linalg.norm(np.diff(a[i - 20:i + 1, 8:15], axis=0), axis=1)) / 0.1
        g_now, g_4s = fk(a[i]), fk(a[i - 40])
        g_1s = fk(a[i - 10])
        rel[k + 1].append(dict(t=e[2], speed=sp, speed2=sp2, fk=g_now, move4s=np.linalg.norm(g_now - g_4s) * 1000, move1s=np.linalg.norm(g_now - g_1s) * 1000, cmd=a[i, 8:15]))
for k in (1, 2):
    R = rel[k]
    F = np.array([r['fk'] for r in R])
    print(f'demo release{k}: t mean %.1f; cmd joint speed at open %.3f rad/s (max %.3f); mean speed prev 2s %.3f; grip-centre move prev 1s %.1f mm, prev 4s %.1f mm; FK(cmd) xyz mean %s std(mm) %s' % (
        np.mean([r['t'] for r in R]), np.median([r['speed'] for r in R]), np.max([r['speed'] for r in R]), np.median([r['speed2'] for r in R]),
        np.median([r['move1s'] for r in R]), np.median([r['move4s'] for r in R]), r3(F.mean(0)), r3(F.std(0) * 1000, 1)))
DEMO_REL = {k: np.array([r['fk'] for r in rel[k]]).mean(0) for k in (1, 2)}
DEMO_REL_CMD = {k: np.array([r['cmd'] for r in rel[k]]) for k in (1, 2)}
# FK validation against demo eef (back arm xyz) and final block positions
val = []
for x in D[:10]:
    with h5py.File(RAW / (x['ep'] + '.hdf5')) as h:
        eef = h['observations/eef'][:]
        qp = h['observations/qpos'][:]
        bp = h['sim/block_poses'][-1]
    idx = x['src'][::20]
    g = np.array([fk(qp[i]) for i in idx])
    val.append(g - eef[idx, 7:10])
val = np.concatenate(val)
print('FK check vs demo observations/eef[7:10]: mean diff mm', r3(val.mean(0) * 1000, 1), 'std mm', r3(val.std(0) * 1000, 2))
# demo: release-command FK vs final block xy
goal = {1: np.array([0.42876959772620005, -0.27570411261264477, 0.045]), 2: np.array([0.42876959772620005, -0.27570411261264477, 0.075])}
for k in (1, 2):
    print(f'demo release{k} FK(cmd) - goal xyz mm', r3((DEMO_REL[k] - goal[k]) * 1000, 1))

# ---------------- demo images, frame 0 ----------------
from PIL import Image
im = collections.defaultdict(list)
for x in D[:8]:
    with h5py.File(RAW / (x['ep'] + '.hdf5')) as h:
        for cam in ['left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera']:
            raw = h['observations/images/' + cam][0]
            arr = np.asarray(Image.open(io.BytesIO(bytes(raw))).convert('RGB'))
            im[cam].append(arr.reshape(-1, 3).mean(0))
print('demo frame0 image size', arr.shape, 'mean RGB per camera:', {k: r3(np.mean(v, 0), 1) for k, v in im.items()}, 'std of mean across demos', {k[:8]: r3(np.std(np.mean(v, 1)), 2) for k, v in im.items()})

# ---------------- official observation log ----------------
rows = [json.loads(l) for l in open(LOG)]
conns = collections.OrderedDict()
for r in rows: conns.setdefault(r['conn'], []).append(r)
# demo frame bank for nearest-neighbour phase lookup: [back 7 joints, back gripper*10]
bank_x, bank_meta = [], []
for x in D:
    cyc = np.cumsum(x['ph'] == 0) + 1
    f = np.hstack([x['s'][:, 8:15], x['s'][:, 15:16] * 10])
    bank_x.append(f); bank_meta += [(float(x['t'][i]), int(cyc[i]), PH[x['ph'][i]]) for i in range(len(f))]
bank_x = np.concatenate(bank_x)
def nn_phase(q, g):
    f = np.concatenate([q, [g * 10]])
    dd = np.linalg.norm(bank_x - f, axis=1)
    idx = np.argsort(dd)[:8]
    mt = [bank_meta[i] for i in idx]
    ph = collections.Counter(f'{c}:{p}' for _, c, p in mt).most_common(1)[0][0]
    return ph, float(np.median([t for t, _, _ in mt])), float(dd[idx[0]])

print('\n=== OFFICIAL connections with >=3 inferences ===')
offs_all, offs_static = [], []
for c, rs in conns.items():
    inf = [r for r in rs if r['type'] == 'infer']
    res = [r for r in rs if r['type'] == 'result']
    if len(inf) < 3: continue
    rst = [r for r in rs if r['type'] == 'reset']
    term = rs[-1]['type']
    print(f'\n--- conn {c}: resets={len(rst)} seed={[r["seed"] for r in rst]} infers={len(inf)} last_step={inf[-1]["step_index"]} last_sim_t={inf[-1]["sim_time_s"]:.1f}s last_record={term}')
    Q = np.array([r['joint_positions'] for r in inf]); G = np.array([r['gripper_widths_m'] for r in inf]); T = np.array([r['sim_time_s'] for r in inf])
    A = [np.array(json.loads(r['actions']) if isinstance(r['actions'], str) else r['actions']) for r in res]
    # left j1 drift
    if len(T) > 2:
        sl, ic = np.polyfit(T, Q[:, 0, 0], 1)
        print('left j1: t0 %.7f  slope %.4e rad/s  max|resid| %.1e ; left j2-7 ptp %s' % (Q[0, 0, 0], sl, np.abs(Q[:, 0, 0] - (sl * T + ic)).max(), r3(np.ptp(Q[:, 0, 1:], 0), 6)))
    # command -> next observed state
    for k in range(min(len(A), len(inf) - 1)):
        diff = Q[k + 1, 1] - A[k][15, 8:15]
        offs_all.append(diff)
        if np.abs(np.diff(A[k][-6:, 8:15], axis=0)).max() < 1e-3: offs_static.append(diff)
    # full commanded timeline at 10 Hz (all 16 actions executed per call)
    cmd = np.concatenate(A[:len(inf)])  # step i -> command executed at step i
    cmd_t = np.arange(len(cmd)) * 0.1
    ev = events(cmd[:, 15], cmd_t)
    print('command-gripper events:', [(e[0], round(e[2], 1)) for e in ev])
    n_open = 0
    for e in ev:
        i = e[1]
        k_obs = [j for j in range(len(inf)) if inf[j]['step_index'] > i]
        later = G[k_obs[:3], 1] * 1000 if k_obs else []
        if e[0] == 'close':
            cls = ['HOLD' if w / 1000 >= HOLD and w / 1000 < CLOSED else ('EMPTY' if w / 1000 < HOLD else 'open') for w in later]
            ph, tt, dist = nn_phase(cmd[i, 8:15], 0.1)
            print(f'  close cmd @%.1fs; obs widths after (mm) %s -> %s; cmd pose ~ demo %s (t~%.1fs, nn dist %.3f)' % (e[2], r3(later, 2), cls, ph, tt, dist))
        else:
            n_open += 1
            sp = np.linalg.norm(cmd[i, 8:15] - cmd[i - 1, 8:15]) / 0.1
            sp2 = np.mean(np.linalg.norm(np.diff(cmd[max(0, i - 20):i + 1, 8:15], axis=0), axis=1)) / 0.1
            g = fk(cmd[i]); m1 = np.linalg.norm(g - fk(cmd[max(0, i - 10)])) * 1000; m4 = np.linalg.norm(g - fk(cmd[max(0, i - 40)])) * 1000
            kk = min(n_open, 2)
            dj = cmd[i, 8:15] - DEMO_REL_CMD[kk].mean(0)
            print(f'  open cmd @%.1fs (release #{n_open}): cmd joint speed %.3f rad/s, mean prev 2s %.3f; grip-centre move prev 1s %.1f mm, prev 4s %.1f mm; FK(cmd)-demo release{kk} mean xyz mm %s; joint diff vs demo mean (rad) %s (demo std %s)' % (
                e[2], sp, sp2, m1, m4, r3((g - DEMO_REL[kk]) * 1000, 1), r3(dj, 3), r3(DEMO_REL_CMD[kk].std(0), 3)))
    # per-observation phase lookup
    print('  obs timeline: t, back grip mm, nn demo phase (cycle:phase, demo t)')
    for k in range(len(inf)):
        ph, tt, dist = nn_phase(Q[k, 1], G[k, 1])
        if k % 2 == 0 or k == len(inf) - 1:
            print(f'   %5.1f  %6.2f  %-14s %5.1f  d=%.3f' % (T[k], G[k, 1] * 1000, ph, tt, dist))
    # images
    keys = list(inf[0]['image_mean_rgb'].keys())
    print('  image mean RGB step0:', {k: r3(inf[0]['image_mean_rgb'][k], 1) for k in keys})
offs_all, offs_static = np.array(offs_all), np.array(offs_static)
print('\nOFFICIAL obs[k+1]-cmd[k][15] back j1..j7: median all (n=%d) %s ; static (n=%d) %s' % (len(offs_all), r3(np.median(offs_all, 0)), len(offs_static), r3(np.median(offs_static, 0)) if len(offs_static) else None))
if len(offs_all): print('   j4 all: mean %.4f p10 %.4f p90 %.4f' % (offs_all[:, 3].mean(), np.percentile(offs_all[:, 3], 10), np.percentile(offs_all[:, 3], 90)))
if len(offs_static): print('   j4 static: values', r3(offs_static[:, 3], 4))
