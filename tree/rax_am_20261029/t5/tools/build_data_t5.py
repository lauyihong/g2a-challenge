"""RAX-AM Task5 dataset builder (Aliyun CPU). Train split for training; validation split only for offline metrics.

Per demo: 30 Hz commands (leader/qpos), observed joints + widths (observations/qpos), per-row skill id g = k*13 + p
from the generator's own 'phase' events (training-time privileged labels, AGENTS exception 2), rows into the skill,
rows left in it, events3 counters from the command history (t45_20261023/mt_phase3 rule, copied in src/phase3.py),
the target offsets (source block pose at its approach start vs the RAX template reference; destination tower
translation vs the template, both from sim/block_poses = teacher labels) and the vertical-sag joint direction of the
working arm (pinv of the position Jacobian at the observed joints) for the learned load-sag correction.
Augmented trajectories: RAX's own rigid retargeting + IK (rax_t5_20261026/program/controller_t5.retarget, imported
read-only) moves every target's demonstrated tool path to a random source offset (+-20 mm / +-11 deg) and destination
offset (+-5 mm); observed joints are shifted by the same joint change (tracking error assumed offset-invariant).
usage: build_data_t5.py VARIANT OUT_DIR [--aug-train K] [--aug-val K] [--procs N]
"""
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
RAXP = Path('/nvme4/tower-challenge-training/rax_t5_20261026/program')
sys.path.insert(1, str(RAXP))
import am_common as C  # noqa: E402
import phase3  # noqa: E402
import controller_t5 as RC  # noqa: E402  (RAX program, read only)
from geom import yaw_of  # noqa: E402
from kin2 import Arm, mat_to_quat_xyzw, quat_xyzw_to_mat, rz  # noqa: E402

LOW = Path('/nvme2/tower-challenge-data/t45/lowdim_isaaclab_20261024')
ARMS = {0: Arm('left'), 1: Arm('back')}


def jl(x):
    return json.loads(x) if isinstance(x, str) else x


def wrap(a):
    return float(np.arctan2(np.sin(a), np.cos(a)))


def load(f):
    z = np.load(f, allow_pickle=True)
    A = json.loads(f.with_suffix('.json').read_text())
    S = A['sim_attrs']
    return dict(split=A['split'], stem=A['stem'], cmd=z['leader__qpos'].astype(np.float64),
                q=z['observations__qpos'].astype(np.float64), B=z['sim__block_poses'].astype(np.float64),
                events=jl(S['events_json']), tm=jl(S['target_mapping']), ids=jl(S['block_ids']),
                sha=hashlib.sha256(f.read_bytes()).hexdigest())


def skill_bounds(d):
    """[(g, start, end)] from the ordered phase events per target ('pause' merged into the previous park)."""
    out = []
    for k, t in enumerate(d['tm']):
        fr = [int(round(e['time'] * 30)) for e in d['events'] if e.get('block_id') == t['block_id']
              and e.get('event') == 'phase' and e['phase'] not in ('pause', 'done')]
        assert len(fr) == C.NP, (d['stem'], k, len(fr))
        names = [e['phase'] for e in d['events'] if e.get('block_id') == t['block_id'] and e.get('event') == 'phase'
                 and e['phase'] not in ('pause', 'done')]
        assert names == ['approach', 'close', 'lift', 'transport', 'place', 'place', 'place', 'release', 'retreat', 'push',
                         'retreat', 'settle', 'park'], names
        for p in range(C.NP):
            out.append([k * C.NP + p, fr[p], None])
    for i in range(len(out)):
        out[i][2] = out[i + 1][1] if i + 1 < len(out) else len(d['cmd'])
    assert out[0][1] == 0
    return out


def rax_segments(d):
    segs = []
    for k, t in enumerate(d['tm']):
        f = RC_phase_frames(d, t['block_id'])
        segs.append(dict(k=k, block_index=int(t['block_index']), arm=int(t['arm']), frames=f,
                         ref_pose=d['B'][f['approach'], t['block_index']].tolist()))
    bounds = [s['frames']['approach'] if k else 0 for k, s in enumerate(segs)] + [len(d['cmd'])]
    for k, s in enumerate(segs):
        s['row0'], s['row1'] = bounds[k], bounds[k + 1]
    return segs


def RC_phase_frames(d, bid):  # identical rule to rax_t5_20261026/export/prior_plan_t5.py phase_frames
    out = {}
    for e in d['events']:
        if e.get('block_id') != bid:
            continue
        if e.get('event') == 'phase' and e['phase'] not in out:
            out[e['phase']] = int(round(e['time'] * 30))
        if e.get('event') == 'grasp_contact_latched' and 'latched' not in out:
            out['latched'] = int(round(e['time'] * 30))
        if e.get('event') == 'released' and 'released' not in out:
            out['released'] = int(round(e['time'] * 30))
    return out


class _P:
    def __init__(self, cmd):
        self.cmd = cmd


G_DEMOS = []


def aug_job(args):
    di, ai, seed = args
    d = G_DEMOS[di]
    rng = np.random.default_rng(seed)
    cmd = d['cmd'].copy()
    src_aug = []
    for s in d['segs']:
        if rng.random() < 0.5:
            a = rng.uniform([-0.02, -0.02, np.radians(-11)], [0.02, 0.02, np.radians(11)])
        else:
            a = rng.normal(0, [0.006, 0.006, np.radians(4)])
            a = np.clip(a, [-0.02, -0.02, np.radians(-11)], [0.02, 0.02, np.radians(11)])
        src_aug.append(a)
    a_d = rng.uniform(-0.005, 0.005, 2)
    reps = []
    for s, a in zip(d['segs'], src_aug):
        ref = np.array(s['ref_pose'])
        pose = ref.copy()
        pose[:2] += a[:2]
        pose[3:] = mat_to_quat_xyzw(rz(a[2]) @ quat_xyzw_to_mat(ref[3:]))
        rows, rep = RC.retarget(_P(d['cmd']), s, pose, tuple(a_d))
        cmd[s['row0']:s['row1']] = rows
        reps.append(rep['ik_rejected'])
    return di, ai, cmd.astype(np.float32), np.array(src_aug), a_d, reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant')
    ap.add_argument('out')
    ap.add_argument('--aug-train', type=int, default=20)
    ap.add_argument('--aug-val', type=int, default=8)
    ap.add_argument('--procs', type=int, default=48)
    a = ap.parse_args()
    v = a.variant
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # template reference (RAX plan: SimData train template; only block poses / segment metadata are used, no commands)
    P = json.loads((RAXP / 'plan_t5.json').read_text())[v]
    zt = np.load(RAXP / f'plan_{v}.npz')
    tplB = zt['blocks']
    ids = P['block_ids']
    dest = [i for i, b in enumerate(ids) if b.startswith('destination')]
    dest_model = [i for i in dest if 'side' in ids[i] or 'roof' in ids[i]]
    segs_t = P['segments']
    refs = [np.array(s['ref_pose']) for s in segs_t]
    perc_ref = dict(blocks0=tplB[0], blocks_row=np.stack([tplB[s['row0']] for s in segs_t]),
                    ids=json.dumps(ids), segs=json.dumps([{k: s[k] for k in ('k', 'block_id', 'block_index', 'arm', 'frames', 'ref_pose', 'goal', 'row0', 'row1')} for s in segs_t]),
                    template=P['template_episode'])
    np.savez(out / f'perc_ref_{v}.npz', **perc_ref)

    files = sorted((LOW / v).glob('*.npz'))
    demos = []
    for f in files:
        d = load(f)
        if d['split'] not in ('train', 'validation'):
            continue  # never test
        assert d['ids'] == ids
        d['bounds'] = skill_bounds(d)
        d['segs'] = rax_segments(d)
        assert [s['arm'] for s in d['segs']] == list(C.TARGET_ARM[v])
        demos.append(d)
    G = C.n_skills(v)
    durs = {g: [] for g in range(G)}
    for d in demos:
        if d['split'] == 'train':
            for g, s, e in d['bounds']:
                durs[g].append(e - s)
    dur_med = np.array([np.median(durs[g]) for g in range(G)])
    print(v, 'demos', {s: sum(d['split'] == s for d in demos) for s in ('train', 'validation')}, 'dur_med', dur_med.tolist(), flush=True)

    for d in demos:
        T = len(d['cmd'])
        g = np.zeros(T, np.int16)
        ks = np.zeros(T, np.int16)
        rem = np.zeros(T, np.int16)
        for gg, s, e in d['bounds']:
            g[s:e] = gg
            ks[s:e] = np.arange(e - s)
            rem[s:e] = e - np.arange(s, e)
        d['g'], d['ks'], d['rem'] = g, ks, rem
        d['ev3'] = phase3.episode_features(d['cmd'])[:T]
        d['src'] = []
        for s, r in zip(d['segs'], refs):
            b = d['B'][s['frames']['approach'], s['block_index']]
            d['src'].append(np.r_[b[:2] - r[:2], wrap(yaw_of(b[3:]) - yaw_of(r[3:]))])
        d['dst'] = (d['B'][0][dest_model, :2] - tplB[0][dest_model, :2]).mean(0)
        vz = np.zeros((T, 16), np.float32)
        for t in range(T):
            p = C.PHASES[g[t] % C.NP]
            if p in C.SLOW_PHASES:
                arm = C.TARGET_ARM[v][g[t] // C.NP]
                J = ARMS[arm].jacobian(d['q'][t, C.ARM_COLS[arm]])[0][:3]
                vz[t, C.ARM_COLS[arm]] = np.linalg.pinv(J) @ np.array([0, 0, 1.0])
        d['vz'] = vz
    print('labels done', round(time.time() - t0, 1), 's', flush=True)

    global G_DEMOS
    G_DEMOS[:] = demos
    jobs = []
    for di, d in enumerate(demos):
        K = a.aug_train if d['split'] == 'train' else a.aug_val
        for ai in range(K):
            seed = int(hashlib.sha256(f'{d["stem"]}:{ai}:raxam-t5'.encode()).hexdigest()[:8], 16)
            jobs.append((di, ai, seed))
    with Pool(a.procs) as pool:
        res = pool.map(aug_job, jobs, chunksize=1)
    print('augment done', len(res), 'trajectories', round(time.time() - t0, 1), 's; IK-rejected rows total',
          int(sum(sum(r[5]) for r in res)), flush=True)

    for split in ('train', 'validation'):
        idx = [i for i, d in enumerate(demos) if d['split'] == split]
        trajs = [(i, None) for i in idx] + [(r[0], r) for r in res if demos[r[0]]['split'] == split]
        Tm = max(len(demos[i]['cmd']) for i in idx)
        N = len(trajs)
        CMD = np.zeros((N, Tm + C.CHUNK, 16), np.float32)
        Q = np.zeros((N, Tm, 16), np.float32)
        OFF = np.zeros((N, len(refs), 5), np.float32)
        L = np.zeros(N, np.int32)
        BASE = np.zeros(N, np.int32)
        AUG = np.zeros(N, np.int8)
        for n, (i, r) in enumerate(trajs):
            d = demos[i]
            T = len(d['cmd'])
            cmd = d['cmd'] if r is None else r[2].astype(np.float64)
            q = d['q'].copy()
            q[:, :7] += cmd[:, :7] - d['cmd'][:, :7]
            q[:, 8:15] += cmd[:, 8:15] - d['cmd'][:, 8:15]
            CMD[n, :T] = cmd
            CMD[n, T:] = cmd[-1]
            Q[n, :T] = q
            Q[n, T:] = q[-1]
            for k in range(len(refs)):
                sa = np.zeros(3) if r is None else r[3][k]
                da = np.zeros(2) if r is None else r[4]
                OFF[n, k] = np.r_[d['src'][k] + sa, d['dst'] + da]
            L[n], BASE[n], AUG[n] = T, idx.index(i), r is not None
        dem = [demos[i] for i in idx]
        pad = lambda key, dt: np.stack([np.pad(d[key], [(0, Tm - len(d[key]))] + [(0, 0)] * (d[key].ndim - 1), mode='edge') for d in dem]).astype(dt)
        np.savez(out / f'data_{v}_{split}.npz', cmd=CMD, q=Q, off=OFF, L=L, base=BASE, aug=AUG,
                 g=pad('g', np.int16), ks=pad('ks', np.int16), rem=pad('rem', np.int16), ev3=pad('ev3', np.float32),
                 vz=pad('vz', np.float32), dur_med=dur_med, stems=np.array([d['stem'] for d in dem]),
                 demo_sha=np.array([d['sha'] for d in dem]))
        print(split, 'trajectories', N, 'Tmax', Tm, flush=True)
    meta = dict(variant=v, n_train=sum(d['split'] == 'train' for d in demos), n_val=sum(d['split'] == 'validation' for d in demos),
                aug_train=a.aug_train, aug_val=a.aug_val, dur_med=dur_med.tolist(), template=P['template_episode'],
                dest_model=dest_model, train_stems=[d['stem'] for d in demos if d['split'] == 'train'],
                val_stems=[d['stem'] for d in demos if d['split'] == 'validation'], seconds=round(time.time() - t0, 1),
                source=str(LOW), retarget='rax_t5_20261026/program/controller_t5.retarget (read-only import)')
    (out / f'data_{v}_meta.json').write_text(json.dumps(meta, indent=1))
    print('DONE', v, round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
