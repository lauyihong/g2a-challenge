"""RAX-AM Task4 dataset builder (Aliyun CPU). Reads ONLY the protocol-guarded low-dim export of the T4 demos
(rax_policy_20261024/out/lowdim/{train,validation}, made by export_lowdim_t4.py from data_protocol_t4 f777c1af; T4 has no
test split) and RAX's plan_t4.json / plan_<variant>.npz for the reference block poses (the cmd template is NOT read).

Outputs (data/<variant>/):
  percept.json  perception / safety constants for the policy: reference pose, block index, arm, layer, occluders and
                push direction per push k, gripper preload, demo per-row step stats, tool-height floor.
  train.npz     flat rows of all train trajectories (44 demos + RAX-retargeted augmentations), validation.npz (6 demos).
     cmd [N,16] absolute commands, qin [N,16] measured q16, skill/k/progress [N], offset [N,3], bound/next [N] selector
     labels, ep_end [N] (index one past the trajectory's last row: future windows are clipped there), sample [N] bool
     (rows usable as sample start), aug [N] (0 = demo, 1 = augmented), traj [N] trajectory id.
usage: python build_data.py OUT_DIR [--augs 5] [--workers 64]
"""
import argparse
import hashlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'rax_lib'))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

from geom import yaw_of  # noqa: E402
from t4am_feat import CHUNK, wrap_half_pi  # noqa: E402
import pulse_teacher as PT  # noqa: E402  (v7p: edited teacher)
RULES = {}  # v7p: variant -> dict(layers, rules)

LOW = Path('/nvme4/tower-challenge-training/rax_policy_20261024/out/lowdim')
PROG = Path('/nvme4/tower-challenge-training/rax_policy_20261024/program')
VARIANTS = ('task4-2_full_tower_pushdown_2', 'task4-3_full_tower_pushdown_3')
PH = ('approach', 'push', 'retreat', 'settle')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_demo(f):
    z = np.load(f, allow_pickle=True)
    A = json.loads(str(z['attrs_json']))
    d = dict(stem=Path(f).stem, cmd=z['cmd'].astype(np.float64), qpos=z['qpos'].astype(np.float64),
             blocks=z['blocks'].astype(np.float64), ev=A['events_json'], tm=A['target_mapping'])
    n = len(d['cmd'])
    segs = []
    for k, t in enumerate(d['tm']):
        ph = {x['phase']: int(round(x['time'] * 30)) for x in d['ev'] if x.get('block_id') == t['block_id'] and x.get('event') == 'phase'}
        geo = next(x for x in d['ev'] if x.get('block_id') == t['block_id'] and x.get('event') == 'push_geometry')
        segs.append(dict(k=k, block_id=t['block_id'], block_index=int(t['block_index']), arm=int(t['arm']),
                         frames={p: min(ph[p], n - 1) for p in PH}, direction=geo['direction']))
    for k, s in enumerate(segs):
        s['row0'] = s['frames']['approach']
        s['row1'] = segs[k + 1]['frames']['approach'] if k + 1 < len(segs) else n
        s['ref_pose'] = d['blocks'][s['row0'], s['block_index']].tolist()  # the demo's own target pose (teacher frame)
    d['segs'] = segs
    return d


def labels(d):
    """Per-row skill, push index, progress; selector labels bound / next."""
    n = len(d['cmd'])
    segs = d['segs']
    skill = np.zeros(n, int)
    k = np.zeros(n, int)
    start = np.zeros(n, int)
    for s in segs:
        order = sorted(PH, key=lambda p: s['frames'][p])
        for t in range(s['row0'], s['row1']):
            cur = max((p for p in order if s['frames'][p] <= t), key=lambda p: s['frames'][p])
            skill[t] = PH.index(cur) + 1
            k[t] = s['k']
            start[t] = s['frames'][cur]
    progress = np.arange(n) - start
    # label id per row for change detection; rows >= n are 'done'
    lab = k * 10 + skill
    bound = np.zeros(n, int)
    nxt = np.zeros(n, int)
    for t in range(n):
        for i in range(1, CHUNK + 1):
            if t + i >= n:
                bound[t], nxt[t] = i, 5
                break
            if lab[t + i] != lab[t]:
                bound[t], nxt[t] = i, skill[t + i]
                break
    return skill, k, progress, bound, nxt


def offsets(d, ref):
    """Per-row target offset: the pose of push k's target at its approach start relative to the reference pose."""
    n = len(d['cmd'])
    off = np.zeros((n, 3))
    per_k = []
    for s in d['segs']:
        p = d['blocks'][s['row0'], s['block_index']]
        r = ref[s['k']]
        o = np.array([p[0] - r[0], p[1] - r[1], wrap_half_pi(yaw_of(p[3:]) - yaw_of(r[3:]))])
        off[s['row0']:s['row1']] = o
        per_k.append(o)
    return off, per_k


def aug_task(args):
    f, k, ai, delta = args
    import retarget_teacher as RT
    d = load_demo(f)
    v_ = Path(f).parent.name
    d = PT.edit(d, RULES[v_]['layers'], RULES[v_]['rules'])  # v7p
    s = d['segs'][k]
    s2 = dict(s, frames=dict(s['frames']))
    s2['frames']['stroke_end'] = RT.stroke_end(d['cmd'], s2)
    p = np.array(s['ref_pose'])
    est = p.copy()
    est[:2] += delta[:2]
    a = delta[2]
    qz = np.array([0, 0, np.sin(a / 2), np.cos(a / 2)])
    x1, y1, z1, w1 = qz
    x2, y2, z2, w2 = p[3:]
    est[3:] = [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
               w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]
    rows, rep = RT.retarget(d['cmd'][s['row0']:s['row1']], s2, est)
    return dict(f=str(f), k=k, ai=ai, delta=delta.tolist(), rows=rows, est=est, rep=rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--augs', type=int, default=5)
    ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--rules', required=True, help='v7p: json, variant -> rules of pulse_teacher')
    args = ap.parse_args()
    out = Path(args.out)
    plan_all = json.loads((PROG / 'plan_t4.json').read_text())
    rng = np.random.default_rng(20261029)
    for v in args.variants.split(','):
        od = out / v
        od.mkdir(parents=True, exist_ok=True)
        P = plan_all[v]
        pz = np.load(PROG / f'plan_{v}.npz')
        blocks0 = pz['blocks0']
        layers = P['layers']
        ref = [np.array(s['ref_pose']) for s in P['segments']]
        files = {sp: sorted((LOW / sp / v).glob('*.npz')) for sp in ('train', 'validation')}
        assert len(files['train']) == 44 and len(files['validation']) == 6
        demos = {sp: [load_demo(f) for f in fs] for sp, fs in files.items()}
        tr = demos['train']
        # ---- perception / safety constants
        K = len(P['segments'])

        def layer_of(b):
            return next(i for i, l in enumerate(layers) if b in l)
        below = []
        for li in range(len(layers)):
            if li > 0:
                below.append([blocks0[b].tolist() for b in layers[li - 1]])
            else:
                below.append([blocks0[b].tolist() for b in range(len(P['block_ids']))
                              if P['block_fixed_on_table'][b] and P['block_ids'][b].startswith('source_base')])
        dirs = np.array([[d['segs'][k]['direction'] for k in range(K)] for d in tr])
        preload = np.mean([d['cmd'][0] - d['qpos'][0] for d in tr], 0)
        steps = np.concatenate([np.abs(np.diff(d['cmd'], axis=0)) for d in tr])
        import retarget_teacher as RT
        tool_z = []
        for d in tr[:8]:
            for a, arm in RT.ARMS.items():
                tool_z.append(min(arm.fk(d['cmd'][i, arm.cols])[0][2] for i in range(0, len(d['cmd']), 5)))
        percept = dict(variant=v, block_ids=P['block_ids'], layers=layers, n_push=K,
                       pushes=[dict(k=k, block_index=s['block_index'], block_id=s['block_id'], arm=s['arm'],
                                    layer=layer_of(s['block_index']), ref_pose=s['ref_pose'],
                                    direction=dirs[:, k].mean(0).tolist()) for k, s in enumerate(P['segments'])],
                       ref_poses_all={str(b): blocks0[b].tolist() for b in range(len(blocks0))},
                       layer_ref={str(li): {str(b): next((s['ref_pose'] for s in P['segments'] if s['block_index'] == b), None)
                                            for b in l} for li, l in enumerate(layers)},
                       below=below, preload=preload.tolist(),
                       demo_step_max=steps.max(0).tolist(), demo_step_p999=np.quantile(steps, 0.999, axis=0).tolist(),
                       tool_z_min=float(min(tool_z)),
                       demo_len_rows=dict(min=int(min(len(d['cmd']) for d in tr)), max=int(max(len(d['cmd']) for d in tr))),
                       grip_check=dict(qpos7=[float(tr[0]['qpos'][:, 7].min()), float(tr[0]['qpos'][:, 7].max())],
                                       cmd7=[float(tr[0]['cmd'][:, 7].min()), float(tr[0]['cmd'][:, 7].max())]),
                       source=dict(lowdim_manifest_sha256=sha(LOW / 'MANIFEST.json'), plan_json_sha256=sha(PROG / 'plan_t4.json'),
                                   plan_npz_sha256=sha(PROG / f'plan_{v}.npz'), note='plan cmd template NOT used'))
        (od / 'percept.json').write_text(json.dumps(percept, indent=1))
        # v7p: the constants above come from the unedited demos; from here on every demo is the edited teacher
        RULES[v] = dict(layers=layers, rules=json.loads(Path(args.rules).read_text())[v])
        demos = {sp: [PT.edit(d, layers, RULES[v]['rules']) for d in ds] for sp, ds in demos.items()}
        (od / 'pulse_info.json').write_text(json.dumps({sp: [dict(stem=d['stem'], n=len(d['cmd']), info=d['pulse_info']) for d in ds] for sp, ds in demos.items()}, indent=0))
        print(v, 'percept written; grip', percept['grip_check'], 'tool_z_min', percept['tool_z_min'], flush=True)

        def pack(trajs):
            cols = {k: [] for k in ('cmd', 'qin', 'skill', 'k', 'progress', 'offset', 'bound', 'next', 'ep_end', 'sample', 'aug', 'traj')}
            base = 0
            for ti, T in enumerate(trajs):
                n = len(T['cmd'])
                for kk in ('cmd', 'qin', 'skill', 'k', 'progress', 'offset', 'bound', 'next', 'sample'):
                    cols[kk].append(T[kk])
                cols['ep_end'].append(np.full(n, base + n))
                cols['aug'].append(np.full(n, T['aug']))
                cols['traj'].append(np.full(n, ti))
                base += n
            return {k: np.concatenate(x) for k, x in cols.items()}

        for sp in ('validation', 'train'):
            trajs = []
            meta = []
            for d in demos[sp]:
                skill, kk, prog, bound, nxt = labels(d)
                off, per_k = offsets(d, ref)
                trajs.append(dict(cmd=d['cmd'], qin=d['qpos'], skill=skill, k=kk, progress=prog, offset=off, bound=bound,
                                  next=nxt, sample=np.ones(len(d['cmd']), bool), aug=0))
                meta.append(dict(stem=d['stem'], n=len(d['cmd']), offsets_mm_deg=[[o[0] * 1000, o[1] * 1000, np.degrees(o[2])] for o in per_k]))
            if sp == 'train' and args.augs > 0:
                tasks = []
                for f in files['train']:
                    for k in range(K):
                        for ai in range(args.augs):
                            if ai % 2 == 0:
                                dl = np.r_[rng.uniform(-0.022, 0.022, 2), np.radians(rng.uniform(-12, 12))]
                            else:
                                dl = np.r_[rng.normal(0, 0.007, 2), np.radians(rng.normal(0, 4))]
                                dl = np.clip(dl, [-0.022, -0.022, np.radians(-12)], [0.022, 0.022, np.radians(12)])
                            tasks.append((f, k, ai, dl))
                print(v, 'augment tasks', len(tasks), flush=True)
                with Pool(args.workers) as pool:
                    res = pool.map(aug_task, tasks, chunksize=1)
                by_f = {str(f): i for i, f in enumerate(files['train'])}
                rej = 0
                for r in res:
                    if r['rep']['ik_rejected']:
                        rej += 1
                        continue
                    d = demos['train'][by_f[r['f']]]
                    s = d['segs'][r['k']]
                    T0 = trajs[by_f[r['f']]]
                    cmd2 = d['cmd'].copy()
                    cmd2[s['row0']:s['row1']] = r['rows']
                    q2 = cmd2 + (d['qpos'] - d['cmd'])  # the demo's own tracking residual moved with the commands
                    est = r['est']
                    rk = ref[r['k']]
                    o = np.array([est[0] - rk[0], est[1] - rk[1], wrap_half_pi(yaw_of(est[3:]) - yaw_of(rk[3:]))])
                    a, b = s['row0'], min(s['row1'] + CHUNK, len(cmd2))
                    off = T0['offset'][a:b].copy()
                    off[:s['row1'] - a] = o
                    smp = np.zeros(b - a, bool)
                    smp[:s['row1'] - a] = True
                    trajs.append(dict(cmd=cmd2[a:b], qin=q2[a:b], skill=T0['skill'][a:b], k=T0['k'][a:b],
                                      progress=T0['progress'][a:b], offset=off, bound=T0['bound'][a:b], next=T0['next'][a:b],
                                      sample=smp, aug=1))
                print(v, 'augment kept', len(res) - rej, 'rejected(ik)', rej, flush=True)
            arr = pack(trajs)
            np.savez(od / f'{sp}.npz', **arr)
            (od / f'{sp}_meta.json').write_text(json.dumps(dict(demos=meta, n_rows=int(len(arr['cmd'])),
                                                                n_traj=len(trajs)), indent=1, default=float))
            print(v, sp, 'rows', len(arr['cmd']), 'trajs', len(trajs), 'sha', sha(od / f'{sp}.npz')[:16], flush=True)


if __name__ == '__main__':
    main()
