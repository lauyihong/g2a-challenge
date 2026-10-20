"""E6 paired replay precheck in v007 (PLACEMENT_PRECISION_PLAN_20261019.md, E6; verifier correction "Pre-check").

Copy-and-extend of v007/replay_v007.py (not modified; only v007_env.py/boot.py are imported, read-only). Each demo is
replayed twice in the SAME batch: 'orig' = its recorded leader/qpos at 30 Hz (exactly replay_v007.py), 'relab' =
leader/qpos with columns 8:15 + delta_q30 (the Delta q(t) of the E6 training labels on the 30 Hz timeline, made by
relabel_v6.py on Aliyun and shipped with a sha256 manifest). Frozen frame-0 scene from v007/scenes (train split only).
Results: /root/autodl-tmp/tower_sim/precision_20261019/e6_replay/results/<tag>/ (new directory, never v007/results).

Pass criteria (pre-registered here before the first run; verifier af440aed4fc5db9bf correction "Pre-check"):
  P1  median over demos of |(relab - orig) final first-block xy - dp1|            <= 0.7 mm
  P2  median over demos of the relab first-block final xy error to its goal       <= 1.5 mm
  P3  norm of the mean over demos of the relab first-block signed xy error (world) <= 1.0 mm
  P4  first-block hold window (w1 == 1): the replayed back-arm qpos tracks q_obs + Delta q, i.e.
      median over demos of RMS_t,j(q_relab - (q_obs_recorded + dq))  <= 0.1 * RMS_j(dq1)   and
      median over demos of beta = <q_relab - q_orig, dq> / |dq|^2     in [0.9, 1.1]
Second-block numbers are reported, not judged (second-block replays are chaotic on some demos).

usage (Isaac Sim 5.1 python): python -u replay_pair_v6.py --tag NAME [--episodes 000001,...] [--envs 4] [--gpu 0]
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

V007 = pathlib.Path('/root/autodl-tmp/tower_sim/v007')
HERE = pathlib.Path('/root/autodl-tmp/tower_sim/precision_20261019/e6_replay')
sys.path.insert(0, str(V007))
DEFAULT = '000001,000002,000003,000008,000041,000009,000038,000051,000012,000011'  # first 10 of split['train']

ap = argparse.ArgumentParser()
ap.add_argument('--episodes', default=DEFAULT)
ap.add_argument('--tag', required=True)
ap.add_argument('--envs', type=int, default=4)
ap.add_argument('--delay-mode', default='zoh_step_start')
ap.add_argument('--gpu', type=int, default=0)
ap.add_argument('--no-render', action='store_true', help='kept for symmetry with replay_v007.py; this script never renders')
ap.add_argument('--inputs', default=str(HERE / 'inputs'))
args = ap.parse_args()
assert args.envs % 2 == 0, 'pairs (orig, relab) share a batch'


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---- inputs (verified before Isaac starts) ------------------------------------------------------------------------
ids = args.episodes.split(',')
inputs = pathlib.Path(args.inputs)
manifest = dict(line.split('  ', 1)[::-1] for line in (inputs / 'MANIFEST.sha256').read_text().splitlines())
for rel, digest in manifest.items():
    assert sha256_file(inputs / rel) == digest, f'input changed: {rel}'
scenes = {e: json.loads((V007 / 'scenes' / f'{e}.json').read_text()) for e in ids}
assert all(s['split'] == 'train' for s in scenes.values()), 'precheck uses train demos only'

import numpy as np  # noqa: E402

info, dq30, w30 = {}, {}, {}
for e in ids:
    full = scenes[e]['source_file'][:-5]
    folder = inputs / full
    info[e] = json.loads((folder / 'info.json').read_text())
    assert info[e]['split'] == 'train' and info[e]['episode'] == full
    dq30[e] = np.load(folder / 'delta_q30.npy')
    w30[e] = np.load(folder / 'w30.npy')
    assert dq30[e].shape == (info[e]['frames_raw'], 7) and w30[e].shape == (info[e]['frames_raw'], 2)
    h5path = V007.parent / 'data/task3-2_vertical_stacking_2' / scenes[e]['source_file']
    assert sha256_file(h5path) == info[e]['hdf5_sha256'], f'{e}: AutoDL HDF5 differs from the relabelled Aliyun source'

out = HERE / 'results' / args.tag
out.mkdir(parents=True, exist_ok=False)

from boot import SimulationApp  # noqa: E402
import v007_env as V  # noqa: E402

cfg0 = V.load_config()
app_kw, _ = V.app_settings(cfg0)
app_kw.update({'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})
app = SimulationApp(app_kw)
import h5py  # noqa: E402

env = V.V007(app, num_envs=args.envs, delay_mode=args.delay_mode)
code = {n: sha256_file(V007 / n) for n in ['v007_env.py', 'replay_v007.py', 'boot.py', 'official_config_v007.json', 'configs/v007_frozen.json']}
code['replay_pair_v6.py'] = sha256_file(pathlib.Path(__file__).resolve())
(out / 'config.json').write_text(json.dumps({'args': vars(args), 'code_sha256': code, 'inputs_manifest_sha256': sha256_file(inputs / 'MANIFEST.sha256'),
                                             'readback': env.readback_report, 'physics_scene': env.scene_report}, indent=1, default=str))
ARM = slice(8, 15)


def summarize(e, run):
    """run: dict variant -> (q, blocks) arrays over the demo's frames."""
    rec = info[e]
    b1, b2 = rec['blocks']
    res = {'episode': e}
    for order, bl in ((1, b1), (2, b2)):
        k, goal = bl['block_index'], np.asarray(bl['goal_xy'])
        fin = {v: run[v][1][-1, k, :2] for v in ('orig', 'relab')}
        shift = (fin['relab'] - fin['orig']) * 1000
        dp = np.asarray(bl['dp_mm'])
        res[f'block{order}'] = {
            'dp_mm': dp.tolist(), 'shift_mm': shift.tolist(), 'shift_minus_dp_mm': float(np.linalg.norm(shift - dp)),
            'orig_xy_err_mm': float(np.linalg.norm(fin['orig'] - goal) * 1000), 'relab_xy_err_mm': float(np.linalg.norm(fin['relab'] - goal) * 1000),
            'orig_signed_xy_mm': ((fin['orig'] - goal) * 1000).tolist(), 'relab_signed_xy_mm': ((fin['relab'] - goal) * 1000).tolist(),
            'relab_dz_minus_orig_mm': float((run['relab'][1][-1, k, 2] - run['orig'][1][-1, k, 2]) * 1000)}
    hold = w30[e][:, 0] == 1.0
    q_obs = ref_q[e]
    dq = dq30[e]
    qo, qr = run['orig'][0], run['relab'][0]
    L = min(len(q_obs), len(qo))
    h = np.flatnonzero(hold[:L])
    resid = qr[h][:, ARM] - (q_obs[h][:, ARM] + dq[h])
    base = qo[h][:, ARM] - q_obs[h][:, ARM]
    dlt = qr[h][:, ARM] - qo[h][:, ARM]
    res['hold_window'] = {
        'frames': int(len(h)), 'rms_dq1_rad': float(np.sqrt(np.mean(np.asarray(b1['dq_rad']) ** 2))),
        'rms_resid_relab_vs_qobs_plus_dq_rad': float(np.sqrt(np.mean(resid ** 2))),
        'rms_orig_vs_qobs_rad': float(np.sqrt(np.mean(base ** 2))),
        'beta': float(np.sum(dlt * dq[h]) / np.sum(dq[h] ** 2)),
        'max_abs_resid_per_joint_rad': np.abs(resid).max(0).tolist()}
    res['task_success_5mm_5deg'] = {}
    for v in ('orig', 'relab'):
        ok = True
        for tm in scenes[e]['target_mapping']:
            k = tm['block_index']
            goal = np.asarray(tm['goal'])
            pe = float(np.linalg.norm(run[v][1][-1, k, :3] - goal[:3]))
            ang = float(V_angle(run[v][1][-1, k, 3:], goal[3:]))
            ok &= pe <= 0.005 and ang <= 5.0
        res['task_success_5mm_5deg'][v] = bool(ok)
    return res


from scipy.spatial.transform import Rotation  # noqa: E402


def V_angle(qa, qb):
    return (Rotation.from_quat(qa).inv() * Rotation.from_quat(qb)).magnitude() * 180 / np.pi


ref_q = {}
summary = []
per = args.envs // 2
for b0 in range(0, len(ids), per):
    batch = ids[b0:b0 + per]
    slots = [(e, v) for e in batch for v in ('orig', 'relab')]
    pad = slots + [slots[0]] * (args.envs - len(slots))
    refs = {}
    for e in batch:
        with h5py.File(V.W / 'data/task3-2_vertical_stacking_2' / scenes[e]['source_file'], 'r') as f:
            refs[e] = {k: f[k][:] for k in ['observations/qpos', 'leader/qpos', 'sim/time']}
        ref_q[e] = refs[e]['observations/qpos'].astype(np.float64)
        assert len(refs[e]['leader/qpos']) == len(dq30[e])
    lens = [len(refs[e]['sim/time']) for e, _ in slots] + [1] * (args.envs - len(slots))
    n = max(lens)
    cmd_all = np.zeros((n, args.envs, 16))
    for i, (e, v) in enumerate(pad):
        src = refs[e]['leader/qpos'].astype(np.float64)
        if v == 'relab' and i < len(slots):
            src = src.copy()
            src[:, ARM] += dq30[e]
        cmd_all[:, i] = src[np.minimum(np.arange(n), len(src) - 1)]
    wall = time.time()
    env.reset([scenes[e] for e, _ in pad])
    Q, Bk = [env.qpos()], [env.blocks()]
    for i in range(n - 1):
        env.step(cmd_all[i])
        Q.append(env.qpos())
        Bk.append(env.blocks())
        if (i + 1) % 300 == 0:
            print(f'progress batch{b0 // per} frame {i + 1}/{n} wall {time.time() - wall:.1f}s', flush=True)
    wall = time.time() - wall
    Q, Bk = np.asarray(Q), np.asarray(Bk)
    for e in batch:
        run = {}
        for i, (ee, v) in enumerate(slots):
            if ee == e:
                L = lens[i]
                run[v] = (Q[:L, i], Bk[:L, i])
        res = summarize(e, run)
        res['batch_wall_s'] = wall
        summary.append(res)
        np.savez_compressed(out / f'{e}.npz', q_orig=run['orig'][0], q_relab=run['relab'][0], blocks_orig=run['orig'][1],
                            blocks_relab=run['relab'][1], cmd_orig=refs[e]['leader/qpos'], dq30=dq30[e], w30=w30[e], ref_q=ref_q[e])
        (out / 'summary.json').write_text(json.dumps(summary, indent=1))
        print('PAIR_RESULT', json.dumps({'episode': e, 'b1': res['block1'], 'hold': res['hold_window']}), flush=True)

b1 = [r['block1'] for r in summary]
hw = [r['hold_window'] for r in summary]
P = {
    'P1_median_shift_minus_dp1_mm': float(np.median([x['shift_minus_dp_mm'] for x in b1])),
    'P2_median_relab_first_xy_err_mm': float(np.median([x['relab_xy_err_mm'] for x in b1])),
    'P3_norm_mean_relab_first_signed_xy_mm': float(np.linalg.norm(np.mean([x['relab_signed_xy_mm'] for x in b1], 0))),
    'P4_median_rms_resid_rad': float(np.median([x['rms_resid_relab_vs_qobs_plus_dq_rad'] for x in hw])),
    'P4_bound_0p1_rms_dq1_rad': float(0.1 * np.median([x['rms_dq1_rad'] for x in hw])),
    'P4_median_beta': float(np.median([x['beta'] for x in hw])),
}
P['pass'] = {'P1': P['P1_median_shift_minus_dp1_mm'] <= 0.7, 'P2': P['P2_median_relab_first_xy_err_mm'] <= 1.5,
             'P3': P['P3_norm_mean_relab_first_signed_xy_mm'] <= 1.0,
             'P4': P['P4_median_rms_resid_rad'] <= P['P4_bound_0p1_rms_dq1_rad'] and 0.9 <= P['P4_median_beta'] <= 1.1}
P['passed'] = all(P['pass'].values())
report = {
    'criteria': P, 'episodes': ids,
    'first_block': {'orig_xy_err_median_mm': float(np.median([x['orig_xy_err_mm'] for x in b1])),
                    'relab_xy_err_median_mm': P['P2_median_relab_first_xy_err_mm'],
                    'orig_mean_signed_xy_mm': np.mean([x['orig_signed_xy_mm'] for x in b1], 0).tolist(),
                    'relab_mean_signed_xy_mm': np.mean([x['relab_signed_xy_mm'] for x in b1], 0).tolist(),
                    'shift_minus_dp_mm_each': [x['shift_minus_dp_mm'] for x in b1]},
    'second_block_report_only_medians_mm': {k: float(np.median([r['block2'][k] for r in summary]))
                                            for k in ('orig_xy_err_mm', 'relab_xy_err_mm', 'shift_minus_dp_mm')},
    'success_5mm_5deg': {v: int(sum(r['task_success_5mm_5deg'][v] for r in summary)) for v in ('orig', 'relab')},
}
(out / 'precheck.json').write_text(json.dumps(report, indent=1))
print('PRECHECK', json.dumps(report), flush=True)
app.close()
