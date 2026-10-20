#!/usr/bin/env python3
"""TOWER Task3-2 HDF5 demos -> LeRobot v3.0 datasets for the MolmoAct2 "E1 recipe" run (2026-10-20). CPU only.

    python convert_task32_lerobot.py convert --split train        # W/data/task32_e1      (split.train, 40 episodes)
    python convert_task32_lerobot.py convert --split validation   # W/data/task32_e1_val  (split.validation, 7; eval only)
    python convert_task32_lerobot.py verify  --split train|validation

Per frame, on E1's 10 Hz grid (comparison/prepared/<ep>/source_indices.npy; re-derived here from sim/time and
sim/action_valid with the comparison_data.py algorithm and asserted equal):
  observation.images.{left_back,left_wrist,back_wrist}  HDF5 JPEG decoded with PIL to RGB uint8 480x640x3 (native),
        stored as the HDF5 holds them (training orientation). No rotation here: serving applies camfix to official images.
  observation.state [10] float32  observations/qpos[8:16] (back J1-7 rad, back gripper m)
        + pi05_v3_phase 'events' features [since/300*2-1, releases-1] after the recorded 10 Hz commands BEFORE the frame
        (episode_features(...)[:-1], the same call E1's trainer makes).
  action [8] float32  leader/qpos[8:16] (absolute back J1-7 + back gripper command).
  task  the official serving instruction (asserted equal to closed_loop_20261012/task3-2_track_10hz.json variants[0]).
fps 10; timestamps are frame_index / 10 (LeRobot's own); the recorded sim times are kept in the sidecar npz.

meta/stats.json: LeRobot computes approximate, histogram-based stats per episode and aggregates them. For
observation.state and action this script then overwrites every stat with exact TRAIN-split values (np.quantile over
all train rows, the call E1's comparison_pi05.Data makes), and sets the 2 counter dims to q01=-1, q99=1 so QUANTILES
normalization is the identity for them (correction #5). Both datasets carry the train-split state/action stats;
validation's own values are only recorded in its manifest. Image stats are LeRobot's (VISUAL normalization is
IDENTITY for MolmoAct2, so they are unused).

Feature names matter: MolmoAct2's processor treats any dim whose name contains "gripper" as a gripper dim
(un-normalized unless policy.normalize_gripper=true). Only 'back_gripper' carries that word; the counters do not.

The split's test episodes are never opened: every HDF5/prepared path goes through SplitGuard, which refuses test ids.
Output is built in <out>.partial and renamed only after stats, manifest and file hashes are written.
"""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''          # CPU only, before torch/lerobot are imported
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')

import argparse
import concurrent.futures
import glob
import hashlib
import importlib.util
import io
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import PIL
from PIL import Image

B = Path('/nvme4/tower-challenge-training')
W = B / 'molmoact2_20261020'
RAW = B / 'data/data/task3-2_vertical_stacking_2'
COMP = B / 'comparison'
PROTOCOL = COMP / 'data_protocol.json'
PROTOCOL_SHA = COMP / 'data_protocol.sha256'
PREPARED = COMP / 'prepared'
PHASE_FILE = B / 'pi05_v3_phase.py'
TRACK_FILE = B / 'closed_loop_20261012/task3-2_track_10hz.json'
E1_NORM = COMP / 'runs/pi05v3_G_events_s42_20261014/pi_normalization.npz'

TASK = 'Use both arms cooperatively to stack the Jenga blocks vertically at the designated target position.'
FPS = 10
H, Wd = 480, 640
CAMERAS = [('observation.images.left_back', 'left_back_camera'),
           ('observation.images.left_wrist', 'left_wrist_camera'),
           ('observation.images.back_wrist', 'back_wrist_camera')]
BACK = slice(8, 16)                      # arm order [left, back]: 8-14 back joints, 15 back gripper
ARM_NAMES = [f'back_joint{i}' for i in range(1, 8)] + ['back_gripper']
COUNTER_NAMES = ['event_since', 'event_releases']
STATE_NAMES = ARM_NAMES + COUNTER_NAMES
CAMERA_TRANSFORMS = {'left_back': 'rotate_180', 'right_front': 'rotate_180', 'left_wrist': 'identity', 'back_wrist': 'identity'}
OUT = {'train': W / 'data/task32_e1', 'validation': W / 'data/task32_e1_val'}
REPO = {'train': 'local/tower_task32_e1', 'validation': 'local/tower_task32_e1_val'}
ROBOT_TYPE = 'tower_nero_bimanual_task32_back_arm'
STAT_KEYS = {'min', 'max', 'mean', 'std', 'count', 'q01', 'q10', 'q50', 'q90', 'q99'}
CHUNK = 16                                # E1 chunk; E1 windows = frames - 15 per episode


def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def log(*a):
    print(f'[{datetime.now(timezone.utc).strftime("%H:%M:%SZ")}]', *a, flush=True)


class SplitGuard:
    """Only train/validation episodes can be resolved to a path; test ids raise before any file is touched."""

    def __init__(self):
        text = PROTOCOL.read_text()
        self.protocol_sha = hashlib.sha256(text.encode()).hexdigest()
        assert self.protocol_sha == PROTOCOL_SHA.read_text().strip(), 'data_protocol.json changed'
        p = json.loads(text)
        self.split = {k: list(p['split'][k]) for k in ('train', 'validation')}
        self._test = frozenset(p['split']['test'])
        assert [len(p['split'][k]) for k in ('train', 'validation', 'test')] == [40, 7, 8]
        allowed = set(self.split['train']) | set(self.split['validation'])
        assert len(allowed) == 47 and not (allowed & self._test)
        self._allowed = frozenset(allowed)
        # audit rows (sha256, frame counts) are kept for allowed episodes only
        self.audit = {a['episode']: a for a in p['audit'] if a['episode'] in self._allowed}
        assert len(self.audit) == 47
        self.opened = []

    def _check(self, ep):
        if ep in self._test:
            raise PermissionError(f'refusing to open test-split episode {ep}')
        if ep not in self._allowed:
            raise KeyError(ep)

    def hdf5(self, ep):
        self._check(ep)
        self.opened.append(f'hdf5:{ep}')
        return RAW / f'{ep}.hdf5'

    def prepared(self, ep):
        self._check(ep)
        self.opened.append(f'prepared:{ep}')
        return PREPARED / ep

    def test_ids_opened(self):
        return sorted({o.split(':', 1)[1] for o in self.opened} & self._test)


def load_phase():
    spec = importlib.util.spec_from_file_location('pi05_v3_phase', PHASE_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.GRIP == 15 and mod.CLOSE_BELOW == 0.05 and mod.OPEN_ABOVE == 0.07 and mod.EVENT_CAP == 300 and mod.RELEASE_CAP == 2
    return mod


def grid_10hz(t, valid):
    """comparison_data.process (E1): nearest raw frame to a 0.1 s grid, valid action rows only."""
    assert np.all(np.diff(t) > 0) and not valid[-1]
    grid = np.arange(t[0], t[np.flatnonzero(valid)[-1]] + 1e-8, .1)
    hi = np.searchsorted(t, grid).clip(0, len(t) - 1)
    lo = (hi - 1).clip(0)
    ids = np.where(abs(t[hi] - grid) < abs(t[lo] - grid), hi, lo)
    ids = ids[valid[ids]]
    assert len(set(ids)) == len(ids) and abs(np.diff(t[ids]) - .1).max() < .04
    return ids


def decode_jpeg(blob):
    raw = blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob)
    with Image.open(io.BytesIO(raw)) as im:
        assert im.format == 'JPEG', im.format
        arr = np.asarray(im.convert('RGB'))
    assert arr.shape == (H, Wd, 3) and arr.dtype == np.uint8, arr.shape
    return arr


def episode_numeric(guard, phase, ep, check_sha=True):
    """Numeric arrays of one episode from its HDF5 (no images)."""
    path = guard.hdf5(ep)
    sha = sha256_file(path) if check_sha else None
    if check_sha:
        assert sha == guard.audit[ep]['sha256'], f'{ep}: HDF5 sha256 differs from data_protocol audit'
    with h5py.File(path, 'r') as f:
        attrs = {k: str(f.attrs[k]) for k in ('arm_order', 'fps', 'camera_transforms', 'instruction', 'schema_version', 'image_encoding')}
        assert json.loads(attrs['arm_order']) == ['left', 'back'] and float(attrs['fps']) == 30.0
        assert json.loads(attrs['camera_transforms']) == CAMERA_TRANSFORMS and attrs['image_encoding'] == 'jpeg'
        t = f['sim/time'][:]
        valid = f['sim/action_valid'][:]
        qpos = f['observations/qpos'][:]
        leader = f['leader/qpos'][:]
    assert qpos.dtype == np.float32 and leader.dtype == np.float32 and qpos.shape == leader.shape == (len(t), 16)
    ids_file = guard.prepared(ep) / 'source_indices.npy'
    ids = np.load(ids_file)
    assert np.array_equal(ids, grid_10hz(t, valid)), f'{ep}: E1 source_indices differ from the re-derived 10 Hz grid'
    assert len(ids) == guard.audit[ep]['frames_10hz'] and len(t) == guard.audit[ep]['frames_raw']
    cmd = leader[ids]                                                   # recorded 10 Hz commands [N,16]
    feats = phase.episode_features(cmd, None, 'events')[:-1]            # row t: after commands 0..t-1
    state = np.concatenate([qpos[ids][:, BACK], feats], axis=1).astype(np.float32)
    action = np.ascontiguousarray(cmd[:, BACK], dtype=np.float32)
    assert np.isfinite(state).all() and np.isfinite(action).all()
    return dict(ids=ids, times=t[ids], state=state, action=action, sha=sha, attrs=attrs, frames_raw=len(t),
                ids_file_sha=sha256_file(ids_file))


def features_spec():
    spec = {key: {'dtype': 'image', 'shape': (H, Wd, 3), 'names': ['height', 'width', 'channels']} for key, _ in CAMERAS}
    spec['observation.state'] = {'dtype': 'float32', 'shape': (len(STATE_NAMES),), 'names': list(STATE_NAMES)}
    spec['action'] = {'dtype': 'float32', 'shape': (len(ARM_NAMES),), 'names': list(ARM_NAMES)}
    assert [n for n in STATE_NAMES if 'gripper' in n.lower()] == ['back_gripper']
    return spec


def exact_stats(arr):
    """Exact stats over all rows; q01/q99 by the same np.quantile call as E1's comparison_pi05.Data."""
    assert arr.dtype == np.float32 and arr.ndim == 2
    lo, hi = np.quantile(arr, [.01, .99], axis=0)
    q10, q50, q90 = np.quantile(arr, [.10, .50, .90], axis=0)
    return {'min': arr.min(0), 'max': arr.max(0), 'mean': arr.mean(0, dtype=np.float64).astype(np.float32),
            'std': arr.std(0, dtype=np.float64).astype(np.float32), 'count': np.array([len(arr)], dtype=np.int64),
            'q01': lo.astype(np.float32), 'q10': q10.astype(np.float32), 'q50': q50.astype(np.float32),
            'q90': q90.astype(np.float32), 'q99': hi.astype(np.float32)}


def train_stats(train_numeric):
    st = np.concatenate([d['state'] for d in train_numeric])
    ac = np.concatenate([d['action'] for d in train_numeric])
    s, a = exact_stats(st), exact_stats(ac)
    n_arm = len(ARM_NAMES)
    s['q01'][n_arm:] = -1.0                # counters: identity under QUANTILES normalization
    s['q99'][n_arm:] = 1.0
    return {'observation.state': s, 'action': a}, st, ac


def out_of_range(arr, stats):
    out = (arr < stats['q01']) | (arr > stats['q99'])
    over = np.maximum(stats['q01'] - arr, arr - stats['q99']).clip(0) * 2 / np.maximum(stats['q99'] - stats['q01'], 1e-12)
    return {'fraction_per_dim': out.mean(0).round(5).tolist(), 'rows_with_any': float(out.any(1).mean()),
            'max_overshoot_normalized': float(over.max())}


def tree_hashes(root):
    files = sorted(p for p in Path(root).rglob('*') if p.is_file())
    entries = [{'path': str(p.relative_to(root)), 'bytes': p.stat().st_size, 'sha256': sha256_file(p)} for p in files]
    identity = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return entries, 'sha256:' + identity


def versions():
    from importlib.metadata import version
    return {'python': platform.python_version(), 'numpy': np.__version__, 'h5py': h5py.__version__,
            'pillow': PIL.__version__, **{p: version(p) for p in ('lerobot', 'datasets', 'pyarrow', 'torch')}}


def convert(args):
    from lerobot.datasets.io_utils import load_stats, write_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = time.monotonic()
    guard, phase = SplitGuard(), load_phase()
    track = json.loads(TRACK_FILE.read_text())
    assert track['variants'][0]['instruction'] == TASK, 'serving instruction differs from the track file'
    out = OUT[args.split]
    partial = out.with_name(out.name + '.partial')
    assert not out.exists(), f'{out} exists (frozen); refusing to overwrite'
    if partial.exists():
        assert args.clean_partial, f'{partial} exists from an interrupted run; pass --clean-partial to remove it'
        shutil.rmtree(partial)
    episodes = guard.split[args.split][:args.limit] if args.limit else guard.split[args.split]
    log('CONVERT', args.split, len(episodes), 'episodes ->', partial)

    # Train-split numeric arrays first (exact stats); for validation these come from the train HDF5s (no images read).
    log('TRAIN_NUMERIC_START')
    train_numeric = {ep: episode_numeric(guard, phase, ep) for ep in guard.split['train']}
    stats_override, train_state, train_action = train_stats(list(train_numeric.values()))
    log('TRAIN_NUMERIC_DONE', sum(len(d['ids']) for d in train_numeric.values()), 'rows')

    features = features_spec()
    ds = LeRobotDataset.create(repo_id=REPO[args.split], fps=FPS, features=features, root=partial,
                               robot_type=ROBOT_TYPE, use_videos=False,
                               image_writer_processes=args.writer_procs, image_writer_threads=args.writer_threads)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.decode_threads)
    rows, numeric_by_ep = [], {}
    for k, ep in enumerate(episodes):
        te = time.monotonic()
        d = train_numeric[ep] if ep in train_numeric else episode_numeric(guard, phase, ep)
        numeric_by_ep[ep] = d
        n = len(d['ids'])
        with h5py.File(guard.hdf5(ep), 'r') as f:
            images = {}
            for key, cam in CAMERAS:
                blobs = f['observations/images/' + cam][d['ids']]          # ids strictly increasing
                images[key] = list(pool.map(decode_jpeg, blobs))
        for i in range(n):
            frame = {key: images[key][i] for key, _ in CAMERAS}
            frame['observation.state'] = d['state'][i]
            frame['action'] = d['action'][i]
            frame['task'] = TASK
            ds.add_frame(frame)
        ds.save_episode()
        del images
        rows.append({'episode_index': k, 'episode': ep, 'hdf5_sha256': d['sha'], 'frames_raw': d['frames_raw'],
                     'frames': n, 'e1_windows': n - (CHUNK - 1), 'source_indices_sha256': sha256_array(d['ids']),
                     'source_indices_file_sha256': d['ids_file_sha'], 'sim_time_first': float(d['times'][0]),
                     'sim_time_last': float(d['times'][-1]), 'state_sha256': sha256_array(d['state']),
                     'action_sha256': sha256_array(d['action'])})
        log('EPISODE', k, ep, n, 'frames', f'{time.monotonic() - te:.1f}s')
    pool.shutdown()
    ds.finalize()
    t_written = time.monotonic()

    # Replace LeRobot's approximate state/action stats with the exact train-split stats.
    lerobot_stats = load_stats(partial)
    approx = {key: {s: np.asarray(lerobot_stats[key][s]).tolist() for s in ('q01', 'q99', 'min', 'max')}
              for key in ('observation.state', 'action')}
    for key, s in stats_override.items():
        assert set(lerobot_stats[key]) == STAT_KEYS, sorted(lerobot_stats[key])
        lerobot_stats[key] = {name: np.asarray(v) for name, v in s.items()}
    write_stats(lerobot_stats, partial)
    reread = load_stats(partial)
    for key, s in stats_override.items():
        for name, v in s.items():
            assert np.array_equal(np.asarray(reread[key][name]).astype(v.dtype), v), (key, name)
    staging = partial / 'images'                      # LeRobot leaves the emptied per-camera staging dirs behind
    if staging.exists():
        assert not any(p.is_file() for p in staging.rglob('*')), 'leftover staging images'
        shutil.rmtree(staging)

    split_state = np.concatenate([numeric_by_ep[ep]['state'] for ep in episodes])
    split_action = np.concatenate([numeric_by_ep[ep]['action'] for ep in episodes])
    np.savez(out.with_name(out.name + '.sources.npz'),
             **{f'{ep}/source_indices': numeric_by_ep[ep]['ids'] for ep in episodes},
             **{f'{ep}/sim_time': numeric_by_ep[ep]['times'] for ep in episodes})
    entries, identity = tree_hashes(partial)
    total = sum(r['frames'] for r in rows)
    manifest = {
        'created_utc': now(), 'split': args.split, 'dataset_root': str(out), 'repo_id': REPO[args.split],
        'format': 'LeRobotDataset v3.0 (LeRobotDataset.create, use_videos=False: PNG images embedded in parquet)',
        'fps': FPS, 'robot_type': ROBOT_TYPE, 'task': TASK,
        'task_source': f'{TRACK_FILE} variants[0].instruction (official serving instruction)',
        'task_source_sha256': sha256_file(TRACK_FILE),
        'hdf5_instruction_not_used': next(iter(numeric_by_ep.values()))['attrs']['instruction'],
        'features': {k: {**v, 'shape': list(v['shape'])} for k, v in features.items()},
        'state_layout': 'observations/qpos[8:16] (back J1-7 rad, back gripper m) + pi05_v3_phase events features '
                        '[since/300*2-1, releases-1] after the recorded 10 Hz commands leader/qpos[ids] before the frame',
        'action_layout': 'leader/qpos[8:16] absolute (back J1-7 rad, back gripper m)',
        'images': 'HDF5 JPEG -> PIL convert(RGB) uint8 480x640x3, stored as HDF5 holds them (training orientation; '
                  'left_back rotated 180 deg vs official delivery, serving applies camfix); PNG compress_level 6',
        'grid': 'comparison/prepared/<ep>/source_indices.npy (E1), asserted equal to the comparison_data.py grid '
                're-derived from sim/time and sim/action_valid',
        'protocol': str(PROTOCOL), 'protocol_sha256': guard.protocol_sha,
        'phase_file': str(PHASE_FILE), 'phase_file_sha256': sha256_file(PHASE_FILE), 'phase_constants': phase.constants(),
        'script': str(Path(__file__).resolve()), 'script_sha256': sha256_file(__file__),
        'episodes': rows, 'total_episodes': len(rows), 'total_frames': total,
        'e1_windows_total': total - (CHUNK - 1) * len(rows),
        'stats': {
            'rule': 'observation.state and action: exact stats over all train-split rows (np.quantile linear, as E1 '
                    'comparison_pi05.Data); counter dims 8,9 of observation.state forced to q01=-1, q99=1 (identity). '
                    'Images: LeRobot approximate stats (unused, VISUAL=IDENTITY).',
            'train_rows': int(len(train_state)), 'values': {k: {n: v.tolist() for n, v in s.items()} for k, s in stats_override.items()},
            'lerobot_approx_before_override': approx,
            'this_split_exact': {'observation.state': {n: v.tolist() for n, v in exact_stats(split_state).items()},
                                 'action': {n: v.tolist() for n, v in exact_stats(split_action).items()}},
            'outside_train_q01_q99_in_this_split': {
                'action': out_of_range(split_action, stats_override['action']),
                'state_arm': out_of_range(split_state[:, :len(ARM_NAMES)],
                                          {n: v[:len(ARM_NAMES)] for n, v in stats_override['observation.state'].items()})},
        },
        'sources_npz': str(out.with_name(out.name + '.sources.npz')),
        'sources_npz_sha256': sha256_file(out.with_name(out.name + '.sources.npz')),
        'guard': {'opened': sorted(set(guard.opened)), 'test_ids_opened': guard.test_ids_opened()},
        'versions': versions(),
        'timing_s': {'write': round(t_written - t0, 1), 'total': round(time.monotonic() - t0, 1)},
        'files': entries, 'dataset_identity': identity,
    }
    assert manifest['guard']['test_ids_opened'] == []
    partial.rename(out)
    mpath = out.with_name(out.name + '.manifest.json')
    mpath.write_text(json.dumps(manifest, indent=1))
    log('DONE', args.split, 'episodes', len(rows), 'frames', total, 'identity', identity,
        'manifest', mpath, 'sha256', sha256_file(mpath)[:16], f'{manifest["timing_s"]["total"]}s')


def verify(args):
    import pyarrow.parquet as pq
    import torch
    from lerobot.datasets.io_utils import load_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = time.monotonic()
    guard, phase = SplitGuard(), load_phase()
    out = OUT[args.split]
    manifest = json.loads(out.with_name(out.name + '.manifest.json').read_text())
    episodes = guard.split[args.split][:args.limit] if args.limit else guard.split[args.split]
    assert [r['episode'] for r in manifest['episodes']] == episodes
    report = {'split': args.split, 'dataset_root': str(out), 'checked_utc': now()}

    # 0. frozen files unchanged
    entries, identity = tree_hashes(out)
    assert identity == manifest['dataset_identity'] and entries == manifest['files'], 'dataset files changed since conversion'
    report['identity'] = identity
    report['files'] = len(entries)
    report['bytes'] = sum(e['bytes'] for e in entries)

    # 1. LeRobot metadata, feature spec, per-episode frame counts
    ds = LeRobotDataset(REPO[args.split], root=out)
    info = json.loads((out / 'meta/info.json').read_text())       # the on-disk spec lerobot_train will read
    assert ds.meta.total_frames == info['total_frames'] and ds.meta.fps == info['fps']
    print('FEATURE_SPEC', json.dumps(info['features'], indent=1))
    report['codebase_version'] = info['codebase_version']
    report['features'] = info['features']
    assert info['fps'] == FPS and info['total_episodes'] == len(episodes)
    eps_meta = ds.meta.episodes
    lengths = [int(eps_meta[k]['length']) for k in range(len(episodes))]
    expected = [len(np.load(guard.prepared(ep) / 'source_indices.npy')) for ep in episodes]
    assert lengths == expected, (lengths, expected)
    assert info['total_frames'] == sum(expected) == len(ds)
    tasks = sorted(ds.meta.tasks.index) if hasattr(ds.meta.tasks, 'index') else ds.meta.tasks
    assert list(tasks) == [TASK], tasks
    report['frames_per_episode'] = dict(zip(episodes, lengths))
    report['total_frames'] = info['total_frames']
    report['e1_windows'] = info['total_frames'] - (CHUNK - 1) * len(episodes)

    # 2. numeric columns straight from the parquet files
    files = sorted(glob.glob(str(out / 'data/**/*.parquet'), recursive=True))
    cols = ['observation.state', 'action', 'episode_index', 'frame_index', 'timestamp', 'index', 'task_index']
    table = {c: [] for c in cols}
    for p in files:
        t = pq.read_table(p, columns=cols)
        for c in cols:
            table[c].extend(t.column(c).to_pylist())
    order = np.argsort(np.asarray(table['index']))
    state = np.asarray(table['observation.state'], dtype=np.float32)[order]
    action = np.asarray(table['action'], dtype=np.float32)[order]
    epi = np.asarray(table['episode_index'])[order]
    fidx = np.asarray(table['frame_index'])[order]
    ts = np.asarray(table['timestamp'], dtype=np.float64)[order]
    assert np.array_equal(np.asarray(table['index'])[order], np.arange(len(order)))
    assert np.allclose(ts, fidx / FPS, atol=1e-6) and set(table['task_index']) == {0}

    # 3. arm state/action == E1's prepared arrays (all episodes) and == direct HDF5 recomputation (3 episodes)
    per_ep = {}
    for k, ep in enumerate(episodes):
        m = epi == k
        assert np.array_equal(fidx[m], np.arange(m.sum()))
        prep = guard.prepared(ep)
        pst, pac = np.load(prep / 'state.npy'), np.load(prep / 'actions.npy')
        assert np.array_equal(state[m][:, :8], pst[:, BACK]) and np.array_equal(action[m], pac[:, BACK]), ep
        per_ep[ep] = (state[m], action[m], pac)
    direct_eps = [episodes[0], episodes[len(episodes) // 2], episodes[-1]]
    for ep in direct_eps:
        with h5py.File(guard.hdf5(ep), 'r') as f:
            qpos, leader = f['observations/qpos'][:], f['leader/qpos'][:]
        ids = np.load(guard.prepared(ep) / 'source_indices.npy')
        st, ac, _ = per_ep[ep]
        assert np.array_equal(st[:, :8], qpos[ids, 8:16]) and np.array_equal(ac, leader[ids, 8:16]), ep
    report['arm_state_action_equal_e1_prepared_all_episodes'] = True
    report['arm_state_action_equal_direct_hdf5'] = direct_eps

    # 4. counters == EpisodeHistory replay of the recorded 10 Hz commands (server-side path), several request strides
    replay = {}
    for stride in (1, 5, 16):
        checked = 0
        for ep in episodes:
            st, _, pac = per_ep[ep]
            hist = phase.EpisodeHistory(None, 'events')
            hist.reset()
            for s in range(0, len(st), stride):
                hist.sync(s)
                assert np.array_equal(hist.features(), st[s, 8:10]), (ep, stride, s)
                hist.returned(pac[s:s + CHUNK, :16])          # the policy "returns" the recorded commands
                checked += 1
            assert hist.anomalies == 0
        replay[f'stride_{stride}'] = checked
    counters = state[:, 8:10]
    rel_tokens = {float(v): int(np.rint((v + 1) / 2 * 255)) for v in np.unique(counters[:, 1])}
    since_vals = np.unique(counters[:, 0])
    since_tokens = np.rint((np.clip(since_vals, -1, 1) + 1) / 2 * 255)
    assert len(set(rel_tokens.values())) == len(rel_tokens) and np.all(np.diff(since_tokens) >= 0)
    assert np.all(np.abs(counters) <= 1) and all(np.array_equal(per_ep[ep][0][0, 8:10], [-1, -1]) for ep in episodes)
    report['counter_replay_requests_checked'] = replay
    report['release_value_to_state_token'] = rel_tokens
    report['since_values'] = {'distinct': int(len(since_vals)), 'min': float(since_vals.min()), 'max': float(since_vals.max()),
                              'distinct_tokens': int(len(np.unique(since_tokens)))}

    # 5. stats: exact train q01/q99, counter identity, parity with E1's saved normalization
    stats = load_stats(out)
    s_st, s_ac = stats['observation.state'], stats['action']
    tr_st, tr_ac = [], []
    for ep in guard.split['train']:
        prep = guard.prepared(ep)
        tr_st.append(np.load(prep / 'state.npy'))
        tr_ac.append(np.load(prep / 'actions.npy'))
    tr_st, tr_ac = np.concatenate(tr_st), np.concatenate(tr_ac)
    e1_lo_st, e1_hi_st = np.quantile(tr_st, [.01, .99], axis=0).astype(np.float32)   # as E1: float64 -> float32
    e1_lo_ac, e1_hi_ac = np.quantile(tr_ac, [.01, .99], axis=0).astype(np.float32)
    f32 = lambda x: np.asarray(x).astype(np.float32)
    assert np.array_equal(f32(s_st['q01'])[:8], e1_lo_st[BACK]) and np.array_equal(f32(s_st['q99'])[:8], e1_hi_st[BACK])
    assert np.array_equal(f32(s_ac['q01']), e1_lo_ac[BACK]) and np.array_equal(f32(s_ac['q99']), e1_hi_ac[BACK])
    assert np.array_equal(f32(s_st['q01'])[8:], [-1, -1]) and np.array_equal(f32(s_st['q99'])[8:], [1, 1])
    e1 = np.load(E1_NORM)
    parity = {}
    for name, lo, hi in (('state', f32(s_st['q01'])[:8], f32(s_st['q99'])[:8]), ('action', f32(s_ac['q01']), f32(s_ac['q99']))):
        center, scale = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-3)
        parity[name] = {'center_bit_equal': bool(np.array_equal(center, e1[name + '_center'][BACK])),
                        'scale_bit_equal': bool(np.array_equal(scale, e1[name + '_scale'][BACK])),
                        'center_max_abs_diff': float(np.abs(center - e1[name + '_center'][BACK]).max()),
                        'scale_max_abs_diff': float(np.abs(scale - e1[name + '_scale'][BACK]).max())}
    report['stats_parity_with_e1_pi_normalization'] = parity
    q01, q99 = torch.tensor(f32(s_st['q01'])), torch.tensor(f32(s_st['q99']))
    x = torch.tensor(counters)
    normed = 2.0 * (x - q01[8:]) / (q99[8:] - q01[8:]) - 1.0                 # LeRobot QUANTILES formula
    report['counter_identity_max_err'] = float((normed - x).abs().max())
    assert report['counter_identity_max_err'] < 1e-6
    report['stats_q01_q99'] = {'observation.state': [f32(s_st['q01']).tolist(), f32(s_st['q99']).tolist()],
                               'action': [f32(s_ac['q01']).tolist(), f32(s_ac['q99']).tolist()]}

    # 6. images: LeRobot __getitem__ vs direct JPEG decode (bit-equal); 224 bilinear vs E1 images.npy
    img_rep = {'frames_checked': 0, 'max_abs_diff_vs_hdf5_decode': 0, 'e1_224': {}}
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    for ep in direct_eps:
        k = episodes.index(ep)
        n = lengths[k]
        ids = np.load(guard.prepared(ep) / 'source_indices.npy')
        e1_images = np.load(guard.prepared(ep) / 'images.npy', mmap_mode='r')
        rows = sorted({0, n // 3, 2 * n // 3, n - 1})
        with h5py.File(guard.hdf5(ep), 'r') as f:
            for r in rows:
                item = ds[int(starts[k] + r)]
                assert int(item['episode_index']) == k and int(item['frame_index']) == r
                assert np.array_equal(item['observation.state'].numpy(), per_ep[ep][0][r])
                for c, (key, cam) in enumerate(CAMERAS):
                    got = item[key]
                    assert got.dtype == torch.float32 and tuple(got.shape) == (3, H, Wd)
                    got = (got.numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
                    ref = decode_jpeg(f['observations/images/' + cam][ids[r]])
                    d = int(np.abs(got.astype(np.int16) - ref).max())
                    img_rep['max_abs_diff_vs_hdf5_decode'] = max(img_rep['max_abs_diff_vs_hdf5_decode'], d)
                    small = np.asarray(Image.fromarray(got).resize((224, 224), Image.Resampling.BILINEAR))
                    d224 = np.abs(small.astype(np.int16) - e1_images[r, c])
                    rec = img_rep['e1_224'].setdefault(cam, {'max_abs_diff': 0, 'pixels_equal_fraction_min': 1.0})
                    rec['max_abs_diff'] = max(rec['max_abs_diff'], int(d224.max()))
                    rec['pixels_equal_fraction_min'] = min(rec['pixels_equal_fraction_min'], float((d224 == 0).mean()))
                    img_rep['frames_checked'] += 1
    assert img_rep['max_abs_diff_vs_hdf5_decode'] == 0
    report['images'] = img_rep

    # 7. 16-step action chunks through LeRobot delta_timestamps (as lerobot_train will request them)
    dsc = LeRobotDataset(REPO[args.split], root=out, delta_timestamps={'action': [i / FPS for i in range(CHUNK)]})
    chunk_rep = []
    for ep in direct_eps:
        k = episodes.index(ep)
        n = lengths[k]
        ac = per_ep[ep][1]
        for r in (0, n - CHUNK, n - 1):
            item = dsc[int(starts[k] + r)]
            got, pad = item['action'].numpy(), item['action_is_pad'].numpy()
            m = min(CHUNK, n - r)
            assert np.array_equal(got[:m], ac[r:r + m]) and not pad[:m].any() and pad[m:].all()
            chunk_rep.append({'episode': ep, 'row': r, 'valid_steps': m, 'padded_steps': int(pad.sum())})
    report['action_chunks'] = chunk_rep
    report['padded_start_frames'] = {'count': (CHUNK - 1) * len(episodes),
                                     'note': 'LeRobot samples every frame; the last 15 per episode give padded '
                                             'chunks (action_is_pad). E1 sampled only full windows (frames-15).'}

    report['guard'] = {'opened': sorted(set(guard.opened)), 'test_ids_opened': guard.test_ids_opened()}
    assert report['guard']['test_ids_opened'] == []
    assert manifest['guard']['test_ids_opened'] == []
    report['seconds'] = round(time.monotonic() - t0, 1)
    rpath = W / 'logs' / f'verify_dataset_{args.split}.json'
    rpath.write_text(json.dumps(report, indent=1))
    log('VERIFY_OK', args.split, 'frames', report['total_frames'], 'e1_windows', report['e1_windows'],
        'report', rpath, 'sha256', sha256_file(rpath)[:16], f'{report["seconds"]}s')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['convert', 'verify'])
    ap.add_argument('--split', required=True, choices=['train', 'validation'])
    ap.add_argument('--limit', type=int, default=0, help='first N episodes only (pipeline test; never for the frozen dataset)')
    ap.add_argument('--writer-procs', type=int, default=0)
    ap.add_argument('--writer-threads', type=int, default=16)
    ap.add_argument('--decode-threads', type=int, default=16)
    ap.add_argument('--clean-partial', action='store_true')
    ap.add_argument('--out-root', help='override output directory (pipeline test only)')
    args = ap.parse_args()
    if args.out_root:
        OUT[args.split] = Path(args.out_root)
        REPO[args.split] = REPO[args.split] + '_test'
    if args.limit and not args.out_root:
        ap.error('--limit requires --out-root (the frozen dataset paths always hold the full split)')
    print('ARGS', json.dumps(vars(args)), 'python', sys.version.split()[0], flush=True)
    (convert if args.command == 'convert' else verify)(args)


if __name__ == '__main__':
    main()
