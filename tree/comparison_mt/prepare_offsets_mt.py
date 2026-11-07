"""Offset-phase 10 Hz re-sampling of the multi-task TRAIN split (2026-10-22, plan act-pi05-task3-2-steady-graham, task 2).

The demonstrations are recorded at 30 Hz; prepare_mt.py's align() keeps the frames nearest to the grid
t0, t0 + 0.1, t0 + 0.2, ... (phase 0::3).  This script writes the two other phases as separate pseudo-episodes: the grid
starts at t0 + k/30 (k = 1, 2), observations (images, state) and labels (actions) are taken from the SAME raw frames,
so every pseudo-episode is a 10 Hz episode with exactly prepare_mt.py's semantics, only shifted by k/30 s.

Reuse of prepare_mt.py (comparison_mt/prepare_mt.py, sha256 pinned below; imported by path, never modified):
  * align_offset() is a verbatim copy of prepare_mt.align() with ONE change: the grid starts at t[0] + k / 30 instead of
    t[0] (k = 0 reproduces align() exactly; the selfcheck mode verifies this byte for byte against comparison_mt/prepared);
  * the arrays are written by prepare_mt.write_arrays() itself (imported), i.e. the same image decoding / 224x224
    bilinear resize, dtypes and file names (images, state, actions, times, source_indices, phase).

Data split: TRAIN ONLY.  Episodes come from data_protocol_mt.json (sha256 pinned) tasks[*].split.train; an episode that
is also listed in validation or test is refused, and no validation/test raw file is ever opened.  Norms (norms_mt.npz)
are NOT re-derived from the offsets; the trainer copy train_mt_v2_mix.py keeps the pinned norms and only adds the
offset windows to training.

Layout (default --out comparison_mt/prepared_offsets):
  k{1,2}/<task>/<stem>/{images,state,actions,times,source_indices,phase}.npy + audit.json (offset audit with the sha256
  of every array file, grid / nearest-frame checks and frame counts)
  k{1,2}/OFFSETS_MANIFEST.json (+ .sha256)  written by `finalize`: base protocol and norms sha256, every episode with its
  array sha256s and frame count, per-task totals; the trainer reads this file
  AUDIT_SUMMARY.json  written by `finalize`: dt / grid checks over all episodes, frame counts, failures
  prepare_offsets_log.jsonl  events
Disk: before any episode is written the projected free space after it must stay >= 200 GiB (FLOOR_GIB); otherwise the
run stops (exit 2), nothing is waited for.  `prepare` refuses to start when the projection for all remaining episodes
is below the floor.

Modes
  prepare    write k1 and k2 for every train episode (idempotent: an episode whose audit.json is complete is skipped);
             one worker per raw episode does both offsets (the raw file is read and sha256-verified once)
  finalize   verify every episode directory (file sizes, small-array sha256), write the manifests and the audit summary
  selfcheck  for the given --episodes (train only): align_offset(k=0) + write_arrays into a test directory and compare
             every array with comparison_mt/prepared/<task>/<stem> (must be identical), plus the k=1/2 grid audit
Priority: main process nice 10, workers nice 19 (CPU only), at most 12 workers.
"""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREPARE_MT = HERE / 'prepare_mt.py'
PREPARE_MT_SHA = '903c743df0124bc96df2423e0336f8fe16d007456f82e34db8dc65f3002d06f8'
_spec = importlib.util.spec_from_file_location('prepare_mt', PREPARE_MT)
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)          # sets TMPDIR etc. under comparison_mt/tmp; defines functions only (main is guarded)

import argparse  # noqa: E402
import concurrent.futures as cf  # noqa: E402
import datetime  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402

MT = P.MT
OUT_DEFAULT = MT / 'prepared_offsets'
TEST_ROOT = MT / 'test_offsets_20261022'
PROTOCOL = MT / 'data_protocol_mt.json'
PROTOCOL_SHA = '45af597577398b498f83ab286cfbd4a0c4598af216c6312a80153920429d1800'
NORMS = MT / 'norms_mt.npz'
NORMS_SHA = '79c87a09ddbb3c7f91a1d0446c5afc15afa35da7aed292dfed645b0e8cc00f8c'
OFFSETS = (1, 2)
FLOOR_GIB = 200
IMAGE_BYTES_PER_FRAME = 3 * 224 * 224 * 3
SMALL_ARRAYS = ['state', 'actions', 'times', 'source_indices', 'phase']
AUDIT_SCHEMA = 'offsets-v1'
MAX_WORKERS = 12


class SpaceFloor(RuntimeError):
    pass


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------- verbatim copy of prepare_mt.align(); the ONLY change is "+ k / 30"
def align_offset(f, k):
    t = f['sim/time'][:]; valid = f['sim/action_valid'][:]
    assert np.all(np.diff(t) > 0) and not valid[-1]
    grid = np.arange(t[0] + k / 30, t[np.flatnonzero(valid)[-1]] + 1e-8, .1)
    hi = np.searchsorted(t, grid).clip(0, len(t) - 1); lo = (hi - 1).clip(0)
    ids = np.where(abs(t[hi] - grid) < abs(t[lo] - grid), hi, lo)
    keep = valid[ids]                                   # (added: the grid points kept, for the audit only)
    ids = ids[valid[ids]]
    assert len(set(ids)) == len(ids) and abs(np.diff(t[ids]) - .1).max() < .04
    state = np.concatenate([f['observations/qpos'][:], f['observations/lifter/position_mm'][:]], 1)
    action = np.concatenate([f['leader/qpos'][:], f['lifter/action_mm'][:]], 1)
    assert np.isfinite(state).all() and np.isfinite(action).all()
    return t, valid, ids, state, action, grid[keep]
# -----------------------------------------------------------------------------------------------------------------


def train_records(protocol):
    """Manifest records of the protocol's TRAIN split only (validation/test refused, never opened)."""
    recs = P.load_manifest()
    out = []
    for task, spec in protocol['tasks'].items():
        train = list(spec['split']['train'])
        other = set(spec['split']['validation']) | set(spec['split']['test'])
        assert not set(train) & other, f'{task}: train overlaps validation/test'
        by_stem = {P.stem(r): r for r in recs if r['task'] == task}
        for e in train:
            assert e in by_stem, f'{task}/{e}: not in data/MANIFEST.jsonl'
            out.append(by_stem[e])
    assert len({r['path'] for r in out}) == len(out)
    return sorted(out, key=lambda r: r['path'])


def load_protocol():
    assert P.file_sha256(PROTOCOL) == PROTOCOL_SHA, 'data_protocol_mt.json differs from the pinned sha256'
    assert P.file_sha256(NORMS) == NORMS_SHA, 'norms_mt.npz differs from the pinned sha256'
    return json.loads(PROTOCOL.read_text())


def check_out(out):
    out = Path(out).resolve()
    assert out == OUT_DEFAULT or TEST_ROOT in out.parents or out == TEST_ROOT, \
        f'--out must be {OUT_DEFAULT} or inside {TEST_ROOT}: {out}'
    return out


def lock(out):
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / '.prepare_offsets.lock', 'w')
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'another prepare_offsets_mt.py holds {out}/.prepare_offsets.lock')
    return fh


def log_event(out, **kw):
    kw['t'] = now()
    line = json.dumps(kw)
    with open(out / 'prepare_offsets_log.jsonl', 'a') as f:
        f.write(line + '\n')
    print(line, flush=True)


def ep_dir(out, k, task, eid):
    return Path(out) / f'k{k}' / task / eid


def is_done(out, k, rec):
    d = ep_dir(out, k, rec['task'], P.stem(rec))
    a = d / 'audit.json'
    if not a.is_file():
        return False
    try:
        audit = json.loads(a.read_text())
    except ValueError:
        return False
    return (audit.get('audit_schema') == AUDIT_SCHEMA and audit.get('raw_sha256') == rec['sha256']
            and audit.get('offset_k') == k and all((d / (n + '.npy')).is_file() for n in P.ARRAYS))


def grid_audit(t, valid, ids, kept_grid, ids0, k):
    """Offset grid checks: 10 Hz spacing, nearest-frame error, no overlap with the 0::3 frames, index delta k."""
    dt = np.diff(t[ids])
    m = min(len(ids), len(ids0))
    delta = ids[:m] - ids0[:m]
    return {'frames10': int(len(ids)), 'base_frames10': int(len(ids0)),
            'grid_start_s': float(t[0] + k / 30), 'first_time_s': float(t[ids[0]]), 'first_index': int(ids[0]),
            'dt_min': float(dt.min()), 'dt_max': float(dt.max()), 'dt_max_abs_dev_from_0.1': float(abs(dt - .1).max()),
            'nearest_frame_error_max_s': float(abs(t[ids] - kept_grid).max()),
            'overlap_with_base_frames': int(len(set(ids.tolist()) & set(ids0.tolist()))),
            'index_delta_equals_k_fraction': float(np.mean(delta == k)) if m else None,
            'index_delta_values': sorted({int(x) for x in np.unique(delta)})[:10],
            'frames10_minus_base': int(len(ids) - len(ids0))}


def work(rec, out, offsets):
    """Both offsets of one raw TRAIN episode. Raises SpaceFloor before writing when the floor would be crossed."""
    t0 = time.time()
    task, eid = rec['task'], P.stem(rec)
    path = P.DATA / rec['path']
    assert path.stat().st_size == rec['bytes'], f'{rec["path"]}: size'
    sha = P.file_sha256(path)
    assert sha == rec['sha256'], f'{rec["path"]}: sha256 does not match MANIFEST'
    base = P.MT / 'prepared' / task / eid
    done = []
    with h5py.File(path, 'r') as f:
        t, valid, ids0, state, action = P.align(f)
        assert np.array_equal(np.load(base / 'source_indices.npy'), ids0), f'{task}/{eid}: base source_indices differ'
        rel0 = {a: P.releases(action[ids0][:, i]) for a, i in P.GRIPPERS.items()}
        for k in offsets:
            if is_done(out, k, rec):
                done.append({'k': k, 'skipped': True})
                continue
            tk, vk, ids, st, ac, kept = align_offset(f, k)
            need = len(ids) * IMAGE_BYTES_PER_FRAME / 2**30 + 0.01
            if P.free_gib() - need < FLOOR_GIB:
                raise SpaceFloor(f'{task}/{eid} k={k}: {P.free_gib():.1f} GiB free, needs {need:.2f} GiB, floor {FLOOR_GIB}')
            final = ep_dir(out, k, task, eid)
            tmp = final.parent / ('.tmp_' + eid)
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True)
            P.write_arrays(f, tmp, tk, ids, st, ac)
            arrays = {n: P.file_sha256(tmp / (n + '.npy')) for n in P.ARRAYS}
            sizes = {n: (tmp / (n + '.npy')).stat().st_size for n in P.ARRAYS}
            a10 = ac[ids].astype('float32')
            audit = {'audit_schema': AUDIT_SCHEMA, 'task': task, 'episode': eid, 'offset_k': k, 'offset_s': k / 30,
                     'split': 'train', 'raw_path': rec['path'], 'raw_sha256': sha, 'frames_raw': int(len(tk)),
                     **grid_audit(tk, vk, ids, kept, ids0, k),
                     'gripper_releases': {a: P.releases(a10[:, i]) for a, i in P.GRIPPERS.items()},
                     'gripper_releases_base': rel0,
                     'trajectory_hash': hashlib.sha256(np.round(a10, 5).tobytes()).hexdigest(),
                     'array_sha256': arrays, 'array_bytes': sizes,
                     'code': {'prepare_offsets_mt.py': P.file_sha256(Path(__file__).resolve()),
                              'prepare_mt.py': PREPARE_MT_SHA},
                     'base_protocol_sha256': PROTOCOL_SHA, 'created': now()}
            (tmp / 'audit.json').write_text(json.dumps(audit, indent=2))
            if final.exists():
                shutil.rmtree(final)
            tmp.rename(final)
            done.append({'k': k, 'frames10': audit['frames10'], 'base_frames10': audit['base_frames10'],
                         'dt_max_abs_dev': audit['dt_max_abs_dev_from_0.1'],
                         'delta_k': audit['index_delta_equals_k_fraction'], 'overlap': audit['overlap_with_base_frames']})
    return {'event': 'prepared', 'task': task, 'episode': eid, 'offsets': done, 'seconds': round(time.time() - t0, 1),
            'free_gib': round(P.free_gib(), 1), 'pid': os.getpid()}


def _init_worker():
    try:
        os.nice(19 - os.nice(0))
    except OSError:
        pass


def mode_prepare(args):
    out = check_out(args.out)
    _l = lock(out)
    protocol = load_protocol()
    recs = train_records(protocol)
    if args.episodes:
        recs = [r for r in recs if P.stem(r) in args.episodes]
        assert len(recs) == len(set(args.episodes)), 'some --episodes are not TRAIN episodes of the protocol'
    if args.tasks:
        recs = [r for r in recs if r['task'] in args.tasks]
    todo = [r for r in recs if not all(is_done(out, k, r) for k in OFFSETS)]
    frames = {(t, e): a['frames10'] for a in protocol['audits'] for t, e in [(a['task'], a['episode'])]}
    remaining = sum(frames[r['task'], P.stem(r)] * sum(not is_done(out, k, r) for k in OFFSETS) for r in todo)
    projected = P.free_gib() - remaining * IMAGE_BYTES_PER_FRAME / 2**30
    log_event(out, event='prepare_start', episodes=len(recs), todo=len(todo), offsets=list(OFFSETS),
              workers=args.workers, free_gib=round(P.free_gib(), 1),
              projected_free_gib_after=round(projected, 1), floor_gib=FLOOR_GIB)
    if projected < FLOOR_GIB:
        log_event(out, event='refused_disk_projection', projected_free_gib_after=round(projected, 1))
        return 2
    failures, stopped = [], None
    with cf.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futs = {ex.submit(work, r, out, OFFSETS): r for r in todo}
        for fut in cf.as_completed(futs):
            r = futs[fut]
            try:
                log_event(out, **fut.result())
            except SpaceFloor as e:
                stopped = str(e)
                log_event(out, event='stopped_disk_floor', path=r['path'], error=stopped)
                for g in futs:
                    g.cancel()
            except Exception as e:  # noqa: BLE001 (logged, the episode is listed as a failure)
                failures.append(r['path'])
                log_event(out, event='error', path=r['path'], error=f'{type(e).__name__}: {e}',
                          traceback=''.join(traceback.format_exception(e))[-2000:])
    done = sum(all(is_done(out, k, r) for k in OFFSETS) for r in recs)
    log_event(out, event='prepare_end', complete_episodes=done, of=len(recs), failures=failures, stopped=stopped,
              free_gib=round(P.free_gib(), 1))
    if stopped:
        return 2
    if failures:
        return 1
    return finalize(out, protocol, recs) if args.finalize else 0


def finalize(out, protocol, recs):
    """Manifest per offset (only complete episodes), audit summary over everything; never overwrites a different file."""
    summary = {'created': now(), 'base_protocol': {'path': str(PROTOCOL), 'sha256': PROTOCOL_SHA},
               'norms': {'path': str(NORMS), 'sha256': NORMS_SHA, 'rederived_from_offsets': False},
               'split': 'train', 'offsets': {}}
    rc = 0
    for k in OFFSETS:
        eps, tasks, missing, problems = {}, {}, [], []
        dev, nfe, overlap, delta_ok, minus = [], [], 0, [], []
        for r in recs:
            task, eid = r['task'], P.stem(r)
            if not is_done(out, k, r):
                missing.append(f'{task}/{eid}')
                continue
            d = ep_dir(out, k, task, eid)
            a = json.loads((d / 'audit.json').read_text())
            ok = all((d / (n + '.npy')).stat().st_size == a['array_bytes'][n] for n in P.ARRAYS)
            ok &= all(P.file_sha256(d / (n + '.npy')) == a['array_sha256'][n] for n in SMALL_ARRAYS)
            n10 = len(np.load(d / 'state.npy', mmap_mode='r'))
            ok &= n10 == a['frames10'] and a['split'] == 'train' and a['task'] == task
            if not ok:
                problems.append(f'{task}/{eid}')
                continue
            eps[f'{task}/{eid}'] = {'task': task, 'episode': eid, 'frames10': a['frames10'], 'raw_sha256': a['raw_sha256'],
                                    'array_sha256': a['array_sha256'], 'array_bytes': a['array_bytes']}
            tasks.setdefault(task, {'episodes': [], 'frames10': 0})
            tasks[task]['episodes'].append(eid)
            tasks[task]['frames10'] += a['frames10']
            dev.append(a['dt_max_abs_dev_from_0.1']); nfe.append(a['nearest_frame_error_max_s'])
            overlap += a['overlap_with_base_frames']; delta_ok.append(a['index_delta_equals_k_fraction'])
            minus.append(a['frames10_minus_base'])
        manifest = {'schema': AUDIT_SCHEMA, 'offset_k': k, 'offset_s': k / 30, 'split': 'train',
                    'base_protocol_sha256': PROTOCOL_SHA, 'norms_sha256': NORMS_SHA,
                    'prepared_root': str(out / f'k{k}'), 'tasks': {t: tasks[t] for t in sorted(tasks)},
                    'episodes': {e: eps[e] for e in sorted(eps)}, 'missing': missing, 'problems': problems,
                    'code': {'prepare_offsets_mt.py': P.file_sha256(Path(__file__).resolve()), 'prepare_mt.py': PREPARE_MT_SHA}}
        text = json.dumps(manifest, indent=2, sort_keys=True)
        mpath = out / f'k{k}' / 'OFFSETS_MANIFEST.json'
        if mpath.exists() and mpath.read_text() != text:
            old = mpath.with_name(f'OFFSETS_MANIFEST.superseded_{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}.json')
            mpath.rename(old)
        P.write_atomic(mpath, text)
        P.write_atomic(mpath.with_suffix('.sha256'), sha_bytes(text.encode()) + '\n')
        summary['offsets'][f'k{k}'] = {
            'episodes': len(eps), 'missing': missing, 'problems': problems,
            'frames10_total': int(sum(v['frames10'] for v in tasks.values())),
            'frames10_per_task': {t: tasks[t]['frames10'] for t in sorted(tasks)},
            'dt_max_abs_dev_from_0.1_max': max(dev) if dev else None,
            'nearest_frame_error_max_s': max(nfe) if nfe else None,
            'overlap_with_base_frames_total': overlap,
            'index_delta_equals_k_fraction_min': min(delta_ok) if delta_ok else None,
            'frames10_minus_base': {str(v): minus.count(v) for v in sorted(set(minus))},
            'manifest_sha256': sha_bytes(text.encode())}
        if missing or problems:
            rc = 1
    summary['base_train_frames10'] = int(sum(protocol['tasks'][t]['frames10']['train'] for t in protocol['tasks']))
    summary['free_gib'] = round(P.free_gib(), 1)
    P.write_atomic(out / 'AUDIT_SUMMARY.json', json.dumps(summary, indent=2))
    log_event(out, event='finalized', summary={k: {kk: v for kk, v in s.items() if kk not in ('missing', 'problems')}
                                               | {'missing': len(s['missing']), 'problems': len(s['problems'])}
                                               for k, s in summary['offsets'].items()})
    return rc


def mode_finalize(args):
    out = check_out(args.out)
    _l = lock(out)
    protocol = load_protocol()
    recs = train_records(protocol)
    if out != OUT_DEFAULT and args.episodes:
        recs = [r for r in recs if P.stem(r) in args.episodes]
    return finalize(out, protocol, recs)


def mode_selfcheck(args):
    """k=0 through align_offset + prepare_mt.write_arrays must reproduce comparison_mt/prepared byte for byte."""
    out = check_out(args.out)
    assert out != OUT_DEFAULT, 'selfcheck writes into a test directory'
    _l = lock(out)
    protocol = load_protocol()
    recs = [r for r in train_records(protocol) if P.stem(r) in (args.episodes or [])]
    assert recs and len(recs) == len(set(args.episodes)), 'selfcheck needs TRAIN --episodes'
    result = {}
    for r in recs:
        task, eid = r['task'], P.stem(r)
        base = P.MT / 'prepared' / task / eid
        d = out / 'k0' / task / eid
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        with h5py.File(P.DATA / r['path'], 'r') as f:
            t, valid, ids, state, action, kept = align_offset(f, 0)
            t_, valid_, ids_, state_, action_ = P.align(f)
            same_align = bool(np.array_equal(ids, ids_) and np.array_equal(t, t_) and np.array_equal(state, state_)
                              and np.array_equal(action, action_))
            P.write_arrays(f, d, t, ids, state, action)
            grids = {}
            for k in OFFSETS:
                tk, vk, ik, _, _, kept_k = align_offset(f, k)
                grids[f'k{k}'] = grid_audit(tk, vk, ik, kept_k, ids, k)
        arrays = {}
        for n in P.ARRAYS:
            a, b = np.load(d / (n + '.npy'), mmap_mode='r'), np.load(base / (n + '.npy'), mmap_mode='r')
            arrays[n] = bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b))
        result[f'{task}/{eid}'] = {'align_offset_k0_equals_align': same_align, 'arrays_identical_to_prepared': arrays,
                                   'grid_audit': grids}
        shutil.rmtree(d)
    ok = all(v['align_offset_k0_equals_align'] and all(v['arrays_identical_to_prepared'].values()) for v in result.values())
    text = json.dumps({'ok': ok, 'episodes': result, 'created': now()}, indent=2)
    P.write_atomic(out / 'selfcheck.json', text)
    print('SELFCHECK', 'ok' if ok else 'FAILED', text, flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['prepare', 'finalize', 'selfcheck'])
    ap.add_argument('--out', default=str(OUT_DEFAULT))
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--tasks', nargs='*')
    ap.add_argument('--episodes', nargs='*', help='TRAIN episode stems only (tests)')
    ap.add_argument('--finalize', action='store_true', help='prepare: run finalize when everything is complete')
    args = ap.parse_args()
    assert 1 <= args.workers <= MAX_WORKERS, f'--workers 1..{MAX_WORKERS}'
    assert P.file_sha256(PREPARE_MT) == PREPARE_MT_SHA, 'prepare_mt.py differs from the pinned sha256'
    try:
        os.nice(10)
    except OSError:
        pass
    Path(os.environ['TMPDIR']).mkdir(parents=True, exist_ok=True)
    return {'prepare': mode_prepare, 'finalize': mode_finalize, 'selfcheck': mode_selfcheck}[args.mode](args)


if __name__ == '__main__':
    sys.exit(main())
