"""Multi-task (Task1-3, six variants) episode preparation, audit, split and normalisation (2026-10-15).

Binding contract: multitask_20261015/CONTRACT.md.  Per-episode alignment, images, state and actions are produced by the
exact code of comparison_data.py process() (30 -> 10 Hz grid on sim/time, action_valid, cameras left_back/left_wrist/
back_wrist decoded and resized to 224x224 bilinear, state = qpos16 + lifter position, actions = leader/qpos16 + lifter
action), so every prepared episode is byte-compatible with comparison/prepared/<stem>/.

Modes
  prepare   process every raw episode on disk whose size and sha256 match data/MANIFEST.jsonl (idempotent: an episode
            whose extended audit exists with the manifest sha256 and the current audit schema is skipped)
  follow    keep preparing episodes as tower-mt-download finishes them (progress.jsonl events downloaded/present);
            when all 331 are prepared run finalize.  Needs --deadline with a timezone (e.g. 2026-10-15T08:00:00Z; the
            server clock is Asia/Shanghai).  Exit 0 finalized, 1 download finished/stopped with episodes missing
            (done event after the last start, unit inactive on 2 consecutive scans, or progress.jsonl silent for
            --stall-minutes), 2 deadline (returns after the at most --workers running episodes finish; nothing is
            queued beyond them), 3 the worker pool broke more than MAX_POOL_RESTARTS times.
  finalize  split, layout groups, data_protocol_mt.json and norms_mt.npz; both are computed and checked before either
            is written, a different existing file is never overwritten, norms without a protocol are refused
  compare   rebuild one Task3-2 episode with this code into a test --out and compare with comparison/prepared/<stem>
  report    per-task facts from the audits present in --out (works on partial data)

Layout under --out (default comparison_mt/):
  prepared/<task>/<stem>/{images,state,actions,times,source_indices,phase}.npy + audit.json (extended), all real
    directories.  Task3-2 episodes are verified byte copies of comparison/prepared/<stem> (never symlinks, so nothing
    written into comparison_mt/prepared can reach comparison/prepared).  Treat prepared/ as read only; derived caches
    (features etc.) belong in a separate directory under comparison_mt/.
  audits/<task>/<stem>.json  canonical copy of the extended audit (identical to prepared/<task>/<stem>/audit.json)
Writes nothing outside --out, which must be comparison_mt/ or a directory inside it.

Priority: the main process runs at nice 10 and workers at nice 19 (CPU only).  No IO priority is set: /nvme4 (nvme4n1)
uses the 'none' scheduler, where ionice classes have no effect; IO load is bounded by --workers.
"""
import os
ROOT_STR = '/nvme4/tower-challenge-training'
MT_STR = ROOT_STR + '/comparison_mt'
# The root partition has little free space: every temp/cache location lives under comparison_mt/tmp.
for _k, _v in [('TMPDIR', MT_STR + '/tmp'), ('HF_HOME', MT_STR + '/tmp/hf_home'),
               ('XDG_CACHE_HOME', MT_STR + '/tmp/xdg_cache'), ('JAX_COMPILATION_CACHE_DIR', MT_STR + '/tmp/jax_cache')]:
    os.environ[_k] = _v
import argparse
import collections
import concurrent.futures as cf
import datetime
import fcntl
import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
import h5py
import numpy as np
from PIL import Image

ROOT = Path(ROOT_STR)
DATA = ROOT / 'data'
C = ROOT / 'comparison'
MT = Path(MT_STR)
MANIFEST = DATA / 'MANIFEST.jsonl'
PROGRESS = MT / 'download' / 'progress.jsonl'
DOWNLOAD_UNIT = 'tower-mt-download'
# Revision used by download_tasks.py; its Task1-3 files are byte-identical to cefb1139 (Task3-2 protocol revision).
REVISION = '5ad6adc9eb3d9e268ea8f2e17e6822a3b526fc62'
CAMERAS = ['left_back_camera', 'left_wrist_camera', 'back_wrist_camera']
TASKS = ['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
         'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3']
T32 = 'task3-2_vertical_stacking_2'
N_EPISODES = 331
SEED = 20261011
ARRAYS = ['images', 'state', 'actions', 'times', 'source_indices', 'phase']
DIM_NAMES = [f'L_j{i}' for i in range(1, 8)] + ['L_grip'] + [f'B_j{i}' for i in range(1, 8)] + ['B_grip', 'lift_L', 'lift_B']
GRIPPERS = {'left': 7, 'back': 15}
RELEASE_M = 0.06          # a release = gripper command crossing 0.06 m upwards
ACTIVE_PTP = 1e-4
FLOOR_GIB = 200           # above the download's own floor (150 GiB) so preparation never starves it
SETTLE_S = 60             # a file without a download event must be this old (download verifies sha after the move)
MAX_WORKERS = 12
MAX_TRIES = 3             # per episode, follow mode
MAX_POOL_RESTARTS = 3     # worker deaths (e.g. OOM kill) tolerated by follow / prepare
AUDIT_SCHEMA = 2          # 2: seed, initial-pose hashes, raw initial poses, layout jitter; Task3-2 copied not linked
NOMINAL_TOL_MM = 10.0     # protocol note: "one nominal layout per task" only if every block is this close to the median
JITTER_KEYS = ('tower_jitter_m', 'center_block_jitter_m', 'center_block_jitter_bound_m')
GROUPING_RULE = ("Within a task, episodes form one layout group when they share sim.attrs['seed'], a bit-identical "
                 "sim.attrs['initial_block_poses'] or a bit-identical sim/block_poses[0] (transitively); a group joins "
                 "the split of its earliest member in the permutation.  Deviation from CONTRACT.md, which keyed on "
                 "block_poses[0] rounded to mm: that key only matched rounding coincidences between distinct jittered "
                 "layouts (kept per task as rounded_mm_coincidences, diagnostic only, not used for the split).")


class DeadlineReached(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------- helpers
def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def stem(rec):
    return Path(rec['path']).stem


def ep_dir(out, task, eid):
    return Path(out) / 'prepared' / task / eid


def audit_path(out, task, eid):
    return Path(out) / 'audits' / task / (eid + '.json')


def file_sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + f'.tmp{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, path)


def free_gib(path='/nvme4'):
    return shutil.disk_usage(path).free / 2**30


def wait_for_space(deadline=None):
    while free_gib() < FLOOR_GIB:
        if deadline and time.time() > deadline:
            raise DeadlineReached(f'deadline passed while waiting for space ({free_gib():.1f} GiB free)')
        print(json.dumps(dict(event='waiting_for_space', free_gib=round(free_gib(), 1), t=now())), flush=True)
        time.sleep(max(1.0, min(300.0, deadline - time.time())) if deadline else 300)


def parse_deadline(text):
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        raise SystemExit(f'--deadline {text!r} is not ISO 8601')
    if dt.tzinfo is None:
        raise SystemExit(f'--deadline {text!r} has no timezone; write e.g. 2026-10-15T08:00:00Z '
                         '(a naive time would be read as server-local Asia/Shanghai, 8 h before UTC)')
    if dt.timestamp() <= time.time():
        raise SystemExit(f'--deadline {text} is already past (now {now()})')
    return dt.timestamp()


def require(cond, msg):
    if not cond:
        raise SystemExit(msg)


def load_manifest():
    recs = [json.loads(x) for x in MANIFEST.read_text().splitlines() if x.strip()]
    recs = sorted((r for r in recs if r['task'] in TASKS), key=lambda r: r['path'])
    assert len(recs) == N_EPISODES and len({r['path'] for r in recs}) == N_EPISODES, 'manifest Task1-3 records'
    return recs


def check_out(out):
    out = Path(out).resolve()
    assert out == MT or MT in out.parents, f'--out must be comparison_mt/ or inside it: {out}'
    return out


def log_event(out, **kw):
    kw['t'] = now()
    line = json.dumps(kw)
    with open(Path(out) / 'prepare_log.jsonl', 'a') as f:
        f.write(line + '\n')
    print(line, flush=True)


def lock(out):
    Path(out).mkdir(parents=True, exist_ok=True)
    fh = open(Path(out) / '.prepare_mt.lock', 'w')
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'another prepare_mt.py holds {out}/.prepare_mt.lock')
    return fh


def _init_worker():
    try:
        os.nice(19 - os.nice(0))        # CPU only; see module docstring for why there is no ionice
    except OSError:
        pass


# ------------------------------------------------------------- exact comparison_data.py process() logic (do not edit)
def align(f):
    t = f['sim/time'][:]; valid = f['sim/action_valid'][:]
    assert np.all(np.diff(t) > 0) and not valid[-1]
    grid = np.arange(t[0], t[np.flatnonzero(valid)[-1]] + 1e-8, .1)
    hi = np.searchsorted(t, grid).clip(0, len(t) - 1); lo = (hi - 1).clip(0)
    ids = np.where(abs(t[hi] - grid) < abs(t[lo] - grid), hi, lo)
    ids = ids[valid[ids]]
    assert len(set(ids)) == len(ids) and abs(np.diff(t[ids]) - .1).max() < .04
    state = np.concatenate([f['observations/qpos'][:], f['observations/lifter/position_mm'][:]], 1)
    action = np.concatenate([f['leader/qpos'][:], f['lifter/action_mm'][:]], 1)
    assert np.isfinite(state).all() and np.isfinite(action).all()
    return t, valid, ids, state, action


def write_arrays(f, dest, t, ids, state, action):
    images = np.lib.format.open_memmap(dest / 'images.npy', mode='w+', dtype='uint8', shape=(len(ids), 3, 224, 224, 3))
    for cam_id, cam in enumerate(CAMERAS):
        for row, index in enumerate(ids):
            blob = f['observations/images/' + cam][index]
            raw = blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob)
            with Image.open(io.BytesIO(raw)) as im:
                images[row, cam_id] = np.asarray(im.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR))
    images.flush(); del images
    np.save(dest / 'state.npy', state[ids].astype('float32'))
    np.save(dest / 'actions.npy', action[ids].astype('float32'))
    np.save(dest / 'times.npy', t[ids]); np.save(dest / 'source_indices.npy', ids)
    phase = f['sim/task_phase'][:][ids]
    np.save(dest / 'phase.npy', phase)  # diagnostics only; not fed to policies


def base_audit(f, eid, sha, t, ids, action):
    initial = f['sim/block_poses'][0]
    return {'episode': eid, 'sha256': sha, 'frames_raw': len(t), 'frames_10hz': len(ids), 'duration': float(t[-1] - t[0]),
            'terminal_success': bool(f['sim/success'][-1]), 'initial_layout_rounded_mm': np.round(initial, 3).tolist(),
            'action_min': action.min(0).tolist(), 'action_max': action.max(0).tolist(),
            'trajectory_hash': hashlib.sha256(np.round(action[ids], 5).tobytes()).hexdigest()}
# ------------------------------------------------------------------------------------------------------------------


def releases(g):
    g = np.asarray(g, dtype=np.float64)
    return int(np.sum((g[:-1] < RELEASE_M) & (g[1:] >= RELEASE_M)))


def _attr(obj, name):
    v = obj.attrs.get(name)
    if isinstance(v, bytes):
        v = v.decode()
    return v


def _json_attr(obj, name):
    v = _attr(obj, name)
    try:
        return json.loads(v) if v else {}
    except ValueError:
        return {}


def extend(audit, task, rec, f, valid, ids, action):
    """Contract additions: task, instruction, per-dim action ptp, gripper releases, frames10, verified raw sha256;
    plus the layout identity used for grouping (seed, initial-pose hashes, raw initial poses, jitter parameters)."""
    instruction = _attr(f, 'instruction')
    assert isinstance(instruction, str) and instruction.strip(), f'no instruction attribute in {rec["path"]}'
    public, slug = _attr(f, 'public_task'), _attr(f, 'task_slug')
    if public is not None:          # task_slug differs from the folder name for Task3 (aligned_stack_N)
        assert task.startswith(f'{public}_'), f'{rec["path"]}: attrs say public_task={public}'
    a10 = action[ids].astype('float32')
    a30 = action[:np.flatnonzero(valid)[-1] + 1]
    sim = f['sim']
    block_ids = _attr(sim, 'block_ids')
    fixed = _attr(sim, 'block_fixed_on_table')
    seed = _attr(sim, 'seed')
    init_attr = _attr(sim, 'initial_block_poses')
    bp0 = np.ascontiguousarray(sim['block_poses'][0])
    layout_meta, config = _json_attr(sim, 'layout_metadata_json'), _json_attr(sim, 'config_json')
    jitter = {f'layout_metadata.{k}': layout_meta[k] for k in JITTER_KEYS if k in layout_meta}
    jitter.update({f'config.{k}': config[k] for k in JITTER_KEYS if k in config})
    ext = dict(audit)
    ext.update(audit_schema=AUDIT_SCHEMA, task=task, instruction=instruction, public_task=public, task_slug=slug,
               raw_path=rec['path'], raw_bytes=rec['bytes'],
               raw_sha256_verified_against_manifest=True, frames10=int(len(ids)),
               action_ptp=np.ptp(a10, 0).tolist(),
               active_dims=[int(i) for i in np.flatnonzero(np.ptp(a10, 0) > ACTIVE_PTP)],
               gripper_releases={k: releases(a10[:, i]) for k, i in GRIPPERS.items()},
               gripper_releases_30hz={k: releases(a30[:, i]) for k, i in GRIPPERS.items()},
               block_ids=json.loads(block_ids) if block_ids else None,
               block_fixed_on_table=json.loads(fixed) if fixed else None,
               seed=None if seed is None else str(seed),
               initial_block_poses_sha256=hashlib.sha256(init_attr.encode()).hexdigest() if init_attr else None,
               block_poses0_sha256=hashlib.sha256(bp0.tobytes()).hexdigest(),
               block_poses0=bp0.tolist(),
               layout_jitter=jitter)
    return ext


def build(rec, out, sha):
    """Real prepared directory (all tasks except Task3-2; Task3-2 only in compare mode)."""
    task, eid = rec['task'], stem(rec)
    final = ep_dir(out, task, eid)
    if final.is_symlink():
        raise RuntimeError(f'{final} is a symlink; refusing to replace it')
    tmp = final.parent / ('.tmp_' + eid)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with h5py.File(DATA / rec['path'], 'r') as f:
        t, valid, ids, state, action = align(f)
        write_arrays(f, tmp, t, ids, state, action)
        ext = extend(base_audit(f, eid, sha, t, ids, action), task, rec, f, valid, ids, action)
    text = json.dumps(ext, indent=2)
    (tmp / 'audit.json').write_text(text)
    if final.exists():
        shutil.rmtree(final)          # stale, incomplete earlier attempt (its extended audit was missing)
    tmp.rename(final)
    write_atomic(audit_path(out, task, eid), text)
    return ext


def copy_t32(rec, out, sha):
    """Task3-2: byte copy of the existing comparison/prepared/<stem> (read only) after verifying sha, alignment, state,
    actions and audit, plus the extended audit.json.  A copy, not a symlink, so later writes into comparison_mt/prepared
    can never reach comparison/prepared (whose directories also hold features.npy from comparison_features.py)."""
    eid = stem(rec)
    src = C / 'prepared' / eid
    old = json.loads((src / 'audit.json').read_text())
    assert old['sha256'] == rec['sha256'] == sha, f'{eid}: comparison audit sha256 != manifest'
    for k in ARRAYS:
        assert (src / (k + '.npy')).is_file(), f'{src}/{k}.npy missing'
    with h5py.File(DATA / rec['path'], 'r') as f:
        t, valid, ids, state, action = align(f)
        assert np.array_equal(np.load(src / 'source_indices.npy'), ids), f'{eid}: source_indices differ'
        assert np.array_equal(np.load(src / 'times.npy'), t[ids]), f'{eid}: times differ'
        assert np.array_equal(np.load(src / 'state.npy'), state[ids].astype('float32')), f'{eid}: state differs'
        assert np.array_equal(np.load(src / 'actions.npy'), action[ids].astype('float32')), f'{eid}: actions differ'
        im = np.load(src / 'images.npy', mmap_mode='r')
        assert im.dtype == np.uint8 and im.shape == (len(ids), 3, 224, 224, 3), f'{eid}: images shape {im.shape}'
        del im
        new = base_audit(f, eid, sha, t, ids, action)
        assert json.loads(json.dumps(new)) == old, f'{eid}: recomputed audit differs from comparison audit'
        ext = extend(old, T32, rec, f, valid, ids, action)
    final = ep_dir(out, T32, eid)
    if final.is_symlink():
        final.unlink()                # link written by the earlier (symlink) version: removes the link, not its target
    tmp = final.parent / ('.tmp_' + eid)
    if tmp.is_symlink():
        tmp.unlink()
    elif tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    shas = {}
    for k in ARRAYS:
        shutil.copyfile(src / (k + '.npy'), tmp / (k + '.npy'))
        shas[k] = file_sha256(src / (k + '.npy'))
        assert file_sha256(tmp / (k + '.npy')) == shas[k], f'{eid}: copied {k}.npy differs from source'
    ext['copied_from'] = str(src)
    ext['copied_file_sha256'] = shas
    text = json.dumps(ext, indent=2)
    (tmp / 'audit.json').write_text(text)
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    write_atomic(audit_path(out, T32, eid), text)
    return ext


def work(rec, out, rebuild_t32=False, deadline=None):
    if deadline and time.time() > deadline:
        raise DeadlineReached('deadline passed before start')
    t0 = time.time()
    wait_for_space(deadline)
    path = DATA / rec['path']
    assert path.stat().st_size == rec['bytes'], f'{rec["path"]}: size {path.stat().st_size} != {rec["bytes"]}'
    sha = file_sha256(path)
    assert sha == rec['sha256'], f'{rec["path"]}: sha256 does not match MANIFEST'
    if rec['task'] == T32 and not rebuild_t32:
        ext, how = copy_t32(rec, out, sha), 'copied'
    else:
        ext, how = build(rec, out, sha), 'prepared'
    return dict(event=how, path=rec['path'], task=rec['task'], frames10=ext['frames10'],
                releases=ext['gripper_releases'], seconds=round(time.time() - t0, 1), pid=os.getpid())


def is_done(out, rec):
    task, eid = rec['task'], stem(rec)
    ap, d = audit_path(out, task, eid), ep_dir(out, task, eid)
    if d.is_symlink() or not ap.is_file() or not (d / 'audit.json').is_file():
        return False
    try:
        a = json.loads(ap.read_text())
        b = json.loads((d / 'audit.json').read_text())
    except ValueError:
        return False
    return (a == b and a.get('audit_schema') == AUDIT_SCHEMA and a.get('sha256') == rec['sha256']
            and a.get('task') == task and all((d / (k + '.npy')).is_file() for k in ARRAYS))


def download_events(path=None):
    """Last event per raw path; '__done__' only when a done event follows the most recent start (a restarted download
    unit writes a new start, and the done of an earlier run must not make follow think the download is over)."""
    ev = {}
    p = Path(path) if path else PROGRESS
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if 'path' in e:
                ev[e['path']] = e['event']
            elif e.get('event') == 'start':
                ev.pop('__done__', None)
                ev['__start__'] = e
            elif e.get('event') == 'done':
                ev['__done__'] = e
    return ev


def unit_state():
    """Read-only systemd query of the download unit ('active', 'inactive', 'failed', ... or 'unknown')."""
    try:
        r = subprocess.run(['systemctl', 'is-active', DOWNLOAD_UNIT], capture_output=True, text=True, timeout=15)
        return r.stdout.strip() or 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def is_ready(rec, ev):
    """Raw file finished: a downloaded/present event, or (pre-existing file) full size and untouched for SETTLE_S."""
    p = DATA / rec['path']
    if not p.is_file() or p.stat().st_size != rec['bytes']:
        return False
    last = ev.get(rec['path'])
    if last in ('downloaded', 'present'):
        return True
    if last is not None:            # retry / failed / checksum_mismatch / waiting_for_space: not finished
        return False
    return time.time() - p.stat().st_mtime > SETTLE_S


class Pool:
    """Process pool with at most `workers` submitted futures (nothing waits in a queue, so a deadline only waits for the
    running episodes) that can be rebuilt after a worker death (BrokenProcessPool, e.g. an OOM kill)."""

    def __init__(self, workers):
        self.workers, self.restarts, self.broken, self.inflight = workers, 0, False, {}
        self.ex = cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)

    def slots(self):
        return 0 if self.broken else self.workers - len(self.inflight)

    def submit(self, key, *call):
        try:
            self.inflight[key] = self.ex.submit(*call)
            return True
        except BrokenProcessPool:
            self.broken = True
            return False

    def collect(self, timeout):
        """Wait up to timeout for a future to finish; return (key, result, exception) for every finished one."""
        if self.inflight and timeout > 0:
            cf.wait(list(self.inflight.values()), timeout=timeout, return_when=cf.FIRST_COMPLETED)
        finished = []
        for key in [k for k, f in self.inflight.items() if f.done()]:
            fut = self.inflight.pop(key)
            try:
                finished.append((key, fut.result(), None))
            except Exception as e:
                self.broken = self.broken or isinstance(e, BrokenProcessPool)
                finished.append((key, None, e))
        return finished

    def restart(self):
        lost = sorted(self.inflight)
        self.inflight.clear()
        self.ex.shutdown(wait=False, cancel_futures=True)
        self.ex = cf.ProcessPoolExecutor(max_workers=self.workers, initializer=_init_worker)
        self.restarts += 1
        self.broken = False
        return lost

    def close(self):
        self.ex.shutdown(wait=True, cancel_futures=True)


def log_failure(out, path, e, **kw):
    log_event(out, event='error', path=path, error=f'{type(e).__name__}: {e}',
              traceback=''.join(traceback.format_exception(e))[-2000:], **kw)


# ------------------------------------------------------------------------------------------------------------ modes
def select(recs, args):
    sel = [r for r in recs if not args.tasks or r['task'] in args.tasks]
    if args.episodes:
        sel = [r for r in sel if stem(r) in args.episodes or Path(r['path']).name in args.episodes]
    return sel


def run_pool(out, todo, workers, rebuild_t32=False, deadline=None):
    failures, queue, pool = [], list(todo), Pool(workers)
    try:
        while queue or pool.inflight:
            if deadline and time.time() > deadline:
                log_event(out, event='prepare_deadline', running=sorted(pool.inflight), not_started=len(queue))
                pool.close()          # waits only for the <= workers running episodes (nothing is queued)
                for path, res, err in pool.collect(0):
                    if err is None:
                        log_event(out, **res)
                    else:
                        failures.append(path)
                        log_failure(out, path, err)
                return failures + [r['path'] for r in queue]
            while queue and pool.slots() > 0:
                r = queue.pop(0)
                if not pool.submit(r['path'], work, r, str(out), rebuild_t32, deadline):
                    queue.insert(0, r)
                    break
            for path, res, err in pool.collect(60):
                if err is None:
                    log_event(out, **res)
                else:
                    failures.append(path)
                    log_failure(out, path, err)
            if pool.broken:
                if pool.restarts >= MAX_POOL_RESTARTS:
                    log_event(out, event='pool_failed', restarts=pool.restarts)
                    return failures + sorted(pool.inflight) + [r['path'] for r in queue]
                lost = pool.restart()
                failures += lost
                log_event(out, event='pool_restarted', restarts=pool.restarts, lost=lost)
    finally:
        pool.close()
    return failures


def mode_prepare(args):
    out = check_out(args.out)
    _l = lock(out)
    recs = load_manifest()
    ev = download_events()
    sel = select(recs, args)
    ready = [r for r in sel if is_ready(r, ev)]
    if args.limit_per_task:
        per = collections.Counter(); keep = []
        for r in ready:
            if per[r['task']] < args.limit_per_task:
                keep.append(r); per[r['task']] += 1
        ready = keep
    todo = [r for r in ready if not is_done(out, r)]
    log_event(out, event='prepare_start', selected=len(sel), ready=len(ready), todo=len(todo),
              already=len(ready) - len(todo), workers=args.workers, deadline=args.deadline, free_gib=round(free_gib(), 1))
    failures = run_pool(out, todo, args.workers, deadline=args.deadline_ts)
    done = sum(is_done(out, r) for r in recs)
    log_event(out, event='prepare_end', prepared_total=done, of=len(recs), failures=failures, free_gib=round(free_gib(), 1))
    return 1 if failures else 0


def mode_follow(args):
    out = check_out(args.out)
    _l = lock(out)
    recs = load_manifest()
    deadline = args.deadline_ts
    tries, done, inactive_scans, space_logged = collections.Counter(), set(), 0, 0.0
    log_event(out, event='follow_start', workers=args.workers, poll=args.poll, deadline=args.deadline,
              stall_minutes=args.stall_minutes, free_gib=round(free_gib(), 1))
    pool = Pool(args.workers)
    try:
        while True:
            if time.time() > deadline:
                log_event(out, event='follow_deadline', prepared=len(done), running=sorted(pool.inflight))
                pool.close()          # waits only for the <= workers running episodes (nothing is queued)
                for p, res, err in pool.collect(0):
                    if err is None:
                        log_event(out, **res)
                    else:
                        log_failure(out, p, err, attempt=tries[p])
                return 2
            ev = download_events()
            space_ok = free_gib() >= FLOOR_GIB
            if not space_ok and time.time() - space_logged > 300:
                log_event(out, event='waiting_for_space', free_gib=round(free_gib(), 1), floor_gib=FLOOR_GIB)
                space_logged = time.time()
            for r in recs:
                p = r['path']
                if not space_ok or pool.slots() <= 0:
                    break
                if p in done or p in pool.inflight or tries[p] >= MAX_TRIES or not is_ready(r, ev):
                    continue
                if is_done(out, r):
                    done.add(p)
                    continue
                if pool.submit(p, work, r, str(out), False, deadline):
                    tries[p] += 1
            for p, res, err in pool.collect(max(0.0, min(args.poll, deadline - time.time()))):
                if err is None:
                    log_event(out, **res)
                else:
                    log_failure(out, p, err, attempt=tries[p])
            if pool.broken:
                if pool.restarts >= MAX_POOL_RESTARTS:
                    log_event(out, event='follow_pool_failed', restarts=pool.restarts, prepared=len(done))
                    return 3
                lost = pool.restart()
                log_event(out, event='pool_restarted', restarts=pool.restarts, lost=lost)
            done |= {r['path'] for r in recs if r['path'] not in done and is_done(out, r)}
            if len(done) == len(recs):
                log_event(out, event='all_prepared', prepared=len(done), free_gib=round(free_gib(), 1))
                break
            if pool.inflight:
                continue
            pending = any(r['path'] not in done and tries[r['path']] < MAX_TRIES and is_ready(r, ev) for r in recs)
            if not pending:
                state = unit_state()
                inactive_scans = inactive_scans + 1 if state in ('inactive', 'failed') else 0
                silent = (time.time() - PROGRESS.stat().st_mtime) / 60 if PROGRESS.exists() else float('inf')
                why = ('done_event' if '__done__' in ev else f'unit_{state}' if inactive_scans >= 2
                       else f'progress_silent_{silent:.0f}min' if silent > args.stall_minutes else None)
                if why:
                    missing = [r['path'] for r in recs if r['path'] not in done]
                    log_event(out, event='follow_stuck', reason=why, prepared=len(done), n_missing=len(missing),
                              missing=missing[:50], exhausted=[p for p in missing if tries[p] >= MAX_TRIES][:50])
                    return 1
            time.sleep(max(0.0, min(args.poll, deadline - time.time())))
    finally:
        pool.close()
    return finalize(out, recs, allow_partial=False)


def mode_finalize(args):
    out = check_out(args.out)
    _l = lock(out)
    if args.allow_partial and out == MT:
        raise SystemExit('--allow-partial is only for test directories inside comparison_mt/')
    return finalize(out, load_manifest(), allow_partial=args.allow_partial)


def layout_key(layout):
    return json.dumps([[x + 0.0 for x in row] for row in layout])     # -0.0 and 0.0 are the same layout


def same_layout_groups(eps, A):
    """Episodes of one task sharing a seed or a bit-identical initial layout, joined transitively (union-find)."""
    parent = {e: e for e in eps}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    first = {}
    for e in eps:
        for key in ('seed', 'initial_block_poses_sha256', 'block_poses0_sha256'):
            v = A[e].get(key)
            if v is None:
                continue
            if (key, v) in first:
                parent[find(e)] = find(first[(key, v)])
            else:
                first[(key, v)] = e
    groups = collections.defaultdict(list)
    for e in eps:
        groups[find(e)].append(e)
    return sorted(sorted(g) for g in groups.values())


def nominal_sizes(n):
    n_val, n_test = round(n * 7 / 55), round(n * 8 / 55)
    return {'train': n - n_val - n_test, 'validation': n_val, 'test': n_test}


def split_episodes(eps, groups):
    """Contract split for one task: eps sorted by path, seeded permutation, n_val=round(n*7/55), n_test=round(n*8/55),
    rest train; every layout group then joins the split of its earliest member in the permutation."""
    perm = [str(x) for x in np.random.default_rng(SEED).permutation(eps)]
    nom = nominal_sizes(len(eps)); n_train, n_val = nom['train'], nom['validation']
    where = {e: ('train' if i < n_train else 'validation' if i < n_train + n_val else 'test') for i, e in enumerate(perm)}
    rank = {e: i for i, e in enumerate(perm)}
    moved = []
    for g in groups:
        head = min(g, key=rank.get)
        for e in g:
            if where[e] != where[head]:
                moved.append({'episode': e, 'from': where[e], 'to': where[head]})
                where[e] = where[head]
    return {s: [e for e in perm if where[e] == s] for s in ('train', 'validation', 'test')}, moved


def layout_facts(eps, A):
    xyz = np.array([np.asarray(A[e]['block_poses0'], dtype=np.float64)[:, :3] for e in eps])   # [n, blocks, 3] m
    rounded = collections.defaultdict(list)
    for e in eps:
        rounded[layout_key(A[e]['initial_layout_rounded_mm'])].append(e)
    jitter = sorted({json.dumps(A[e]['layout_jitter'], sort_keys=True) for e in eps})
    return {'episodes': len(eps), 'distinct_seeds': len({A[e]['seed'] for e in eps}),
            'distinct_initial_block_poses': len({A[e]['initial_block_poses_sha256'] for e in eps}),
            'distinct_block_poses0': len({A[e]['block_poses0_sha256'] for e in eps}),
            'jitter_parameters': [json.loads(j) for j in jitter],
            'block_poses0_xyz_std_mm_per_block_max': round(float(xyz.std(0).max() * 1000), 3) if len(eps) > 1 else None,
            'block_poses0_xyz_max_abs_dev_from_median_mm': round(float(np.abs(xyz - np.median(xyz, 0)).max() * 1000), 3),
            'rounded_mm_coincidences': sorted(sorted(g) for g in rounded.values() if len(g) > 1)}


def compute_norms(out, tasks, allow_partial):
    """Train split only, pooled over tasks, exactly as comparison_pi05.py Data."""
    st, ac, per_task = [], [], {}
    for task, spec in tasks.items():
        s = [np.load(ep_dir(out, task, e) / 'state.npy') for e in spec['split']['train']]
        a = [np.load(ep_dir(out, task, e) / 'actions.npy') for e in spec['split']['train']]
        if not a:
            require(allow_partial, f'{task}: empty train split')
            continue                    # partial test data only
        st += s; ac += a; per_task[task] = np.concatenate(a)
    st, ac = np.concatenate(st), np.concatenate(ac)
    q = {}
    for name, arr in [('state', st), ('action', ac)]:
        lo, hi = np.quantile(arr, [.01, .99], axis=0).astype('float32')
        q[name + '_center'] = (lo + hi) / 2
        q[name + '_scale'] = np.maximum((hi - lo) / 2, 1e-3)
    union = np.zeros(18, bool)
    for task, a in per_task.items():
        q['active_' + task] = np.ptp(a, axis=0) > ACTIVE_PTP
        q['action_mean_' + task] = a.mean(0).astype('float32')  # extra: per-task fill value for inactive dims
        union |= q['active_' + task]
    q['active_union'] = union
    return q, len(ac)


def finalize(out, recs, allow_partial):
    audits = {r['path']: json.loads(audit_path(out, r['task'], stem(r)).read_text()) for r in recs if is_done(out, r)}
    require(len(audits) == len(recs) or allow_partial, f'only {len(audits)}/{len(recs)} episodes prepared; refusing to finalize')
    # exact duplicates would leak across splits (comparison_data.py asserts the same for Task3-2)
    traj = collections.Counter(a['trajectory_hash'] for a in audits.values())
    raw = collections.Counter(a['sha256'] for a in audits.values())
    dup_traj = sorted(p for p, a in audits.items() if traj[a['trajectory_hash']] > 1)
    dup_raw = sorted(p for p, a in audits.items() if raw[a['sha256']] > 1)
    require(not dup_traj, f'exact trajectory duplicates (trajectory_hash), group split required: {dup_traj[:20]}')
    require(not dup_raw, f'duplicate raw files (sha256): {dup_raw[:20]}')
    old_text = (C / 'data_protocol.json').read_text()
    old = json.loads(old_text)
    tasks = {}
    for task in TASKS:
        trs = [r for r in recs if r['task'] == task and r['path'] in audits]
        if not trs:
            continue
        eps = [stem(r) for r in trs]
        A = {stem(r): audits[r['path']] for r in trs}
        prompts = sorted({A[e]['instruction'] for e in eps})
        require(len(prompts) == 1, f'{task}: instruction differs between episodes: {prompts}')
        groups = same_layout_groups(eps, A)
        moved, across = [], []
        if task == T32:
            split = {k: list(v) for k, v in old['split'].items()}
            if allow_partial:
                split = {k: [e for e in v if e in A] for k, v in split.items()}
            else:
                require(sorted(sum(split.values(), [])) == sorted(eps), 'Task3-2 episodes != comparison protocol')
                require({k: len(v) for k, v in split.items()} == {'train': 40, 'validation': 7, 'test': 8},
                        'Task3-2 split sizes != 40/7/8')
            where = {e: s for s, v in split.items() for e in v}
            across = [g for g in groups if len({where[e] for e in g}) > 1]
        else:
            split, moved = split_episodes(eps, groups)
            nom = nominal_sizes(len(eps))
            off = {s: len(split[s]) - nom[s] for s in nom}
            require(all(abs(d) <= 1 for d in off.values()),
                    f'{task}: split sizes {({s: len(v) for s, v in split.items()})} deviate from nominal {nom} by more '
                    f'than 1 after layout grouping (groups {[g for g in groups if len(g) > 1]}); decide by hand')
            require(allow_partial or all(split.values()), f'{task}: empty split {({s: len(v) for s, v in split.items()})}')
        frames = {s: int(sum(A[e]['frames10'] for e in v)) for s, v in split.items()}
        frames['total'] = int(sum(A[e]['frames10'] for e in eps))
        tasks[task] = {'prompt': prompts[0], 'episodes': eps, 'split': split,
                       'split_sizes': {s: len(v) for s, v in split.items()},
                       'nominal_split_sizes': nominal_sizes(len(eps)) if task != T32 else {'train': 40, 'validation': 7, 'test': 8},
                       'layout_groups': [g for g in groups if len(g) > 1],
                       'unique_initial_layouts': len(groups), 'moved_by_layout_group': moved,
                       'layout_groups_across_splits': across, 'layout_facts': layout_facts(eps, A), 'frames10': frames}
        if task == T32:
            tasks[task]['split_source'] = {'path': 'comparison/data_protocol.json',
                                           'sha256': hashlib.sha256(old_text.encode()).hexdigest()}
    no_shared = all(not t['layout_groups'] for t in tasks.values())
    seeds_unique = all(t['layout_facts']['distinct_seeds'] == len(t['episodes']) for t in tasks.values())
    max_dev = max(t['layout_facts']['block_poses0_xyz_max_abs_dev_from_median_mm'] for t in tasks.values())
    one_nominal = max_dev <= NOMINAL_TOL_MM
    note = (('Each task has one nominal scene layout (every block within '
             f'{NOMINAL_TOL_MM:g} mm of the task median, max {max_dev:.1f} mm); episodes differ only by small random '
             'offsets (jitter_parameters, e.g. tower_jitter_m 0.003; spread in layout_facts). '
             if one_nominal else
             f'Initial layouts vary by up to {max_dev:.1f} mm from the task median (see layout_facts). ')
            + ('Simulation seeds are unique within every task and no two episodes of a task share a bit-identical '
               'initial layout, so the splits measure episode-level generalisation only, not unseen-layout '
               'generalisation (as stated in comparison/data_protocol.json for Task3-2). '
               if no_shared and seeds_unique else
               'Some episodes share a seed or a bit-identical initial layout (layout_groups); each group is kept in one '
               'split, otherwise the splits measure episode-level generalisation only. ')
            + 'Task3-2 keeps the existing comparison split (40/7/8).')
    protocol = {'revision': REVISION, 'seed': SEED, 'cameras': CAMERAS, 'tasks': tasks,
                'audits': [audits[r['path']] for r in sorted((r for r in recs if r['path'] in audits),
                                                             key=lambda r: (r['task'], stem(r)))],
                'manifest_sha256': file_sha256(MANIFEST), 'audit_schema': AUDIT_SCHEMA,
                'grouping_rule': GROUPING_RULE,
                'checks': {'episodes_checked': len(audits), 'trajectory_hash_unique_all_tasks': True,
                           'raw_sha256_unique_all_tasks': True, 'seeds_unique_within_every_task': seeds_unique,
                           'no_shared_layout_within_any_task': no_shared,
                           'block_poses0_max_abs_dev_from_task_median_mm': max_dev,
                           f'one_nominal_layout_per_task_within_{NOMINAL_TOL_MM:g}mm': one_nominal},
                'note': note}
    if allow_partial:
        protocol['partial'] = f'{len(audits)}/{len(recs)} episodes (test only)'
    encoded = json.dumps(protocol, sort_keys=True, indent=2)
    q, train_frames = compute_norms(out, tasks, allow_partial)

    # check both outputs before writing either, so a mismatched protocol/norms pair can never be left on disk
    ppath, npath = Path(out) / 'data_protocol_mt.json', Path(out) / 'norms_mt.npz'
    p_same = ppath.exists() and ppath.read_text() == encoded
    require(not ppath.exists() or p_same, f'{ppath} exists with different content; refusing to overwrite')
    if npath.exists():
        cur = dict(np.load(npath))
        n_same = set(cur) == set(q) and all(cur[k].dtype == q[k].dtype and np.array_equal(cur[k], q[k]) for k in q)
        require(n_same, f'{npath} exists with different content; refusing to overwrite')
        require(ppath.exists(), f'{npath} exists without {ppath.name}; refusing to pair them (remove it by hand)')
    if p_same:
        print('PROTOCOL_UNCHANGED', ppath, flush=True)
    else:
        write_atomic(ppath, encoded)
    write_atomic(Path(out) / 'data_protocol_mt.sha256', hashlib.sha256(encoded.encode()).hexdigest() + '\n')
    if npath.exists():
        print('NORMS_UNCHANGED', npath, flush=True)
    else:
        tmp = npath.with_name('.norms_mt.tmp.npz')
        np.savez(tmp, **q)
        os.replace(tmp, npath)
    write_atomic(Path(out) / 'norms_mt.sha256', file_sha256(npath) + '\n')

    print(f'FINALIZED protocol_sha256={hashlib.sha256(encoded.encode()).hexdigest()} train_frames={train_frames}', flush=True)
    print('CHECKS', json.dumps(protocol['checks']), flush=True)
    for task, spec in tasks.items():
        by = {a['episode']: a for a in audits.values() if a['task'] == task}
        rel = {k: [by[e]['gripper_releases'][k] for e in spec['episodes']] for k in GRIPPERS}
        lf = spec['layout_facts']
        print(json.dumps({'task': task, 'prompt': spec['prompt'], 'split_sizes': spec['split_sizes'],
                          'nominal': spec['nominal_split_sizes'], 'frames10': spec['frames10'],
                          'layout_groups': spec['layout_groups'], 'moved': len(spec['moved_by_layout_group']),
                          'across': len(spec['layout_groups_across_splits']), 'distinct_seeds': lf['distinct_seeds'],
                          'xyz_std_mm_max': lf['block_poses0_xyz_std_mm_per_block_max'],
                          'rounded_mm_coincidences': lf['rounded_mm_coincidences'],
                          'active_train_dims': [DIM_NAMES[i] for i in np.flatnonzero(q.get('active_' + task, np.zeros(18, bool)))],
                          'releases_left': dict(sorted(collections.Counter(rel['left']).items())),
                          'releases_back': dict(sorted(collections.Counter(rel['back']).items()))}), flush=True)
    print('ACTIVE_UNION', [DIM_NAMES[i] for i in np.flatnonzero(q['active_union'])], flush=True)
    return 0


def mode_compare(args):
    """Rebuild a Task3-2 episode with this code (test dir only) and compare every array with comparison/prepared."""
    out = check_out(args.out)
    if out == MT:
        raise SystemExit('compare writes real Task3-2 arrays; use a test --out inside comparison_mt/')
    _l = lock(out)
    rec = [r for r in load_manifest() if r['task'] == T32 and stem(r) == args.episode]
    assert len(rec) == 1, f'unknown Task3-2 episode {args.episode}'
    rec = rec[0]
    d = ep_dir(out, T32, stem(rec))
    if d.is_symlink():
        d.unlink()                      # a test link from a run of the earlier (symlink) version in the same test dir
    print(json.dumps(work(rec, str(out), rebuild_t32=True)), flush=True)
    src = C / 'prepared' / stem(rec)
    result = {'episode': stem(rec), 'arrays': {}}
    for k in ARRAYS:
        a, b = np.load(d / (k + '.npy'), mmap_mode='r'), np.load(src / (k + '.npy'), mmap_mode='r')
        result['arrays'][k] = {'shape': list(a.shape), 'dtype': str(a.dtype),
                               'identical': bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)),
                               'file_sha256_identical': file_sha256(d / (k + '.npy')) == file_sha256(src / (k + '.npy'))}
    new = json.loads((d / 'audit.json').read_text())
    old = json.loads((src / 'audit.json').read_text())
    result['base_audit_identical'] = all(new[k] == v for k, v in old.items())
    result['all_identical'] = result['base_audit_identical'] and all(
        v['identical'] and v['file_sha256_identical'] for v in result['arrays'].values())
    print('COMPARE', json.dumps(result), flush=True)
    if args.json:
        write_atomic(Path(args.json), json.dumps(result, indent=2))
    return 0 if result['all_identical'] else 1


def mode_report(args):
    out = check_out(args.out)
    recs = load_manifest()
    rep = {'out': str(out), 't': now(), 'free_gib_nvme4': round(free_gib(), 1), 'free_gib_root': round(free_gib('/'), 1),
           'tasks': {}}
    for task in TASKS:
        A = [json.loads(audit_path(out, task, stem(r)).read_text()) for r in recs if r['task'] == task and is_done(out, r)]
        if not A:
            rep['tasks'][task] = {'prepared': 0}
            continue
        ptp = np.max([a['action_ptp'] for a in A], 0)
        lay = A[0]['initial_layout_rounded_mm']
        by = {a['episode']: a for a in A}
        groups = same_layout_groups(sorted(by), by)
        rep['tasks'][task] = {
            'prepared': len(A), 'manifest_episodes': sum(r['task'] == task for r in recs),
            'instructions': sorted({a['instruction'] for a in A}),
            'episodes': {a['episode']: {'frames10': a['frames10'], 'releases': a['gripper_releases'],
                                        'releases_30hz': a['gripper_releases_30hz'], 'terminal_success': a['terminal_success'],
                                        'moving_dims': [DIM_NAMES[i] for i in a['active_dims']]} for a in A},
            'moving_dims_any_episode': [DIM_NAMES[i] for i in np.flatnonzero(ptp > ACTIVE_PTP)],
            'action_ptp_max': {DIM_NAMES[i]: round(float(ptp[i]), 4) for i in range(18)},
            'blocks': len(lay), 'block_ids': A[0].get('block_ids'), 'block_fixed_on_table': A[0].get('block_fixed_on_table'),
            'initial_layout_xyz_mm_first_episode': [[round(1000 * x) for x in row[:3]] for row in lay],
            'shared_layout_groups_among_prepared': [g for g in groups if len(g) > 1],
            'layout_facts_among_prepared': layout_facts(sorted(by), by)}
    text = json.dumps(rep, indent=2)
    if args.json:
        write_atomic(Path(args.json), text)
    print(text, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['prepare', 'follow', 'finalize', 'compare', 'report'])
    ap.add_argument('--out', default=str(MT), help='comparison_mt/ (default) or a test directory inside it')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tasks', nargs='*', help='prepare: restrict to these tasks')
    ap.add_argument('--episodes', nargs='*', help='prepare: restrict to these episode stems')
    ap.add_argument('--limit-per-task', type=int, default=0, help='prepare: at most N ready episodes per task (tests)')
    ap.add_argument('--poll', type=int, default=60, help='follow: seconds between scans')
    ap.add_argument('--deadline', help='ISO 8601 time WITH timezone, e.g. 2026-10-15T08:00:00Z (required for follow, '
                                       'optional for prepare); follow exits 2 after it')
    ap.add_argument('--stall-minutes', type=float, default=60,
                    help='follow: with nothing running or ready, progress.jsonl silent this long = download stopped')
    ap.add_argument('--allow-partial', action='store_true', help='finalize: test directories only')
    ap.add_argument('--episode', help='compare: Task3-2 episode stem')
    ap.add_argument('--json', help='compare/report: also write the result here (inside comparison_mt/)')
    args = ap.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f'--workers must be 1..{MAX_WORKERS}')
    args.deadline_ts = parse_deadline(args.deadline) if args.deadline else None
    if args.mode == 'follow' and args.deadline_ts is None:
        raise SystemExit('follow requires --deadline (with timezone), e.g. --deadline 2026-10-15T08:00:00Z')
    if args.json:
        check_out(Path(args.json).parent)
    try:
        os.nice(10)
    except OSError:
        pass
    Path(os.environ['TMPDIR']).mkdir(parents=True, exist_ok=True)
    return {'prepare': mode_prepare, 'follow': mode_follow, 'finalize': mode_finalize,
            'compare': mode_compare, 'report': mode_report}[args.mode](args)


if __name__ == '__main__':
    sys.exit(main())
