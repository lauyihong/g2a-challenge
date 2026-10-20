"""Pre-/post-convergence frame windows of the Task3-2 demonstrations (ATT-census + E4-PC, 2026-10-19).

Windows (PLACEMENT_PRECISION_PLAN_20261019.md section 0/1, verifier wf_51949181 'aux-attention'), per block k = 1, 2
(k = order of release in the demonstration):
  approach_k   t_grasp_k   - 4.5 s .. t_grasp_k   - 2.5 s   (pre-convergence: image carries source jitter)
  transport_k  t_release_k - 7.5 s .. t_release_k - 5.5 s   (pre-convergence: image carries goal jitter)
  place_k      t_release_k - 2.5 s .. t_release_k          (post-convergence: arm state already fixes release xy)
t_grasp / t_release are the times of the LAST 'grasp_center_verified' / 'released' event of that block in the HDF5
sim.attrs['events_json'] -- the same anchors the verifier's R^2 analysis used (verify_plan/state_shortcut*.py,
grasp_shortcut.py). A window holds the prepared 10 Hz frames whose recorded time (prepared/<e>/times.npy, checked
equal to sim/time[source_indices]) lies in the closed interval (1e-6 s tolerance).
The recorded gripper-command events (EventCounter hysteresis 50/70 mm) are returned as a cross-check only.

Split hygiene: only episodes named in data_protocol.json split['train'] / split['validation'] are ever opened.
install_test_guard() makes any later open of a path containing a test-split episode id raise (Python audit hook for
open(), plus a guarded h5py.File); every reader below also asserts the episode is not a test episode.
"""
import json
import os
import pathlib
import sys

import numpy as np

B = pathlib.Path('/nvme4/tower-challenge-training')
R = B / 'comparison'
RAW = B / 'data/data/task3-2_vertical_stacking_2'
PROTOCOL = json.loads((R / 'data_protocol.json').read_text())
TEST = frozenset(PROTOCOL['split']['test'])
TRAIN = tuple(PROTOCOL['split']['train'])
VALIDATION = tuple(PROTOCOL['split']['validation'])
assert len(TEST) == 8 and len(TRAIN) == 40 and len(VALIDATION) == 7
assert not (TEST & set(TRAIN)) and not (TEST & set(VALIDATION)) and not (set(TRAIN) & set(VALIDATION))

WINDOWS = {'approach': ('grasp', -4.5, -2.5), 'transport': ('release', -7.5, -5.5), 'place': ('release', -2.5, 0.0)}
PRE_CONVERGENCE = ('approach', 'transport')
POST_CONVERGENCE = ('place',)
BLOCK_IDS = ('source_l2_center', 'source_l1_center')
TOL = 1e-6
CLOSE_BELOW, OPEN_ABOVE, OPEN = 0.05, 0.07, 0.06   # pi05_v3_phase EventCounter constants (cross-check only)

_GUARD = {'installed': False, 'blocked': 0}


def _mentions_test(path):
    try:
        s = os.fsdecode(path) if isinstance(path, (bytes, os.PathLike)) else path
    except TypeError:
        return None
    if not isinstance(s, str):
        return None
    for e in TEST:
        if e in s:
            return e
    return None


def install_test_guard():
    """Raise on any open() / h5py.File of a path that names a test-split episode (process-wide, idempotent)."""
    if _GUARD['installed']:
        return
    def hook(event, args):
        if event == 'open' and args:
            e = _mentions_test(args[0])
            if e is not None:
                _GUARD['blocked'] += 1
                raise PermissionError(f'test-split episode must never be opened: {e}')
    sys.addaudithook(hook)
    import h5py
    original = h5py.File

    class GuardedFile(original):
        def __init__(self, name, *a, **k):
            e = _mentions_test(name)
            if e is not None:
                _GUARD['blocked'] += 1
                raise PermissionError(f'test-split episode must never be opened: {e}')
            super().__init__(name, *a, **k)
    h5py.File = GuardedFile
    _GUARD['installed'] = True


def guard_status():
    return dict(_GUARD)


def command_events(actions):
    """Recorded back-gripper command events (EventCounter hysteresis): ([close frames], [open frames])."""
    g = np.asarray(actions, dtype=np.float64)[:, 15]
    closed, close, opened = g[0] < OPEN, [], []
    for i in range(1, len(g)):
        if not closed and g[i] < CLOSE_BELOW:
            closed = True
            close.append(i)
        elif closed and g[i] > OPEN_ABOVE:
            closed = False
            opened.append(i)
    return close, opened


def episode_events(e, allowed):
    """Event times/frames of one train or validation demonstration. allowed: the split tuple the caller may read."""
    import h5py
    assert e not in TEST and e in allowed, e
    times = np.load(R / 'prepared' / e / 'times.npy')
    rows = np.load(R / 'prepared' / e / 'source_indices.npy')
    actions = np.load(R / 'prepared' / e / 'actions.npy', mmap_mode='r')
    with h5py.File(RAW / f'{e}.hdf5', 'r') as f:
        events = json.loads(f['sim'].attrs['events_json'])
        sim_t = f['sim/time'][:]
    assert len(times) == len(rows) == len(actions) and np.array_equal(times, sim_t[rows]), f'times.npy != sim/time in {e}'
    blocks = []
    for blk in BLOCK_IDS:
        g = [x['time'] for x in events if x.get('block_id') == blk and x['event'] == 'grasp_center_verified']
        r = [x['time'] for x in events if x.get('block_id') == blk and x['event'] == 'released']
        assert g and r, f'missing grasp/release event for {blk} in {e}'
        blocks.append({'block_id': blk, 't_grasp': float(g[-1]), 't_release': float(r[-1]),
                       'f_grasp': int(np.searchsorted(times, g[-1] - TOL)),
                       'f_release': int(np.searchsorted(times, r[-1] - TOL))})
    blocks.sort(key=lambda b: b['t_release'])
    assert blocks[0]['t_release'] < blocks[1]['t_grasp'], f'blocks overlap in {e}'
    close, opened = command_events(actions)
    return {'episode': e, 'n_frames': int(len(times)), 'dt': float(np.median(np.diff(times))),
            'blocks': blocks, 'cmd_close_frames': close, 'cmd_open_frames': opened}


def window_frames(times, anchor_time, lo, hi):
    return np.nonzero((times >= anchor_time + lo - TOL) & (times <= anchor_time + hi + TOL))[0]


def episode_windows(e, allowed):
    """{'<cls>_<k>': sorted frame indices} for cls in WINDOWS, k in (1, 2), plus the event record."""
    ev = episode_events(e, allowed)
    times = np.load(R / 'prepared' / e / 'times.npy')
    out = {}
    for k, blk in enumerate(ev['blocks'], start=1):
        for cls, (anchor, lo, hi) in WINDOWS.items():
            t0 = blk['t_grasp'] if anchor == 'grasp' else blk['t_release']
            idx = window_frames(times, t0, lo, hi)
            assert len(idx) >= 15, f'{e} {cls}_{k}: only {len(idx)} frames'
            out[f'{cls}_{k}'] = [int(i) for i in idx]
    names = sorted(out)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            assert not set(out[names[a]]) & set(out[names[b]]), f'{e}: windows {names[a]} and {names[b]} overlap'
    return out, ev


def sha256_file(path):
    import hashlib
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def write_with_sha(path, obj):
    """Write JSON (sorted keys, indent 1) and <path>.sha256 next to it; return the sha256."""
    path = pathlib.Path(path)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + '\n')
    digest = sha256_file(path)
    path.with_name(path.name + '.sha256').write_text(f'{digest}  {path.name}\n')
    return digest


def read_with_sha(path):
    """Load a JSON written by write_with_sha after checking its .sha256."""
    path = pathlib.Path(path)
    want = path.with_name(path.name + '.sha256').read_text().split()[0]
    got = sha256_file(path)
    assert got == want, f'{path}: sha256 {got} != recorded {want}'
    return json.loads(path.read_text()), got
