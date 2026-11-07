"""TEMPORARY, test-only protocol + norms for preflighting train_mt.py before the real Task1-3 data is ready (2026-10-15).

Writes only comparison_mt/test_protocol/ (refuses to overwrite; delete it after the preflight). Nothing is fabricated:
  * Task3-2: the 55 existing comparison/prepared/<stem> episodes (read only, symlinked) with the existing 40/7/8 split;
  * every other task: only complete episodes that prepare_mt.py already wrote (comparison_mt/test_prep/ or comparison_mt/,
    layout prepared/<task>/<stem>/ + canonical audits/<task>/<stem>.json, never a .tmp_ directory). Per task the last
    episode (sorted) is validation and the rest train; a task with a single episode uses it for train AND validation
    (allowed only because the protocol is marked test_only);
  * if no other task has a complete episode yet, Task3-2 is split into two pseudo-tasks TESTONLY_task3-2_A / _B
    (even/odd positions of each split) with distinct, clearly test-only prompts, to exercise the multi-task code path.
Norms use the formulas of prepare_mt.py finalize (pooled train-only q01/q99 exactly as comparison_pi05.py Data,
active_<task> = ptp > 1e-4, action_mean_<task>, active_union). train_mt.py refuses a non-preflight run on this protocol.
Usage: comparison/vendor/openpi/.venv/bin/python comparison_mt/make_test_protocol.py
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path('/nvme4/tower-challenge-training')
C = ROOT / 'comparison'
MT = ROOT / 'comparison_mt'
OUT = MT / 'test_protocol'
SOURCES = [MT / 'test_prep', MT]
TASKS = ['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
         'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3']
T32 = 'task3-2_vertical_stacking_2'
CAMERAS = ['left_back_camera', 'left_wrist_camera', 'back_wrist_camera']
ACTIVE_PTP = 1e-4
REFERENCE_Q = C / 'runs/pi05v2_A_long_s42_20261013/pi_normalization.npz'  # recipe A's Task3-2-only q (read only)


def complete_episode(d, audit_file, task):
    """A finished prepare_mt.py episode: final directory, canonical audit written, arrays consistent."""
    if d.name.startswith('.') or not d.is_dir() or not audit_file.is_file() or not (d / 'audit.json').is_file():
        return None
    try:
        audit = json.loads(audit_file.read_text())
        arrays = {k: np.load(d / (k + '.npy'), mmap_mode='r') for k in ('images', 'state', 'actions')}
    except (OSError, ValueError):
        return None
    n = len(arrays['state'])
    ok = (audit.get('task') == task and isinstance(audit.get('instruction'), str) and audit.get('frames10') == n
          and n >= 16 and arrays['images'].shape == (n, 3, 224, 224, 3) and arrays['images'].dtype == np.uint8
          and arrays['state'].shape == (n, 18) and arrays['actions'].shape == (n, 18))
    return audit if ok else None


def t32_instruction():
    """The dataset's own instruction text for Task3-2 (an extended audit if present, else the HDF5 attribute)."""
    for src in SOURCES:
        for f in sorted((src / 'audits' / T32).glob('*.json')):
            a = json.loads(f.read_text())
            if a.get('instruction'):
                return a['instruction'], str(f)
    import h5py
    f = sorted((ROOT / 'data/data' / T32).glob('*.hdf5'))[0]
    with h5py.File(f, 'r') as h:
        v = h.attrs['instruction']
    return (v.decode() if isinstance(v, bytes) else str(v)), str(f)


def main():
    if OUT.exists() or OUT.is_symlink():
        raise SystemExit(f'{OUT} exists; it is temporary - delete it first')
    old = json.loads((C / 'data_protocol.json').read_text())
    prompt32, prompt32_source = t32_instruction()
    found = {}
    for task in TASKS:
        if task == T32:
            continue
        for src in SOURCES:
            base = src / 'prepared' / task
            if not base.is_dir():
                continue
            for d in sorted(base.iterdir()):
                if d.name in found.get(task, {}):
                    continue
                audit = complete_episode(d, src / 'audits' / task / (d.name + '.json'), task)
                if audit is not None:
                    found.setdefault(task, {})[d.name] = (d.resolve(), audit)
    tasks, links = {}, {}
    if found:
        mode = 'real_tasks'
        split32 = {k: list(old['split'][k]) for k in ('train', 'validation', 'test')}
        tasks[T32] = {'prompt': prompt32, 'prompt_source': prompt32_source, 'split': split32,
                      'episode_source': 'comparison/prepared; split = comparison/data_protocol.json'}
        links[T32] = {e: C / 'prepared' / e for e in sum(split32.values(), [])}
        for task in TASKS:
            if task not in found:
                continue
            eps = sorted(found[task])
            prompts = sorted({found[task][e][1]['instruction'] for e in eps})
            assert len(prompts) == 1, f'{task}: instruction differs between episodes: {prompts}'
            tasks[task] = {'prompt': prompts[0], 'prompt_source': 'audit instruction (HDF5 attribute)',
                           'split': {'train': eps[:-1] or eps, 'validation': eps[-1:], 'test': []},
                           'overlap_train_validation': len(eps) == 1,
                           'episode_source': sorted({str(found[task][e][0].parent) for e in eps})}
            links[task] = {e: found[task][e][0] for e in eps}
    else:
        mode = 'pseudo_tasks'
        for half, name in ((0, 'TESTONLY_task3-2_A'), (1, 'TESTONLY_task3-2_B')):
            split = {k: list(old['split'][k][half::2]) for k in ('train', 'validation', 'test')}
            tasks[name] = {'prompt': prompt32 if half == 0 else 'TEST ONLY pseudo task B. ' + prompt32,
                           'prompt_source': prompt32_source, 'split': split,
                           'episode_source': f'comparison/prepared, positions {half}::2 of each Task3-2 split'}
            links[name] = {e: C / 'prepared' / e for e in sum(split.values(), [])}
    tasks = dict(sorted(tasks.items()))

    for task, eps in links.items():
        (OUT / 'prepared' / task).mkdir(parents=True)
        for e, src in eps.items():
            (OUT / 'prepared' / task / e).symlink_to(src, target_is_directory=True)

    def load(task, e, k):
        return np.load(OUT / 'prepared' / task / e / (k + '.npy'))

    st, ac, q = [], [], {}
    for task, spec in tasks.items():
        s = [load(task, e, 'state') for e in spec['split']['train']]
        a = [load(task, e, 'actions') for e in spec['split']['train']]
        st += s
        ac += a
        a = np.concatenate(a)
        q['active_' + task] = np.ptp(a, axis=0) > ACTIVE_PTP
        q['action_mean_' + task] = a.mean(0).astype('float32')
        spec['split_sizes'] = {k: len(v) for k, v in spec['split'].items()}
        spec['frames10'] = {k: int(sum(len(load(task, e, 'state')) for e in v)) for k, v in spec['split'].items()}
        spec['active_dims'] = [int(i) for i in np.flatnonzero(q['active_' + task])]
    st, ac = np.concatenate(st), np.concatenate(ac)
    for name, arr in [('state', st), ('action', ac)]:
        lo, hi = np.quantile(arr, [.01, .99], axis=0).astype('float32')
        q[name + '_center'] = (lo + hi) / 2
        q[name + '_scale'] = np.maximum((hi - lo) / 2, 1e-3)
    q['active_union'] = np.any([q['active_' + t] for t in tasks], axis=0)

    checks = {}
    if mode == 'pseudo_tasks' and REFERENCE_Q.exists():
        ref = np.load(REFERENCE_Q)
        checks['pooled_q_equals_recipe_A_task3-2_q'] = all(np.array_equal(ref[k], q[k]) for k in ref.files)
    protocol = {'revision': 'TEST-ONLY (not a training protocol)', 'test_only': True, 'mode': mode,
                'seed': 20261011, 'cameras': CAMERAS, 'prepared_root': str(OUT / 'prepared'), 'tasks': tasks,
                'audits': [], 'checks': checks,
                'note': 'Temporary preflight protocol built by make_test_protocol.py from data already on disk; '
                        'validation numbers are pipeline checks only, never results.'}
    (OUT / 'data_protocol_mt.json').write_text(json.dumps(protocol, sort_keys=True, indent=2) + '\n')
    np.savez(OUT / 'norms_mt.npz', **q)
    print('TEST_PROTOCOL', json.dumps({
        'mode': mode, 'out': str(OUT), 'checks': checks,
        'tasks': {t: {'split_sizes': v['split_sizes'], 'train_frames': v['frames10']['train'],
                      'active_dims': v['active_dims'], 'prompt': v['prompt']} for t, v in tasks.items()},
        'active_union': [int(i) for i in np.flatnonzero(q['active_union'])]}, indent=1), flush=True)


if __name__ == '__main__':
    main()
