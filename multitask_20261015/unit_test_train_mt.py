"""CPU unit tests for train_mt.py pieces that run without the GPU (extracted with ast; nothing of train_mt is imported).
Fixtures live in comparison_mt/tmp/unit_fixture_<pid>/ and are deleted at the end. Local mirror: multitask_20261015/.
Usage: comparison/vendor/openpi/.venv/bin/python -B -I comparison_mt/unit_test_train_mt.py comparison_mt/train_mt.py"""
import ast
import hashlib
import json
import shutil
import socket
import struct
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np

SRC = Path(sys.argv[1]).read_text()
TREE = ast.parse(SRC)
MT = Path('/nvme4/tower-challenge-training/comparison_mt')
FIX = MT / 'tmp' / f'unit_fixture_{__import__("os").getpid()}'


def extract(names):
    """Execute, in source order, the top-level assignments and definitions of train_mt.py whose names are listed."""
    ns = {'np': np, 'json': json, 'hashlib': hashlib, 'struct': struct, 'time': time, 'socket': socket, 'Path': Path}
    for node in TREE.body:
        if isinstance(node, ast.Assign):
            targets = [t for x in node.targets for t in (x.elts if isinstance(x, ast.Tuple) else [x])]
            hit = any(isinstance(t, ast.Name) and t.id in names for t in targets)
        else:
            hit = isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
        if hit:
            exec(compile(ast.Module([node], []), 'train_mt.py', 'exec'), ns)
    missing = [n for n in names if n not in ns]
    assert not missing, missing
    return ns


results = {}


def check(name, cond):
    results[name] = bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)


ns = extract({'_crc_table', '_CRC', '_masked_crc32c', '_varint', '_len_field', 'TensorBoard', '_read_varint',
              '_proto_fields', 'tensorboard_readback', 'n_batches', 'EVAL_BATCH', 'mask_routing_test', 'DIM_NAMES',
              'HORIZON', 'DIMS', 'PAD', 'MAX_TOKENS', 'protocol_integrity', 'dataset_instruction', 'time_plan', 'EST',
              'SUMMARY_KEYS'})
FIX.mkdir(parents=True)
try:
    # ---------------------------------------------------------------- TensorBoard writer + read-back (+ tensorboard)
    tb = ns['TensorBoard'](FIX / 'tb')
    tb.scalars(0, {'sampling_weight/a': 0.25, 'sampling_weight/b': 0.75})
    for s in range(1, 6):
        tb.scalars(s, {'train/loss': 1.0 / s, 'train/lr': 1e-5 * s, 'skip/nan': float('nan'), 'skip/none': None})
    rb = ns['tensorboard_readback'](tb)
    check('tb_readback_ok', rb['ok'] and rb['records'] == 7 and rb['scalars_read'] == 12)
    raw = bytearray(tb.path.read_bytes())
    good = bytes(raw)
    raw[-6] ^= 0xFF
    tb.path.write_bytes(bytes(raw))
    check('tb_readback_detects_corruption', not ns['tensorboard_readback'](tb)['ok'])
    tb.path.write_bytes(good)
    code = ("import sys; from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as E; "
            "a=E(sys.argv[1]); a.Reload(); t=a.Tags()['scalars']; "
            "print(sorted(t)); print([(e.step, round(e.value, 9)) for e in a.Scalars('train/loss')])")
    out = subprocess.run(['/nvme4/tower-challenge-training/.venv/bin/python', '-B', '-I', '-c', code, str(FIX / 'tb')],
                         capture_output=True, text=True, cwd=str(FIX))
    print('TENSORBOARD_2.20', out.stdout.strip().replace('\n', ' | '), out.stderr.strip()[-300:], flush=True)
    want = [(s, round(float(np.float32(1.0 / s)), 9)) for s in range(1, 6)]
    check('tb_real_tensorboard_reads_scalars', out.returncode == 0 and str(want) in out.stdout
          and "'train/lr'" in out.stdout and 'skip/' not in out.stdout)

    # ---------------------------------------------------------------- evaluate(): per-task batches and keys == recipe A
    fn = next(n for n in ast.walk(TREE) if isinstance(n, ast.FunctionDef) and n.name == '_main')
    ev = next(n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate')
    cls = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == 'MTData')
    meth = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    rng = np.random.default_rng(1)
    tasks = sorted(['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
                    'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3'])
    T32 = 'task3-2_vertical_stacking_2'
    data = types.SimpleNamespace(tasks=tasks, split={}, items={}, active={}, action_mean={}, metric_norm={},
                                 q={'action_scale': np.ones(18, np.float32), 'action_center': np.zeros(18, np.float32)})
    for t in tasks:
        n_val = 7 if t == T32 else int(rng.integers(5, 9))
        data.split[t] = {'validation': [f'{t[:8]}_ep{k:02d}' for k in range(n_val)]}
        for e in data.split[t]['validation']:
            n = int(rng.integers(200, 600))
            data.items[t, e] = {'state': np.zeros((n, 18), np.float32), 'actions': rng.normal(size=(n, 18)).astype(np.float32)}
        data.active[t] = np.ones(18, bool)
        data.action_mean[t] = np.zeros(18, np.float32)
        data.metric_norm[t] = {}
    evns = {'np': np, 'time': time, 'EVAL_BATCH': 8, 'DIMS': 18, 'HORIZON': 16, 'SUMMARY_KEYS': ns['SUMMARY_KEYS']}
    exec(compile(ast.Module([meth['eval_windows']], []), 'train_mt.py', 'exec'), evns)
    data.eval_windows = lambda per: evns['eval_windows'](data, per)
    calls = []
    data.batch = lambda padded: (list(padded), None)
    evns.update(data=data, ds=None, metrics=lambda p, a, s, n: {'normalized_active_mse': float(np.mean((p - a) ** 2)),
                                                                'active_joint_rmse_rad': 0.0, 'gripper_mae': 0.0},
                jax=types.SimpleNamespace(random=types.SimpleNamespace(key=lambda k: k), device_put=lambda x, d: x))
    exec(compile(ast.Module([ev], []), 'train_mt.py', 'exec'), evns)

    def sampler(params, key, observation):
        calls.append((key, observation))
        return np.zeros((len(observation), 16, 32), np.float32)

    res = evns['evaluate'](sampler, None, data.eval_windows(16))
    t32_calls = [c for c in calls if c[1][0][0] == T32]
    a_ids = [(e, int(i)) for e in data.split[T32]['validation']
             for i in np.linspace(0, len(data.items[T32, e]['state']) - 16, 16, dtype=int)]       # recipe A eval_ids
    a_calls = [(100 + off, a_ids[off:off + 8]) for off in range(0, len(a_ids), 8)]
    check('eval_t32_keys_and_batches_equal_recipe_A',
          [(k, [(e, i) for _, e, i in obs]) for k, obs in t32_calls] == a_calls and len(a_calls) == 14)
    check('eval_every_batch_single_task_and_size_8', all(len({w[0] for w in obs}) == 1 and len(obs) == 8 for _, obs in calls))
    per_task_keys = {}
    for k, obs in calls:
        per_task_keys.setdefault(obs[0][0], []).append(k)
    check('eval_keys_restart_per_task', all(v == [100 + 8 * j for j in range(len(v))] for v in per_task_keys.values()))
    check('eval_batches_counted', res['eval_batches'] == len(calls) == ns['n_batches'](data.eval_windows(16)))
    check('eval_windows_per_task', all(res['per_task'][t]['windows'] == 16 * len(data.split[t]['validation']) for t in tasks))
    # padding rows never leak into metrics: per-task MSE equals the MSE over that task's real windows only
    t = tasks[0]
    tw = [w for w in data.eval_windows(16) if w[0] == t]
    act = np.stack([data.items[t, e]['actions'][i:i + 16] for _, e, i in tw])
    check('eval_padding_excluded', np.isclose(res['per_task'][t]['normalized_active_mse'], np.mean(act ** 2)))

    # ---------------------------------------------------------------- mask routing test (real MTData.batch code)
    bns = {'np': np, 'HORIZON': 16, 'PAD': 14,
           'M': types.SimpleNamespace(IMAGE_KEYS=['a', 'b', 'c'],
                                      Observation=types.SimpleNamespace(from_dict=lambda d: d))}
    exec(compile(ast.Module([meth['batch']], []), 'train_mt.py', 'exec'), bns)
    real_batch = bns['batch']

    def fake_data(actives, constant_dims=()):
        d = types.SimpleNamespace(tasks=sorted(actives), items={}, active=dict(actives),
                                  q={'state_center': np.zeros(18, np.float32), 'state_scale': np.ones(18, np.float32),
                                     'action_center': np.full(18, .1, np.float32), 'action_scale': np.full(18, 2, np.float32)})
        for t in d.tasks:
            a = rng.normal(size=(40, 18)).astype(np.float32)
            a[:, list(constant_dims)] = .1               # constant at the centre: normalised target exactly 0
            d.items[t, 'e0'] = {'images': np.zeros((40, 3, 2, 2, 3), np.uint8), 'state': np.zeros((40, 18), np.float32),
                                'actions': a, 'tokens': np.zeros((40, 4), np.int32), 'masks': np.ones((40, 4), bool)}
        d.batch = lambda ids: real_batch(d, ids)
        return d

    same = {t: np.r_[np.zeros(8, bool), np.ones(10, bool)] for t in tasks}      # identical real masks (pseudo tasks)
    d = fake_data(same)
    ids = [(tasks[j % 6], 'e0', j) for j in range(8)]
    r = ns['mask_routing_test'](d, ids)
    check('routing_passes_with_identical_real_masks', r['passed'] is True and len(r['patterns']) == 6
          and len({tuple(p) for p in r['patterns'].values()}) == 6)
    check('routing_restores_real_masks', all(np.array_equal(d.active[t], same[t]) for t in tasks))
    d2 = fake_data(same)
    d2.batch = lambda ids: real_batch(types.SimpleNamespace(**{**vars(d2), 'active': {t: d2.active[tasks[0]] for t in tasks}}), ids)
    check('routing_detects_global_mask_bug', ns['mask_routing_test'](d2, ids)['passed'] is False)
    d3 = fake_data(same)

    def shifted(ids):            # every row masked with the NEXT task's mask
        nxt = {t: d3.active[tasks[(k + 1) % 6]] for k, t in enumerate(tasks)}
        return real_batch(types.SimpleNamespace(**{**vars(d3), 'active': nxt}), ids)
    d3.batch = shifted
    check('routing_detects_wrong_task_mask', ns['mask_routing_test'](d3, ids)['passed'] is False)
    d4 = fake_data(same, constant_dims=range(16))                     # only 2 informative dims, 3 needed for 6 tasks
    r4 = ns['mask_routing_test'](d4, ids)
    check('routing_fails_not_skips_when_too_few_dims', r4['passed'] is False and 'reason' in r4)
    d5 = fake_data({tasks[0]: same[tasks[0]], tasks[1]: same[tasks[1]]})
    r5 = ns['mask_routing_test'](d5, [(tasks[j % 2], 'e0', j) for j in range(8)])
    check('routing_two_tasks_two_bits', r5['passed'] is True and len(r5['patterns'][tasks[0]]) == 1)

    # ---------------------------------------------------------------- protocol integrity
    root = FIX / 'prepared'

    def make_protocol(n=10):
        protocol = {'tasks': {}, 'audits': []}
        for k, t in enumerate(tasks):
            eps = [f'episode_{k}{j:03d}' for j in range(n)]
            protocol['tasks'][t] = {'prompt': f'prompt {t}', 'episodes': eps,
                                    'split': {'train': eps[:7], 'validation': eps[7:9], 'test': eps[9:]}}
            for e in eps:
                a = {'task': t, 'episode': e, 'instruction': f'prompt {t}', 'sha256': hashlib.sha256(f'{t}{e}'.encode()).hexdigest()}
                protocol['audits'].append(a)
                (root / t / e).mkdir(parents=True, exist_ok=True)
                (root / t / e / 'audit.json').write_text(json.dumps(a))
        return protocol

    def raises(fn, *a):
        try:
            fn(*a)
        except AssertionError as exc:
            return str(exc)
        return None

    pi = ns['protocol_integrity']
    p = make_protocol()
    check('integrity_ok', pi(p, root)['audits_checked'] == 60)
    q = json.loads(json.dumps(p)); q['tasks'][tasks[1]]['split']['validation'].append(q['tasks'][tasks[1]]['split']['train'][0])
    check('integrity_train_validation_overlap', 'share' in (raises(pi, q, root) or ''))
    q = json.loads(json.dumps(p)); q['tasks'][tasks[2]]['split']['test'] = []
    check('integrity_split_union_mismatch', 'splits != episodes' in (raises(pi, q, root) or ''))
    q = json.loads(json.dumps(p)); q['tasks'][tasks[3]]['prompt'] = 'another prompt'
    check('integrity_prompt_mismatch', 'instruction' in (raises(pi, q, root) or ''))
    e0 = p['tasks'][tasks[4]]['episodes'][0]
    a = json.loads((root / tasks[4] / e0 / 'audit.json').read_text())
    (root / tasks[4] / e0 / 'audit.json').write_text(json.dumps({**a, 'task': tasks[5]}))
    check('integrity_misplaced_episode', 'audit says' in (raises(pi, p, root) or ''))
    (root / tasks[4] / e0 / 'audit.json').write_text(json.dumps({**a, 'frames10': 3}))
    check('integrity_audit_differs_from_protocol', 'differs from the protocol audit' in (raises(pi, p, root) or ''))
    (root / tasks[4] / e0 / 'audit.json').write_text(json.dumps(a))
    q = json.loads(json.dumps(p))
    dup = next(x for x in q['audits'] if x['task'] == tasks[5] and x['episode'] == q['tasks'][tasks[5]]['episodes'][0])
    dup['sha256'] = a['sha256']
    (root / tasks[5] / dup['episode'] / 'audit.json').write_text(json.dumps(dup))
    check('integrity_duplicate_raw_across_tasks', 'more than once' in (raises(pi, q, root) or ''))

    # ---------------------------------------------------------------- time plan
    tp = ns['time_plan']
    plan_data = types.SimpleNamespace(eval_windows=data.eval_windows)
    for steps, every, hours in [(15000, 1000, 5.5), (15000, 1000, 6.5), (100, 10, 0.2), (3, 1, 0.5)]:
        args = types.SimpleNamespace(eval_windows=4, final_windows=16, est_step_seconds=1.3, eval_every=every,
                                     steps=steps, reserve_minutes=20)
        stop = time.time() + hours * 3600
        plan = tp(args, plan_data, stop)
        per_eval = plan['subset_eval_batches'] * ns['EST']['eval_batch'] + ns['EST']['save']

        def need(s):
            return ns['EST']['startup'] + s * 1.3 + (s // every) * per_eval
        avail = plan['seconds_available_for_training']
        print('TIME_PLAN', steps, every, hours, plan['max_steps'], round(plan['seconds_needed_for_requested_steps']),
              round(avail), round(plan['final_phase_seconds']), flush=True)
        check(f'time_plan_max_steps_tight_{steps}_{hours}h', need(plan['max_steps']) <= avail < need(plan['max_steps'] + 1))
    check('time_plan_final_phase_fits_default_reserve', plan['final_phase_seconds'] < 20 * 60)
finally:
    shutil.rmtree(FIX)
print('UNIT_TESTS', 'passed' if all(results.values()) else 'FAILED', sum(results.values()), '/', len(results), flush=True)
sys.exit(0 if all(results.values()) else 1)
