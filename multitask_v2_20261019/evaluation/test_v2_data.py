"""CPU tests (a), (c), (d) of comparison_mt/train_mt_v2.py on the real protocol (no GPU, nothing written outside
evaluation/mt_v2_20261019/results).

  a  --phase-input none --sampling sqrt --grad-accum 1 on 1 device == train_mt.py: train_mt.py's MTData / LightingAug
     and helpers are extracted from comparison_mt/train_mt.py with ast (the file is not imported, so its GPU7 guard does
     not run) and compared with train_mt_v2's: every data attribute, every precomputed token, the evaluation windows,
     and the first N_STEPS training steps of the loop (windows from default_rng(seed) and the host batch with the
     lighting draws, exactly as train_mt.py's loop makes them vs train_mt_v2.make_train_batch + to_device's host side)
     compared array by array, bitwise;
  c  proportional sampling: task frequencies of 2,000,000 draws vs the training-window shares (chi-square, 5 dof) and
     episode frequencies within each task vs the episodes' window shares (chi-square per task), i.e. uniform over all
     235,282 training windows;
  d  token lengths with --phase-input events: every frame of every task (asserted in MTData), plus the worst case of
     every reachable counter value (since 0..300 x left 0..4 x back 0..3) on each task's longest state, plus an
     absolute bound over any discretised state value.
Usage: JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= comparison/vendor/openpi/.venv/bin/python -B \
           evaluation/mt_v2_20261019/test_v2_data.py [N_STEPS]
"""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import ast
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/nvme4/tower-challenge-training')
MT = ROOT / 'comparison_mt'
OUT = ROOT / 'evaluation/mt_v2_20261019/results'
N_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
t_start = time.time()

spec = importlib.util.spec_from_file_location('train_mt_v2', MT / 'train_mt_v2.py')
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)          # CPU platform: the GPU guard does not run, JAX stays on CPU
import jax  # noqa: E402
assert jax.default_backend() == 'cpu'
from scipy import stats  # noqa: E402

SRC = (MT / 'train_mt.py').read_text()
TREE = ast.parse(SRC)
NAMES = {'MTData', 'protocol_integrity', 'dataset_instruction', 'quantile_norm', 'task_stats', 'sha256_file',
         'apply_lighting', 'LightingAug', 'white_balance_gains', 'kelvin_to_rgb', 'rec601_luma', 'lighting_luminance',
         'LIGHTING', 'LUMA_WEIGHTS', 'HORIZON', 'DIMS', 'PAD', 'MAX_TOKENS', 'ACTIVE_PTP', 'CAMERAS', 'Q_KEYS',
         'EVAL_BATCH'}


def extract():
    """train_mt.py's own definitions (source order), with the imports they use from the same libraries."""
    ns = {'np': np, 'json': json, 'hashlib': hashlib, 'Path': Path, 'M': v2.M, 'mt_prompt': v2.mt_prompt,
          'MT': MT, 'ROOT': ROOT}
    for node in TREE.body:
        if isinstance(node, ast.Assign):
            targets = [t for x in node.targets for t in (x.elts if isinstance(x, ast.Tuple) else [x])]
            hit = any(isinstance(t, ast.Name) and t.id in NAMES for t in targets)
        else:
            hit = isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in NAMES
        if hit:
            exec(compile(ast.Module([node], []), 'train_mt.py', 'exec'), ns)
    missing = sorted(n for n in NAMES if n not in ns)
    assert not missing, missing
    return ns


results, details = {}, {}


def check(name, cond, info=None):
    results[name] = bool(cond)
    if info is not None:
        details[name] = info
    print(('PASS ' if cond else 'FAIL ') + name + ('' if info is None else ' ' + json.dumps(info, default=str)[:2000]),
          flush=True)


def obs_arrays(ob, ac):
    out = {'actions': np.asarray(ac), 'state': np.asarray(ob.state), 'tokens': np.asarray(ob.tokenized_prompt),
           'masks': np.asarray(ob.tokenized_prompt_mask)}
    for k in v2.M.IMAGE_KEYS:
        out['image/' + k] = np.asarray(ob.images[k])
        out['image_mask/' + k] = np.asarray(ob.image_masks[k])
    return out


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


ref = extract()
tok = v2.tokenizer.PaligemmaTokenizer(max_len=v2.MAX_TOKENS)
protocol, norms = str(MT / 'data_protocol_mt.json'), str(MT / 'norms_mt.npz')

# ------------------------------------------------------------------------------------------------------- (a)
t0 = time.time()
data_a = ref['MTData'](protocol, norms, tok)
t_a = time.time() - t0
t0 = time.time()
data_b = v2.MTData(protocol, norms, tok, phase_input='none', sampling='sqrt')
t_b = time.time() - t0
attr = {
    'tasks': data_a.tasks == data_b.tasks, 'prompts': data_a.prompts == data_b.prompts,
    'split': data_a.split == data_b.split, 'ids': data_a.ids == data_b.ids,
    'train_frames': data_a.train_frames == data_b.train_frames,
    'weights_sqrt': same(data_a.weights, data_b.weights),
    'q': all(same(data_a.q[k], data_b.q[k]) for k in data_a.q),
    'active': all(same(data_a.active[t], data_b.active[t]) for t in data_a.tasks),
    'action_mean': all(same(data_a.action_mean[t], data_b.action_mean[t]) for t in data_a.tasks),
    'metric_norm': all(same(np.asarray(data_a.metric_norm[t][k]), np.asarray(data_b.metric_norm[t][k]))
                       for t in data_a.tasks for k in data_a.metric_norm[t]),
    'max_tokens': data_a.max_tokens == data_b.max_tokens, 'integrity': data_a.integrity == data_b.integrity,
    'items': set(data_a.items) == set(data_b.items),
    'tokens_all_frames': all(same(data_a.items[k]['tokens'], data_b.items[k]['tokens'])
                             and same(data_a.items[k]['masks'], data_b.items[k]['masks']) for k in data_a.items),
    'eval_windows_4': data_a.eval_windows(4) == data_b.eval_windows(4),
    'eval_windows_16': data_a.eval_windows(16) == data_b.eval_windows(16),
    'state_dims_pad': (data_b.state_dims, data_b.state_pad) == (18, 14),
}
check('a1_data_attributes_identical', all(attr.values()), attr)

seed, batch = 42, 8
rng_a, rng_b = np.random.default_rng(seed), np.random.default_rng(seed)
light_a, light_b = ref['LightingAug'](0.5, seed), v2.LightingAug(0.5, seed)
bad_ids, bad_arrays, applied = [], [], 0
t0 = time.time()
for step in range(1, N_STEPS + 1):
    ids_a = data_a.sample_windows(rng_a, batch)                                      # train_mt.py's loop, verbatim
    draw_a = light_a.draw(len(ids_a))
    host_a = data_a.batch(ids_a, lighting=draw_a)
    ids_b, host_b = v2.make_train_batch(data_b, rng_b, light_b, batch)                 # train_mt_v2's loop
    host_b_dev = host_b      # grad_accum 1: to_device puts this host batch on the devices as is (no reshaping)
    applied += int(draw_a['applied'].sum())
    if ids_a != ids_b:
        bad_ids.append(step)
    arr_a, arr_b = obs_arrays(*host_a), obs_arrays(*host_b_dev)
    diff = [k for k in arr_a if not same(arr_a[k], arr_b[k])]
    if diff:
        bad_arrays.append([step, diff])
check('a2_first_steps_windows_and_batches_identical', not bad_ids and not bad_arrays,
      {'steps': N_STEPS, 'batch': batch, 'samples': N_STEPS * batch, 'lighting_applied_samples': applied,
       'window_mismatch_steps': bad_ids[:5], 'array_mismatches': bad_arrays[:5], 'seconds': round(time.time() - t0, 1)})
check('a3_lighting_state_identical_after_steps',
      light_a.summary() == light_b.summary() and data_a.lighting_batches == data_b.lighting_batches == N_STEPS
      and rng_a.bit_generator.state == rng_b.bit_generator.state,
      {'summary': light_b.summary(), 'lighting_batches': data_b.lighting_batches})
# split_micro keeps row order: concatenating the K micro-batches gives the global batch back
ob, ac = host_b
ok_split = True
for k in (2, 4, 8):
    m_ob, m_ac = v2.split_micro((ob, ac), k)
    ok_split &= same(np.asarray(m_ac).reshape(np.asarray(ac).shape), np.asarray(ac)) and \
        same(np.asarray(m_ob.state).reshape(np.asarray(ob.state).shape), np.asarray(ob.state)) and \
        np.asarray(m_ac).shape[:2] == (k, batch // k)
check('a4_split_micro_row_order', ok_split)
# evaluation batches (no lighting) of the 4-window subset, first 3 batches per task
ev_bad = []
for t in data_a.tasks:
    tw = [w for w in data_a.eval_windows(4) if w[0] == t]
    for off in range(0, min(len(tw), 24), 8):
        sub = tw[off:off + 8]
        sub = sub + [sub[-1]] * (8 - len(sub))
        a_, b_ = obs_arrays(*data_a.batch(sub)), obs_arrays(*data_b.batch(sub))
        if any(not same(a_[k], b_[k]) for k in a_):
            ev_bad.append([t, off])
check('a5_evaluation_batches_identical', not ev_bad, {'mismatches': ev_bad})
del data_a

# ------------------------------------------------------------------------------------------------------- (c)
t0 = time.time()
data_p = v2.MTData(protocol, norms, tok, phase_input='events', sampling='proportional')
t_p = time.time() - t0
windows = {t: len(data_p.ids['train'][t]) for t in data_p.tasks}
total_w = sum(windows.values())
share = np.array([windows[t] / total_w for t in data_p.tasks])
N = 2_000_000
t0 = time.time()
draws = data_p.sample_windows(np.random.default_rng(0), N)
task_idx = {t: k for k, t in enumerate(data_p.tasks)}
counts = np.bincount([task_idx[w[0]] for w in draws], minlength=len(data_p.tasks))
chi = stats.chisquare(counts, share * N)
ep_p = {}
for t in data_p.tasks:
    eps = data_p.split[t]['train']
    w_e = np.array([len(data_p.items[t, e]['state']) - 15 for e in eps], dtype=np.float64)
    pos = {e: k for k, e in enumerate(eps)}
    c_e = np.bincount([pos[w[1]] for w in draws if w[0] == t], minlength=len(eps))
    r = stats.chisquare(c_e, w_e / w_e.sum() * c_e.sum())
    ep_p[t] = {'episodes': len(eps), 'chi2': float(r.statistic), 'p': float(r.pvalue)}
all_train = all(w in set(data_p.ids['train'][w[0]]) for w in draws[:200_000])
info_c = {'draws': N, 'train_windows': windows, 'total_windows': total_w,
          'weights': {t: float(w) for t, w in zip(data_p.tasks, data_p.weights)},
          'weights_equal_window_shares': bool(np.allclose(data_p.weights, share, rtol=0, atol=1e-15)),
          'empirical': {t: float(c / N) for t, c in zip(data_p.tasks, counts)},
          'max_abs_dev': float(np.abs(counts / N - share).max()),
          'task_chi2': float(chi.statistic), 'task_dof': len(share) - 1, 'task_p': float(chi.pvalue),
          'episode_chi2_per_task': ep_p, 'min_episode_p': min(v['p'] for v in ep_p.values()),
          'first_200k_draws_are_train_windows': all_train, 'seconds': round(time.time() - t0, 1)}
check('c1_proportional_task_frequencies_chi_square', info_c['weights_equal_window_shares'] and chi.pvalue > 1e-3
      and all_train, info_c)
check('c2_within_task_episode_frequencies_chi_square', info_c['min_episode_p'] > 1e-3 / len(ep_p),
      {'min_p': info_c['min_episode_p'], 'bonferroni_threshold': 1e-3 / len(ep_p)})
sqrt_w = np.sqrt([data_p.train_frames[t] for t in data_p.tasks])
check('c3_sqrt_weights_reference', same(data_b.weights, sqrt_w / sqrt_w.sum()),
      {'sqrt_weights': {t: float(w) for t, w in zip(data_b.tasks, data_b.weights)}})

# ------------------------------------------------------------------------------------------------------- (d)
q = data_p.q
per_task = {}
worst_any = 0
for t in data_p.tasks:
    best_len, best_state = -1, None
    for e in data_p.split[t]['train'] + data_p.split[t]['validation'] + data_p.split[t]['test']:
        item = data_b.items[t, e]                     # phase-free token lengths -> longest 18-value state of the task
        j = int(np.argmax(item['masks'].sum(1)))
        if item['masks'][j].sum() > best_len:
            best_len = int(item['masks'][j].sum())
            best_state = np.clip((item['state'][j] - q['state_center']) / q['state_scale'], -1, 1)
    worst = 0
    for since in range(0, 301):
        for rl in range(0, 5):
            for rb in range(0, 4):
                f = np.array([since / 300 * 2 - 1, rl / 4 * 2 - 1, rb / 3 * 2 - 1], dtype=np.float32)
                _, m = tok.tokenize(data_p.prompts[t], np.concatenate([best_state, f]))
                worst = max(worst, int(m.sum()))
    # absolute bound: every one of the 21 values at the bin whose number needs the most tokens
    bins = [-1 + (v + 0.5) * 2 / 256 for v in range(256)]
    absolute = max(int(tok.tokenize(data_p.prompts[t], np.full(21, x, np.float32))[1].sum()) for x in bins)
    rnd = np.random.default_rng(1)
    random_max = max(int(tok.tokenize(data_p.prompts[t], rnd.uniform(-1, 1, 21).astype(np.float32))[1].sum())
                     for _ in range(3000))
    per_task[t] = {'max_tokens_no_events_all_frames': data_b.max_tokens[t],
                   'max_tokens_events_all_frames': data_p.max_tokens[t],
                   'worst_reachable_counters_on_longest_state': worst,
                   'homogeneous_21_value_max': absolute, 'random_21_value_max_3000': random_max}
    worst_any = max(worst_any, worst, data_p.max_tokens[t])
check('d1_token_length_events_below_128', worst_any < 128 and all(v['max_tokens_events_all_frames'] < 128
                                                                   for v in per_task.values()),
      {'per_task': per_task, 'max_over_tasks': worst_any})
check('d2_absolute_bound_below_128', max(max(v['homogeneous_21_value_max'], v['random_21_value_max_3000'])
                                         for v in per_task.values()) < 128)
check('d3_events_state_layout', (data_p.state_dims, data_p.state_pad) == (21, 11))

summary = {'test': 'test_v2_data', 'train_mt_v2_sha256': hashlib.sha256((MT / 'train_mt_v2.py').read_bytes()).hexdigest(),
           'train_mt_sha256': hashlib.sha256((MT / 'train_mt.py').read_bytes()).hexdigest(),
           'mt_phase_sha256': hashlib.sha256((MT / 'mt_phase.py').read_bytes()).hexdigest(),
           'data_seconds': {'train_mt_none_sqrt': round(t_a, 1), 'v2_none_sqrt': round(t_b, 1),
                            'v2_events_proportional': round(t_p, 1)},
           'seconds': round(time.time() - t_start, 1), 'results': results, 'details': details,
           'all_passed': all(results.values())}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'test_v2_data.json').write_text(json.dumps(summary, indent=1, default=str))
print('SUMMARY', json.dumps({k: summary[k] for k in ('data_seconds', 'seconds', 'all_passed')}), flush=True)
sys.exit(0 if summary['all_passed'] else 1)
