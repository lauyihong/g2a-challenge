"""ATT-census for one run (2026-10-19): per-layer attention mass of the 16 action-expert queries on each camera's
image tokens, the text tokens, the discretized-state tokens and the action tokens, at t=1 with zero noise (zero1),
on the 7 VALIDATION demonstrations (frozen frame list census_frames_val.json; diagnostics only, no training use).

Bit-equality evidence written to the result JSON (all must be bitwise identical, else exit 1):
  (a) every census batch: x_0 of zero1_census (patched, census computed and returned) == x_0 of the official
      pi0 sample_actions(num_steps=1, noise=0) traced WITHOUT the patch;
  (b) every census batch: same replica traced WITHOUT the patch (patch inactive) == (a)'s x_0;
  (c) first 2 batches: official sample_actions(num_steps=10, fixed key) traced inside vs outside patched();
  (d) first 2 batches: official sample_actions(num_steps=1, noise=0) traced inside vs outside patched().
Observations are built by the serving class V3Predictor.observation (recorded images, recorded 18-d state, the
event counters from the recorded commands before the frame, the training prompt). One GPU (run_census.sh: GPU4 after
GPU4_OPEN, memory fraction 0.25, no preallocation, under the shared gpu4.lock flock; E1/E3/E4 ran on GPU5 before the
18:15 UTC policy change). The persistent compilation cache is disabled
so nothing is written outside this directory. Output: results/census_<label>.npz and .json (+ .sha256).
"""
import os
import sys
import argparse
import hashlib
import json
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
sys.path.insert(0, str(HERE))
import pc_windows as W
W.install_test_guard()

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True)
ap.add_argument('--checkpoint', default='final', choices=['final', 'best'])
ap.add_argument('--label', required=True)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--limit-batches', type=int, default=0, help='smoke: only the first N batches (0 = all)')
args = ap.parse_args()
# GPU policy 2026-10-19 18:15 UTC: GPU5 hosts an official endpoint and is never used again; diagnostics run on GPU4
# only, once the main session has created GPU4_OPEN (run_census.sh also takes gpu4.lock). E1/E3/E4 were censused on
# GPU5 by the previous revision of this file, which differed only in this device check.
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '4', 'census runs on GPU4 only (GPU5 is an official endpoint)'
assert (B / 'evaluation/precision_20261019/GPU4_OPEN').exists(), 'GPU4 not opened by the main session'
assert os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE') == 'false'
assert float(os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION', '1')) <= 0.25

import numpy as np
from pi05_v3_policy import V3Predictor, R, M, PROMPT, jax
from flax import nnx          # the same flax nnx that comparison_pi05 / pi05_v2_policy use (pi05_v3_policy does not re-export it)
from pi05_v3_phase import episode_features
import jax.numpy as jnp
jax.config.update('jax_enable_compilation_cache', False)
import census_attention as CA

t_start = time.monotonic()
OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
frames_doc, frames_sha = W.read_with_sha(HERE / 'census_frames_val.json')
assert tuple(frames_doc['episodes']) == tuple(sorted(W.VALIDATION)) or set(frames_doc['episodes']) == set(W.VALIDATION)
# The frozen windows must still be what the data say.
for e in W.VALIDATION:
    win, _ = W.episode_windows(e, W.VALIDATION)
    assert win == frames_doc['episodes'][e]['windows'], f'census window drift in {e}'

p = V3Predictor(args.run, args.checkpoint)
assert p.phase_input == 'events' and p.state_mode == 'recorded'
try:
    from jax._src import compilation_cache as _cc
    cache_used = bool(_cc.is_cache_used(jax.devices()[0].client))
except Exception as exc:   # API drift: fall back to the config flag
    print('CACHE_CHECK_FALLBACK', repr(exc), flush=True)
    cache_used = bool(jax.config.jax_enable_compilation_cache)
assert not cache_used, 'persistent compilation cache must be off'
graph, params = p.graph, p.params
assert tuple(M.IMAGE_KEYS) == tuple(sorted(M.IMAGE_KEYS)), 'jit dict flattening would reorder the cameras'
CAMERA_OF_KEY = dict(zip(M.IMAGE_KEYS, p.protocol['cameras']))

# Frame list: unique (episode, frame) with class labels.
CLASSES = [f'{c}_{k}' for c in W.WINDOWS for k in (1, 2)] + ['timeline']
rows, labels = [], []
for ei, e in enumerate(W.VALIDATION):
    doc = frames_doc['episodes'][e]
    lab = {}
    for cls in CLASSES:
        for f in (doc['timeline'] if cls == 'timeline' else doc['windows'][cls]):
            lab.setdefault(int(f), set()).add(cls)
    for f in sorted(lab):
        rows.append((ei, f))
        labels.append(sum(1 << CLASSES.index(c) for c in lab[f]))
rows = np.asarray(rows, np.int64)
labels = np.asarray(labels, np.int64)
data = {}
for e in W.VALIDATION:
    acts = np.load(R / 'prepared' / e / 'actions.npy')
    data[e] = dict(images=np.load(R / 'prepared' / e / 'images.npy', mmap_mode='r'),
                   state=np.load(R / 'prepared' / e / 'state.npy'),
                   feats=episode_features(acts, p.q['action_scale'], p.phase_input))
    assert data[e]['state'].shape[1] == 18 and len(data[e]['feats']) == len(acts) + 1

zeros_noise = lambda b: jnp.zeros((b, 16, 32), jnp.float32)
KEY = jax.random.key(1234)


def merged():
    m = nnx.merge(graph, params)
    m.eval()
    return m


def _official1(prm, obs):
    m = nnx.merge(graph, prm); m.eval()
    return m.sample_actions(KEY, obs, num_steps=1, noise=zeros_noise(obs.state.shape[0]))


def _official10(prm, obs):
    m = nnx.merge(graph, prm); m.eval()
    return m.sample_actions(KEY, obs, num_steps=10)


def _replica(prm, obs):
    m = nnx.merge(graph, prm); m.eval()
    return CA.zero1_core(m, obs)[0]


def _census(prm, obs, onehot):
    m = nnx.merge(graph, prm); m.eval()
    return CA.zero1_census(m, obs, onehot)


official1 = jax.jit(_official1)               # always traced/called outside the patch
official10 = jax.jit(_official10)
replica_plain = jax.jit(_replica)
census_fn = jax.jit(_census)                  # always traced/called inside the patch
official1_p = jax.jit(lambda prm, obs: _official1(prm, obs))
official10_p = jax.jit(lambda prm, obs: _official10(prm, obs))


def bits_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


n = len(rows)
nb = (n + args.batch - 1) // args.batch
if args.limit_batches:
    nb = min(nb, args.limit_batches)
mass_all, x0_all, ngroups_state = [], [], set()
checks = {'a_census_vs_official_zero1': [0, 0], 'b_replica_patch_on_vs_off': [0, 0],
          'c_official_sample10_patch_on_vs_off': [0, 0], 'd_official_zero1_patch_on_vs_off': [0, 0]}
sanity = {'max_abs_mass_sum_minus_1': 0.0, 'max_pad_mass': 0.0, 'max_abs_x0': 0.0}
t_gpu = time.monotonic()
for bi in range(nb):
    sel = list(range(bi * args.batch, min(n, (bi + 1) * args.batch)))
    real = len(sel)
    sel = sel + [sel[-1]] * (args.batch - real)          # fixed batch shape (no retrace outside the patch)
    eps = [W.VALIDATION[rows[i, 0]] for i in sel]
    fr = [int(rows[i, 1]) for i in sel]
    images = np.stack([np.asarray(data[e]['images'][f]) for e, f in zip(eps, fr)])
    state = np.stack([data[e]['state'][f] for e, f in zip(eps, fr)]).astype(np.float32)
    feats = np.stack([data[e]['feats'][f] for e, f in zip(eps, fr)])
    ob_np = p.observation(images, state, None, feats)
    groups, nstate = CA.key_groups(p.tok, ob_np.tokenized_prompt, ob_np.tokenized_prompt_mask, 256, M.IMAGE_KEYS, 16)
    ngroups_state.add(nstate)
    onehot = np.eye(len(CA.GROUPS), dtype=np.float32)[groups]
    obs = jax.device_put(ob_np)
    x_off = np.asarray(official1(params, obs))
    x_rep = np.asarray(replica_plain(params, obs))
    with CA.patched():
        x_cen, mass, pmask = census_fn(params, obs, jnp.asarray(onehot))
        if bi < 2:
            x_off_p = np.asarray(official1_p(params, obs))
            s10_p = np.asarray(official10_p(params, obs))
    x_cen, mass = np.asarray(x_cen), np.asarray(mass)
    assert int(np.asarray(pmask).shape[1]) + 16 == groups.shape[1] == 3 * 256 + 128 + 16
    checks['a_census_vs_official_zero1'][bits_equal(x_cen, x_off)] += 1
    checks['b_replica_patch_on_vs_off'][bits_equal(x_cen, x_rep)] += 1
    if bi < 2:
        s10 = np.asarray(official10(params, obs))
        checks['c_official_sample10_patch_on_vs_off'][bits_equal(s10, s10_p)] += 1
        checks['d_official_zero1_patch_on_vs_off'][bits_equal(x_off, x_off_p)] += 1
    sums = mass.sum(-1)
    sanity['max_abs_mass_sum_minus_1'] = max(sanity['max_abs_mass_sum_minus_1'], float(np.abs(sums - 1).max()))
    sanity['max_pad_mass'] = max(sanity['max_pad_mass'], float(mass[..., CA.GROUPS.index('pad')].max()))
    sanity['max_abs_x0'] = max(sanity['max_abs_x0'], float(np.abs(x_cen).max()))
    mass_all.append(np.transpose(mass, (1, 0, 2, 3))[:real])   # [b, L, heads, G]
    x0_all.append(x_cen[:real, :, :18])
    if bi % 25 == 0:
        print('BATCH', bi, nb, json.dumps({k: v for k, v in checks.items()}), flush=True)
gpu_seconds = time.monotonic() - t_gpu
mass_all = np.concatenate(mass_all).astype(np.float32)
x0_all = np.concatenate(x0_all).astype(np.float32)
m = len(mass_all)
rows, labels = rows[:m], labels[:m]
all_equal = all(v[0] == 0 and v[1] > 0 for v in checks.values())

# Summary: mean over frames of each class, per layer (mean over heads).
def class_mean(cls_list):
    sel = np.zeros(m, bool)
    for c in cls_list:
        sel |= (labels >> CLASSES.index(c)) & 1 == 1
    if not sel.any():
        return None, 0
    return mass_all[sel].mean(axis=(0, 2)), int(sel.sum())        # [L, G]

summary = {}
for name, cls_list in {**{c: [c] for c in CLASSES},
                       'approach': ['approach_1', 'approach_2'], 'transport': ['transport_1', 'transport_2'],
                       'place': ['place_1', 'place_2']}.items():
    lg, cnt = class_mean(cls_list)
    if lg is None:
        continue
    cam = lg[:, list(CA.CAMERA_GROUPS)].sum(1)
    prefix = lg[:, [CA.GROUPS.index(g) for g in CA.GROUPS if g not in ('action', 'pad')]].sum(1)
    summary[name] = {'frames': cnt,
                     'layer_mean': {g: float(lg[:, j].mean()) for j, g in enumerate(CA.GROUPS)},
                     'camera_share_layer_mean': float(cam.mean()),
                     'camera_share_of_prefix_layer_mean': float((cam / prefix).mean()),
                     'camera_share_per_layer': [float(x) for x in cam]}

stem = f'census_{args.label}'
np.savez_compressed(OUT / f'{stem}.npz', mass=mass_all, x0_zero1_norm=x0_all, episode_index=rows[:, 0], frame=rows[:, 1],
                    label_bits=labels, classes=np.array(CLASSES), groups=np.array(CA.GROUPS),
                    episodes=np.array(W.VALIDATION))
npz_sha = W.sha256_file(OUT / f'{stem}.npz')
pathlib.Path(OUT / f'{stem}.npz.sha256').write_text(f'{npz_sha}  {stem}.npz\n')
result = {
    'label': args.label, 'run': args.run, 'checkpoint': args.checkpoint, 'step': p.step,
    'checkpoint_path': str(p.checkpoint), 'frames': m, 'batches': nb, 'batch_size': args.batch,
    'limit_batches': args.limit_batches,
    'operating_point': 'zero1: t=1, x_1 = 0, one Euler step (sample_actions num_steps=1, noise=0)',
    'bit_equality': {k: {'equal_batches': v[1], 'unequal_batches': v[0]} for k, v in checks.items()},
    'bit_equality_all_passed': bool(all_equal), 'sanity': sanity, 'state_tokens_per_sample': sorted(ngroups_state),
    'cameras': CAMERA_OF_KEY, 'groups': list(CA.GROUPS), 'classes': CLASSES, 'summary': summary,
    'frames_manifest_sha256': frames_sha, 'npz_sha256': npz_sha,
    'code_sha256': {f: W.sha256_file(HERE / f) for f in ('run_census.py', 'census_attention.py', 'pc_windows.py')},
    'gemma_attention_call_sha256': CA.ORIGINAL_CALL_SHA256, 'gemma_py_sha256': CA.GEMMA_SHA256,
    'prompt': PROMPT, 'persistent_compilation_cache_used': cache_used, 'jax': jax.__version__,
    'device': str(jax.devices()[0]), 'gpu_loop_seconds': gpu_seconds, 'wall_seconds': time.monotonic() - t_start,
    'test_guard': W.guard_status(),
}
sha = W.write_with_sha(OUT / f'{stem}.json', result)
print('CENSUS_DONE', args.label, json.dumps({'bit_equality': result['bit_equality'], 'sanity': sanity,
      'approach': summary.get('approach', {}).get('camera_share_layer_mean'),
      'place': summary.get('place', {}).get('camera_share_layer_mean'), 'json_sha256': sha}), flush=True)
sys.exit(0 if all_equal else 1)
