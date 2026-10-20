"""CPU checks for the E6 data and trainer wrapper (2026-10-19). Exit code 0 only if every check passes.

1. Normalization: E1's pi_normalization.npz equals, bit for bit, the train-only 1%/99% quantiles recomputed (same code
   as comparison_pi05.Data) from the ORIGINAL comparison/prepared train split; it also equals G42's. So a data object
   that pins it and loads train+validation only is E1's data object for every train/validation window.
2. Dataset: for every relabelled episode, actions/state equal the original except actions/state[:, 8:15] in rows with
   delta_q10 != 0, where the difference equals delta_q10; MANIFEST.sha256 re-verifies (every file, symlinks followed).
3. Parity with stubs (same technique as pi05_v5_20261017/check_placeloss_v5.py): comparison_pi05_v3.main with E1's
   arguments on the E1 reference data (original prepared, pinned E1 normalization) and train_e6.main (the real
   RelabelData loader on prepared_relabel_v6) are run on the CPU with the model, train step and checkpoint writer
   replaced by stubs (no parameters loaded, nothing trained). Required: identical window draws; per batch identical
   images, image masks and events features; actions/state identical outside the relabel frames and differing inside
   them by exactly delta_q / scale; tokenized prompts identical for every window whose state frame is outside the
   relabel rows; first batch reported window by window; config.json carries the E1 recipe plus the 'e6' block.
No test-split file is opened (audit hook raises). Temporary run directories are removed.
  usage: JAX_PLATFORMS=cpu python -u check_e6.py [--steps 300]
"""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import train_e6 as w   # installs the test-split audit hook
import comparison_pi05_v3 as v3
from comparison_pi05 import jax, nnx as real_nnx

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=300)
cli = ap.parse_args()
OUT = Path(HERE)
TMP = OUT / 'scratch'
results = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'jax_backend': jax.default_backend(), 'steps': cli.steps}
assert jax.default_backend() == 'cpu'
C = w.C
split = w._protocol()['split']

# 1. normalization ----------------------------------------------------------------------------------------------
st = np.concatenate([np.load(C / 'prepared' / e / 'state.npy', mmap_mode='r') for e in split['train']])
ac = np.concatenate([np.load(C / 'prepared' / e / 'actions.npy', mmap_mode='r') for e in split['train']])
recomputed = {}
for name, arr in [('state', st), ('action', ac)]:
    lo, hi = np.quantile(arr, [.01, .99], axis=0).astype('float32')
    recomputed[name + '_center'] = (lo + hi) / 2
    recomputed[name + '_scale'] = np.maximum((hi - lo) / 2, 1e-3)
e1q = w.pinned_q()
g42q = dict(np.load(C / 'runs/pi05v3_G_events_s42_20261014/pi_normalization.npz'))
results['normalization'] = {
    'e1_equals_train_quantiles_of_original_prepared': all(np.array_equal(e1q[k], recomputed[k]) for k in w.Q_KEYS),
    'e1_equals_g42': all(np.array_equal(e1q[k], g42q[k]) for k in w.Q_KEYS),
    'e1_sha256': w.sha256_file(w.E1_NORM)}

# 2. dataset ----------------------------------------------------------------------------------------------------
R6 = w.RELABEL
ds = {'episodes': 0, 'max_abs_err_vs_dq': 0.0, 'untouched_identical': True, 'relabel_rows': 0}
dq10 = {}
for sub, eps in (('train', split['train']), ('validation_eval', split['validation'])):
    for e in eps:
        d = np.load(R6 / 'relabel' / sub / e / 'delta_q10.npy')
        dq10[e] = d
        rows = np.abs(d).max(1) > 0
        ds['relabel_rows'] += int(rows.sum())
        for name in ('actions', 'state'):
            new = np.load(R6 / sub / e / f'{name}.npy')
            old = np.load(C / 'prepared' / e / f'{name}.npy')
            keep = np.r_[0:8, 15:18]
            ds['untouched_identical'] &= bool(np.array_equal(new[:, keep], old[:, keep]) and np.array_equal(new[~rows], old[~rows]))
            ds['max_abs_err_vs_dq'] = max(ds['max_abs_err_vs_dq'], float(np.abs(new[:, 8:15].astype(np.float64) - old[:, 8:15] - d).max()))
        ds['episodes'] += 1
bad = []
for line in (R6 / 'MANIFEST.sha256').read_text().splitlines():
    digest, rel = line.split('  ', 1)
    if w.sha256_file(R6 / rel) != digest:
        bad.append(rel)
ds['manifest_entries'] = len((R6 / 'MANIFEST.sha256').read_text().splitlines())
ds['manifest_mismatches'] = bad
ds['manifest_sha256'] = w.sha256_file(R6 / 'MANIFEST.sha256')
results['dataset'] = ds

# 3. parity with stubs ------------------------------------------------------------------------------------------
LOG, BATCHES, CALLED = [], [], []


class Rec:
    def __init__(self, g, seed):
        self.g, self.seed = g, seed

    def integers(self, *a, **k):
        out = self.g.integers(*a, **k)
        LOG.append(('integers', self.seed, np.asarray(out).tolist()))
        return out

    def choice(self, *a, **k):
        out = self.g.choice(*a, **k)
        LOG.append(('choice', self.seed, np.asarray(out).tolist()))
        return out

    def __getattr__(self, k):
        return getattr(self.g, k)


class NPRandom:
    def default_rng(self, seed=None):
        return Rec(np.random.default_rng(seed), seed)

    def __getattr__(self, k):
        return getattr(np.random, k)


class NP:
    random = NPRandom()

    def __getattr__(self, k):
        return getattr(np, k)


class JAX:
    @staticmethod
    def jit(fun=None, **kwargs):
        return fun

    @staticmethod
    def device_put(x, *a, **k):
        return x

    def __getattr__(self, k):
        return getattr(jax, k)


class Params:
    size = 3_400_000_000

    def filter(self, *a):
        return self

    def to_pure_dict(self):
        return {}


class State:
    params, ema_params, model_def = Params(), None, None


class Model:
    def eval(self):
        pass

    def sample_actions(self, rng, observation, num_steps=10):
        return np.zeros((np.asarray(observation.state).shape[0], 16, 32), np.float32)


class NNX:
    @staticmethod
    def merge(*a):
        return Model()

    def __getattr__(self, k):
        return getattr(real_nnx, k)


def arrays(batch):
    ob, act = batch
    return {'images': {k: np.asarray(v) for k, v in ob.images.items()}, 'image_masks': {k: np.asarray(v) for k, v in ob.image_masks.items()},
            'state': np.asarray(ob.state), 'tokens': np.asarray(ob.tokenized_prompt), 'token_masks': np.asarray(ob.tokenized_prompt_mask),
            'actions': np.asarray(act)}


class Train:
    @staticmethod
    def init_train_state(config, rng, mesh, resume=False):
        return State(), None

    @staticmethod
    def train_step(config, rng, state, batch):
        CALLED.append('official')
        BATCHES.append(arrays(batch))
        return state, {'loss': 0.5, 'grad_norm': 1.0}


class Checkpointer:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def save(self, path, tree):
        Path(path).mkdir(parents=True, exist_ok=True)


class OCP:
    PyTreeCheckpointer = Checkpointer


TMP.mkdir(parents=True, exist_ok=True)
root = Path(tempfile.mkdtemp(prefix='e6_check_', dir=TMP))
(root / 'runs').mkdir()
(root / 'data_protocol.sha256').symlink_to(C / 'data_protocol.sha256')
v3.np, v3.jax, v3.nnx, v3.official_train, v3.ocp, v3.R = NP(), JAX(), NNX(), Train(), OCP(), root
deadline = '2099-01-01T00:00:00+00:00'


def collect(name):
    assert all(x[1] == 42 for x in LOG), 'only the sampling generator should be drawn from'
    out = dict(draws=[x[2] for x in LOG], batches=list(BATCHES), called=sorted(set(CALLED)),
               config=json.loads((root / 'runs' / name / 'config.json').read_text()))
    LOG.clear(), BATCHES.clear(), CALLED.clear()
    return out


t0 = time.monotonic()
# E6 through the real wrapper (RelabelData on prepared_relabel_v6, relabelled validation copy)
w.main(['--name', 'e6', '--deadline-utc', deadline, '--runs-root', str(root), '--smoke-steps', str(cli.steps)])
e6 = collect('e6')
# E1 reference: unmodified comparison_pi05_v3.main, E1 arguments, original prepared data with E1's normalization
ref_data = w.RelabelData(train_root=C / 'prepared', validation_root=C / 'prepared')
v3.Data = lambda: ref_data
recipe = list(w.E1_RECIPE)
recipe[recipe.index('--steps') + 1] = str(cli.steps)
sys.argv = ['comparison_pi05_v3.py', '--name', 'e1ref', '--deadline-utc', deadline] + recipe
v3.main()
e1 = collect('e1ref')
seconds = time.monotonic() - t0

# window-level expectations
train_ids = [(e, i) for e in split['train'] for i in range(len(np.load(C / 'prepared' / e / 'state.npy', mmap_mode='r')) - 15)]
assert len(train_ids) == len(ref_data.ids['train']) and train_ids == ref_data.ids['train']
q = w.pinned_q()
active = ref_data.norm['active']
stats = dict(windows=0, windows_touching_relabel=0, state_rows_relabelled=0, token_rows_changed=0,
             token_changes_outside_relabel_state_rows=0, max_err_action_diff_vs_dq=0.0, max_err_state_diff_vs_dq=0.0,
             images_identical=True, image_masks_identical=True, events_features_identical=True,
             actions_identical_outside_relabel=True, state_identical_outside_relabel=True, padding_identical=True)
first = []
for step, (b6, b1, draw) in enumerate(zip(e6['batches'], e1['batches'], e1['draws'])):
    stats['images_identical'] &= all(np.array_equal(b6['images'][k], b1['images'][k]) for k in b1['images'])
    stats['image_masks_identical'] &= all(np.array_equal(b6['image_masks'][k], b1['image_masks'][k]) for k in b1['image_masks'])
    stats['events_features_identical'] &= bool(np.array_equal(b6['state'][:, 18:20], b1['state'][:, 18:20]))
    stats['padding_identical'] &= bool(np.array_equal(b6['state'][:, 20:], b1['state'][:, 20:]) and np.array_equal(b6['actions'][:, :, 18:], b1['actions'][:, :, 18:]))
    for row, idx in enumerate(draw):
        e, i = train_ids[idx]
        d = dq10[e]
        sd = d[i]                               # state frame
        ad = d[i:i + 16]                        # 16 action frames
        touch = bool(np.abs(d[i:i + 16]).max() > 0)
        stats['windows'] += 1
        stats['windows_touching_relabel'] += touch
        # state: normalized and clipped, first 18 dims
        exp_s = np.clip((ref_data.items[e]['state'][i] - q['state_center']) / q['state_scale'], -1, 1)
        new_raw = ref_data.items[e]['state'][i].astype(np.float64).copy()
        new_raw[8:15] += sd
        exp_s6 = np.clip((new_raw.astype(np.float32) - q['state_center']) / q['state_scale'], -1, 1)
        if np.abs(sd).max() > 0:
            stats['state_rows_relabelled'] += 1
            stats['max_err_state_diff_vs_dq'] = max(stats['max_err_state_diff_vs_dq'], float(np.abs((b6['state'][row, :18] - b1['state'][row, :18]) - (exp_s6 - exp_s)).max()))
            stats['token_rows_changed'] += int(not np.array_equal(b6['tokens'][row], b1['tokens'][row]))
        else:
            ok = np.array_equal(b6['state'][row], b1['state'][row])
            stats['state_identical_outside_relabel'] &= bool(ok)
            same_tok = np.array_equal(b6['tokens'][row], b1['tokens'][row]) and np.array_equal(b6['token_masks'][row], b1['token_masks'][row])
            stats['token_changes_outside_relabel_state_rows'] += int(not same_tok)
        # actions: normalized, inactive dims zeroed
        diff = b6['actions'][row, :, :18].astype(np.float64) - b1['actions'][row, :, :18]
        rows_t = np.abs(ad).max(1) > 0
        expect = np.zeros((16, 18))
        expect[:, 8:15] = ad / q['action_scale'][8:15]
        expect[:, ~active] = 0
        stats['max_err_action_diff_vs_dq'] = max(stats['max_err_action_diff_vs_dq'], float(np.abs(diff - expect).max()))
        stats['actions_identical_outside_relabel'] &= bool(np.array_equal(b6['actions'][row][~rows_t], b1['actions'][row][~rows_t]))
        if step == 0:
            first.append({'episode': e, 'frame': i, 'touches_relabel_frames': touch, 'relabelled_action_frames': int(rows_t.sum()),
                          'state_frame_relabelled': bool(np.abs(sd).max() > 0),
                          'state_equal': bool(np.array_equal(b6['state'][row], b1['state'][row])),
                          'tokens_equal': bool(np.array_equal(b6['tokens'][row], b1['tokens'][row])),
                          'actions_equal': bool(np.array_equal(b6['actions'][row], b1['actions'][row])),
                          'images_equal': all(np.array_equal(b6['images'][k][row], b1['images'][k][row]) for k in b1['images'])})
cfg6, cfg1 = e6['config'], e1['config']
config_diff = sorted(k for k in cfg1 if k not in {'name', 'native_config'} and cfg1[k] != cfg6.get(k))
results['parity'] = {
    'steps': cli.steps, 'seconds': seconds,
    'draws_identical': e6['draws'] == e1['draws'] and len(e1['draws']) == cli.steps,
    'batches': [len(e6['batches']), len(e1['batches'])],
    'train_step_called': [e6['called'], e1['called']],
    **stats,
    'first_batch': first,
    'first_batch_identical_outside_relabel_windows': all(f['state_equal'] and f['tokens_equal'] and f['actions_equal'] and f['images_equal']
                                                       for f in first if not f['touches_relabel_frames']),
    'first_batch_windows_touching_relabel': sum(f['touches_relabel_frames'] for f in first),
    'config_keys_differing_from_e1ref': config_diff,
    'e6_block': cfg6.get('e6'),
    'e6_config_recipe_equals_E1_run_config': {k: cfg6[k] == json.loads((w.E1_RUN / 'config.json').read_text())[k] for k in w.E1_KEYS if k != 'steps'},
}
shutil.rmtree(root)
results['tmp_removed'] = not root.exists()
p, n, d = results['parity'], results['normalization'], results['dataset']
ok = (n['e1_equals_train_quantiles_of_original_prepared'] and n['e1_equals_g42']
      and d['episodes'] == 47 and d['untouched_identical'] and d['max_abs_err_vs_dq'] < 1e-6 and not d['manifest_mismatches']
      and p['draws_identical'] and p['batches'] == [cli.steps, cli.steps] and p['train_step_called'] == [['official'], ['official']]
      and p['images_identical'] and p['image_masks_identical'] and p['events_features_identical'] and p['padding_identical']
      and p['actions_identical_outside_relabel'] and p['state_identical_outside_relabel']
      and p['token_changes_outside_relabel_state_rows'] == 0 and p['max_err_action_diff_vs_dq'] < 1e-4 and p['max_err_state_diff_vs_dq'] < 1e-5
      and p['first_batch_identical_outside_relabel_windows'] and p['config_keys_differing_from_e1ref'] == []
      and p['e6_block'] is not None and all(p['e6_config_recipe_equals_E1_run_config'].values()) and results['tmp_removed'])
results['passed'] = bool(ok)
(OUT / 'e6_check.json').write_text(json.dumps(results, indent=1, default=str))
print('E6_CHECK', json.dumps({k: v for k, v in results.items() if k != 'parity'}, default=str), flush=True)
print('E6_PARITY', json.dumps({k: v for k, v in p.items() if k not in ('first_batch', 'e6_block')}, default=str), flush=True)
sys.exit(0 if ok else 1)
