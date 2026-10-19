"""CPU checks for comparison_pi05_v5_placeloss.py (experiment E4, 2026-10-17). Exit code 0 only if every check passes.

1. Loss arithmetic: weighted_mean with all-ones weights is bit-identical to jnp.mean (openpi's loss), and with real
   weights equals the explicit sum(w * l) / (B * H).
2. Weight table: for every training window the per-step weights equal W where phase.npy (verified against the HDF5
   sim/task_phase) puts the target frame in place/release, else 1, divided by c; the uniform-sampling mean of the
   normalized weights is 1.
3. Parity: comparison_pi05_v4_place.main (E1 settings, W = 1) and comparison_pi05_v5_placeloss.main are run on the
   CPU with the model, optimizer step, sampler and checkpoint writer replaced by stubs (no parameters are loaded,
   nothing is trained). With --place-loss-weight 1 the window draws and a SHA-256 of every batch must be identical to
   v4 and the unmodified openpi train_step must be the one called. With --place-loss-weight 3 the draws and batches
   must still be identical to v4 (E1's batches), weighted_train_step must be the one called, and the weights handed
   to it must equal the table rows of the drawn windows.
Runs only on the CPU (JAX_PLATFORMS=cpu, no CUDA device visible); temporary run directories are removed.
"""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
B = '/nvme4/tower-challenge-training'
sys.path.insert(0, B)
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import comparison_pi05_v4_place as v4
import comparison_pi05_v5_placeloss as v5
from comparison_pi05 import Data, R, jax, nnx as real_nnx

OUT = Path(B) / 'evaluation/pi05_v5_20261017'
TMP = OUT / 'tmp'
STEPS = int(os.environ.get('PLACELOSS_CHECK_STEPS', '300'))
W = 3.0
E1_ARGS = ['--peak-lr', '5e-6', '--warmup-steps', '100', '--phase-input', 'events', '--checkpoints', 'best_and_final',
           '--init-params', str(R / 'runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params'),
           '--deadline-utc', '2099-01-01T00:00:00+00:00']
results = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'jax_backend': jax.default_backend()}
assert jax.default_backend() == 'cpu'

# 1. loss arithmetic ---------------------------------------------------------------------------------------------
rng = np.random.default_rng(0)
chunked = jnp.asarray(rng.random((8, 16)), jnp.float32)
w = jnp.asarray(rng.choice([1.0, W], size=(8, 16)) / 1.4, jnp.float32)
results['loss_arithmetic'] = {
    'ones_equals_jnp_mean': bool(v5.weighted_mean(chunked, jnp.ones_like(chunked)) == jnp.mean(chunked)),
    'weighted_abs_diff': float(abs(v5.weighted_mean(chunked, w) - np.sum(np.asarray(w, np.float64) * np.asarray(chunked, np.float64)) / 128)),
}

# 2. weight table ------------------------------------------------------------------------------------------------
protocol = json.loads((R / 'data_protocol.json').read_text())
episodes = sorted(sum(protocol['split'].values(), []))
names, codes = v4.verified_phases({e: np.load(R / 'prepared' / e / 'phase.npy') for e in episodes}, episodes)
place = [names.index('place'), names.index('release')]
data = Data()
train_ids = list(data.ids['train'])
n_of = {e: len(item['state']) for e, item in data.items.items()}
inside = np.zeros((len(train_ids), 16), bool)
for row, (e, i) in enumerate(train_ids):   # independent of window_phase_codes: explicit loop with the held last frame
    for t in range(16):
        inside[row, t] = codes[e][min(i + t, n_of[e] - 1)] in place
share = float(inside.mean())
c = 1 + (W - 1) * share
table = np.where(inside, W, 1.0) / c
results['weight_table'] = {
    'train_windows': len(train_ids), 'step_share_place_release': share, 'expected_c': c,
    'expected_weight_share': W * share / c, 'windows_with_any_weighted_step': int(inside.any(1).sum()),
    'uniform_mean_of_normalized_weights': float(table.mean()),
}

# 3. parity with stubs -------------------------------------------------------------------------------------------
LOG, BATCHES, WEIGHTS, CALLED = [], [], [], []


class Rec:
    """Seeded numpy Generator that records every integers/choice draw."""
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


def digest(batch):
    h = hashlib.sha256()
    for leaf in jax.tree.leaves(batch):
        a = np.asarray(leaf)
        h.update(str((a.dtype, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class Train:
    @staticmethod
    def init_train_state(config, rng, mesh, resume=False):
        return State(), None

    @staticmethod
    def train_step(config, rng, state, batch):
        CALLED.append('official')
        BATCHES.append(digest(batch))
        return state, {'loss': 0.5, 'grad_norm': 1.0}


def weighted_stub(config, rng, state, batch, weights):
    CALLED.append('weighted')
    BATCHES.append(digest(batch))
    WEIGHTS.append(np.asarray(weights))
    return state, {'loss': 0.5, 'grad_norm': 1.0, 'unweighted_loss': 0.5}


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
root = Path(tempfile.mkdtemp(prefix='placeloss_check_', dir=TMP))
(root / 'runs').mkdir()
(root / 'data_protocol.sha256').symlink_to(R / 'data_protocol.sha256')
(root / 'prepared').symlink_to(R / 'prepared')
for mod in (v4, v5):
    mod.np, mod.jax, mod.nnx, mod.official_train, mod.ocp = NP(), JAX(), NNX(), Train(), OCP()
    mod.R, mod.Data = root, (lambda: data)
v5.weighted_train_step = weighted_stub


def run(mod, name, extra):
    LOG.clear(), BATCHES.clear(), WEIGHTS.clear(), CALLED.clear()
    sys.argv = ['x', '--name', name] + extra
    t = time.monotonic()
    mod.main()
    assert all(x[1] == 42 for x in LOG), 'only the sampling generator should be drawn from'
    config = json.loads((root / 'runs' / name / 'config.json').read_text())
    return dict(kinds=sorted({x[0] for x in LOG}), draws=[x[2] for x in LOG], batches=list(BATCHES),
                weights=list(WEIGHTS), called=sorted(set(CALLED)), config=config, seconds=time.monotonic() - t)


steps = ['--steps', str(STEPS)]
base = run(v4, 'v4_E1', steps + E1_ARGS)
one = run(v5, 'v5_W1', steps + E1_ARGS)
three = run(v5, 'v5_W3', steps + E1_ARGS + ['--place-loss-weight', str(W)])
drawn = np.asarray(three['draws'])
given = np.stack(three['weights']) if three['weights'] else np.zeros((0, 8, 16))
extra_keys = {k for k in three['config'] if k not in base['config']}
results['parity'] = {
    'steps': STEPS, 'draw_kinds': [base['kinds'], one['kinds'], three['kinds']],
    'train_step_called': {'v4': base['called'], 'v5_W1': one['called'], 'v5_W3': three['called']},
    'W1_draws_identical_to_v4': one['draws'] == base['draws'] and len(base['draws']) == STEPS,
    'W1_batches_identical_to_v4': one['batches'] == base['batches'] and len(base['batches']) == STEPS,
    'W3_draws_identical_to_v4': three['draws'] == base['draws'],
    'W3_batches_identical_to_v4': three['batches'] == base['batches'],
    'W3_weights_equal_table_max_abs': float(np.abs(given - table[drawn]).max()) if len(given) == STEPS else None,
    'W3_drawn_mean_weight': float(given.mean()) if len(given) else None,
    'W3_config_c': three['config']['place_loss_normalizer_c'], 'expected_c': c,
    'W3_config_step_share': three['config']['place_loss_step_share'],
    'W3_config_loss_fields': {k: three['config'][k] for k in sorted(extra_keys)},
    'W1_config_keys_differing_from_v4': sorted(k for k in base['config']
                                               if k not in {'name', 'native_config', 'code_sha256', 'parent_trainer_sha256'}
                                               and base['config'][k] != one['config'].get(k)),
    'seconds': [base['seconds'], one['seconds'], three['seconds']],
}
shutil.rmtree(root)
results['tmp_removed'] = not root.exists()

p = results['parity']
ok = (results['loss_arithmetic']['ones_equals_jnp_mean'] and results['loss_arithmetic']['weighted_abs_diff'] < 1e-6
      and abs(results['weight_table']['uniform_mean_of_normalized_weights'] - 1) < 1e-9
      and p['draw_kinds'] == [['integers']] * 3
      and p['train_step_called'] == {'v4': ['official'], 'v5_W1': ['official'], 'v5_W3': ['weighted']}
      and p['W1_draws_identical_to_v4'] and p['W1_batches_identical_to_v4']
      and p['W3_draws_identical_to_v4'] and p['W3_batches_identical_to_v4']
      and p['W3_weights_equal_table_max_abs'] is not None and p['W3_weights_equal_table_max_abs'] < 1e-6
      and abs(p['W3_config_c'] - c) < 1e-9 and abs(p['W3_config_step_share'] - share) < 1e-12
      and p['W1_config_keys_differing_from_v4'] == [])
results['passed'] = bool(ok)
(OUT / 'placeloss_check.json').write_text(json.dumps(results, indent=2))
print('PLACELOSS_CHECK', json.dumps(results), flush=True)
sys.exit(0 if ok else 1)
