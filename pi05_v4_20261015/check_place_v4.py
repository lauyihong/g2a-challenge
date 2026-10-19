"""CPU checks for comparison_pi05_v4_place.py (experiment E2, 2026-10-15). Exit code 0 only if every check passes.

1. Phase source: for every prepared Task3-2 episode, comparison/prepared/<ep>/phase.npy equals the raw HDF5
   sim/task_phase at source_indices, and all episodes carry the same sim.attrs phase_names.
2. Sanity table: per official phase, how many training windows contain it / start in it; placement windows and
   their sampling probability for a few W.
3. Parity: comparison_pi05_v3.main and comparison_pi05_v4_place.main (W = 1) are run on the CPU with the model,
   optimizer step, sampler and checkpoint writer replaced by stubs (no parameters are loaded, nothing is
   trained). The window indices each draws from the seeded numpy Generator and a SHA-256 of every batch handed
   to train_step must be identical, also with --transition-weight 2. With W = 3 the draws must differ and the
   share of placement windows among the drawn windows must match the logged sampling probability.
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
import comparison_pi05_v3 as v3
import comparison_pi05_v4_place as v4
from comparison_pi05 import Data, R, jax, nnx as real_nnx

OUT = Path(B) / 'evaluation/pi05_v4_20261015'
TMP = OUT / 'tmp'
STEPS = int(os.environ.get('PLACE_CHECK_STEPS', '300'))
WEIGHTED_STEPS = int(os.environ.get('PLACE_CHECK_WEIGHTED_STEPS', '1500'))
E1_ARGS = ['--peak-lr', '5e-6', '--warmup-steps', '100', '--phase-input', 'events', '--checkpoints', 'best_and_final',
           '--init-params', str(R / 'runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params'),
           '--deadline-utc', '2099-01-01T00:00:00+00:00']
results = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'jax_backend': jax.default_backend()}
assert jax.default_backend() == 'cpu'

# 1. phase source ------------------------------------------------------------------------------------------------
protocol = json.loads((R / 'data_protocol.json').read_text())
episodes = sorted(sum(protocol['split'].values(), []))
prepared = {e: np.load(R / 'prepared' / e / 'phase.npy') for e in episodes}
names, codes = v4.verified_phases(prepared, episodes)   # raises on any mismatch
place = [names.index('place'), names.index('release')]
segments = {}
for e in episodes:
    c = codes[e]
    starts = np.flatnonzero(np.diff(np.concatenate([[-1], c])) != 0)
    segments[e] = [names[c[s]] for s in starts]
seg_place = {e: sum(s == 'place' for s in v) for e, v in segments.items()}
seg_release = {e: sum(s == 'release' for s in v) for e, v in segments.items()}
results['phase_source'] = {
    'episodes_checked': len(episodes), 'phase_names': names, 'all_equal_to_hdf5_task_phase_at_source_indices': True,
    'place_segments_per_episode': {str(k): int(v) for k, v in zip(*np.unique(list(seg_place.values()), return_counts=True))},
    'release_segments_per_episode': {str(k): int(v) for k, v in zip(*np.unique(list(seg_release.values()), return_counts=True))},
    'frames_per_phase_10hz_train': {names[k]: int(sum((codes[e] == k).sum() for e in protocol['split']['train']))
                                    for k in range(len(names))},
}

# 2. sanity table ------------------------------------------------------------------------------------------------
data = Data()
train_ids = list(data.ids['train'])
contains, first = v4.phase_membership(train_ids, codes, len(names))
is_place = contains[:, place].any(1)
f = float(is_place.mean())
results['window_table'] = {
    'train_windows': len(train_ids), 'placement_windows': int(is_place.sum()), 'placement_fraction': f,
    'per_phase': {names[k]: {'windows_containing': int(contains[:, k].sum()), 'windows_starting_in': int((first == k).sum())}
                  for k in range(len(names))},
    'place_sampling_probability_by_W': {str(w): w * f / (w * f + 1 - f) for w in (1, 2, 3, 4, 5)},
    'validation_placement_windows': int(v4.phase_membership(data.eval_ids('validation'), codes, len(names))[0][:, place].any(1).sum()),
    'validation_eval_windows': len(data.eval_ids('validation')),
}

# 3. parity with stubs -------------------------------------------------------------------------------------------
LOG = []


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


BATCHES = []


class Train:
    @staticmethod
    def init_train_state(config, rng, mesh, resume=False):
        return State(), None

    @staticmethod
    def train_step(config, rng, state, batch):
        h = hashlib.sha256()
        for leaf in jax.tree.leaves(batch):
            a = np.asarray(leaf)
            h.update(str((a.dtype, a.shape)).encode())
            h.update(a.tobytes())
        BATCHES.append(h.hexdigest())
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
root = Path(tempfile.mkdtemp(prefix='place_check_', dir=TMP))
(root / 'runs').mkdir()
(root / 'data_protocol.sha256').symlink_to(R / 'data_protocol.sha256')
(root / 'prepared').symlink_to(R / 'prepared')
for mod in (v3, v4):
    mod.np, mod.jax, mod.nnx, mod.official_train, mod.ocp = NP(), JAX(), NNX(), Train(), OCP()
    mod.R, mod.Data = root, (lambda: data)


def run(mod, name, extra):
    LOG.clear()
    BATCHES.clear()
    sys.argv = ['x', '--name', name] + extra
    t = time.monotonic()
    mod.main()
    draws = [x[2] for x in LOG if x[1] == 42]
    assert all(x[1] == 42 for x in LOG), 'only the sampling generator should be drawn from'
    config = json.loads((root / 'runs' / name / 'config.json').read_text())
    rows = [json.loads(x) for x in (root / 'runs' / name / 'metrics.jsonl').read_text().splitlines()]
    return dict(kinds=sorted({x[0] for x in LOG}), draws=draws, batches=list(BATCHES), config=config, rows=rows,
                seconds=time.monotonic() - t)


def same_config(a, b):
    skip = {'name', 'native_config', 'code_sha256'}
    return sorted(k for k in a if k not in skip and a[k] != b.get(k))


def same_rows(a, b):
    skip = {'elapsed_seconds', 'device_memory'}
    return all(all(x[k] == y[k] for k in x if k not in skip) for x, y in zip(a, b)) and len(a) == len(b)


parity = {}
steps = ['--steps', str(STEPS)]
for label, extra in [('E1_settings', []), ('transition_weight_2', ['--transition-weight', '2'])]:
    a = run(v3, f'v3_{label}', steps + E1_ARGS + extra)
    b = run(v4, f'v4_{label}', steps + E1_ARGS + extra)
    flat_a, flat_b = np.asarray(a['draws']).ravel(), np.asarray(b['draws']).ravel()
    parity[label] = {
        'steps': STEPS, 'draw_kind_v3': a['kinds'], 'draw_kind_v4': b['kinds'],
        'sampled_ids_identical': a['draws'] == b['draws'] and len(a['draws']) == STEPS,
        'batches_identical': a['batches'] == b['batches'] and len(a['batches']) == STEPS,
        'sampled_ids_sha256': hashlib.sha256(flat_a.astype('<i8').tobytes()).hexdigest(),
        'sampled_ids_sha256_v4': hashlib.sha256(flat_b.astype('<i8').tobytes()).hexdigest(),
        'batch_digest_chain_sha256': hashlib.sha256(''.join(a['batches']).encode()).hexdigest(),
        'batch_digest_chain_sha256_v4': hashlib.sha256(''.join(b['batches']).encode()).hexdigest(),
        'config_keys_differing_from_v3': same_config(a['config'], b['config']),
        'v3_validation_keys_identical': same_rows(a['rows'], b['rows']),
        'v4_place_sampling_probability': b['config']['place_sampling_probability'],
        'first_step_windows': [train_ids[i] for i in a['draws'][0]],
        'seconds': [a['seconds'], b['seconds']],
    }
    if label == 'E1_settings':
        w1_draws = b['draws']
w3 = run(v4, 'v4_W3', ['--steps', str(WEIGHTED_STEPS), '--place-weight', '3'] + E1_ARGS)
ids = np.asarray(w3['draws']).ravel()
p = w3['config']['place_sampling_probability']
n = len(ids)
share = float(is_place[ids].mean())
parity['W3'] = {
    'steps': WEIGHTED_STEPS, 'draw_kind': w3['kinds'], 'drawn_windows': n,
    'drawn_placement_share': share, 'logged_place_sampling_probability': p,
    'expected_from_fraction': 3 * f / (3 * f + 1 - f),
    'z_score': (share - p) / np.sqrt(p * (1 - p) / n),
    'differs_from_W1': w3['draws'][:STEPS] != w1_draws[:WEIGHTED_STEPS],
    'config_place_fields': {k: w3['config'][k] for k in w3['config'] if k.startswith('place_') or k in (
        'expected_place_windows_per_batch', 'sampling', 'phase_window_counts', 'transition_sampling_probability')},
    'validation_place_keys': sorted(k for k in w3['rows'][-1] if k.startswith('place_')),
}
results['parity'] = parity
shutil.rmtree(root)
results['tmp_removed'] = not root.exists()

ok = (all(v['sampled_ids_identical'] and v['batches_identical'] and v['v3_validation_keys_identical']
          and v['config_keys_differing_from_v3'] == [] for k, v in parity.items() if k != 'W3')
      and abs(parity['W3']['z_score']) < 4 and parity['W3']['draw_kind'] == ['choice'] and parity['W3']['differs_from_W1']
      and abs(parity['W3']['logged_place_sampling_probability'] - parity['W3']['expected_from_fraction']) < 1e-9
      and parity['E1_settings']['draw_kind_v4'] == ['integers'])
results['passed'] = bool(ok)
(OUT / 'place_check.json').write_text(json.dumps(results, indent=2))
print('PLACE_CHECK', json.dumps({k: v for k, v in results.items() if k != 'parity'}), flush=True)
print('PLACE_PARITY', json.dumps(parity), flush=True)
sys.exit(0 if ok else 1)
