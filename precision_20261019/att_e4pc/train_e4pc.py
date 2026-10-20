"""E4-PC (2026-10-19): E4's per-step loss weighting with the W=3 mask moved to the PRE-CONVERGENCE frames.

This file wraps comparison_pi05_v5_placeloss.py (E4; imported, never edited, sha256 pinned) and changes exactly one
thing: the boolean [windows, 16] mask that E4 builds with steps_in_phases() (target frame in place/release). E4-PC
uses instead the pre-convergence frames of BOTH blocks, frozen in e4pc_windows_train.json (train split only):
  approach_k   t_grasp_k   - 4.5 .. - 2.5 s   (k = 1, 2; t_grasp = last HDF5 'grasp_center_verified' of the block)
  transport_k  t_release_k - 7.5 .. - 5.5 s   (t_release = last HDF5 'released' of the block)
--pc-anchor obs (default): every one of the 16 target steps of a window whose OBSERVATION frame i is a
  pre-convergence frame gets W (the image there carries mm information the state does not; the chunk it predicts
  runs into the convergence). --pc-anchor target: step t gets W if target frame i+t is pre-convergence (E4's rule).
Everything else is E4's main(): same sampler and batches as E1 (uniform integers draw, data seed = --seed), the
normaliser c = expected weight of one (window, step) so the loss scale is E1's, weighted_train_step for W != 1 and
the unmodified openpi train_step for W == 1, the same evaluation, checkpoints and run layout (comparison/runs/NAME).
Two additions around it, both bit-neutral for the batches: comparison_pi05.Data is replaced by a copy that never
opens test-split files (the test guard raises on any attempt), and config.json gains an 'e4pc' block (mask
definition, manifest sha256, mask statistics, this file's sha256).

--smoke-steps N (smoke only; GPU4 after the main session created GPU4_OPEN, GPU policy of 2026-10-19 18:15 UTC; GPU5
is an official endpoint and is never used again): the run directory goes under --smoke-root and main() is stopped
before step N+1 (no evaluation, no checkpoint). Two kinds:
  forward-only (default; memory fraction <= 0.25): the openpi train step is replaced by a stand-in that computes the
    step's loss (same rng, same params, same batch) without gradients or optimizer. It is a different XLA program, so
    the 2026-10-19 GPU5 runs matched E1's step-1 loss only to 8.8e-7 relative (--smoke-no-callback drops the host
    callback that materialises the chunked loss; same result).
  --smoke-real (memory fraction <= 0.9; ~53 GB peak, E1 metrics.jsonl device_memory): E4's real path, i.e. the
    unmodified openpi init_train_state and train_step (W == 1) or E4's weighted_train_step (W != 1) with the real
    optimizer, only redirected to the smoke root. Steps 1 and 2 are compared bitwise with E1 (W == 1: train_loss and
    grad_norm) or E4 (--e4-original-mask, W == 3: train_loss, unweighted loss, grad_norm, batch weight); for the E4-PC
    mask the step-1 unweighted loss is compared with E1's.
With W == 1 the step-1 loss is compared with E1's recorded step-1 train_loss; with --e4-original-mask and W == 3 with
E4's step-1 losses. The smoke report also checks bitwise: batch weights / c (vs E4), normaliser arrays (vs E1 and
E4), settings (vs E1), and the mask statistics against the CPU test (results/test_cpu.json).
"""
import argparse
import dataclasses
import functools
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
sys.path.insert(0, str(HERE))
import pc_windows as W
W.install_test_guard()

E4_SHA256 = '63bc85602e1f706db6897e5e2cf9c8d92ce9695fe881c184f2e4487f614098bc'   # = E4 run config code_sha256
E1_RUN = 'pi05v3_G_events_s42_cont7500_lr5e6_20261015'
E4_RUN = 'pi05v5_G_events_placeloss3_s42_cont7500_lr5e6_20261017'

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument('--pc-anchor', choices=['obs', 'target'], default='obs')
pre.add_argument('--pc-windows', default=str(HERE / 'e4pc_windows_train.json'))
pre.add_argument('--smoke-steps', type=int, default=0)
pre.add_argument('--smoke-root', default=None)
pre.add_argument('--smoke-report', default=None)
pre.add_argument('--e4-original-mask', action='store_true', help='smoke only: keep E4 place/release mask (harness check)')
pre.add_argument('--smoke-no-callback', action='store_true',
                 help='smoke only: forward-only step WITHOUT the host callback (bitwise attempt vs E1/E4; no host recomputation)')
pre.add_argument('--smoke-real', action='store_true',
                 help='smoke only: real optimizer path (unmodified train steps), redirected to the smoke root')
MINE, REST = pre.parse_known_args()
SMOKE = MINE.smoke_steps > 0
assert not MINE.e4_original_mask or SMOKE, '--e4-original-mask is a smoke-only harness check'
assert not MINE.smoke_no_callback or SMOKE, '--smoke-no-callback is smoke-only'
assert not MINE.smoke_real or SMOKE, '--smoke-real is smoke-only'
assert not (MINE.smoke_real and MINE.smoke_no_callback), '--smoke-real has no callback anyway'
if SMOKE:
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '4' and os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE') == 'false', \
        'smokes run on GPU4 only (GPU5 is an official endpoint), without preallocation'
    assert (B / 'evaluation/precision_20261019/GPU4_OPEN').exists(), 'GPU4 not opened by the main session'
    assert float(os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION', '1')) <= (0.9 if MINE.smoke_real else 0.25)
    assert MINE.smoke_root and pathlib.Path(MINE.smoke_root).resolve().is_relative_to(HERE)
    assert 1 <= MINE.smoke_steps <= 2, 'progress.jsonl logs steps 1 and 2 only'
else:
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('0', '1', '3', '4'), \
        'real E4-PC runs use one of GPU0/1/3/4 (run_e4pc.sh; GPU2 may belong to another project, GPU5-7 are endpoints)'

assert hashlib.sha256((B / 'comparison_pi05_v5_placeloss.py').read_bytes()).hexdigest() == E4_SHA256, 'E4 trainer changed'
import numpy as np
import comparison_pi05 as CP
import comparison_pi05_v5_placeloss as E4

# ---- arguments forwarded to E4's main (checked here, parsed again by E4) ----
chk = argparse.ArgumentParser(add_help=False)
chk.add_argument('--name', required=True)
chk.add_argument('--place-loss-weight', type=float, required=True)
chk.add_argument('--place-weight', type=float, default=1.0)
chk.add_argument('--phase-input', default='none')
chk.add_argument('--state-mode', default='recorded')
chk.add_argument('--pad-end', type=int, default=0)
FWD, _ = chk.parse_known_args(REST)
assert FWD.place_weight == 1, 'E4-PC weights the loss only; sampling stays E1'
assert FWD.phase_input == 'events' and FWD.state_mode == 'recorded' and FWD.pad_end == 0, 'E1/E4 settings required'


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


# ---- frozen pre-convergence windows (train split only), re-derived from the data and compared ----
DOC, DOC_SHA = W.read_with_sha(MINE.pc_windows)
assert set(DOC['episodes']) == set(W.TRAIN), 'manifest must cover exactly the train split'
PC = {}
for e in W.TRAIN:
    win, ev = W.episode_windows(e, W.TRAIN)
    assert win == DOC['episodes'][e]['windows'], f'E4-PC window drift in {e}'
    f = np.zeros(ev['n_frames'], bool)
    for cls in W.PRE_CONVERGENCE:
        for k in (1, 2):
            f[win[f'{cls}_{k}']] = True
    PC[e] = f
INFO = {}


def pc_steps_in_phases(ids, codes, loss_codes):
    """Replacement for E4.steps_in_phases: [len(ids), 16] bool E4-PC mask (codes/loss_codes only for the overlap stat)."""
    mask = np.zeros((len(ids), 16), bool)
    for r, (e, i) in enumerate(ids):
        pf = PC[e]
        if MINE.pc_anchor == 'obs':
            mask[r, :] = pf[min(i, len(pf) - 1)]
        else:
            mask[r] = pf[np.minimum(np.arange(i, i + 16), len(pf) - 1)]
    e4_mask = _E4_STEPS(ids, codes, loss_codes)
    INFO.update({'train_windows': len(ids), 'windows_with_weighted_steps': int(mask.any(1).sum()),
                 'weighted_step_fraction_uniform': float(mask.mean()),
                 'overlap_with_e4_place_release_steps': int((mask & e4_mask).sum()),
                 'e4_place_release_step_fraction_uniform': float(e4_mask.mean())})
    INFO['ids'] = list(ids)
    INFO['mask'] = mask
    INFO['e4_mask'] = e4_mask
    print('E4PC_MASK', json.dumps({k: v for k, v in INFO.items() if k not in PRIVATE}), flush=True)
    return mask if not MINE.e4_original_mask else e4_mask


PRIVATE = ('ids', 'mask', 'e4_mask')


_E4_STEPS = E4.steps_in_phases
E4.steps_in_phases = pc_steps_in_phases


class TrainValData(CP.Data):
    """comparison_pi05.Data.__init__ restricted to split['train'] + split['validation'] (same arrays, same train-only
    normaliser, same tokens); the test split is never listed, so never opened. batch/eval_ids are inherited."""

    def __init__(self):
        R = CP.R
        self.protocol = json.loads((R / 'data_protocol.json').read_text())
        self.norm = dict(np.load(R / 'norms.npz'))
        keep = self.protocol['split']['train'] + self.protocol['split']['validation']
        assert not set(keep) & W.TEST
        self.items = {e: {k: np.load(R / 'prepared' / e / (k + '.npy'), mmap_mode='r')
                          for k in ['images', 'state', 'actions', 'phase']} for e in keep}
        self.ids = {s: [(e, i) for e in self.protocol['split'][s] for i in range(len(self.items[e]['state']) - 15)]
                    for s in ('train', 'validation')}
        st = np.concatenate([self.items[e]['state'] for e in self.protocol['split']['train']])
        ac = np.concatenate([self.items[e]['actions'] for e in self.protocol['split']['train']])
        self.q = {}
        for name, arr in [('state', st), ('action', ac)]:
            lo, hi = np.quantile(arr, [.01, .99], axis=0).astype('float32')
            self.q[name + '_center'] = (lo + hi) / 2
            self.q[name + '_scale'] = np.maximum((hi - lo) / 2, 1e-3)
        tokpath = pathlib.Path(os.environ['OPENPI_DATA_HOME']) / 'big_vision/paligemma_tokenizer.model'
        assert tokpath.exists(), 'tokenizer must already be cached (no download)'
        self.tokenizer_sha = hashlib.sha256(tokpath.read_bytes()).hexdigest()
        tok = CP.tokenizer.PaligemmaTokenizer(max_len=128)
        maxlen = 0
        for e, item in self.items.items():
            states = np.clip((item['state'] - self.q['state_center']) / self.q['state_scale'], -1, 1)
            tokens, masks = zip(*(tok.tokenize(CP.PROMPT, s) for s in states))
            item['tokens'] = np.array(tokens, dtype=np.int32)
            item['masks'] = np.array(masks, dtype=bool)
            maxlen = max(maxlen, int(item['masks'].sum(1).max()))
        assert maxlen < 128, 'Prompt/state truncation; increase max_token_len before training'
        print('DATA_READY_MAX_TOKENS', maxlen, '(train+validation only)', flush=True)


E4.Data = TrainValData

E4PC_RULE = (f"E4-PC: w[b, t] = W if ({'observation frame i' if MINE.pc_anchor == 'obs' else 'target frame i+t'}) is a "
             'pre-convergence frame (approach_k: t_grasp_k-4.5..-2.5 s, transport_k: t_release_k-7.5..-5.5 s, k=1,2; '
             'e4pc_windows_train.json), else 1; step loss = mean(w * chunked_loss) / c (c as in E4)')
_E4_WRITE_JSON = E4.write_json


def write_json(path, value):
    if pathlib.Path(path).name == 'config.json':
        value = dict(value)
        value['trainer'] = 'train_e4pc.py wrapping comparison_pi05_v5_placeloss.main (E4 code unmodified)'
        value['code_sha256'] = {**value['code_sha256'], 'train_e4pc.py': sha(__file__), 'pc_windows.py': sha(HERE / 'pc_windows.py')}
        if not MINE.e4_original_mask:
            value['place_loss_phase_codes'] = None
            value['place_loss_phases'] = 'unused by E4-PC (mask from e4pc_windows_train.json)'
            value['place_loss_rule'] = E4PC_RULE
        value['data_class'] = 'train_e4pc.TrainValData (train+validation only; test split never opened)'
        value['e4pc'] = {
            'anchor': MINE.pc_anchor, 'windows_manifest': str(pathlib.Path(MINE.pc_windows).resolve()),
            'windows_manifest_sha256': DOC_SHA, 'definition': DOC['definition'], 'anchors': DOC['anchors'],
            'mask_stats': {k: v for k, v in INFO.items() if k not in PRIVATE},
            'e4_original_mask_harness_check': MINE.e4_original_mask,
            'smoke_forward_only': SMOKE,
        }
    return _E4_WRITE_JSON(path, value)


E4.write_json = write_json

# ---------------- smoke-only stand-ins (forward-only loss; never used by a real run) ----------------
CAPTURED = []
PROXY = [None]


class SmokeStop(Exception):
    pass


def _install_smoke():
    import flax.struct
    import jax
    import jax.numpy as jnp
    from flax import nnx
    jax.config.update('jax_enable_compilation_cache', False)
    OT = E4.official_train
    REAL_STEPS = (E4.weighted_train_step, OT.train_step)     # the functions E4.main jits on its real path

    @flax.struct.dataclass
    class SmokeState:
        step: jax.Array
        params: nnx.State
        model_def: nnx.GraphDef = flax.struct.field(pytree_node=False)
        ema_params: object = None

    def init_train_state(config, init_rng, mesh, *, resume):
        assert not resume
        rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        model_shape = nnx.eval_shape(config.model.create, jax.random.key(0))
        _, state_shape = nnx.split(model_shape)
        partial = OT._load_weights_and_validate(config.weight_loader, state_shape.to_pure_dict())
        model = config.model.load(partial, remove_extra_params=False)
        del partial
        graphdef, params = nnx.split(model)
        params = jax.device_put(params, rep)
        return SmokeState(step=jnp.asarray(0, jnp.int32), params=params, model_def=graphdef), rep

    def _record(step, chunked):
        CAPTURED.append((int(step), np.asarray(chunked, dtype=np.float32)))

    def _maybe_record(step, chunked):
        if not MINE.smoke_no_callback:          # trace-time switch: the no-callback program has no host callback
            jax.debug.callback(_record, step, chunked)

    def smoke_train_step(config, rng, state, batch):
        """openpi train_step's forward: same merge/train()/fold_in/compute_loss/mean; no gradient, no update."""
        model = nnx.merge(state.model_def, state.params)
        model.train()
        train_rng = jax.random.fold_in(rng, state.step)
        observation, actions = batch
        chunked_loss = model.compute_loss(train_rng, observation, actions, train=True)
        _maybe_record(state.step, chunked_loss)
        return state.replace(step=state.step + 1), {'loss': jnp.mean(chunked_loss), 'grad_norm': jnp.zeros((), jnp.float32)}

    def smoke_weighted_train_step(config, rng, state, batch, weights):
        """E4 weighted_train_step's forward (weighted_mean and the unweighted mean of the same chunked loss)."""
        model = nnx.merge(state.model_def, state.params)
        model.train()
        train_rng = jax.random.fold_in(rng, state.step)
        observation, actions = batch
        chunked_loss = model.compute_loss(train_rng, observation, actions, train=True)
        _maybe_record(state.step, chunked_loss)
        return state.replace(step=state.step + 1), {'loss': E4.weighted_mean(chunked_loss, weights),
                                                   'grad_norm': jnp.zeros((), jnp.float32),
                                                   'unweighted_loss': jnp.mean(chunked_loss)}

    step_funcs = REAL_STEPS if MINE.smoke_real else (smoke_train_step, smoke_weighted_train_step)

    class JaxProxy:
        """E4's module-level 'jax': forwards everything; jit() of the (smoke or real) train step stops main() before
        step N+1, i.e. before any evaluation or checkpoint."""
        def __init__(self, real, limit):
            self._real, self._limit, self.calls, self.wrapped = real, limit, 0, []

        def __getattr__(self, name):
            return getattr(self._real, name)

        def jit(self, fun, *a, **k):
            compiled = self._real.jit(fun, *a, **k)
            if not any(getattr(fun, 'func', None) is f for f in step_funcs):
                return compiled
            self.wrapped.append(getattr(fun.func, '__qualname__', '?'))

            def counted(*args):
                self.calls += 1
                if self.calls > self._limit:
                    raise SmokeStop()
                return compiled(*args)
            return counted

    import types
    if not MINE.smoke_real:
        E4.official_train = types.SimpleNamespace(init_train_state=init_train_state, train_step=smoke_train_step)
        E4.weighted_train_step = smoke_weighted_train_step
    E4.jax = PROXY[0] = JaxProxy(jax, MINE.smoke_steps)
    root = pathlib.Path(MINE.smoke_root).resolve()
    (root / 'runs').mkdir(parents=True, exist_ok=True)
    for link, target in (('prepared', CP.R / 'prepared'), ('data_protocol.sha256', CP.R / 'data_protocol.sha256')):
        if not (root / link).exists():
            (root / link).symlink_to(target)
    E4.R = root                  # run dir, jax-cache path and disk check go under the smoke root
    return root


def smoke_report(root):
    run = root / 'runs' / FWD.name
    cfg = json.loads((run / 'config.json').read_text())
    rows = [json.loads(x) for x in (run / 'progress.jsonl').read_text().splitlines()]
    e1 = json.loads((CP.R / 'runs' / E1_RUN / 'progress.jsonl').read_text().splitlines()[0])
    e4 = json.loads((CP.R / 'runs' / E4_RUN / 'progress.jsonl').read_text().splitlines()[0])
    e4cfg = json.loads((CP.R / 'runs' / E4_RUN / 'config.json').read_text())
    # Replicate E4 main's draws (uniform integers, data seed) and its per-step weights to recompute the loss on host.
    import jax
    jax.effects_barrier()
    CAPTURED.sort(key=lambda x: x[0])
    host_cb = not (MINE.smoke_no_callback or MINE.smoke_real)
    if not host_cb:
        assert not CAPTURED
    else:
        assert [s for s, _ in CAPTURED] == list(range(MINE.smoke_steps)), [s for s, _ in CAPTURED]
    ids = INFO['ids']
    mask = INFO['e4_mask'] if MINE.e4_original_mask else INFO['mask']
    w = FWD.place_loss_weight
    raw = np.where(mask, w, 1.0)
    c = float(raw.mean(1).mean())                      # uniform sampling: weights = 1/len(ids)
    step_w = (raw / c).astype(np.float32)
    seed = cfg['seed']
    rng = np.random.default_rng(seed)
    checks = []
    for k in range(MINE.smoke_steps):
        drawn = rng.integers(len(ids), size=cfg['batch_size'])
        row = rows[k]
        assert row['step'] == k + 1
        chk = {'step': k + 1, 'logged_train_loss': row['train_loss'],
               'logged_unweighted': row.get('unweighted_train_loss'),
               'batch_mean_loss_weight': row.get('batch_mean_loss_weight'),
               'host_batch_mean_loss_weight': float(step_w[drawn].mean()),
               'weighted_rows_in_batch': int(mask[drawn].any(1).sum()),
               'drawn_windows': [[e, int(i)] for e, i in (ids[j] for j in drawn)]}
        if host_cb:
            chunked = CAPTURED[k][1]
            chk['host_weighted_loss_f64'] = float(np.mean(step_w[drawn].astype(np.float64) * chunked.astype(np.float64)))
            chk['host_unweighted_loss_f64'] = float(np.mean(chunked.astype(np.float64)))
        checks.append(chk)
    first = checks[0]
    unweighted1 = first['logged_unweighted'] if first['logged_unweighted'] is not None else first['logged_train_loss']
    # Inputs other than the batch: normaliser arrays and the settings must be E1's (and E4's) exactly.
    e1_run, e4_run = CP.R / 'runs' / E1_RUN, CP.R / 'runs' / E4_RUN
    e1cfg = json.loads((e1_run / 'config.json').read_text())
    mine_q = dict(np.load(run / 'pi_normalization.npz'))
    norm_eq = {}
    for label, other in (('E1', e1_run), ('E4', e4_run)):
        q = dict(np.load(other / 'pi_normalization.npz'))
        norm_eq[label] = bool(set(q) == set(mine_q) and all(
            q[k].dtype == mine_q[k].dtype and q[k].shape == mine_q[k].shape and q[k].tobytes() == mine_q[k].tobytes() for k in q))
    same_keys = ('seed', 'batch_size', 'steps', 'peak_lr', 'warmup_steps', 'ema', 'state_mode', 'state_noise', 'phase_input',
                 'transition_weight', 'pad_end', 'init_params', 'params', 'prompt', 'protocol_sha', 'tokenizer_sha256',
                 'phase_constants', 'train_windows', 'eval_every', 'cameras', 'jax')
    settings = {k: [cfg.get(k), e1cfg.get(k)] for k in same_keys}
    out = {
        'mode': {'place_loss_weight': w, 'anchor': MINE.pc_anchor, 'e4_original_mask': MINE.e4_original_mask,
                 'forward_only_stand_in': not MINE.smoke_real, 'real_optimizer_path': MINE.smoke_real,
                 'host_callback': host_cb, 'steps': len(checks),
                 'jitted_train_step': PROXY[0].wrapped if PROXY[0] else None,
                 'train_step_calls_incl_stop': PROXY[0].calls if PROXY[0] else None,
                 'device': str(jax.devices()[0]), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                 'mem_fraction': os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),
                 'xla_flags': os.environ.get('XLA_FLAGS')},
        'normaliser_arrays_bitwise_equal': norm_eq,
        'settings_vs_E1': settings, 'settings_equal_E1': all(a == b for a, b in settings.values()),
        'config_place_loss': {k: cfg.get(k) for k in ('place_loss_normalizer_c', 'place_loss_step_share',
                                                      'place_loss_weight_share', 'place_loss_windows_with_any_weighted_step',
                                                      'train_step', 'sampling', 'train_windows')},
        'host_normalizer_c': c, 'host_step_share': float(mask.mean()),
        'e4pc_block': cfg.get('e4pc'),
        'steps': checks,
        'E1_step1_train_loss': e1['train_loss'], 'E4_step1': {k: e4.get(k) for k in ('train_loss', 'unweighted_train_loss', 'batch_mean_loss_weight')},
        'E4_config_c': e4cfg['place_loss_normalizer_c'],
        'step1_unweighted_equals_E1_bitwise': unweighted1 == e1['train_loss'],
        'step1_unweighted_rel_diff_to_E1': abs(unweighted1 - e1['train_loss']) / e1['train_loss'],
    }
    if w != 1 and 'host_weighted_loss_f64' in first:
        out['step1_weighted_host_rel_diff'] = abs(first['logged_train_loss'] - first['host_weighted_loss_f64']) / first['host_weighted_loss_f64']
    if MINE.e4_original_mask:
        out['step1_equals_E4_bitwise'] = {'train_loss': first['logged_train_loss'] == e4['train_loss'],
                                          'unweighted': first['logged_unweighted'] == e4['unweighted_train_loss'],
                                          'batch_mean_loss_weight': first['batch_mean_loss_weight'] == e4['batch_mean_loss_weight'],
                                          'c': cfg['place_loss_normalizer_c'] == e4cfg['place_loss_normalizer_c']}
    # Per-step bitwise comparison with the recorded E1 / E4 progress rows (steps 1..N; grad_norm is meaningful only
    # on the real path, where the forward-only stand-in logs 0).
    e1_rows = [json.loads(x) for x in (e1_run / 'progress.jsonl').read_text().splitlines()[:len(rows)]]
    e4_rows = [json.loads(x) for x in (e4_run / 'progress.jsonl').read_text().splitlines()[:len(rows)]]
    out['per_step_vs_E1'] = [{'step': a['step'], 'train_loss': [a['train_loss'], b['train_loss']],
                              'train_loss_bitwise': a['train_loss'] == b['train_loss'],
                              'unweighted_bitwise': a.get('unweighted_train_loss', a['train_loss']) == b['train_loss'],
                              'grad_norm': [a['grad_norm'], b['grad_norm']], 'grad_norm_bitwise': a['grad_norm'] == b['grad_norm']}
                             for a, b in zip(rows, e1_rows)]
    out['per_step_vs_E4'] = [{'step': a['step'], 'train_loss_bitwise': a['train_loss'] == b['train_loss'],
                              'unweighted_bitwise': a.get('unweighted_train_loss') == b.get('unweighted_train_loss'),
                              'batch_mean_loss_weight_bitwise': a.get('batch_mean_loss_weight') == b.get('batch_mean_loss_weight'),
                              'grad_norm_bitwise': a['grad_norm'] == b['grad_norm']}
                             for a, b in zip(rows, e4_rows)]
    # Mask statistics against the CPU test (anchor obs, W = 3), and the host recomputation of the batch weights.
    cpu = json.loads((HERE / 'results' / 'test_cpu.json').read_text())['mask']['obs']
    out['mask_vs_cpu_test'] = {'config_c': cfg['place_loss_normalizer_c'], 'cpu_c_W3': cpu['c_W3'],
                               'config_step_share': cfg['place_loss_step_share'], 'cpu_step_share': cpu['step_share'],
                               'config_weight_share': cfg['place_loss_weight_share'], 'cpu_weight_share_W3': cpu['weight_share_W3'],
                               'config_windows_with_weighted_steps': cfg['place_loss_windows_with_any_weighted_step'],
                               'cpu_windows_with_weighted_steps': cpu['windows_with_weighted_steps']}
    host_bw = [(c_['batch_mean_loss_weight'], c_['host_batch_mean_loss_weight']) for c_ in checks]
    out['batch_weight_host_equal'] = all(a is None or a == b for a, b in host_bw)
    # Verdicts (the pass criteria of each mode).
    if MINE.smoke_real:
        if w == 1:
            ok = all(s['train_loss_bitwise'] and s['grad_norm_bitwise'] for s in out['per_step_vs_E1'])
            out['verdict'] = {'criterion': 'W=1 real path: steps 1..N train_loss AND grad_norm bitwise equal to E1',
                              'passed': bool(ok and out['normaliser_arrays_bitwise_equal']['E1'] and out['settings_equal_E1'])}
        elif MINE.e4_original_mask:
            ok = all(all(v for k, v in s.items() if k != 'step') for s in out['per_step_vs_E4'])
            out['verdict'] = {'criterion': 'E4 mask, W=3 real path: steps 1..N weighted+unweighted loss, batch weight, '
                                           'grad_norm bitwise equal to E4; c equal to E4',
                              'passed': bool(ok and all(out['step1_equals_E4_bitwise'].values()))}
        else:
            mk = out['mask_vs_cpu_test']
            # c and the weight share are sums in a different order than the CPU test (2026-10-19 GPU5 smoke: c differs
            # by 2.4e-15), so they are compared to 1e-12 relative; the step share and the window count exactly.
            rel = lambda a, b: abs(a - b) / abs(b)
            mask_ok = (rel(mk['config_c'], mk['cpu_c_W3']) < 1e-12 and mk['config_step_share'] == mk['cpu_step_share']
                       and rel(mk['config_weight_share'], mk['cpu_weight_share_W3']) < 1e-12
                       and mk['config_windows_with_weighted_steps'] == mk['cpu_windows_with_weighted_steps'])
            out['verdict'] = {'criterion': 'E4-PC mask, W=3 real path: step-1 unweighted loss bitwise equal to E1; mask '
                                           'c / step share / weight share / window count equal to the CPU test; batch '
                                           'weights equal to the host recomputation',
                              'mask_equal_cpu_test': bool(mask_ok),
                              'passed': bool(mask_ok and out['per_step_vs_E1'][0]['unweighted_bitwise']
                                             and out['batch_weight_host_equal'])}
    out['code_sha256'] = {'train_e4pc.py': sha(__file__), 'pc_windows.py': sha(HERE / 'pc_windows.py')}
    out['test_guard'] = W.guard_status()
    return out


def main():
    sys.argv = [sys.argv[0]] + REST
    if not SMOKE:
        E4.main()
        return
    root = _install_smoke()
    try:
        E4.main()
        raise RuntimeError('smoke did not stop (fewer steps than --smoke-steps?)')
    except SmokeStop:
        pass
    report = smoke_report(root)
    dest = pathlib.Path(MINE.smoke_report or (root / f'smoke_{FWD.name}.json'))
    digest = W.write_with_sha(dest, report)
    print('E4PC_SMOKE', json.dumps({k: report[k] for k in report if k.startswith('step1') or k == 'verdict'}), digest,
          flush=True)
    if MINE.smoke_real and not report['verdict']['passed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
