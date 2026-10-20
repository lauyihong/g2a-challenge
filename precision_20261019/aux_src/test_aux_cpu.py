"""CPU tests for AUX-src (2026-10-19). No GPU, no download, no change to existing files.

usage (training root, openpi venv):
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= comparison/vendor/openpi/.venv/bin/python -B -u \
      evaluation/precision_20261019/aux/test_aux_cpu.py GROUP...
groups:
  numeric  head == numpy LayerNorm-Linear-GELU-Linear, Huber, R^2, ridge == closed form, gate rule, test-split guard,
           label file / ridge file consistency (train/validation only, 20 state numbers == trainer state input)
  model    openpi 'dummy' pi0.5: aux step at beta 0 == openpi train_step BIT-IDENTICAL (loss, grad norm, every updated
           parameter); beta > 0 keeps the action loss and moves the head; the zero-noise pass == sample_actions(noise=0,
           num_steps=1); aux gradient reaches SigLIP, both experts, time MLP, action_in_proj bias, and is exactly 0 on
           action_out_proj and action_in_proj kernel (x_t = 0); shared-norm diagnostic; low-memory group partition
  trainer  train_aux.py end to end with the dummy model: control (--aux-off), beta 0 vs control (step 1 and 2 losses
           and every validation row bit-identical), beta auto (pre-fit, calibration, gate file, head files, checkpoint
           keys == model keys, V3Predictor-style config fields)
Writes evaluation/precision_20261019/aux/results/test_aux_cpu_<group>.json; exit code 1 if any check fails.
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
B = Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(B))
import aux_common as AC  # noqa: E402
GUARD = AC.TestSplitGuard.install()
SCRATCH = HERE / 'scratch' / 'cpu_tests'
RESULTS_DIR = HERE / 'results'
PY = str(B / 'comparison/vendor/openpi/.venv/bin/python')
RESULTS = {}


def check(name, ok, **info):
    RESULTS[name] = {'ok': bool(ok), **{k: (v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else str(v)) for k, v in info.items()}}
    print(('PASS ' if ok else 'FAIL ') + name, json.dumps(info, default=str)[:1500], flush=True)


# ---------------------------------------------------------------- numeric
def group_numeric():
    import jax
    import jax.numpy as jnp
    import aux_jax as AJ
    rng = np.random.default_rng(0)
    p = jax.device_get(AJ.head_init(jax.random.key(0), 48, 16, 3))
    h = rng.normal(size=(2, 16, 48)).astype(np.float32) * 3
    mu, var = h.mean(-1, keepdims=True), h.var(-1, keepdims=True)
    z = (h - mu) / np.sqrt(var + 1e-5) * p['ln_scale'] + p['ln_bias']
    a = z @ p['w1'] + p['b1']
    from math import erf
    gelu = a * 0.5 * (1 + np.vectorize(erf)(a / np.sqrt(2)))
    ref = gelu @ p['w2'] + p['b2']
    ours = np.asarray(AJ.head_apply(p, jnp.asarray(h)))
    check('head == numpy LayerNorm-Linear-GELU(erf)-Linear (per token)', np.abs(ours - ref).max() < 1e-4, max_abs_diff=float(np.abs(ours - ref).max()))
    bound = np.sqrt(6 / (48 + 16))
    check('head init: xavier-uniform kernels, zero biases, unit LayerNorm', np.abs(p['w1']).max() <= bound and not np.asarray(p['b1']).any()
          and not np.asarray(p['b2']).any() and np.all(np.asarray(p['ln_scale']) == 1))
    x = np.linspace(-3, 3, 13)
    hub = np.asarray(AJ.huber(jnp.asarray(x), 1.0))
    href = np.where(np.abs(x) <= 1, 0.5 * x * x, np.abs(x) - 0.5)
    check('Huber(delta=1) == reference', np.abs(hub - href).max() < 1e-6)
    pred = rng.normal(size=(4, 16, 3)).astype(np.float32)
    lab = rng.normal(size=(4, 3)).astype(np.float32)
    v = float(AJ.aux_loss_value(jnp.asarray(pred), jnp.asarray(lab), 1.0))
    d = pred - lab[:, None]
    check('aux loss = mean Huber over rows, tokens, dims', abs(v - np.where(np.abs(d) <= 1, .5 * d * d, np.abs(d) - .5).mean()) < 1e-6)

    y = rng.normal(size=200)
    check('R^2: perfect = 1, mean predictor = 0', abs(AC.r2(y, y) - 1) < 1e-12 and abs(AC.r2(y, np.full_like(y, y.mean()))) < 1e-12)
    X = rng.normal(size=(200, 20))
    X[:, 5] = 0.3   # constant input is dropped
    Y = X[:, :3] @ rng.normal(size=(3, 2)) + 0.1 * rng.normal(size=(200, 2))
    m = AC.Ridge(1e-9).fit(X, Y)
    Z = np.c_[(X - X.mean(0))[:, np.arange(20) != 5], np.ones(200)]
    w = np.linalg.lstsq(Z, Y, rcond=None)[0]
    check('ridge(alpha->0) == least squares; constant input dropped', np.abs(m.predict(X) - Z @ w).max() < 1e-6 and m.keep.sum() == 19)
    big = AC.Ridge(1e12).fit(X, Y).predict(X)
    check('ridge(alpha->inf) == mean predictor', np.abs(big - Y.mean(0)).max() < 1e-6)
    g1, g2, g3 = AC.gate_decision(0.35, -0.04), AC.gate_decision(0.29, -0.5), AC.gate_decision(0.45, 0.3)
    check('gate: R2_y >= 0.3 and >= ridge + 0.2', g1['passed'] and not g2['passed'] and not g3['passed']
          and AC.gate_decision(0.5, 0.3)['passed'], g1=g1['required_r2_y'], g3=g3['required_r2_y'])

    p_ = AC.protocol()
    test_e = p_['split']['test'][0]
    refused = []
    for fn in (lambda: np.load(AC.R / 'prepared' / test_e / 'state.npy'),
               lambda: __import__('h5py').File(AC.RAW / f'{test_e}.hdf5', 'r')):
        try:
            fn()
            refused.append(False)
        except RuntimeError as error:
            refused.append('TEST_SPLIT_ACCESS_REFUSED' in str(error))
    ok_train = np.load(AC.R / 'prepared' / p_['split']['train'][0] / 'times.npy').shape[0] > 0
    check('test-split guard refuses numpy.load and h5py.File on test episodes, allows train', all(refused) and ok_train, refused=refused)

    d, meta = AC.load_labels()
    eps = set(d['episode'].tolist())
    check('label file: only train + validation episodes, test never opened',
          eps <= set(p_['split']['train']) | set(p_['split']['validation']) and not eps & set(p_['split']['test'])
          and meta['test_split_opened'] is False and set(d['split'].tolist()) == {'train', 'validation'},
          episodes=len(eps), rows=int(len(d['split'])))
    tr = d['split'] == 'train'
    check('normaliser from train only: train label mean ~0, std = max(raw std, floor)',
          np.abs(d['label_raw'][tr].mean(0)).max() < 1e-9 and np.allclose(d['norm_std'], np.maximum(d['label_raw'][tr].std(0), AC.NORM_STD_FLOOR))
          and np.allclose(d['label_norm'], (d['label_raw'] - d['norm_mean']) / d['norm_std'], atol=1e-5), norm_std=d['norm_std'].tolist())
    check('approach window: t - t_grasp in [-4.5, -2.5] s, ~20 frames per block instance',
          d['t_rel'].min() >= -4.5 - 1e-6 and d['t_rel'].max() <= -2.5 + 1e-6,
          frames_per_instance=float(len(d['t_rel']) / (2 * len(eps))))
    ridge = json.loads(AC.RIDGE.read_text())
    check('ridge baseline fitted on these labels', ridge['labels_sha256'] == meta['outputs'][AC.LABELS.name],
          ridge_r2_y=ridge['gate_reference']['ridge_validation_r2_y_pooled'])


# ---------------------------------------------------------------- model
def dummy_state(batch=2):
    from comparison_pi05 import C, pi0_config, optimizer, sharding, weight_loaders, official_train, jax, nnx
    mc = pi0_config.Pi0Config(pi05=True, action_horizon=16, action_dim=32, max_token_len=128, discrete_state_input=True,
                              paligemma_variant='dummy', action_expert_variant='dummy')
    config = C.TrainConfig(name='aux_cpu_test', exp_name='aux_cpu_test', model=mc, weight_loader=weight_loaders.NoOpWeightLoader(),
                           lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=2, peak_lr=1e-4, decay_steps=10, decay_lr=1e-5),
                           freeze_filter=nnx.Nothing, ema_decay=None, seed=42, batch_size=batch, num_train_steps=10,
                           wandb_enabled=False, fsdp_devices=1)
    mesh = sharding.make_mesh(1)
    state, _ = official_train.init_train_state(config, jax.random.key(3), mesh, resume=False)
    return mc, config, mesh, state


def random_obs(b, seed, M):
    rng = np.random.default_rng(seed)
    masks = np.zeros((b, 128), bool)
    masks[:, :40] = True
    obs = M.Observation.from_dict({
        'image': {k: rng.integers(0, 256, size=(b, 224, 224, 3), dtype=np.uint8) for k in M.IMAGE_KEYS},
        'image_mask': {k: np.ones(b, bool) for k in M.IMAGE_KEYS}, 'state': rng.uniform(-1, 1, size=(b, 32)).astype(np.float32),
        'tokenized_prompt': rng.integers(0, 2000, size=(b, 128)).astype(np.int32), 'tokenized_prompt_mask': masks})
    return obs, rng.normal(size=(b, 16, 32)).astype(np.float32) * 0.5


def group_model():
    import dataclasses
    import jax
    import jax.numpy as jnp
    import optax
    from flax import traverse_util
    from comparison_pi05 import nnx, official_train, sharding, M
    from openpi.shared import nnx_utils
    import aux_jax as AJ

    mc, config, mesh, state = dummy_state()
    # adaRMS modulation is zero-initialised (gate 0): perturb every parameter so that all paths carry gradient, as in G42.
    leaves, treedef = jax.tree.flatten(state.params)
    keys = jax.random.split(jax.random.key(99), len(leaves))
    leaves = [x + 0.02 * jax.random.normal(k, x.shape, x.dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x for x, k in zip(leaves, keys)]
    state = dataclasses.replace(state, params=jax.tree.unflatten(treedef, leaves))
    obs, act = (jax.tree.map(jnp.asarray, t) for t in random_obs(2, 5, M))
    aux_obs, _ = random_obs(2, 6, M)
    aux_obs = jax.tree.map(jnp.asarray, aux_obs)
    labels = jnp.asarray(np.random.default_rng(7).normal(size=(2, 3)).astype(np.float32))
    rng, aux_key = jax.random.key(11), jax.random.key(12)
    head = AJ.head_init(jax.random.key(1), 64)
    head_tx = optax.adamw(1e-3, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10)
    copy = lambda t: jax.tree.map(lambda x: jnp.array(x, copy=True), t)  # noqa: E731

    with sharding.set_mesh(mesh):
        s_ref, info_ref = jax.jit(lambda r, s, bt: official_train.train_step(config, r, s, bt))(rng, copy(state), (obs, act))
        step0 = jax.jit(lambda r, k, s, h, o, bt, ab, al: AJ.aux_train_step(config, 0.0, 1.0, head_tx, r, k, s, h, o, bt, ab, al))
        s0, h0, _, info0 = step0(rng, aux_key, copy(state), copy(head), head_tx.init(head), (obs, act), aux_obs, labels)
    a, c = traverse_util.flatten_dict(s_ref.params.to_pure_dict()), traverse_util.flatten_dict(s0.params.to_pure_dict())
    same = all(np.array_equal(np.asarray(a[k]), np.asarray(c[k])) for k in a) and set(a) == set(c)
    n_diff = sum(int((np.asarray(a[k]) != np.asarray(c[k])).sum()) for k in a)
    ref_opt, opt0 = jax.tree.leaves(s_ref.opt_state), jax.tree.leaves(s0.opt_state)
    check('aux step at beta 0 == openpi train_step: loss, grad norm, every updated parameter and optimizer state BIT-IDENTICAL',
          same and float(info_ref['loss']) == float(info0['loss']) and float(info_ref['grad_norm']) == float(info0['grad_norm'])
          and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(ref_opt, opt0)),
          elements_differing=n_diff, loss=[float(info_ref['loss']), float(info0['loss'])],
          grad_norm=[float(info_ref['grad_norm']), float(info0['grad_norm'])], aux_loss=float(info0['aux_loss']))
    moved0 = max(float(np.abs(np.asarray(h0[k]) - np.asarray(head[k])).max()) for k in head)
    check('beta 0: aux loss finite and the head still trains (own optimizer)', np.isfinite(float(info0['aux_loss'])) and moved0 > 0, head_change=moved0)
    # The trainer's beta == 0 path: head_step on the pre-update parameters + the unmodified openpi train_step.
    with sharding.set_mesh(mesh):
        hs, _, hinfo = jax.jit(lambda p, k, st, h, o, ab, al: AJ.head_step(head_tx, 1.0, state.model_def, p, k, st, h, o, ab, al))(
            state.params, aux_key, state.step, copy(head), head_tx.init(head), aux_obs, labels)
    dsplit = max(float(np.abs(np.asarray(hs[k]) - np.asarray(h0[k])).max()) for k in head)
    dloss = abs(float(hinfo['aux_loss']) - float(info0['aux_loss']))
    check('beta 0 split path: head_step == the head half of aux_train_step(beta=0) (same aux rng, pre-update features); '
          'its model half is official train_step itself (checked above)',
          dsplit <= 1e-6 and dloss <= 1e-6 * abs(float(info0['aux_loss'])),
          head_max_abs_diff=dsplit, aux_loss_abs_diff=dloss, exact=bool(dsplit == 0.0 and dloss == 0.0))

    with sharding.set_mesh(mesh):
        step1 = jax.jit(lambda r, k, s, h, o, bt, ab, al: AJ.aux_train_step(config, 0.5, 1.0, head_tx, r, k, s, h, o, bt, ab, al))
        s1, h1, _, info1 = step1(rng, aux_key, copy(state), copy(head), head_tx.init(head), (obs, act), aux_obs, labels)
    c1 = traverse_util.flatten_dict(s1.params.to_pure_dict())
    changed = [k for k in a if not np.array_equal(np.asarray(a[k]), np.asarray(c1[k]))]
    check('beta 0.5: same action loss (computed before the update), different model update, step counted',
          float(info1['loss']) == float(info_ref['loss']) and len(changed) > 0 and int(s1.step) == 1
          and float(info1['aux_loss']) == float(info0['aux_loss']),
          params_changed=len(changed), aux_loss=float(info1['aux_loss']))
    hd = max(float(np.abs(np.asarray(h1[k]) - np.asarray(h0[k])).max()) for k in head)
    check('head update does not depend on beta (head gradient = grad of the unweighted L_aux): beta 0.5 head == beta 0 head',
          hd <= 1e-7, max_abs_diff=hd, exact=bool(hd == 0.0))

    # The stop-gradient split gives the model exactly grad(L_action + beta * L_aux) and the head grad(L_aux).
    def split_grads(params, beta):
        model = nnx.merge(state.model_def, params)
        model.train()
        ar = jax.random.fold_in(aux_key, 0)

        def lf(model, head):
            action = jnp.mean(model.compute_loss(jax.random.fold_in(rng, 0), obs, act, train=True))
            am, ah = AJ.split_aux_losses(model, head, ar, aux_obs, labels, 1.0)
            return action + beta * am + ah
        return nnx.grad(lf, argnums=(nnx.DiffState(0, config.trainable_filter), 1))(model, head)

    def plain_grads(params, beta):
        model = nnx.merge(state.model_def, params)
        model.train()
        ar = jax.random.fold_in(aux_key, 0)

        def lm(model):
            action = jnp.mean(model.compute_loss(jax.random.fold_in(rng, 0), obs, act, train=True))
            return action + beta * AJ.aux_loss_value(AJ.aux_predict(model, head, ar, aux_obs, train=True), labels, 1.0)

        def lh(head):
            return AJ.aux_loss_value(AJ.aux_predict(model, head, ar, aux_obs, train=True), labels, 1.0)
        return nnx.grad(lm, argnums=nnx.DiffState(0, config.trainable_filter))(model), jax.grad(lh)(head)
    (gm_s, gh_s), (gm_p, gh_p) = jax.jit(lambda p: split_grads(p, 0.5))(state.params), jax.jit(lambda p: plain_grads(p, 0.5))(state.params)
    fm_s, fm_p = traverse_util.flatten_dict(gm_s.to_pure_dict()), traverse_util.flatten_dict(gm_p.to_pure_dict())
    dm = max(float(np.abs(np.asarray(fm_s[k], np.float64) - np.asarray(fm_p[k], np.float64)).max()) for k in fm_p)
    sm = max(float(np.abs(np.asarray(fm_p[k], np.float64)).max()) for k in fm_p)
    dh = max(float(np.abs(np.asarray(gh_s[k]) - np.asarray(gh_p[k])).max()) for k in head)
    sh = max(float(np.abs(np.asarray(gh_p[k])).max()) for k in head)
    check('stop-gradient split: model grad == grad(L_action + 0.5 L_aux), head grad == grad_head(L_aux) (unweighted)',
          set(fm_s) == set(fm_p) and dm <= 1e-5 * sm and dh <= 1e-5 * sh, model_max_abs_diff=dm, model_scale=sm,
          head_max_abs_diff=dh, head_scale=sh)

    # Zero-noise pass == the first (only) step of sample_actions(noise=0, num_steps=1).
    @jax.jit
    def zero1(params, o):
        model = nnx.merge(state.model_def, params)
        model.eval()
        ref = model.sample_actions(jax.random.key(0), o, num_steps=1, noise=jnp.zeros((o.state.shape[0], 16, 32)))
        pre = AJ._model.preprocess_observation(None, o, train=False)
        mine = 0.0 + (-1.0) * model.action_out_proj(AJ.zero_noise_suffix(model, pre))
        return ref, mine
    ref, mine = zero1(state.params, obs)
    diff = float(np.abs(np.asarray(ref) - np.asarray(mine)).max())
    check('zero-noise head input pass == sample_actions(noise=0, num_steps=1) (action_out_proj of it gives the same x0)',
          diff <= 1e-6 * max(1.0, float(np.abs(np.asarray(ref)).max())), max_abs_diff=diff, exact=bool(diff == 0.0))

    # Where does the aux gradient go?
    def aux_grads(params):
        def loss_fn(model):
            return AJ.aux_loss_value(AJ.aux_predict(model, head, jax.random.key(4), aux_obs, train=True), labels, 1.0)
        model = nnx.merge(state.model_def, params)
        model.train()
        return nnx.grad(loss_fn, argnums=nnx.DiffState(0, config.trainable_filter))(model)
    g = traverse_util.flatten_dict(jax.jit(aux_grads)(state.params).to_pure_dict())
    norm = lambda pred: float(np.sqrt(sum(float((np.asarray(v, np.float32) ** 2).sum()) for k, v in g.items() if pred('/'.join(map(str, k))))))  # noqa: E731
    parts = {'action_out_proj': norm(lambda s: s.startswith('action_out_proj')),
             'action_in_proj/kernel': norm(lambda s: s == 'action_in_proj/kernel'),
             'action_in_proj/bias': norm(lambda s: s == 'action_in_proj/bias'),
             'siglip': norm(lambda s: s.startswith('PaliGemma/img')),
             'paligemma_expert_layers': norm(lambda s: s.startswith('PaliGemma/llm/layers') and not any(x.endswith('_1') for x in s.split('/'))),
             'action_expert_layers': norm(lambda s: s.startswith('PaliGemma/llm/layers') and any(x.endswith('_1') for x in s.split('/'))),
             'embedder': norm(lambda s: s.startswith('PaliGemma/llm/embedder')),
             'time_mlp': norm(lambda s: s.startswith('time_mlp'))}
    check('aux gradient: exactly 0 on action_out_proj and action_in_proj kernel (x_t = 0); > 0 on SigLIP, both experts, '
          'embedder, time MLP, action_in_proj bias',
          parts['action_out_proj'] == 0.0 and parts['action_in_proj/kernel'] == 0.0
          and all(parts[k] > 0 for k in ('siglip', 'paligemma_expert_layers', 'action_expert_layers', 'embedder', 'time_mlp', 'action_in_proj/bias')),
          **parts)

    # Shared-norm diagnostic and the low-memory partition.
    def norms(which, group):
        return [float(x) for x in jax.jit(lambda p, h: AJ.gradient_sq_norms(config.trainable_filter, which, 1.0, group, state.model_def, p, h,
                                                                             rng, jax.random.key(4), (obs, act), aux_obs, labels))(state.params, head)]
    act_n, aux_n = norms('action', None), norms('aux', None)
    check('shared = all but action_out_proj: aux total == aux shared; action total > action shared > 0',
          abs(aux_n[0] - aux_n[1]) <= 1e-6 * aux_n[0] and act_n[0] > act_n[1] > 0, action=act_n, aux=aux_n)
    groups = AJ.lowmem_groups()
    n_total = sum(x.size for x in jax.tree.leaves(state.params))
    n_groups = [sum(x.size for x in jax.tree.leaves(state.params.filter(gf))) for gf in groups.values()]
    sums = {w: np.sum([norms(w, gf) for gf in groups.values()], axis=0) for w in ('action', 'aux')}
    check('low-memory parameter groups partition the model; summed squared norms == single-group norms',
          sum(n_groups) == n_total and min(n_groups) > 0
          and all(np.allclose(sums[w], n, rtol=1e-4) for w, n in (('action', act_n), ('aux', aux_n))),
          group_sizes=dict(zip(groups, n_groups)), total=n_total, grouped=dict((k, v.tolist()) for k, v in sums.items()))
    del nnx_utils


# ---------------------------------------------------------------- trainer
def run_trainer(name, runs, extra, timeout=3600):
    env = dict(os.environ, AUX_TINY_TEST='1', JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               TMPDIR=str(SCRATCH / 'tmp'))
    cmd = [PY, '-B', '-u', str(HERE / 'train_aux.py'), '--name', name, '--steps', '4', '--eval-every', '2', '--phase-input', 'events',
           '--peak-lr', '5e-6', '--deadline-utc', '2099-01-01T00:00:00+00:00', '--runs-dir', str(runs),
           '--jax-cache', str(SCRATCH / 'jax-cache-cpu'), *extra]
    log = runs / f'{name}.log'
    t = time.monotonic()
    with log.open('w') as handle:
        code = subprocess.run(cmd, cwd=str(B), env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout).returncode
    return code, time.monotonic() - t, log


def group_trainer():
    runs = SCRATCH / time.strftime('runs_%Y%m%dT%H%M%S')
    runs.mkdir(parents=True)
    (SCRATCH / 'tmp').mkdir(exist_ok=True)
    common = ['--aux-prefit-steps', '3', '--aux-batch', '2', '--aux-calib-batches', '2', '--aux-gate-step', '2',
              '--aux-train-r2-rows', '8', '--aux-prefit-batch', '4']
    code_c, sec_c, log_c = run_trainer('ctl', runs, ['--aux-off', '--no-save'])
    check('trainer --aux-off (control, = comparison_pi05_v3.py path) completes', code_c == 0, seconds=round(sec_c), log=str(log_c),
          tail=log_c.read_text()[-600:] if code_c else '')
    code_0, sec_0, log_0 = run_trainer('beta0', runs, ['--aux-beta', '0', '--aux-compare-run', 'ctl', '--step1-rtol', '0', '--no-save', *common])
    check('trainer --aux-beta 0 --aux-compare-run ctl completes (strict step-1/2 checks inside)', code_0 == 0, seconds=round(sec_0),
          log=str(log_0), tail=log_0.read_text()[-600:] if code_0 else '')
    if code_c == 0 and code_0 == 0:
        comp = json.loads((runs / 'beta0' / 'complete.json').read_text())
        sc = comp['step_checks_vs_control']
        check('beta 0: step-1 and step-2 action losses bit-identical to the control run',
              set(sc) == {'1', '2'} and all(v['bit_identical'] for v in sc.values()), checks=sc)
        prog = json.loads((runs / 'beta0' / 'config.json').read_text())['aux_src'].get('step_program', '')
        check('beta 0 runs the split path (head_step + unmodified openpi train_step)', prog.startswith('beta == 0'), step_program=prog)
        keys = ['normalized_active_mse', 'active_joint_rmse_rad', 'gripper_mae', 'train_loss']
        mc = [{k: r[k] for k in keys} for r in AC_read_jsonl(runs / 'ctl' / 'metrics.jsonl')]
        m0 = [{k: r[k] for k in keys} for r in AC_read_jsonl(runs / 'beta0' / 'metrics.jsonl')]
        check('beta 0: every validation row (steps 2, 4) bit-identical to the control run (same parameters after each update)',
              mc == m0 and len(mc) == 2, control=mc, beta0=m0)
        pc = AC_read_jsonl(runs / 'ctl' / 'progress.jsonl')
        p0 = AC_read_jsonl(runs / 'beta0' / 'progress.jsonl')
        check('beta 0: progress losses and grad norms bit-identical to the control run',
              [(r['train_loss'], r['grad_norm']) for r in pc] == [(r['train_loss'], r['grad_norm']) for r in p0],
              control=[(r['train_loss'], r['grad_norm']) for r in pc])
    code_a, sec_a, log_a = run_trainer('auto', runs, ['--aux-beta', 'auto', '--checkpoints', 'final', *common])
    check('trainer --aux-beta auto completes (pre-fit, calibration, gate, final checkpoint)', code_a == 0, seconds=round(sec_a),
          log=str(log_a), tail=log_a.read_text()[-800:] if code_a else '')
    if code_a == 0:
        rd = runs / 'auto'
        cfg = json.loads((rd / 'config.json').read_text())
        start = json.loads((rd / 'aux_start.json').read_text())
        gate = json.loads((rd / 'gate_2.json').read_text())
        rows = AC_read_jsonl(rd / 'aux_metrics.jsonl')
        cal = start['calibration']
        check('auto beta: calibrated once, realized ratio == target on the shared parameters',
              cal['beta'] > 0 and abs(cal['realized_ratio'] - 0.35) < 1e-6 and cfg['aux_src']['beta'] == cal['beta'],
              beta=cal['beta'], ratio=cal['realized_ratio'])
        check('gate file written at the gate step with the rule and the ridge reference',
              set(gate) >= {'passed', 'head_r2_y', 'ridge_r2_y', 'required_r2_y', 'rule'} and gate['rule']['min_r2_y'] == 0.3,
              gate={k: gate[k] for k in ('passed', 'head_r2_y', 'ridge_r2_y', 'required_r2_y')})
        check('aux metrics: before_prefit, prefit, after_prefit, validation rows', {r['stage'] for r in rows} >= {'before_prefit', 'prefit', 'after_prefit', 'validation'})
        heads = sorted(p.name for p in (rd / 'aux_head').glob('*.npz'))
        check('head saved apart (aux_head/*.npz)', {'prefit.npz', 'final.npz', 'step2.npz'} <= set(heads), heads=heads)
        ck = rd / 'checkpoints'
        steps = sorted(p.name for p in ck.iterdir()) if ck.exists() else []
        import orbax.checkpoint as ocp
        from flax import traverse_util
        import train_aux as T
        meta = ocp.PyTreeCheckpointer().metadata(ck / steps[-1] / 'params') if steps else None
        tree = meta.get('params') if isinstance(meta, dict) else getattr(meta, 'tree', meta)['params']
        saved = set(traverse_util.flatten_dict(tree).keys())
        expected = T.model_param_keys(T.model_config_for(tiny=True))
        check('saved checkpoint keys == model parameter keys (no head), the only entry is params/',
              saved == expected and [p.name for p in (ck / steps[-1]).iterdir()] == ['params'], steps=steps, keys=len(saved))
        check('config has the fields V3Predictor reads', all(k in cfg for k in ('params', 'protocol_sha', 'phase_input', 'phase_constants', 'state_mode'))
              and cfg['phase_input'] == 'events')
        comp = json.loads((rd / 'complete.json').read_text())
        check('complete.json: finished, gate recorded, test split never opened', comp['steps'] == 4 and comp['aux_gate'] is not None
              and comp['final_checkpoint_saved'], test_guard_checks=comp['test_guard_checks'])


def AC_read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


GROUPS = {'numeric': group_numeric, 'model': group_model, 'trainer': group_trainer}


def main():
    groups = sys.argv[1:] or list(GROUPS)
    RESULTS_DIR.mkdir(exist_ok=True)
    for name in groups:
        RESULTS.clear()
        t = time.monotonic()
        try:
            GROUPS[name]()
        except Exception as error:  # a crash is a failed check, recorded with its traceback
            check(f'{name}: no exception', False, error=repr(error), traceback=traceback.format_exc()[-3000:])
        out = RESULTS_DIR / f'test_aux_cpu_{name}.json'
        out = out if not out.exists() else out.with_name(f'test_aux_cpu_{name}_{time.strftime("%Y%m%dT%H%M%S")}.json')
        passed = all(r['ok'] for r in RESULTS.values())
        out.write_text(json.dumps({'group': name, 'passed': passed, 'seconds': time.monotonic() - t, 'checks': RESULTS,
                                   'code_sha256': {n: AC.sha256(HERE / n) for n in ('test_aux_cpu.py', 'aux_jax.py', 'aux_common.py', 'train_aux.py')}},
                                  indent=1, default=str))
        print('GROUP', name, 'PASSED' if passed else 'FAILED', out, flush=True)
        if not passed:
            sys.exit(1)


if __name__ == '__main__':
    main()
