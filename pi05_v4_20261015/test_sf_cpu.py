"""CPU tests for E3 Spatial Forcing (2026-10-15). No GPU, no download, no change to existing files.

usage (training root, openpi venv):  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -u evaluation/pi05_v4_20261015/test_sf_cpu.py GROUP...
groups:
  numeric  positional embedding, align-corners resize, align loss and projector against torch references (SF code)
  warp     base-camera augmentation key path (== openpi preprocess) and target-resampling semantics
  model    openpi 'dummy' pi0.5: split llm == compute_loss, prefix tap == joint tap, SF step at weight 0 == openpi
           train_step, alignment gradient reaches exactly SigLIP/embedder/PaliGemma blocks [0, k), prefit/validation/diag
  store    feature extraction (dummy backend, real frames) incl. interruption + resume, reader, corruption, disk estimate
  trainer  comparison_pi05_v5_sf.py end to end with the dummy model and a synthetic store: control run (--sf-weight 0)
           and SF run (--sf-compare-run control: hyperparameter + step-1 checks, stop rule, saved parameters without projector,
           grad_norm_total in SF rows vs grad_norm in control rows)
  chain    run_e3_chain.sh helpers: preflight_sf_v5.py --is-current/--tap-mode (reuse only for the vetted code, no heavy
           imports), the real fits() deadline gate, budget consistency, fetch only under --fetch, E3 with the preflight tap mode
Writes evaluation/pi05_v4_20261015/tmp/test_sf_cpu_<group>.json; exit code 1 if any check fails.
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
TMP = HERE / 'tmp' / 'sf_cpu_tests'
PY = str(ROOT / 'comparison/vendor/openpi/.venv/bin/python')
R = ROOT / 'comparison'
RESULTS = {}


def check(name, ok, **info):
    RESULTS[name] = {'ok': bool(ok), **{k: (v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else str(v)) for k, v in info.items()}}
    print(('PASS ' if ok else 'FAIL ') + name, json.dumps(info, default=str)[:1500], flush=True)


# ---------------------------------------------------------------- numeric
def group_numeric():
    import torch
    import torch.nn.functional as F
    import jax
    import jax.numpy as jnp
    import sf_store as S
    import sf_vggt_features as X
    import sf_jax

    pe_np, pe_t = S.pe16_numpy(), X.pe16_torch()
    check('pe16 numpy == torch reference (openpi-SF functions)', np.abs(pe_np - pe_t).max() < 1e-5,
          max_abs_diff=float(np.abs(pe_np - pe_t).max()), pe_max=float(np.abs(pe_np).max()))
    x = np.random.default_rng(0).normal(size=(37, 37, 8))
    ref = F.interpolate(torch.tensor(x).permute(2, 0, 1)[None], size=(16, 16), mode='bilinear', align_corners=True)[0].permute(1, 2, 0).numpy()
    check('resize_align_corners == torch bilinear align_corners', np.abs(S.resize_align_corners(x, 16) - ref).max() < 1e-10)

    rng = np.random.default_rng(1)
    pred, tgt = rng.normal(size=(4, 768, 64)).astype(np.float32), rng.normal(size=(4, 768, 64)).astype(np.float32)
    tgt[1] += 2 * pred[1]
    valid = rng.random((4, 768)) > 0.2

    def torch_ref(p, t, m):  # openpi-SF projectors.compute_align_loss_cosine: loop over batch, mean over valid, /B
        p, t, m = torch.tensor(p), torch.tensor(t), torch.tensor(m)
        total = 0.0
        for b in range(p.shape[0]):
            pn, tn = F.normalize(p[b][m[b]], dim=-1), F.normalize(t[b][m[b]], dim=-1)
            total = total + (1 - (pn * tn).sum(-1).mean())
        return float(total / p.shape[0])
    ours = float(sf_jax.align_loss(jnp.asarray(pred), jnp.asarray(tgt), jnp.asarray(valid))[0])
    check('align_loss == SF cosine loss (masked, per-sample mean)', abs(ours - torch_ref(pred, tgt, valid)) < 1e-5,
          ours=ours, ref=torch_ref(pred, tgt, valid))

    p = jax.device_get(sf_jax.projector_init(jax.random.key(0), 48, 64))
    h = rng.normal(size=(2, 10, 48)).astype(np.float32) * 3
    ln = torch.nn.LayerNorm(48, eps=1e-5)
    fc1, fc2 = torch.nn.Linear(48, 64), torch.nn.Linear(64, 64)
    with torch.no_grad():
        ln.weight.copy_(torch.tensor(np.asarray(p['ln_scale']))); ln.bias.copy_(torch.tensor(np.asarray(p['ln_bias'])))
        fc1.weight.copy_(torch.tensor(np.asarray(p['w1']).T)); fc1.bias.copy_(torch.tensor(np.asarray(p['b1'])))
        fc2.weight.copy_(torch.tensor(np.asarray(p['w2']).T)); fc2.bias.copy_(torch.tensor(np.asarray(p['b2'])))
        ref = fc2(torch.nn.GELU()(fc1(ln(torch.tensor(h))))).numpy()
    ours = np.asarray(sf_jax.projector_apply(p, jnp.asarray(h)))
    check('projector == torch LayerNorm-Linear-GELU-Linear', np.abs(ours - ref).max() < 1e-4, max_abs_diff=float(np.abs(ours - ref).max()))
    bound = np.sqrt(6 / (48 + 64))
    check('projector init: xavier-uniform kernels, zero biases, unit LayerNorm',
          np.abs(p['w1']).max() <= bound and not np.asarray(p['b1']).any() and not np.asarray(p['b2']).any()
          and np.all(np.asarray(p['ln_scale']) == 1), w1_max=float(np.abs(p['w1']).max()), bound=float(bound))


# ---------------------------------------------------------------- warp
def group_warp():
    import augmax
    import jax
    import jax.numpy as jnp
    from jax.scipy import ndimage
    import sf_jax
    from comparison_pi05 import M

    rng = np.random.default_rng(2)
    b = 6
    obs = M.Observation.from_dict({
        'image': {k: rng.integers(0, 256, size=(b, 224, 224, 3), dtype=np.uint8) for k in M.IMAGE_KEYS},
        'image_mask': {k: np.ones(b, bool) for k in M.IMAGE_KEYS}, 'state': rng.normal(size=(b, 32)).astype(np.float32),
        'tokenized_prompt': np.zeros((b, 128), np.int32), 'tokenized_prompt_mask': np.ones((b, 128), bool)})
    diffs = []
    for seed in range(3):
        train_rng = jax.random.fold_in(jax.random.key(42), seed)
        pre = jax.random.split(train_rng, 3)[0]
        ref = jax.jit(lambda r, o: M.preprocess_observation(r, o, train=True).images['base_0_rgb'])(pre, obs)
        img, coords = jax.jit(sf_jax.augment_with_coords)(pre, obs.images['base_0_rgb'])
        diffs.append(float(jnp.max(jnp.abs(ref - img))))
    check('augment_with_coords image == openpi preprocess_observation (same key path)', max(diffs) <= 1e-6, max_abs_diff=max(diffs))

    # Identity map -> u = (row, col) exactly, all valid; integer u samples the grid exactly.
    yy, xx = np.meshgrid(np.arange(224.), np.arange(224.), indexing='ij')
    ident = jnp.asarray(np.stack([yy, xx, np.ones_like(yy)], -1)[None])
    u, ok = sf_jax.token_sources(ident)
    rr, cc = np.meshgrid(np.arange(16.), np.arange(16.), indexing='ij')
    grid = jnp.asarray(rng.normal(size=(1, 16, 16, 5)).astype(np.float32))
    check('token_sources(identity) == token grid; sample_grid exact at integer u',
          np.abs(np.asarray(u[0]) - np.stack([rr, cc], -1)).max() < 1e-5 and bool(ok.all())
          and np.abs(np.asarray(sf_jax.sample_grid(grid, u)) - np.asarray(grid)).max() < 1e-5)

    # Semantics: a smooth image carried through the very same chain (as an extra DENSE input, so the geometric key is
    # the training one) must match the target grid resampled at the token sources.
    def smooth(y, x):
        return np.stack([0.5 + 0.4 * np.sin(2 * np.pi * y / 97 + .3), 0.5 + 0.4 * np.cos(2 * np.pi * x / 131),
                         0.5 + 0.4 * np.sin(2 * np.pi * (x + 2 * y) / 173)], -1).astype(np.float32)
    def affine(y, x):  # bilinear resampling of an affine image is exact, so any convention error shows up
        return np.stack([y / 223, x / 223, 0.5 + (x - y) / 446], -1).astype(np.float32)
    centres = np.arange(16) * 14 + 6.5
    cy, cx = np.meshgrid(centres, centres, indexing='ij')
    chain = sf_jax.base_chain(224, 224, input_types=[augmax.InputType.IMAGE, augmax.InputType.DENSE, augmax.InputType.DENSE])
    for label, fn, tol in (('affine', affine, 1e-4), ('smooth', smooth, 0.08)):
        img = fn(yy, xx)
        grid = jnp.asarray(fn(cy, cx)[None])  # "features" of the un-augmented image at its token centres
        errs, errs_edge, errs_swapped, valid_fraction, shifts, edge_fraction = [], [], [], [], [], []
        for seed in range(8):
            key = jax.random.fold_in(jax.random.key(7), seed)
            _, coords, warped = chain(key, [jnp.asarray(img), ident[0], jnp.asarray(img)])
            u, ok = sf_jax.token_sources(coords[None])
            target = np.asarray(sf_jax.sample_grid(grid, u))[0]
            seen = np.asarray(warped).reshape(16, 14, 16, 14, 3)[:, 6:8, :, 6:8].mean(axis=(1, 3))
            swapped = np.asarray(sf_jax.sample_grid(grid, u[..., ::-1]))[0]
            m = np.asarray(ok[0])
            un = np.asarray(u[0])
            inside = m & np.all((un >= 0) & (un <= 15), axis=-1)  # source between token centres: no clamping
            edge = m & ~inside  # valid, but the source lies in the outer half-token band: clamped to the edge cell
            errs.append(float(np.abs(target - seen)[inside].max()))
            errs_edge.append(float(np.abs(target - seen)[edge].max()) if edge.any() else 0.0)
            errs_swapped.append(float(np.abs(swapped - seen)[inside].max()))
            valid_fraction.append(float(m.mean()))
            edge_fraction.append(float(edge.mean()))
            shifts.append(float(np.abs(un - np.stack([rr, cc], -1))[m].max()))
        check(f'warped base target matches the augmented {label} image at every valid interior token',
              max(errs) < tol and min(errs_swapped) > 4 * max(max(errs), 0.01) and max(shifts) < 2.0, tolerance=tol,
              max_err_interior=max(errs), max_err_clamped_edge=max(errs_edge), edge_token_fraction=max(edge_fraction),
              min_err_if_axes_swapped=min(errs_swapped), valid_fraction=[min(valid_fraction), max(valid_fraction)],
              max_valid_token_shift=max(shifts))


# ---------------------------------------------------------------- model
def dummy_state(batch=2):
    from comparison_pi05 import C, pi0_config, optimizer, sharding, weight_loaders, official_train, jax, nnx
    mc = pi0_config.Pi0Config(pi05=True, action_horizon=16, action_dim=32, max_token_len=128, discrete_state_input=True,
                              paligemma_variant='dummy', action_expert_variant='dummy')
    config = C.TrainConfig(name='sf_cpu_test', exp_name='sf_cpu_test', model=mc, weight_loader=weight_loaders.NoOpWeightLoader(),
                           lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=2, peak_lr=1e-4, decay_steps=10, decay_lr=1e-5),
                           freeze_filter=nnx.Nothing, ema_decay=None, seed=42, batch_size=batch, num_train_steps=10,
                           wandb_enabled=False, fsdp_devices=1)
    mesh = sharding.make_mesh(1)
    state, _ = official_train.init_train_state(config, jax.random.key(3), mesh, resume=False)
    return mc, config, mesh, state


def random_batch(b, seed=5):
    import jax
    import jax.numpy as jnp
    from comparison_pi05 import M
    obs, act = _random_batch_np(b, seed, M)
    return jax.tree.map(jnp.asarray, obs), jnp.asarray(act)  # device arrays, as the trainer's jax.device_put batches


def _random_batch_np(b, seed, M):
    rng = np.random.default_rng(seed)
    masks = np.zeros((b, 128), bool)
    masks[:, :40] = True
    obs = M.Observation.from_dict({
        'image': {k: rng.integers(0, 256, size=(b, 224, 224, 3), dtype=np.uint8) for k in M.IMAGE_KEYS},
        'image_mask': {k: np.ones(b, bool) for k in M.IMAGE_KEYS}, 'state': rng.uniform(-1, 1, size=(b, 32)).astype(np.float32),
        'tokenized_prompt': rng.integers(0, 2000, size=(b, 128)).astype(np.int32), 'tokenized_prompt_mask': masks})
    return obs, rng.normal(size=(b, 16, 32)).astype(np.float32) * 0.5


def group_model():
    import jax
    import jax.numpy as jnp
    import optax
    from flax import traverse_util
    from comparison_pi05 import nnx, official_train, sharding
    import sf_jax

    import dataclasses
    mc, config, mesh, state = dummy_state()
    # pi0.5's adaRMS modulation is zero-initialised (gate 0), so at random init the action expert ignores attention and the
    # action loss sends no gradient into the prefix. Perturb every parameter so that all paths carry gradient, as in G42.
    leaves, treedef = jax.tree.flatten(state.params)
    noise_keys = jax.random.split(jax.random.key(99), len(leaves))
    leaves = [x + 0.02 * jax.random.normal(nk, x.shape, x.dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x
              for x, nk in zip(leaves, noise_keys)]
    state = dataclasses.replace(state, params=jax.tree.unflatten(treedef, leaves))
    b, k = 2, 2
    obs, act = random_batch(b)
    rng = jax.random.key(11)
    tap = sf_jax.Tap(mc, k)
    feats = jnp.asarray(np.random.default_rng(6).normal(size=(b, 3, 16, 16, 24)).astype(np.float16))
    pe16 = jnp.asarray(np.random.default_rng(7).normal(size=(16, 16, 24)).astype(np.float32) * 0.1)
    width = 64

    @jax.jit
    def losses(params, rng):
        model = nnx.merge(state.model_def, params)
        model.train()
        ref = model.compute_loss(rng, obs, act, train=True)
        split, hidden = sf_jax.tapped_compute_loss(tap, model, rng, obs, act, train=True)
        pre = jax.random.split(rng, 3)[0]
        alone = tap.prefix_hidden(model, sf_jax._model.preprocess_observation(pre, obs, train=True))
        return ref, split, hidden, alone
    ref, split, hidden, alone = losses(state.params, rng)
    check('split llm == model.compute_loss (dummy pi0.5, train=True)', np.abs(np.asarray(ref) - np.asarray(split)).max() <= 1e-6 * max(1, np.abs(np.asarray(ref)).max()),
          max_abs_diff=float(np.abs(np.asarray(ref) - np.asarray(split)).max()))
    n = alone.shape[1]
    h, a1 = np.asarray(hidden[:, :n], np.float32), np.asarray(alone, np.float32)
    d = np.abs(h - a1)
    rel_norm, median_ratio = float(np.linalg.norm(d) / np.linalg.norm(h)), float(np.median(d) / np.median(np.abs(h)))
    # Same criterion as the trainer's startup check (bf16: attention over 896 vs 912 keys rounds differently).
    check('prefix-only tap == prefix part of the joint pass (bf16 rounding only)', rel_norm <= 2e-2 and median_ratio <= 2e-2,
          rel_norm=rel_norm, median_ratio=median_ratio, max_abs_diff=float(d.max()), max_abs=float(np.abs(h).max()),
          exact_fraction=float((d == 0).mean()), prefix_tokens=int(n), hidden_tokens=int(hidden.shape[1]))
    check('image tokens = 3 x 256 at the front of the prefix', n == 768 + 128 and sf_jax.n_image_tokens(obs) == 768)

    proj = sf_jax.projector_init(jax.random.key(1), width, 24)
    proj_tx = optax.adamw(1e-3, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10)
    copy = lambda t: jax.tree.map(lambda x: jnp.array(x, copy=True), t)
    with sharding.set_mesh(mesh):
        s_ref, info_ref = jax.jit(lambda r, s, bt: official_train.train_step(config, r, s, bt))(rng, copy(state), (obs, act))
        s0, p0, _, info0 = jax.jit(lambda r, s, p, o, bt, f, pe: sf_jax.sf_train_step(config, tap, 'split', 0.0, proj_tx, r, s, p, o, bt, f, pe))(
            rng, copy(state), copy(proj), proj_tx.init(proj), (obs, act), feats, pe16)
    a, c = traverse_util.flatten_dict(s_ref.params.to_pure_dict()), traverse_util.flatten_dict(s0.params.to_pure_dict())
    diffs = [np.abs(np.asarray(a[key], np.float32) - np.asarray(c[key], np.float32)).ravel() for key in a]
    worst = max(float(d.max()) for d in diffs)
    n_total, n_diff = sum(d.size for d in diffs), sum(int((d > 1e-9).sum()) for d in diffs)
    lr0 = 1e-4 / 3  # first-step lr of the test schedule; Adam's first update is about +-lr0 per element
    check('SF step with weight 0 == openpi train_step (updated parameters, loss, grad norm)',
          n_diff <= 1e-5 * n_total and worst <= 2.5 * lr0
          and abs(float(info_ref['loss']) - float(info0['loss'])) <= 1e-6 * max(1, float(info_ref['loss']))
          and abs(float(info_ref['grad_norm']) - float(info0['grad_norm'])) <= 1e-5 * float(info_ref['grad_norm']),
          max_param_diff=worst, elements_differing=n_diff, elements=n_total, loss=[float(info_ref['loss']), float(info0['loss'])],
          grad_norm=[float(info_ref['grad_norm']), float(info0['grad_norm'])], align_loss=float(info0['align_loss']))
    with sharding.set_mesh(mesh):
        s1, p1, _, info1 = jax.jit(lambda r, s, p, o, bt, f, pe: sf_jax.sf_train_step(config, tap, 'split', 0.5, proj_tx, r, s, p, o, bt, f, pe))(
            rng, copy(state), copy(proj), proj_tx.init(proj), (obs, act), feats, pe16)
    moved = max(float(np.abs(np.asarray(p1[key]) - np.asarray(proj[key])).max()) for key in proj)
    check('SF step with weight 0.5: same action loss, finite align loss, projector updated, model step counted',
          abs(float(info1['loss']) - float(info0['loss'])) <= 1e-7 * max(1, float(info0['loss'])) and np.isfinite(float(info1['align_loss']))
          and moved > 0 and int(s1.step) == 1, align_loss=float(info1['align_loss']), align_cos=float(info1['align_cos']),
          proj_change=moved, base_valid_fraction=float(info1['base_valid_fraction']))

    # Where does the alignment gradient go? Exactly SigLIP, the embedder and PaliGemma blocks [0, k).
    def align_grads(mode):
        def loss_fn(model):
            target, valid, _ = sf_jax.train_targets(rng, obs, feats, pe16)
            _, h = sf_jax.action_and_hidden(tap, mode, model, rng, obs, act)
            return sf_jax.align_loss(sf_jax.projector_apply(proj, h[:, :768]), target, valid)[0]
        return jax.jit(lambda params: nnx.grad(loss_fn, argnums=nnx.DiffState(0, config.trainable_filter))(
            nnx.merge(state.model_def, params)))(state.params)
    g = traverse_util.flatten_dict(align_grads('split').to_pure_dict())
    g_sep = traverse_util.flatten_dict(align_grads('separate').to_pure_dict())
    bad, per_block = [], {}
    for key, v in g.items():
        v = np.asarray(v, np.float32)
        names = [str(x) for x in key]
        if names[:3] == ['PaliGemma', 'llm', 'layers']:
            norms = np.sqrt((v.reshape(v.shape[0], -1) ** 2).sum(1))
            expert1 = any(x.endswith('_1') for x in names)
            if expert1 and norms.any():
                bad.append(('expert1', key))
            if not expert1:
                per_block['/'.join(names[3:])] = norms.tolist()
                if (norms[:k] == 0).any() or norms[k:].any():
                    bad.append(('block', key, norms.tolist()))
        elif names[:2] == ['PaliGemma', 'img'] or names[:3] == ['PaliGemma', 'llm', 'embedder']:
            pass
        elif np.abs(v).max() > 0:
            bad.append(('other', key))
    img_norm = float(np.sqrt(sum((np.asarray(v, np.float32) ** 2).sum() for key, v in g.items() if key[1] == 'img')))
    check(f'alignment gradient reaches exactly blocks [0, {k}) of the PaliGemma expert (+ SigLIP, embedder)', not bad and img_norm > 0,
          violations=[str(x) for x in bad[:5]], siglip_grad_norm=img_norm, example_block_norms=list(per_block.items())[:2])
    worst = max(float(np.abs(np.asarray(g[key], np.float32) - np.asarray(g_sep[key], np.float32)).max()) for key in g)
    scale = max(float(np.abs(np.asarray(v, np.float32)).max()) for v in g.values())
    num = np.sqrt(sum(float(((np.asarray(g[key], np.float32) - np.asarray(g_sep[key], np.float32)) ** 2).sum()) for key in g))
    den = np.sqrt(sum(float((np.asarray(v, np.float32) ** 2).sum()) for v in g.values()))
    check("'separate' tap mode gives the same alignment gradient as 'split' (bf16 rounding only)", num / den <= 1e-2,
          rel_norm=float(num / den), max_abs_diff=worst, scale=scale)

    with sharding.set_mesh(mesh):
        parts = {w: [float(x) for x in jax.jit(lambda r, s, p, bt, f, pe, w=w: sf_jax.gradient_parts(config, tap, 'split', 0.5, w, r, s, p, bt, f, pe))(
            rng, state, proj, (obs, act), feats, pe16)] for w in ('action', 'align')}
    check('gradient diagnostic: align gradient lives only on shared parameters', abs(parts['align'][0] - parts['align'][1]) <= 1e-4 * parts['align'][0]
          and parts['action'][0] > parts['action'][1] > 0, parts=parts)

    prefit_tx = optax.adamw(3e-3, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10)
    fn = jax.jit(lambda pr, r, p, o, bt, f, pe: sf_jax.prefit_step(tap, prefit_tx, state.model_def, pr, r, p, o, bt, f, pe))
    p, o, hist = proj, prefit_tx.init(proj), []
    for i in range(25):
        p, o, info = fn(state.params, jax.random.key(0), p, o, (obs, act), feats, pe16)
        hist.append(float(info['align_loss']))
    # Random targets (no structure to learn beyond memorisation) with a 24-wide head: expect a clear, steady decrease.
    check('prefit: projector-only steps reduce the alignment loss on a fixed batch',
          hist[-1] < hist[0] - 0.02 and np.mean(hist[-5:]) < np.mean(hist[:5]), first=hist[0], last=hist[-1], every5=hist[::5])
    cos = np.asarray(jax.jit(lambda pr, p, ob, f, pe: sf_jax.validation_cos(tap, state.model_def, pr, p, ob, f, pe))(state.params, p, obs, feats, pe16))
    check('validation_cos: finite [batch, 3 cameras]', cos.shape == (b, 3) and np.isfinite(cos).all(), cos=cos.tolist())


# ---------------------------------------------------------------- store
def run(cmd, env=None, timeout=3600):
    t = time.monotonic()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env={**os.environ, **(env or {})})
    return p.returncode, p.stdout + p.stderr, time.monotonic() - t


def group_store():
    import sf_store as S
    work = TMP / 'store'
    shutil.rmtree(work, ignore_errors=True)
    prepared = work / 'prepared'
    real = json.loads((R / 'data_protocol.json').read_text())
    picks = {'train': real['split']['train'][:2], 'validation': real['split']['validation'][:1], 'test': []}
    for e in picks['train'] + picks['validation']:
        (prepared / e).mkdir(parents=True)
        np.save(prepared / e / 'images.npy', np.load(R / 'prepared' / e / 'images.npy', mmap_mode='r')[:10 + len(e) % 3])
    protocol = work / 'protocol.json'
    protocol.write_text(json.dumps({'split': picks, 'cameras': real['cameras']}))
    script = str(HERE / 'sf_vggt_features.py')
    base = [PY, '-u', script, '--backend', 'dummy', '--device', 'cpu', '--dummy-dim', '64', '--batch', '4',
            '--prepared', str(prepared), '--protocol', str(protocol)]
    code_a, log_a, sec_a = run(base + ['--out', str(work / 'A')])
    code_b1, log_b1, _ = run(base + ['--out', str(work / 'B'), '--stop-after-batches', '2'])
    partial = sorted(p.name for p in (work / 'B').glob('*.progress.npy'))
    code_b2, log_b2, _ = run(base + ['--out', str(work / 'B')])
    files = sorted(p.name for p in (work / 'A').glob('*.npy'))
    same = all(np.array_equal(np.load(work / 'A' / f), np.load(work / 'B' / f)) for f in files)
    check('extraction (dummy backend, real frames) completes; interrupted + resumed run == uninterrupted run',
          code_a == 0 and code_b1 == 0 and code_b2 == 0 and partial and same and 'FEATURES_COMPLETE' in log_a
          and not list((work / 'B').glob('*.progress.npy')), exit_codes=[code_a, code_b1, code_b2], partial_after_stop=partial,
          files=files, seconds=sec_a, log_tail=log_a[-400:] if code_a else '')
    code_c, log_c, _ = run(base + ['--out', str(work / 'A')])
    check('rerun on a complete store recomputes nothing', code_c == 0 and json.loads((work / 'A' / 'manifest.json').read_text())['this_run_frames'] == 0,
          log_tail=log_c[-300:])
    frames_of = {e: len(np.load(prepared / e / 'images.npy', mmap_mode='r')) for e in picks['train'] + picks['validation']}
    psha = S.sha256_file(protocol)
    store = S.FeatureStore(work / 'A', frames_of, psha, verify=True, images_root=prepared, allow_synthetic=True)
    e = picks['train'][1]
    direct = np.load(work / 'A' / f'{e}.npy')
    rows = store.batch([(e, 3), (e, 0)])
    check('FeatureStore: verified, rows == file rows, layout [T,3,16,16,D] float16', store.verified and np.array_equal(rows[0], direct[3])
          and np.array_equal(rows[1], direct[0]) and rows.shape == (2, 3, 16, 16, 64) and rows.dtype == np.float16)
    try:
        S.FeatureStore(work / 'A', frames_of, psha, verify=False)
        refused = False
    except AssertionError:
        refused = True
    check('FeatureStore refuses a synthetic store unless allowed', refused)
    shutil.copytree(work / 'A', work / 'C')
    with open(work / 'C' / f'{e}.npy', 'r+b') as f:
        f.seek(-7, 2)
        byte = f.read(1)
        f.seek(-7, 2)
        f.write(bytes([byte[0] ^ 0xFF]))
    try:
        S.FeatureStore(work / 'C', frames_of, psha, verify=True, allow_synthetic=True)
        caught = False
    except AssertionError:
        caught = True
    check('FeatureStore detects a corrupted feature file (sha256)', caught)
    m = json.loads((work / 'A' / 'manifest.json').read_text())
    check('manifest: complete, protocol sha, pe16 cross-check, determinism', m['complete'] and m['protocol_sha256'] == psha
          and m['pe_numpy_max_abs_diff'] < 1e-5 and m['determinism_check']['max_abs_diff'] == 0.0,
          determinism=m['determinism_check'], max_abs=m['max_abs'])
    code_e, log_e, _ = run([PY, '-u', script, '--estimate-only', '--device', 'cpu', '--out', str(work / 'estimate')])
    lines = [line for line in log_e.splitlines() if line.startswith('DISK_ESTIMATE')]
    est = json.loads(lines[0][len('DISK_ESTIMATE '):]) if lines else {'total_GB': float('inf'), 'log': log_e[-800:]}
    check('disk estimate for the real train+validation frames (VGGT, 2048-d, float16) is below 150 GB', code_e == 0 and est['total_GB'] < 150,
          estimate=est)
    shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------- trainer
def synthetic_store(root, dim=32):
    import sf_store as S
    from concurrent.futures import ThreadPoolExecutor
    protocol = json.loads((R / 'data_protocol.json').read_text())
    episodes = [(e, s) for s in ('train', 'validation') for e in protocol['split'][s]]
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    records = {}

    def write(es):
        e, s, seed = es
        n = np.load(R / 'prepared' / e / 'images.npy', mmap_mode='r').shape[0]
        a = np.random.default_rng(seed).normal(size=(n, 3, 16, 16, dim)).astype(np.float16)
        np.save(root / f'{e}.npy', a)
        return e, {'episode': e, 'split': s, 'frames': n, 'shape': list(a.shape), 'bytes': (root / f'{e}.npy').stat().st_size,
                   'sha256': S.sha256_file(root / f'{e}.npy'), 'max_abs': float(np.abs(a).max()),
                   'images_sha256': S.sha256_file(R / 'prepared' / e / 'images.npy')}
    with ThreadPoolExecutor(16) as pool:
        records = dict(pool.map(write, [(e, s, int(rng.integers(1 << 30))) for e, s in episodes]))
    np.save(root / 'pe16.npy', S.pe16_numpy(dim))
    S.atomic_write_json(root / 'manifest.json', {
        'complete': True, 'synthetic': True, 'backend': 'synthetic-test', 'layout': S.LAYOUT, 'grid': S.GRID, 'cameras_count': S.CAMERAS,
        'cameras': protocol['cameras'], 'dim': dim, 'protocol_sha256': S.sha256_file(R / 'data_protocol.json'),
        'pe16_sha256': S.sha256_file(root / 'pe16.npy'), 'episodes': records})


def group_trainer():
    from datetime import datetime, timedelta, timezone
    from flax import traverse_util
    import orbax.checkpoint as ocp
    work = TMP / 'trainer'
    shutil.rmtree(work, ignore_errors=True)
    t = time.monotonic()
    synthetic_store(work / 'store')
    store_seconds = time.monotonic() - t
    deadline = (datetime.now(timezone.utc) + timedelta(hours=4)).isoformat(timespec='seconds')
    common = ['--steps', '8', '--eval-every', '2', '--batch-size', '2', '--peak-lr', '1e-4', '--warmup-steps', '2',
              '--phase-input', 'events', '--checkpoints', 'best_and_final', '--deadline-utc', deadline, '--runs-dir', str(work / 'runs')]
    env = {'SF_TINY_TEST': '1', 'JAX_PLATFORMS': 'cpu', 'CUDA_VISIBLE_DEVICES': '', 'TMPDIR': str(HERE / 'tmp'),
           'HF_HUB_OFFLINE': '1', 'WANDB_MODE': 'disabled', 'XLA_FLAGS': '--xla_cpu_multi_thread_eigen=true'}
    trainer = str(ROOT / 'comparison_pi05_v5_sf.py')
    code0, log0, sec0 = run([PY, '-u', trainer, '--name', 'ctrl'] + common + ['--no-save'], env=env, timeout=5400)
    (work / 'ctrl.log').write_text(log0)
    ctrl = work / 'runs' / 'ctrl'
    check('trainer --sf-weight 0 (v3 path) runs to completion', code0 == 0 and (ctrl / 'complete.json').exists()
          and json.loads((ctrl / 'config.json').read_text())['spatial_forcing'] is None and not (ctrl / 'sf_metrics.jsonl').exists(),
          seconds=sec0, log_tail=log0[-1500:] if code0 else '')
    code1, log1, sec1 = run([PY, '-u', trainer, '--name', 'sf'] + common + [
        '--sf-weight', '0.1', '--sf-layer', '2', '--sf-features', str(work / 'store'), '--sf-prefit-steps', '3',
        '--sf-proj-warmup', '2', '--sf-prefit-warmup', '1', '--sf-compare-run', 'ctrl', '--sf-stop-from', '4', '--sf-stop-factor', '1e-9'],
        env=env, timeout=5400)
    (work / 'sf.log').write_text(log1)
    run_dir = work / 'runs' / 'sf'
    ok = code1 == 0 and (run_dir / 'complete.json').exists()
    info = {'seconds': sec1, 'log_tail': log1[-2500:] if not ok else ''}
    if ok:
        complete = json.loads((run_dir / 'complete.json').read_text())
        cfg = json.loads((run_dir / 'config.json').read_text())
        rows = [json.loads(x) for x in (run_dir / 'metrics.jsonl').read_text().splitlines()]
        prog = [json.loads(x) for x in (run_dir / 'progress.jsonl').read_text().splitlines()]
        ctrl_prog = [json.loads(x) for x in (ctrl / 'progress.jsonl').read_text().splitlines()]
        start = json.loads((run_dir / 'sf_start.json').read_text())
        info.update(complete={k: complete[k] for k in ('steps', 'stopped_early', 'stop_reason', 'sf_step1_vs_control', 'best_step')},
                    startup=start['startup_checks'], after_prefit=start['after_prefit'],
                    metrics_keys=sorted(rows[-1]), step1=[prog[0]['train_loss'], ctrl_prog[0]['train_loss']])
        ctrl_rows = [json.loads(x) for x in (ctrl / 'metrics.jsonl').read_text().splitlines()]
        ctrl_complete = json.loads((ctrl / 'complete.json').read_text())
        # An SF gradient norm includes the alignment term: it must never appear under E1's action-only name 'grad_norm'.
        grad_fields_ok = (all('grad_norm_total' in r and 'grad_norm' not in r for r in prog + rows)
                          and 'final_grad_norm_total' in complete and 'final_grad_norm' not in complete
                          and 'grad_norm_total' in cfg['spatial_forcing']['grad_norm_fields']
                          and all('grad_norm' in r and 'grad_norm_total' not in r for r in ctrl_prog + ctrl_rows)
                          and 'final_grad_norm' in ctrl_complete and 'final_grad_norm_total' not in ctrl_complete)
        info.update(grad_fields_ok=grad_fields_ok, sf_progress_keys=sorted(prog[0]), ctrl_progress_keys=sorted(ctrl_prog[0]))
        ok = (grad_fields_ok and complete['stop_reason'] == 'sf_stop_rule' and complete['steps'] == 6 and complete['stopped_early']
              and complete['sf_step1_vs_control']['rel_diff'] < 1e-4 and cfg['spatial_forcing']['tap_mode'] == 'split'
              and start['startup_checks']['augmentation_max_abs_diff'] <= 1e-6
              and all(np.isfinite(r['val_align_cos']) and 'grad_align_over_action_shared' in r and 'normalized_active_mse' in r for r in rows)
              and {p.name for p in (run_dir / 'sf_projector').glob('*.npz')} >= {'prefit.npz', 'final.npz', 'best.npz'})
        # Saved parameters: the model only, loadable into the model's state without the projector.
        steps = sorted(int(p.name) for p in (run_dir / 'checkpoints').iterdir())
        with ocp.PyTreeCheckpointer() as ckpt:
            saved = ckpt.restore(run_dir / 'checkpoints' / str(steps[-1]) / 'params')
        keys = set(traverse_util.flatten_dict(saved['params']))
        info.update(checkpoint_steps=steps, saved_leaves=len(keys), saved_top=sorted({k[0] for k in keys}))
        projector_keys = {'ln_scale', 'ln_bias', 'w1', 'b1', 'w2', 'b2'}
        ok = ok and not any(set(map(str, k)) & projector_keys for k in keys) and sorted({k[0] for k in keys}) == sorted(
            {'PaliGemma', 'action_in_proj', 'action_out_proj', 'time_mlp_in', 'time_mlp_out'})
        n_params = sum(np.asarray(v).size for v in traverse_util.flatten_dict(saved['params']).values())
        info.update(saved_params=n_params, config_params=cfg['params'])
        ok = ok and n_params == cfg['params']
    check('trainer SF run: startup checks, step-1 == control, prefit, validation cos, diagnostics, stop rule, '
          'projector saved apart, checkpoint = model parameters only, grad_norm_total (SF) vs grad_norm (control)', ok,
          store_seconds=store_seconds, **info)
    shutil.rmtree(work / 'store', ignore_errors=True)
    shutil.rmtree(work / 'runs' / 'sf' / 'checkpoints', ignore_errors=True)


# ---------------------------------------------------------------- chain
def group_chain():
    """run_e3_chain.sh helpers: preflight reuse only for the vetted code, tap mode, deadline gate, budget consistency."""
    import hashlib
    from datetime import datetime, timezone
    work = TMP / 'chain'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    pre = HERE / 'preflight_sf_v5.py'
    chain = (HERE / 'run_e3_chain.sh').read_text()
    files = {'comparison_pi05_v5_sf.py': ROOT / 'comparison_pi05_v5_sf.py',
             'evaluation/pi05_v4_20261015/sf_jax.py': HERE / 'sf_jax.py',
             'evaluation/pi05_v4_20261015/sf_store.py': HERE / 'sf_store.py'}
    now = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()}
    stale = dict(now, **{'evaluation/pi05_v4_20261015/sf_jax.py': '0' * 64})
    cases = {  # name: (record or None for a missing file, expected --is-current exit, expected --tap-mode exit)
        'current': ({'passed': True, 'code_sha256': now, 'spatial_forcing': {'tap_mode': 'split'}}, 0, 0),
        'code_changed': ({'passed': True, 'code_sha256': stale, 'spatial_forcing': {'tap_mode': 'split'}}, 1, 0),
        'old_format_no_sha': ({'passed': True, 'code_sha256_matches_files': True, 'spatial_forcing': {'tap_mode': 'split'}}, 1, 0),
        'failed': ({'passed': False, 'code_sha256': now, 'spatial_forcing': {'tap_mode': 'separate'}}, 1, 1),
        'missing': (None, 1, 1),
    }
    probe = ('import runpy, sys\nsys.argv = [sys.argv[1], sys.argv[2], sys.argv[3]]\ntry:\n    runpy.run_path(sys.argv[0], run_name="__main__")\n'
             'except SystemExit as e:\n    print("EXIT", e.code, "jax" in sys.modules, "numpy" in sys.modules)\n')
    results, ok = {}, True
    for name, (record, want_current, want_tap) in cases.items():
        path = work / f'{name}.json'
        if record is not None:
            path.write_text(json.dumps(record))
        got = {}
        for mode in ('--is-current', '--tap-mode'):
            out = subprocess.run([PY, '-c', probe, str(pre), mode, str(path)], capture_output=True, text=True, timeout=120,
                                 env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
            last = out.stdout.strip().splitlines()
            got[mode] = {'exit': int(last[-1].split()[1]), 'heavy_imports': last[-1].split()[2:], 'stdout': last[:-1]}
        results[name] = got
        ok = ok and got['--is-current']['exit'] == want_current and got['--tap-mode']['exit'] == want_tap
        ok = ok and all(g['heavy_imports'] == ['False', 'False'] for g in got.values())
    ok = ok and results['current']['--tap-mode']['stdout'] == ['split']
    ok = ok and 'evaluation/pi05_v4_20261015/sf_jax.py' in results['code_changed']['--is-current']['stdout'][0]
    check('preflight_sf_v5.py --is-current / --tap-mode: reuse only a passed record of the code on disk, no jax/numpy import',
          ok, cases=results)

    # Deadline gate: the real fits()/ts() lines of the chain, evaluated against a deadline one hour from now.
    lines = chain.splitlines()
    defs = [next(x for x in lines if x.startswith(f'{f}(){{')) for f in ('ts', 'fits')]
    deadline = datetime.fromtimestamp(time.time() + 3600, timezone.utc).isoformat(timespec='seconds')
    gate = {}
    for need in (1800, 3500, 3700, 12600):
        out = subprocess.run(['bash', '-c', '\n'.join(defs) + '\nDEADLINE=$1\nfits $2 && echo FITS || echo NOFIT', 'x', deadline, str(need)],
                             capture_output=True, text=True, timeout=30)
        gate[need] = out.stdout.strip()
    var = {k: v.split('#')[0].strip() for k, v in (x.split('=', 1) for x in lines if x[:1].isupper() and '=' in x and ' ' not in x.split('=')[0])}
    ts = lambda s: datetime.fromisoformat(s).timestamp()  # noqa: E731
    budget_ok = (ts(var['DEADLINE']) - ts(var['FEATURES_FINISH_BY']) == int(var['E3_BUDGET_SPLIT']) + int(var['PREFLIGHT_BUDGET'])
                 and int(var['E3_BUDGET_SEPARATE']) > int(var['E3_BUDGET_SPLIT']) and ts(var['WAIT_UNTIL']) < ts(var['FEATURES_FINISH_BY']))
    syntax = subprocess.run(['bash', '-n', str(HERE / 'run_e3_chain.sh')], capture_output=True, text=True)
    check('run_e3_chain.sh: bash -n, fits() gate, FEATURES_FINISH_BY = DEADLINE - E3 split budget - preflight budget',
          syntax.returncode == 0 and gate == {1800: 'FITS', 3500: 'FITS', 3700: 'NOFIT', 12600: 'NOFIT'} and budget_ok,
          gate=gate, budget_ok=budget_ok, syntax_err=syntax.stderr[-500:],
          budgets={k: var[k] for k in ('DEADLINE', 'FEATURES_FINISH_BY', 'WAIT_UNTIL', 'PREFLIGHT_BUDGET', 'E3_BUDGET_SPLIT', 'E3_BUDGET_SEPARATE')})
    # The chain must never download unless --fetch is given, and E3 must run with the preflight's tap mode.
    fetch_calls = [x for x in lines if 'fetch_vggt.sh' in x and not x.lstrip().startswith('#')]
    check('run_e3_chain.sh: fetch only under --fetch, E3 uses --sf-tap $TAP after preflight_current',
          all(('status fetch' in x or 'bash $V/fetch_vggt.sh' in x or 'wait_vggt' in x) for x in fetch_calls)
          and chain.index('if [ "${1:-}" = "--fetch" ]') < chain.index('bash $V/fetch_vggt.sh')
          and '--sf-tap $TAP' in chain and chain.index('preflight_current || fail e3') < chain.index('--sf-tap $TAP'),
          fetch_lines=fetch_calls)


GROUPS = {'numeric': group_numeric, 'warp': group_warp, 'model': group_model, 'store': group_store, 'trainer': group_trainer,
          'chain': group_chain}

if __name__ == '__main__':
    names = sys.argv[1:] or list(GROUPS)
    TMP.mkdir(parents=True, exist_ok=True)
    for name in names:
        t = time.monotonic()
        try:
            GROUPS[name]()
        except Exception:
            check(f'{name}: no exception', False, traceback=traceback.format_exc()[-3000:])
        print(f'GROUP_DONE {name} {time.monotonic() - t:.1f}s', flush=True)
    out = HERE / 'tmp' / f'test_sf_cpu_{"_".join(names)}.json'
    out.write_text(json.dumps(RESULTS, indent=2, default=str))
    failed = [k for k, v in RESULTS.items() if not v['ok']]
    print('SUMMARY', json.dumps({'passed': len(RESULTS) - len(failed), 'failed': failed, 'file': str(out)}), flush=True)
    sys.exit(1 if failed else 0)
