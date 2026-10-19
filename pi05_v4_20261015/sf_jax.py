"""E3 (Spatial Forcing, 2026-10-15): JAX pieces for openpi pi0.5. Nothing in openpi is modified.

Design: E3_SPATIAL_FORCING_DESIGN.md. Training-only auxiliary loss
    L = L_action + w * L_align,   L_align = mean_batch(1 - mean_{valid image tokens} cos(proj(h_k), f_VGGT + PE))
h_k = residual stream of the PaliGemma expert after the first k of its 18 blocks (k = 12: openpi-SF's pi0 setting),
for the 768 image tokens (3 cameras x 256). proj = LayerNorm -> Linear -> GELU(erf) -> Linear (openpi-SF AlignProjector
with use_vlm_norm). The projector is a separate pytree with its own AdamW and is never part of the openpi TrainState,
so checkpoints, weight loading, gradient clipping and the served model are exactly those of comparison_pi05_v3.py.

The k-th hidden state comes from running the same stacked parameters as two scans (blocks [0, k) then [k, depth)),
which is the computation of gemma.Module.__call__ split in two (no extra FLOPs). The base camera is randomly cropped,
resized and rotated by openpi's training augmentation; the same augmax chain with the same per-sample keys is run on a
pixel-coordinate map, and the VGGT target grid of the base camera is resampled at each augmented token's source
position (tokens whose centre falls in the rotation's empty corners are excluded, like SF's padding mask).
"""
import dataclasses

import augmax
import flax.nnx as nnx
from flax.nnx.bridge import variables as bridge_vars
import jax
import jax.numpy as jnp
import optax

from openpi.models import gemma as _gemma
from openpi.models import model as _model
from openpi.models import pi0 as _pi0

BASE_KEY = 'base_0_rgb'
PATCH = 14
TOKENS_PER_IMAGE = 256


# ---------------- k-th layer tap ----------------
def _run_layers(module, xs, positions, mask, adarms_cond):
    # = gemma.Module.__call__: self.layers(embedded, kv_cache, positions, mask, adarms_cond, deterministic), kv_cache None
    return module.layers(xs, None, positions, mask, adarms_cond, True)


def _run_final_norms(module, xs, adarms_cond):
    # = gemma.Module.__call__ return statement
    return [f(e, a)[0] if e is not None else e for f, e, a in zip(module.final_norms, xs, adarms_cond, strict=True)]


class Tap:
    """Runs model.PaliGemma.llm as two scans and also returns the PaliGemma residual stream after `layer` blocks."""

    def __init__(self, model_config, layer):
        configs = [_gemma.get_config(model_config.paligemma_variant), _gemma.get_config(model_config.action_expert_variant)]
        self.depth = configs[0].depth
        assert 0 < layer < self.depth, f'--sf-layer must be in [1, {self.depth - 1}]'
        self.layer = layer
        self.dtype = model_config.dtype

        def module(depth):  # same construction as pi0.Pi0.__init__, only the depth differs
            return _gemma.Module(configs=[dataclasses.replace(c, depth=depth) for c in configs],
                                 embed_dtype=model_config.dtype, adarms=model_config.pi05)
        self.lower, self.upper = module(layer), module(self.depth - layer)

    def params(self, model):
        """Linen parameters of model.PaliGemma.llm split at the tap (as in nnx.bridge.ToNNX.__call__); differentiable."""
        llm = model.PaliGemma.llm
        p = bridge_vars.nnx_attrs_to_linen_vars({n: getattr(llm, n) for n in llm.linen_attributes})['params']
        k = self.layer
        lower = {**p, 'layers': jax.tree.map(lambda x: x[:k], p['layers'])}
        upper = {**p, 'layers': jax.tree.map(lambda x: x[k:], p['layers'])}
        return lower, upper

    def llm(self, model, xs, positions, attn_mask, adarms_cond):
        """= model.PaliGemma.llm(xs, mask=attn_mask, positions=positions, adarms_cond=adarms_cond) (outputs only), plus h_k."""
        lower, upper = self.params(model)
        xs = jax.tree.map(lambda e: e.astype(self.dtype), xs)
        mask = jnp.asarray(attn_mask)[:, None, :, :]
        h, _ = self.lower.apply({'params': lower}, xs, positions, mask, adarms_cond, method=_run_layers)
        tap = h[0]
        h, _ = self.upper.apply({'params': upper}, h, positions, mask, adarms_cond, method=_run_layers)
        return self.upper.apply({'params': upper}, h, adarms_cond, method=_run_final_norms), tap

    def prefix_hidden(self, model, observation):
        """h_k of the prefix alone (images + text) for an already preprocessed observation. Equal to the prefix part of
        the joint pass because prefix tokens never attend to suffix tokens (pi0.py prefix-LM mask)."""
        tokens, mask, ar_mask = model.embed_prefix(observation)
        attn = _pi0.make_attn_mask(mask, ar_mask)
        positions = jnp.cumsum(mask, axis=1) - 1
        lower, _ = self.params(model)
        h, _ = self.lower.apply({'params': lower}, [tokens.astype(self.dtype), None], positions, attn[:, None, :, :],
                                [None, None], method=_run_layers)
        return h[0]


def tapped_compute_loss(tap, model, rng, observation, actions, *, train):
    """pi0.Pi0.compute_loss line by line (same rng split and use), with the llm call replaced by tap.llm.
    Returns (per-sample, per-step loss [B, H], h_k [B, prefix, width])."""
    preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    observation = _model.preprocess_observation(preprocess_rng, observation, train=train)
    batch_shape = actions.shape[:-2]
    noise = jax.random.normal(noise_rng, actions.shape)
    time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
    time_expanded = time[..., None, None]
    x_t = time_expanded * noise + (1 - time_expanded) * actions
    u_t = noise - actions
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(observation, x_t, time)
    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    attn_mask = _pi0.make_attn_mask(input_mask, ar_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    (prefix_out, suffix_out), hidden = tap.llm(model, [prefix_tokens, suffix_tokens], positions, attn_mask,
                                               [None, adarms_cond])
    v_t = model.action_out_proj(suffix_out[:, -model.action_horizon:])
    return jnp.mean(jnp.square(v_t - u_t), axis=-1), hidden


TAP_MODES = ('split', 'separate')


def action_and_hidden(tap, mode, model, rng, observation, actions):
    """Training forward: per-sample action loss [B, H] and h_k. 'split': one joint pass run as two scans (no extra
    compute). 'separate' (fallback): the unmodified model.compute_loss plus a prefix-only pass for h_k on the same
    augmented images (same preprocess key); mathematically identical, about +50% step time."""
    if mode == 'split':
        return tapped_compute_loss(tap, model, rng, observation, actions, train=True)
    assert mode == 'separate', mode
    chunked_loss = model.compute_loss(rng, observation, actions, train=True)
    obs = _model.preprocess_observation(jax.random.split(rng, 3)[0], observation, train=True)
    return chunked_loss, tap.prefix_hidden(model, obs)


# ---------------- projector and loss ----------------
def projector_init(key, d_in, d_out, d_hidden=None):
    """openpi-SF AlignProjector(use_vlm_norm=True): LayerNorm(d_in) -> Linear(d_in, d_hidden) -> GELU -> Linear(d_hidden, d_out),
    xavier-uniform kernels, zero biases; d_hidden = 2 x 1024 = 2048 (= d_out for VGGT-1B)."""
    d_hidden = d_out if d_hidden is None else d_hidden
    k1, k2 = jax.random.split(key)
    xavier = jax.nn.initializers.xavier_uniform()
    return {'ln_scale': jnp.ones((d_in,), jnp.float32), 'ln_bias': jnp.zeros((d_in,), jnp.float32),
            'w1': xavier(k1, (d_in, d_hidden), jnp.float32), 'b1': jnp.zeros((d_hidden,), jnp.float32),
            'w2': xavier(k2, (d_hidden, d_out), jnp.float32), 'b2': jnp.zeros((d_out,), jnp.float32)}


def projector_apply(p, h, eps=1e-5):
    h = h.astype(jnp.float32)
    mu = jnp.mean(h, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(h - mu), axis=-1, keepdims=True)
    h = (h - mu) * jax.lax.rsqrt(var + eps) * p['ln_scale'] + p['ln_bias']
    h = jax.nn.gelu(h @ p['w1'] + p['b1'], approximate=False)
    return h @ p['w2'] + p['b2']


def _normalize(x, eps=1e-12):  # torch F.normalize
    return x / jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(x), axis=-1, keepdims=True)), eps)


def token_cos(pred, target):
    return jnp.sum(_normalize(pred.astype(jnp.float32)) * _normalize(target.astype(jnp.float32)), axis=-1)


def align_loss(pred, target, valid):
    """openpi-SF compute_align_loss_cosine: per sample 1 - mean cos over valid tokens, then mean over the batch.
    pred, target [B, N, D]; valid [B, N]. Returns (loss, mean per-sample cos)."""
    v = valid.astype(jnp.float32)
    per = jnp.sum(token_cos(pred, target) * v, axis=-1) / jnp.maximum(jnp.sum(v, axis=-1), 1.0)
    return jnp.mean(1.0 - per), jnp.mean(per)


# ---------------- targets ----------------
def base_chain(height, width, input_types=None):
    """openpi model.preprocess_observation's training chain for a non-wrist camera (same objects, same order)."""
    return augmax.Chain(
        augmax.RandomCrop(int(width * 0.95), int(height * 0.95)),
        augmax.Resize(width, height),
        augmax.Rotate((-5, 5)),
        augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5),
        input_types=input_types)


def augment_with_coords(preprocess_rng, image):
    """image [B, H, W, 3] in [-1, 1] (Observation.images[base]). Returns (augmented image in [-1, 1], equal to
    preprocess_observation(preprocess_rng, ..., train=True).images[base], and the augmented (y, x, 1) source-pixel map)."""
    b, h, w, _ = image.shape
    yy, xx = jnp.meshgrid(jnp.arange(h, dtype=jnp.float32), jnp.arange(w, dtype=jnp.float32), indexing='ij')
    coords = jnp.broadcast_to(jnp.stack([yy, xx, jnp.ones_like(yy)], axis=-1), (b, h, w, 3))
    chain = base_chain(h, w, input_types=[augmax.InputType.IMAGE, augmax.InputType.DENSE])
    keys = jax.random.split(preprocess_rng, b)  # = preprocess_observation: one key per sample, same rng for every camera
    out_image, out_coords = jax.vmap(chain)(keys, [image / 2.0 + 0.5, coords])
    return out_image * 2.0 - 1.0, out_coords


def token_sources(coords, patch=PATCH):
    """Augmented (y, x, 1) map [B, H, W, 3] -> (u [B, g, g, 2] target-grid coordinates of each token centre's source,
    valid [B, g, g]). Token (r, c) covers pixels [14r, 14r + 14) x [14c, 14c + 14), centre 14r + 6.5; the map is affine,
    so the mean of the 4 centre pixels is the exact source of the centre. u = (source - 6.5) / 14 (identity -> (r, c))."""
    b, h, w, _ = coords.shape
    g = h // patch
    c = coords.reshape(b, g, patch, g, patch, 3)[:, :, patch // 2 - 1:patch // 2 + 1, :, patch // 2 - 1:patch // 2 + 1, :]
    valid = jnp.all(c[..., 2] >= 0.999, axis=(2, 4))  # all 4 centre pixels sampled from inside the source image
    src = jnp.mean(c[..., :2], axis=(2, 4))
    return (src - (patch - 1) / 2.0) / patch, valid


def sample_grid(grid, u):
    """Bilinear sample of grid [B, g, g, D] at u [B, g2, g2, 2] (row, col), clamped to the grid. Float32 result."""
    b, g = grid.shape[0], grid.shape[1]
    u = jnp.clip(u, 0.0, g - 1.0)
    i0 = jnp.clip(jnp.floor(u), 0, g - 2).astype(jnp.int32)
    f = u - i0
    y0, x0, fy, fx = i0[..., 0], i0[..., 1], f[..., 0:1], f[..., 1:2]
    bi = jnp.arange(b)[:, None, None]

    def at(y, x):
        return grid[bi, y, x].astype(jnp.float32)
    return (at(y0, x0) * (1 - fy) * (1 - fx) + at(y0, x0 + 1) * (1 - fy) * fx
            + at(y0 + 1, x0) * fy * (1 - fx) + at(y0 + 1, x0 + 1) * fy * fx)


def targets(features, pe16, base_u=None, base_valid=None):
    """features [B, 3, g, g, D] (store rows), pe16 [g, g, D]. Returns (target [B, 3*g*g, D] float32, valid [B, 3*g*g]).
    Without base_u (no augmentation) every target is store row + PE, i.e. exactly SF's pooled VGGT feature + PE."""
    f = features.astype(jnp.float32)
    base = f[:, 0] if base_u is None else sample_grid(f[:, 0], base_u)
    t = jnp.stack([base, f[:, 1], f[:, 2]], axis=1) + pe16.astype(jnp.float32)
    b, s, g, _, d = t.shape
    valid = jnp.ones((b, s, g, g), bool)
    if base_valid is not None:
        valid = valid.at[:, 0].set(base_valid)
    return t.reshape(b, s * g * g, d), valid.reshape(b, s * g * g)


def train_targets(train_rng, observation, features, pe16):
    """Targets for a training step whose model rng is train_rng (compute_loss splits it into preprocess/noise/time)."""
    preprocess_rng = jax.random.split(train_rng, 3)[0]
    _, coords = augment_with_coords(preprocess_rng, observation.images[BASE_KEY])
    u, ok = token_sources(coords)
    t, valid = targets(features, pe16, u, ok)
    return t, valid, jnp.mean(ok.astype(jnp.float32))


def n_image_tokens(observation):
    assert list(observation.images) == list(_model.IMAGE_KEYS), list(observation.images)
    return len(_model.IMAGE_KEYS) * TOKENS_PER_IMAGE


# ---------------- steps ----------------
def sf_train_step(config, tap, mode, weight, proj_tx, rng, state, proj, proj_opt, batch, features, pe16):
    """openpi scripts/train.py train_step (same lines, same order, same rng) with L = L_action + weight * L_align.
    The projector has its own optimizer; config.optimizer (incl. clip_by_global_norm) sees only the model gradient."""
    model = nnx.merge(state.model_def, state.params)
    model.train()
    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch
    target, valid, base_valid = train_targets(train_rng, observation, features, pe16)
    n_img = n_image_tokens(observation)

    def loss_fn(model, proj, rng, observation, actions):
        chunked_loss, hidden = action_and_hidden(tap, mode, model, rng, observation, actions)
        action = jnp.mean(chunked_loss)
        align, cos = align_loss(projector_apply(proj, hidden[:, :n_img]), target, valid)
        return action + weight * align, (action, align, cos)

    diff_state = nnx.DiffState(0, config.trainable_filter)
    (_, (loss, align, cos)), (grads, proj_grads) = nnx.value_and_grad(
        loss_fn, argnums=(diff_state, 1), has_aux=True)(model, proj, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)
    nnx.update(model, new_params)
    new_params = nnx.state(model)
    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(new_state, ema_params=jax.tree.map(
            lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params))

    proj_updates, new_proj_opt = proj_tx.update(proj_grads, proj_opt, proj)
    new_proj = optax.apply_updates(proj, proj_updates)
    info = {'loss': loss, 'grad_norm': optax.global_norm(grads), 'align_loss': align, 'align_cos': cos,
            'proj_grad_norm': optax.global_norm(proj_grads), 'base_valid_fraction': base_valid}
    return new_state, new_proj, new_proj_opt, info


def prefit_step(tap, proj_tx, model_def, params, rng, proj, proj_opt, batch, features, pe16):
    """Projector-only step on frozen VLA features (stage 0). rng plays the role of train_rng (same augmentation path)."""
    model = nnx.merge(model_def, params)
    model.eval()
    observation, _ = batch
    target, valid, base_valid = train_targets(rng, observation, features, pe16)
    preprocess_rng = jax.random.split(rng, 3)[0]
    obs = _model.preprocess_observation(preprocess_rng, observation, train=True)
    hidden = jax.lax.stop_gradient(tap.prefix_hidden(model, obs)[:, :n_image_tokens(obs)])

    def loss_fn(proj):
        return align_loss(projector_apply(proj, hidden), target, valid)
    (loss, cos), grads = jax.value_and_grad(loss_fn, has_aux=True)(proj)
    updates, proj_opt = proj_tx.update(grads, proj_opt, proj)
    return optax.apply_updates(proj, updates), proj_opt, {'align_loss': loss, 'align_cos': cos,
                                                          'proj_grad_norm': optax.global_norm(grads),
                                                          'base_valid_fraction': base_valid}


def validation_cos(tap, model_def, params, proj, observation, features, pe16):
    """No augmentation (train=False): per-sample, per-camera mean token cos [B, 3]."""
    model = nnx.merge(model_def, params)
    model.eval()
    obs = _model.preprocess_observation(None, observation, train=False)
    n_img = n_image_tokens(obs)
    pred = projector_apply(proj, tap.prefix_hidden(model, obs)[:, :n_img])
    target, _ = targets(features, pe16)
    cos = token_cos(pred, target)
    return cos.reshape(cos.shape[0], len(_model.IMAGE_KEYS), -1).mean(axis=-1)


def shared_mask(path, layer):
    """Parameters both losses reach: SigLIP, the token embedder and PaliGemma-expert blocks [0, layer).
    Returns None (not shared) or a slice for the stacked block axis."""
    names = [str(getattr(k, 'key', getattr(k, 'name', k))) for k in path]
    if names[:2] == ['PaliGemma', 'img'] or names[:3] == ['PaliGemma', 'llm', 'embedder']:
        return slice(None)
    if names[:3] == ['PaliGemma', 'llm', 'layers'] and not any(n.endswith('_1') for n in names):
        return slice(0, layer)
    return None


def _norms(grads, layer):
    leaves = jax.tree_util.tree_flatten_with_path(grads)[0]
    total = sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for _, x in leaves)
    shared = 0.0
    for path, x in leaves:
        s = shared_mask(path, layer)
        if s is not None:
            shared = shared + jnp.sum(jnp.square(x[s].astype(jnp.float32)))
    return jnp.sqrt(total), jnp.sqrt(shared)


def gradient_parts(config, tap, mode, weight, which, train_rng, state, proj, batch, features, pe16):
    """Diagnostic on a fixed batch and a fixed rng: norm of the model gradient of L_action ('action') or of
    weight * L_align ('align'), over all parameters and over the shared ones. Changes nothing."""
    model = nnx.merge(state.model_def, state.params)
    model.train()
    observation, actions = batch
    target, valid, _ = train_targets(train_rng, observation, features, pe16)
    n_img = n_image_tokens(observation)

    def loss_fn(model):
        chunked_loss, hidden = action_and_hidden(tap, mode, model, train_rng, observation, actions)
        if which == 'action':
            return jnp.mean(chunked_loss)
        return weight * align_loss(projector_apply(proj, hidden[:, :n_img]), target, valid)[0]
    grads = nnx.grad(loss_fn, argnums=nnx.DiffState(0, config.trainable_filter))(model)
    return _norms(grads, tap.layer)
